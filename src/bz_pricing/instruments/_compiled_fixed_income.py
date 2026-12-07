from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.cache import get_cache_generation, is_cache_enabled
from bz_pricing.core.curves import Curve, SimpleCurve
from bz_pricing.core.discount import coerce_compounding
from bz_pricing.core.parallel import lin_parts, process_jobs, resolve_num_threads
from bz_pricing.core.portfolio_core import (
    price_cashflow_matrix_scenarios_csr,
    price_cashflow_portfolio_csr,
    reinterpolate_and_price_curve_scenarios_csr,
)
from bz_pricing.instruments._portfolio_adapters import extract_curve_rates
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet, compute_var_metrics


def _compute_portfolio_var(
    stress_fn: Callable[..., Dict[str, Any]],
    scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
    tickers: Sequence[str],
    classes: Sequence[str],
    confidence_levels: Sequence[float] = (0.95, 0.99),
    weights: Optional[Sequence[float]] = None,
    n_jobs: int = 1,
    mp_batches: int = 1,
    use_cache: Optional[bool] = None,
) -> Dict[str, Any]:
    """Executa reprecificação integral dos cenários e consolida VaR, CVaR e contribuições marginais."""
    scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
    kwargs: Dict[str, Any] = {"n_jobs": n_jobs, "mp_batches": mp_batches}
    if use_cache is not None:
        kwargs["use_cache"] = use_cache
    res_stress = stress_fn(scen_set, **kwargs)
    w_use = np.asarray(weights, dtype=np.float64) / np.sum(weights) if weights is not None else scen_set.weights
    return compute_var_metrics(
        res_stress["pnl_matrix"],
        res_stress["base_pv"],
        confidence_levels=confidence_levels,
        weights=w_use,
        scenario_names=scen_set.names,
        tickers=tickers,
        classes=classes,
    )


def _group_key_indices(keys: Sequence[Optional[str]]) -> Dict[str, np.ndarray]:
    grouped: Dict[str, List[int]] = {}
    for idx, key in enumerate(keys):
        if key is not None:
            grouped.setdefault(key, []).append(idx)
    return {k: np.asarray(v, dtype=np.intp) for k, v in grouped.items()}


def _factor_unique_mapping(items: Sequence[Any]) -> Tuple[List[Any], np.ndarray]:
    u_items: List[Any] = []
    idx_map: Dict[Any, int] = {}
    col_idx = np.empty(len(items), dtype=np.int32)
    for i, item in enumerate(items):
        gid = idx_map.get(item)
        if gid is None:
            gid = len(u_items)
            idx_map[item] = gid
            u_items.append(item)
        col_idx[i] = gid
    return u_items, col_idx


def _dedup_rows_by_signature(
    n: int,
    sig_fn: Callable[[int], Tuple[Any, ...]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Agrupa linhas estruturalmente idênticas de um bloco SoA preservando paridade exata."""
    if n <= 1:
        return None, None
    tmpl_map: Dict[Tuple[Any, ...], int] = {}
    uniq_indices: List[int] = []
    row_to_uniq = np.empty(n, dtype=np.int32)
    for i in range(n):
        sig = sig_fn(i)
        uid = tmpl_map.get(sig)
        if uid is None:
            uid = len(uniq_indices)
            tmpl_map[sig] = uid
            uniq_indices.append(i)
        row_to_uniq[i] = uid
    if len(uniq_indices) < n:
        return np.asarray(uniq_indices, dtype=np.int32), row_to_uniq
    return None, None


def _run_fi_reinterp_molecule(
    portfolio: "CompiledFixedIncomePortfolio",
    flow_mask: np.ndarray,
    t_nodes: np.ndarray,
    y_chunk: np.ndarray,
    interp: Any,
    t_sec: Any,
    rd: int,
    rm: str,
    pv_mat: np.ndarray,
    totals: np.ndarray,
    s0: int,
    s1: int,
    extra_chunk: Optional[np.ndarray] = None,
    pre_uniq_t: Optional[np.ndarray] = None,
    pre_flow_to_uniq: Optional[np.ndarray] = None,
    uniq_bond_indices: Optional[np.ndarray] = None,
    bond_to_uniq: Optional[np.ndarray] = None,
    col_indices: Optional[np.ndarray] = None,
) -> None:
    """Executa reinterpolação de curva + reprecificação CSR `nogil` escrevendo direto em `[s0:s1]`."""
    reinterpolate_and_price_curve_scenarios_csr(
        portfolio.offsets,
        portfolio.times,
        portfolio.cashflows,
        portfolio.rates,
        portfolio.day_count_bases,
        portfolio.compoundings,
        portfolio.freqs,
        portfolio.df_truncs,
        portfolio.flow_truncs,
        portfolio.flow_is_truncs,
        portfolio.pv_truncs,
        portfolio.quantities,
        flow_mask,
        t_nodes,
        np.ascontiguousarray(y_chunk, dtype=np.float64),
        interp,
        t_sec,
        int(rd),
        str(rm) == "trunc",
        portfolio.post_scales,
        portfolio.final_truncs,
        extra_chunk,
        pre_uniq_t,
        pre_flow_to_uniq,
        uniq_bond_indices,
        bond_to_uniq,
        pv_mat[s0:s1, :],
        totals[s0:s1],
        col_indices,
    )


def _run_fi_raw_shocks_molecule(
    portfolio: "CompiledFixedIncomePortfolio",
    shocks_chunk: Sequence[MarketShock],
    pv_mat: np.ndarray,
    s0: int,
) -> None:
    """Avalia lote de choques com curvas em paralelo (`nogil` na reinterpolação e no CSR)."""
    for i, sh in enumerate(shocks_chunk):
        pv_mat[s0 + i, :] = portfolio.price_with_shock(sh, return_df=False)[1]


def _run_fi_scenarios_molecule(
    portfolio: "CompiledFixedIncomePortfolio",
    bond_shifts_chunk: np.ndarray,
    pv_mat: np.ndarray,
    totals: np.ndarray,
    s0: int,
    s1: int,
    shift_group_ids: Optional[np.ndarray] = None,
    pre_flow_to_u: Optional[np.ndarray] = None,
    pre_u_rep_bond: Optional[np.ndarray] = None,
    pre_u_tau: Optional[np.ndarray] = None,
    pre_u_base_r: Optional[np.ndarray] = None,
    pre_u_df_tr: Optional[np.ndarray] = None,
    uniq_bond_indices: Optional[np.ndarray] = None,
    bond_to_uniq: Optional[np.ndarray] = None,
    shifts_by_group: bool = False,
    col_indices: Optional[np.ndarray] = None,
) -> None:
    """Executa reprecificação CSR `nogil` para uma molécula `[s0:s1]` escrevendo direto no destino."""
    price_cashflow_matrix_scenarios_csr(
        portfolio.offsets,
        portfolio.times,
        portfolio.cashflows,
        portfolio.rates,
        portfolio.day_count_bases,
        portfolio.compoundings,
        portfolio.freqs,
        portfolio.df_truncs,
        portfolio.flow_truncs,
        portfolio.flow_is_truncs,
        portfolio.pv_truncs,
        portfolio.quantities,
        bond_shifts_chunk,
        portfolio.post_scales,
        portfolio.final_truncs,
        None,
        shift_group_ids,
        pre_flow_to_u,
        pre_u_rep_bond,
        pre_u_tau,
        pre_u_base_r,
        pre_u_df_tr,
        uniq_bond_indices,
        bond_to_uniq,
        pv_mat[s0:s1, :],
        totals[s0:s1],
        shifts_by_group,
        col_indices,
    )



class CompiledFixedIncomePortfolio:
    """
    Representação compilada em memória contígua CSR (Compressed Sparse Row) de títulos de
    renda fixa para avaliação, reprecificação de curva e estresse em Cython (`nogil`).
    """

    def __init__(
        self,
        offsets: np.ndarray,
        times: np.ndarray,
        cashflows: np.ndarray,
        rates: np.ndarray,
        day_count_bases: np.ndarray,
        compoundings: np.ndarray,
        freqs: np.ndarray,
        df_truncs: np.ndarray,
        flow_truncs: np.ndarray,
        flow_is_truncs: np.ndarray,
        pv_truncs: np.ndarray,
        quantities: np.ndarray,
        tickers: List[str],
        classes: List[str],
        post_scales: Optional[np.ndarray] = None,
        final_truncs: Optional[np.ndarray] = None,
        curve_keys: Optional[Sequence[str]] = None,
        credit_keys: Optional[Sequence[Optional[str]]] = None,
        is_credit: Optional[np.ndarray] = None,
    ):
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self.times = np.ascontiguousarray(times, dtype=np.float64)
        self.cashflows = np.ascontiguousarray(cashflows, dtype=np.float64)
        self.rates = np.ascontiguousarray(rates, dtype=np.float64)
        self.day_count_bases = np.ascontiguousarray(day_count_bases, dtype=np.float64)
        self.compoundings = np.ascontiguousarray(compoundings, dtype=np.int32)
        self.freqs = np.ascontiguousarray(freqs, dtype=np.int32)
        self.df_truncs = np.ascontiguousarray(df_truncs, dtype=np.int32)
        self.flow_truncs = np.ascontiguousarray(flow_truncs, dtype=np.int32)
        self.flow_is_truncs = np.ascontiguousarray(flow_is_truncs, dtype=np.int32)
        self.pv_truncs = np.ascontiguousarray(pv_truncs, dtype=np.int32)
        self.quantities = np.ascontiguousarray(quantities, dtype=np.float64)
        self.tickers = list(tickers)
        self.classes = list(classes)
        self.n_instruments = len(self.tickers)
        self.post_scales = (
            np.ascontiguousarray(post_scales, dtype=np.float64)
            if post_scales is not None
            else np.ones(self.n_instruments, dtype=np.float64)
        )
        self.final_truncs = (
            np.ascontiguousarray(final_truncs, dtype=np.int32)
            if final_truncs is not None
            else np.full(self.n_instruments, -1, dtype=np.int32)
        )
        self.curve_keys = list(curve_keys) if curve_keys is not None else ["default"] * self.n_instruments
        self.credit_keys = list(credit_keys) if credit_keys is not None else [None] * self.n_instruments
        self.is_credit = (
            np.ascontiguousarray(is_credit, dtype=np.int32)
            if is_credit is not None
            else np.zeros(self.n_instruments, dtype=np.int32)
        )
        self._flow_curve_idx_cache: Optional[Dict[str, np.ndarray]] = None
        self._cache_gen: int = get_cache_generation()
        self._reinterp_plan_cache: Dict[Optional[str], Tuple[Any, ...]] = {}
        self._matrix_dedup_cache: Dict[bytes, Tuple[Any, ...]] = {}
        self._shift_group_cache: Dict[Tuple[Any, ...], Tuple[Optional[np.ndarray], List[Tuple[Any, ...]]]] = {}
        self._curve_key_groups: Dict[str, np.ndarray] = _group_key_indices(self.curve_keys)
        self._credit_key_groups: Dict[str, np.ndarray] = _group_key_indices(self.credit_keys)
        self._ticker_idx: Dict[str, int] = {tk: idx for idx, tk in enumerate(self.tickers)}
        self._credit_idx: np.ndarray = np.flatnonzero(self.is_credit != 0)
        self._zero_gids: np.ndarray = np.zeros(self.n_instruments, dtype=np.int32)
        self._base_pv_cache: Optional[Tuple[int, np.ndarray]] = None

    def _sync_cache_gen(self) -> None:
        gen = get_cache_generation()
        if gen != self._cache_gen:
            self._reinterp_plan_cache.clear()
            self._matrix_dedup_cache.clear()
            self._shift_group_cache.clear()
            self._base_pv_cache = None
            self._cache_gen = gen

    def _base_pv_vec(self, use_cache: Optional[bool] = None) -> np.ndarray:
        """Calcula apenas o vetor de PVs base em Cython sem custo de duration/convexidade."""
        n_b = self.n_instruments
        if n_b == 0:
            return np.empty(0, dtype=np.float64)
        cache_on = is_cache_enabled(use_cache)
        r_sig = hash(self.rates.tobytes()) if cache_on else 0
        if cache_on:
            self._sync_cache_gen()
            if self._base_pv_cache is not None and self._base_pv_cache[0] == r_sig:
                return self._base_pv_cache[1]
        pre_f2u, pre_rep, pre_tau, pre_r, pre_dftr, uniq_b, b2u, _ = self._get_matrix_dedup_plan(
            self._zero_gids, use_cache=use_cache
        )
        zero_sh = np.zeros((1, 1), dtype=np.float64)
        mat, _ = price_cashflow_matrix_scenarios_csr(
            self.offsets, self.times, self.cashflows, self.rates,
            self.day_count_bases, self.compoundings, self.freqs,
            self.df_truncs, self.flow_truncs, self.flow_is_truncs, self.pv_truncs,
            self.quantities, zero_sh, self.post_scales, self.final_truncs,
            None, self._zero_gids, pre_f2u, pre_rep, pre_tau, pre_r, pre_dftr,
            uniq_b, b2u, None, None, True, None,
        )
        pv_vec = mat[0]
        if cache_on:
            self._base_pv_cache = (r_sig, pv_vec)
        return pv_vec

    def _dedup_bond_templates(
        self,
        extra_bond_keys: Optional[Sequence[int]] = None,
        flow_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Agrupa títulos estruturalmente idênticos preservando paridade exata de PU."""
        n_b = self.n_instruments
        if n_b <= 1:
            return None, None
        has_fm = flow_mask is not None
        has_extra_k = extra_bond_keys is not None
        offsets = self.offsets
        times = self.times
        cashflows = self.cashflows
        rates = self.rates
        bases = self.day_count_bases
        comps = self.compoundings
        freqs = self.freqs
        df_trs = self.df_truncs
        fl_trs = self.flow_truncs
        fl_is_trs = self.flow_is_truncs
        pv_trs = self.pv_truncs
        p_scales = self.post_scales
        fin_trs = self.final_truncs

        def _sig(k: int) -> Tuple[Any, ...]:
            s_i = int(offsets[k])
            e_i = int(offsets[k + 1])
            return (
                float(bases[k]),
                int(comps[k]),
                int(freqs[k]),
                int(df_trs[k]),
                int(fl_trs[k]),
                int(fl_is_trs[k]),
                int(pv_trs[k]),
                float(p_scales[k]),
                int(fin_trs[k]),
                int(extra_bond_keys[k]) if has_extra_k else 0,
                times[s_i:e_i].tobytes(),
                cashflows[s_i:e_i].tobytes(),
                rates[s_i:e_i].tobytes(),
                flow_mask[s_i:e_i].tobytes() if has_fm else b"",
            )

        return _dedup_rows_by_signature(n_b, _sig)

    def _get_reinterp_plan(self, curve_key: Optional[str], use_cache: Optional[bool] = None) -> Tuple[Any, ...]:
        cache_on = is_cache_enabled(use_cache)
        if cache_on:
            self._sync_cache_gen()
            cached = self._reinterp_plan_cache.get(curve_key)
            if cached is not None:
                return cached
        flow_mask = self._build_flow_mask(curve_key)
        n_flows = len(self.times)
        masked_pos = np.flatnonzero((flow_mask != 0) & (self.times > 0.0))
        if len(masked_pos) > 0:
            uniq_t, inv_idx = np.unique(self.times[masked_pos], return_inverse=True)
            uniq_t = np.ascontiguousarray(uniq_t, dtype=np.float64)
            flow_to_uniq = np.full(n_flows, -1, dtype=np.int32)
            flow_to_uniq[masked_pos] = inv_idx.astype(np.int32, copy=False)
        else:
            uniq_t = np.empty(0, dtype=np.float64)
            flow_to_uniq = np.full(n_flows, -1, dtype=np.int32)
        uniq_b, b2u = self._dedup_bond_templates(flow_mask=flow_mask)
        if uniq_b is not None:
            eval_flows = int(np.sum(self.offsets[uniq_b + 1] - self.offsets[uniq_b]))
        else:
            eval_flows = n_flows
        plan = (flow_mask, uniq_t, flow_to_uniq, uniq_b, b2u, eval_flows)
        if cache_on:
            if len(self._reinterp_plan_cache) >= 32:
                self._reinterp_plan_cache.clear()
            self._reinterp_plan_cache[curve_key] = plan
        return plan

    def _get_matrix_dedup_plan(
        self,
        shift_group_ids: Optional[np.ndarray],
        use_cache: Optional[bool] = None,
    ) -> Tuple[Any, ...]:
        n_flows = len(self.times)
        if shift_group_ids is None:
            return (None, None, None, None, None, None, None, n_flows)
        cache_on = is_cache_enabled(use_cache)
        cache_key = shift_group_ids.tobytes() if cache_on else b""
        if cache_on:
            self._sync_cache_gen()
            cached = self._matrix_dedup_cache.get(cache_key)
            if cached is not None:
                return cached
        uniq_b, b2u = self._dedup_bond_templates(extra_bond_keys=shift_group_ids)
        exp_code = int(coerce_compounding("exponential"))
        offsets = self.offsets
        times = self.times
        rates = self.rates
        bases = self.day_count_bases
        comps = self.compoundings
        df_trs = self.df_truncs
        bonds_iter = uniq_b if uniq_b is not None else range(self.n_instruments)
        eval_flows = 0
        n_exp_flows = 0
        key_map: Dict[Tuple[int, float, float, int], int] = {}
        rep_list: List[int] = []
        tau_list: List[float] = []
        rate_list: List[float] = []
        dftr_list: List[int] = []
        flow_to_u = np.full(n_flows, -1, dtype=np.int32)
        for k in bonds_iter:
            k_i = int(k)
            s_i = int(offsets[k_i])
            e_i = int(offsets[k_i + 1])
            eval_flows += (e_i - s_i)
            if int(comps[k_i]) != exp_code:
                continue
            basis = float(bases[k_i])
            inv_basis = 1.0 / (basis if basis > 0.0 else 252.0)
            g_k = int(shift_group_ids[k_i])
            df_tr = int(df_trs[k_i])
            for idx in range(s_i, e_i):
                tau = float(times[idx]) * inv_basis
                if tau > 0.0:
                    n_exp_flows += 1
                    r_v = float(rates[idx])
                    d_key = (g_k, tau, r_v, df_tr)
                    uid = key_map.get(d_key)
                    if uid is None:
                        uid = len(rep_list)
                        key_map[d_key] = uid
                        rep_list.append(k_i)
                        tau_list.append(tau)
                        rate_list.append(r_v)
                        dftr_list.append(df_tr)
                    flow_to_u[idx] = uid
        if 0 < len(rep_list) < n_exp_flows:
            plan = (
                flow_to_u,
                np.asarray(rep_list, dtype=np.int32),
                np.asarray(tau_list, dtype=np.float64),
                np.asarray(rate_list, dtype=np.float64),
                np.asarray(dftr_list, dtype=np.int32),
                uniq_b,
                b2u,
                eval_flows,
            )
        else:
            plan = (None, None, None, None, None, uniq_b, b2u, eval_flows)
        if cache_on:
            if len(self._matrix_dedup_cache) >= 16:
                self._matrix_dedup_cache.clear()
            self._matrix_dedup_cache[cache_key] = plan
        return plan

    def _get_shift_group_plan(
        self,
        active_c_keys: frozenset,
        active_s_keys: frozenset,
        has_sp_base: bool,
        use_cache: Optional[bool] = None,
    ) -> Tuple[Optional[np.ndarray], List[Tuple[Any, ...]]]:
        n_b = self.n_instruments
        cache_on = is_cache_enabled(use_cache)
        skey = (active_c_keys, active_s_keys, bool(has_sp_base))
        if cache_on:
            self._sync_cache_gen()
            cached = self._shift_group_cache.get(skey)
            if cached is not None:
                return cached
        gid_map: Dict[Tuple[Any, ...], int] = {}
        group_specs: List[Tuple[Any, ...]] = []
        g_ids = np.empty(n_b, dtype=np.int32)
        for k in range(n_b):
            ck = self.curve_keys[k] if self.curve_keys[k] in active_c_keys else None
            crk = self.credit_keys[k] if (self.credit_keys[k] in active_s_keys) else None
            tk_k = self.tickers[k] if (crk is None and self.tickers[k] in active_s_keys) else None
            cred_flag = bool(self.is_credit[k]) if has_sp_base else False
            g_key = (ck, crk, tk_k, cred_flag)
            gid = gid_map.get(g_key)
            if gid is None:
                gid = len(group_specs)
                gid_map[g_key] = gid
                group_specs.append(g_key)
            g_ids[k] = gid
        res = (g_ids, group_specs) if len(group_specs) < n_b else (None, [])
        if cache_on:
            if len(self._shift_group_cache) >= 16:
                self._shift_group_cache.clear()
            self._shift_group_cache[skey] = res
        return res

    def _get_flow_indices_by_curve_key(self) -> Dict[str, np.ndarray]:
        if self._flow_curve_idx_cache is not None:
            return self._flow_curve_idx_cache
        n_flows = len(self.times)
        if self.n_instruments == 0 or n_flows == 0:
            self._flow_curve_idx_cache = {}
            return self._flow_curve_idx_cache
        unique_keys = set(self.curve_keys)
        if len(unique_keys) == 1:
            self._flow_curve_idx_cache = {next(iter(unique_keys)): np.arange(n_flows, dtype=np.int32)}
            return self._flow_curve_idx_cache

        grouped: Dict[str, List[np.ndarray]] = {}
        for k in range(self.n_instruments):
            s_i, e_i = int(self.offsets[k]), int(self.offsets[k + 1])
            if e_i > s_i:
                grouped.setdefault(self.curve_keys[k], []).append(np.arange(s_i, e_i, dtype=np.int32))
        self._flow_curve_idx_cache = {ck: np.concatenate(chunks) for ck, chunks in grouped.items()}
        return self._flow_curve_idx_cache

    def _build_df(self, arrays: Tuple[np.ndarray, ...]) -> pd.DataFrame:
        pu, pv_pos, dur, mac_d, mod_d, dv01, conv = arrays
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "pu": pu,
            "pv_total": pv_pos,
            "duration": dur,
            "macaulay_duration": mac_d,
            "modified_duration": mod_d,
            "dv01_total": dv01,
            "convexity": conv,
        })

    def _run_csr(self, rates: np.ndarray, rate_shift: float) -> Tuple[np.ndarray, ...]:
        return price_cashflow_portfolio_csr(
            self.offsets,
            self.times,
            self.cashflows,
            rates,
            self.day_count_bases,
            self.compoundings,
            self.freqs,
            self.df_truncs,
            self.flow_truncs,
            self.flow_is_truncs,
            self.pv_truncs,
            self.quantities,
            float(rate_shift),
            self.post_scales,
            self.final_truncs,
        )

    def price_arrays(self, rate_shift: float = 0.0) -> Tuple[np.ndarray, ...]:
        """Executa o kernel Cython retornando arrays NumPy brutos sem alocação de DataFrame."""
        return self._run_csr(self.rates, rate_shift)

    def price(self, rate_shift: float = 0.0) -> pd.DataFrame:
        """Retorna DataFrame consolidado com PU, valor financeiro, duration, DV01 e convexidade."""
        return self._build_df(self.price_arrays(rate_shift=rate_shift))

    def reprice_with_curve(
        self,
        curve_or_map: Union[Curve, float, Dict[str, Union[float, Curve]]],
        rate_shift: float = 0.0,
        return_df: bool = True,
        use_cache: Optional[bool] = None,
    ) -> Union[pd.DataFrame, Tuple[np.ndarray, ...]]:
        """
        Reavalia os fluxos CSR já compilados contra uma nova curva ou mapa `{curve_key: curva}`
        sem reconstruir objetos ou consultar calendários.
        """
        if len(self.times) == 0:
            rates_new = self.rates
        elif isinstance(curve_or_map, (Curve, int, float)):
            if isinstance(curve_or_map, Curve) and len(self.times) >= 64:
                _, uniq_t, f2u, _, _, _ = self._get_reinterp_plan(None, use_cache=use_cache)
                if len(uniq_t) > 0 and len(uniq_t) < len(self.times):
                    uniq_r = extract_curve_rates(uniq_t, curve_or_map, use_cache=use_cache)
                    rates_new = np.zeros(len(self.times), dtype=np.float64)
                    pos_m = f2u >= 0
                    rates_new[pos_m] = uniq_r[f2u[pos_m]]
                else:
                    rates_new = extract_curve_rates(self.times, curve_or_map, use_cache=use_cache)
            else:
                rates_new = extract_curve_rates(self.times, curve_or_map, use_cache=use_cache)
        elif isinstance(curve_or_map, dict):
            rates_new = self.rates.copy()
            for ck, f_idx in self._get_flow_indices_by_curve_key().items():
                if ck in curve_or_map:
                    c_obj = curve_or_map[ck]
                    if isinstance(c_obj, Curve) and len(f_idx) >= 64:
                        _, uniq_t, f2u, _, _, _ = self._get_reinterp_plan(ck, use_cache=use_cache)
                        if len(uniq_t) > 0 and len(uniq_t) < len(f_idx):
                            uniq_r = extract_curve_rates(uniq_t, c_obj, use_cache=use_cache)
                            sub_u = f2u[f_idx]
                            pos_m = sub_u >= 0
                            sub_out = np.zeros(len(f_idx), dtype=np.float64)
                            sub_out[pos_m] = uniq_r[sub_u[pos_m]]
                            rates_new[f_idx] = sub_out
                            continue
                    rates_new[f_idx] = extract_curve_rates(self.times[f_idx], c_obj, use_cache=use_cache)
        else:
            raise TypeError(f"Tipo não suportado em reprice_with_curve: {type(curve_or_map)}")

        arrays = self._run_csr(rates_new, rate_shift)
        return self._build_df(arrays) if return_df else arrays

    def _build_flow_mask(self, curve_key: Optional[str]) -> np.ndarray:
        n_flows = len(self.times)
        if n_flows == 0:
            return np.empty(0, dtype=np.int32)
        if curve_key is None:
            return np.ones(n_flows, dtype=np.int32)
        mask = np.zeros(n_flows, dtype=np.int32)
        f_idx = self._get_flow_indices_by_curve_key().get(curve_key)
        if f_idx is not None and len(f_idx) > 0:
            mask[f_idx] = 1
        return mask

    def stress_curve_scenarios(
        self,
        curve: SimpleCurve,
        y_nodes_scenarios: Union[Sequence[Sequence[float]], np.ndarray],
        curve_key: Optional[str] = None,
        scenario_names: Optional[Sequence[str]] = None,
        bond_extra_shifts: Optional[np.ndarray] = None,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Reinterpola uma `SimpleCurve` para M cenários de nós e reavalia toda a carteira CSR
        em Cython `nogil`, eliminando gargalos de GIL no Full Repricing com choques por vértice.
        """
        if not isinstance(curve, SimpleCurve):
            raise TypeError("stress_curve_scenarios requer uma instância de SimpleCurve.")
        t_nodes = np.ascontiguousarray(curve.t_nodes, dtype=np.float64)
        t_sec = curve.t_sec_nodes
        if t_sec is not None:
            t_sec = np.ascontiguousarray(t_sec, dtype=np.float64)
        interp = curve.interpolator
        rd, rm = int(curve.round_decimals), str(curve.round_mode)
        y_mat = np.ascontiguousarray(y_nodes_scenarios, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[1] != len(t_nodes):
            raise ValueError("y_nodes_scenarios deve possuir shape (n_scenarios, len(curve.t_nodes)).")
        m = int(y_mat.shape[0])
        n_b = self.n_instruments
        flow_mask, pre_uniq_t, pre_f2u, uniq_b, b2u, eval_flows = self._get_reinterp_plan(curve_key, use_cache=use_cache)
        if n_b == 0:
            base_pv_vec = np.empty(0, dtype=np.float64)
        else:
            y_base = np.ascontiguousarray(curve.y_nodes, dtype=np.float64)[None, :]
            base_mat, _ = reinterpolate_and_price_curve_scenarios_csr(
                self.offsets, self.times, self.cashflows, self.rates,
                self.day_count_bases, self.compoundings, self.freqs,
                self.df_truncs, self.flow_truncs, self.flow_is_truncs, self.pv_truncs,
                self.quantities, flow_mask, t_nodes, y_base, interp,
                t_sec, rd, rm == "trunc", self.post_scales, self.final_truncs,
                None, pre_uniq_t, pre_f2u, uniq_b, b2u,
            )
            base_pv_vec = base_mat[0]
        base_pv = float(np.sum(base_pv_vec))

        if m == 0 or n_b == 0:
            mat_empty = np.zeros((m, n_b), dtype=np.float64)
            return {
                "scenario_names": list(scenario_names) if scenario_names is not None else [],
                "pv_matrix": mat_empty,
                "pnl_matrix": mat_empty.copy(),
                "total_pv_by_scenario": np.zeros(m, dtype=np.float64),
                "pnl_by_scenario": np.zeros(m, dtype=np.float64),
                "base_pv": base_pv,
            }
        extra_mat = (
            np.ascontiguousarray(bond_extra_shifts, dtype=np.float64)
            if bond_extra_shifts is not None
            else None
        )
        uniq_b_use = uniq_b if extra_mat is None else None
        b2u_use = b2u if extra_mat is None else None
        eff_flows = eval_flows if extra_mat is None else len(self.times)
        work_units = m * max(eff_flows, n_b)
        workers = resolve_num_threads(n_jobs)
        if workers > 1 and m >= 2 and work_units >= 150_000:
            eff_workers = min(workers, m, max(1, work_units // 75_000))
            pv_mat = np.empty((m, n_b), dtype=np.float64)
            totals = np.empty(m, dtype=np.float64)
            parts = lin_parts(m, eff_workers * max(1, int(mp_batches)))
            jobs = [
                {
                    "func": _run_fi_reinterp_molecule,
                    "portfolio": self,
                    "flow_mask": flow_mask,
                    "t_nodes": t_nodes,
                    "y_chunk": y_mat[int(parts[i - 1]) : int(parts[i])],
                    "interp": interp,
                    "t_sec": t_sec,
                    "rd": rd,
                    "rm": rm,
                    "pv_mat": pv_mat,
                    "totals": totals,
                    "s0": int(parts[i - 1]),
                    "s1": int(parts[i]),
                    "extra_chunk": extra_mat[int(parts[i - 1]) : int(parts[i])] if extra_mat is not None else None,
                    "pre_uniq_t": pre_uniq_t,
                    "pre_flow_to_uniq": pre_f2u,
                    "uniq_bond_indices": uniq_b_use,
                    "bond_to_uniq": b2u_use,
                }
                for i in range(1, len(parts))
                if parts[i] > parts[i - 1]
            ]
            process_jobs(jobs, task="fi_reinterp_scenarios", num_threads=eff_workers, backend="thread")
        else:
            pv_mat, totals = reinterpolate_and_price_curve_scenarios_csr(
                self.offsets,
                self.times,
                self.cashflows,
                self.rates,
                self.day_count_bases,
                self.compoundings,
                self.freqs,
                self.df_truncs,
                self.flow_truncs,
                self.flow_is_truncs,
                self.pv_truncs,
                self.quantities,
                flow_mask,
                t_nodes,
                y_mat,
                interp,
                t_sec,
                rd,
                rm == "trunc",
                self.post_scales,
                self.final_truncs,
                extra_mat,
                pre_uniq_t,
                pre_f2u,
                uniq_b_use,
                b2u_use,
            )

        names = list(scenario_names) if scenario_names is not None else [f"SCEN_{i}" for i in range(m)]
        return {
            "scenario_names": names,
            "pv_matrix": pv_mat,
            "pnl_matrix": pv_mat - base_pv_vec[None, :],
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }

    def key_rate_dv01(
        self,
        curve: SimpleCurve,
        vertices: Optional[Sequence[float]] = None,
        bump: float = 1e-4,
        curve_key: Optional[str] = None,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Calcula o Key-Rate DV01 por vértice de uma `SimpleCurve` reinterpolando e reavaliando
        os fluxos CSR diretamente em Cython (`nogil`), com particionamento paralelo via `n_jobs`.
        """
        if not isinstance(curve, SimpleCurve):
            raise TypeError("key_rate_dv01 requer uma instância de SimpleCurve com nós explícitos.")
        t_nodes = np.ascontiguousarray(curve.t_nodes, dtype=np.float64)
        y_nodes = np.ascontiguousarray(curve.y_nodes, dtype=np.float64)

        if vertices is None:
            node_indices = list(range(len(t_nodes)))
        else:
            node_indices = list(dict.fromkeys(int(np.argmin(np.abs(t_nodes - float(v)))) for v in vertices))

        if not node_indices:
            return pd.DataFrame(columns=["vertex", "krdv01"])

        y_bumped = np.repeat(y_nodes[None, :], len(node_indices), axis=0)
        for row_i, idx_node in enumerate(node_indices):
            y_bumped[row_i, idx_node] += float(bump)

        res = self.stress_curve_scenarios(
            curve=curve,
            y_nodes_scenarios=y_bumped,
            curve_key=curve_key,
            n_jobs=n_jobs,
            mp_batches=mp_batches,
            use_cache=use_cache,
        )
        scale_bp = 1e-4 / float(bump)
        krdv01_vals = (res["base_pv"] - res["total_pv_by_scenario"]) * scale_bp
        return pd.DataFrame({
            "vertex": t_nodes[np.asarray(node_indices, dtype=np.intp)].astype(np.float64),
            "krdv01": np.asarray(krdv01_vals, dtype=np.float64),
        })

    def _resolve_shock_arrays(self, shock: MarketShock) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Converte um `MarketShock` em vetores de deslocamento por título e opcionalmente por fluxo."""
        n_b = self.n_instruments
        bond_shifts = np.full(n_b, float(shock.rate_shift), dtype=np.float64)
        flow_shifts: Optional[np.ndarray] = None

        if shock.curve_shifts:
            ck_groups = self._curve_key_groups
            for ck, spec in shock.curve_shifts.items():
                idxs = ck_groups.get(ck)
                if idxs is None or len(idxs) == 0:
                    continue
                if isinstance(spec, (int, float)):
                    bond_shifts[idxs] = float(spec)
                else:
                    if flow_shifts is None:
                        flow_shifts = np.zeros(len(self.times), dtype=np.float64)
                    if isinstance(spec, Curve):
                        for k_i in idxs:
                            k = int(k_i)
                            s_i, e_i = int(self.offsets[k]), int(self.offsets[k + 1])
                            if e_i > s_i:
                                flow_shifts[s_i:e_i] = extract_curve_rates(self.times[s_i:e_i], spec) - self.rates[s_i:e_i]
                            bond_shifts[k] = 0.0
                    else:
                        ten_arr, sh_arr = spec
                        ten_np = np.asarray(ten_arr, dtype=np.float64)
                        sh_np = np.asarray(sh_arr, dtype=np.float64)
                        ord_t = np.argsort(ten_np)
                        t_sorted = ten_np[ord_t]
                        s_sorted = sh_np[ord_t]
                        for k_i in idxs:
                            k = int(k_i)
                            s_i, e_i = int(self.offsets[k]), int(self.offsets[k + 1])
                            if e_i > s_i:
                                flow_shifts[s_i:e_i] = np.interp(self.times[s_i:e_i], t_sorted, s_sorted)
                            bond_shifts[k] = 0.0

        sp_global = float(shock.spread_shift)
        sp_map = shock.spread_shifts
        if sp_global != 0.0 or sp_map:
            if not sp_map:
                if len(self._credit_idx) > 0:
                    bond_shifts[self._credit_idx] += sp_global
            else:
                if sp_global != 0.0 and len(self._credit_idx) > 0:
                    bond_shifts[self._credit_idx] += sp_global
                applied_tk: set = set()
                for ck_cred, add_val in sp_map.items():
                    idxs = self._credit_key_groups.get(ck_cred)
                    if idxs is not None and len(idxs) > 0:
                        bond_shifts[idxs] += float(add_val)
                        applied_tk.update(int(i) for i in idxs)
                if sp_global == 0.0:
                    for tk, add_val in sp_map.items():
                        k_tk = self._ticker_idx.get(tk)
                        if k_tk is not None and k_tk not in applied_tk and self.credit_keys[k_tk] not in sp_map:
                            bond_shifts[k_tk] += float(add_val)
                else:
                    for k in range(n_b):
                        ck_c = self.credit_keys[k]
                        if (ck_c and ck_c in sp_map) or bool(self.is_credit[k]):
                            continue
                        if self.tickers[k] in sp_map:
                            bond_shifts[k] += sp_global + float(sp_map[self.tickers[k]])

        return bond_shifts, flow_shifts

    def price_with_shock(
        self,
        shock: Union[MarketShock, Dict[str, Any]],
        return_df: bool = True,
        pv_only: bool = False,
    ) -> Union[pd.DataFrame, Tuple[np.ndarray, ...], np.ndarray]:
        """Reprecifica a carteira CSR aplicando choques específicos por curva e spread de crédito."""
        sh = shock if isinstance(shock, MarketShock) else MarketShock.from_dict(shock)
        bond_shifts, flow_shifts = self._resolve_shock_arrays(sh)
        if pv_only and not return_df:
            n_b = self.n_instruments
            if n_b == 0:
                return np.empty(0, dtype=np.float64)
            if flow_shifts is None:
                if len(bond_shifts) == 0 or np.all(bond_shifts == bond_shifts[0]):
                    sh_mat = np.full((1, 1), float(bond_shifts[0]) if len(bond_shifts) > 0 else 0.0, dtype=np.float64)
                    gids = self._zero_gids
                    by_grp = True
                else:
                    sh_mat = np.ascontiguousarray(bond_shifts[None, :], dtype=np.float64)
                    gids = None
                    by_grp = False
                mat, _ = price_cashflow_matrix_scenarios_csr(
                    self.offsets, self.times, self.cashflows, self.rates,
                    self.day_count_bases, self.compoundings, self.freqs,
                    self.df_truncs, self.flow_truncs, self.flow_is_truncs, self.pv_truncs,
                    self.quantities, sh_mat, self.post_scales, self.final_truncs,
                    None, gids, None, None, None, None, None,
                    None, None, None, None, by_grp, None,
                )
                return mat[0]
            rates_eff = self.rates + np.repeat(bond_shifts, np.diff(self.offsets)) + flow_shifts
            sh_mat = np.zeros((1, 1), dtype=np.float64)
            mat, _ = price_cashflow_matrix_scenarios_csr(
                self.offsets, self.times, self.cashflows, np.ascontiguousarray(rates_eff, dtype=np.float64),
                self.day_count_bases, self.compoundings, self.freqs,
                self.df_truncs, self.flow_truncs, self.flow_is_truncs, self.pv_truncs,
                self.quantities, sh_mat, self.post_scales, self.final_truncs,
                None, self._zero_gids, None, None, None, None, None,
                None, None, None, None, True, None,
            )
            return mat[0]

        if len(self.times) == 0:
            arrays = self._run_csr(self.rates, 0.0)
        elif np.all(bond_shifts == bond_shifts[0]) and flow_shifts is None:
            arrays = self._run_csr(self.rates, float(bond_shifts[0]) if len(bond_shifts) > 0 else 0.0)
        else:
            rates_eff = self.rates + np.repeat(bond_shifts, np.diff(self.offsets))
            if flow_shifts is not None:
                rates_eff = rates_eff + flow_shifts
            arrays = self._run_csr(np.ascontiguousarray(rates_eff, dtype=np.float64), 0.0)
        return self._build_df(arrays) if return_df else arrays

    def _run_matrix_plan(
        self,
        shifts_c: np.ndarray,
        shift_group_ids: Optional[np.ndarray],
        shifts_by_group: bool,
        out_mat_buf: Optional[np.ndarray],
        col_indices: Optional[np.ndarray],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        m = int(shifts_c.shape[0])
        n_b = self.n_instruments
        workers = resolve_num_threads(n_jobs)
        pv_mat = out_mat_buf if out_mat_buf is not None else np.empty((m, n_b), dtype=np.float64)
        totals = np.empty(m, dtype=np.float64)
        if m == 0 or n_b == 0:
            if n_b == 0:
                totals.fill(0.0)
            return pv_mat, totals
        pre_f2u, pre_rep, pre_tau, pre_r, pre_dftr, uniq_b, b2u, eval_flows = self._get_matrix_dedup_plan(
            shift_group_ids, use_cache=use_cache
        )
        work_units = m * max(eval_flows, n_b)
        if workers > 1 and m >= 2 and work_units >= 150_000:
            eff_workers = min(workers, m, max(1, work_units // 75_000))
            parts = lin_parts(m, eff_workers * max(1, int(mp_batches)))
            jobs = [
                {
                    "func": _run_fi_scenarios_molecule,
                    "portfolio": self,
                    "bond_shifts_chunk": shifts_c[int(parts[i - 1]) : int(parts[i])],
                    "pv_mat": pv_mat,
                    "totals": totals,
                    "s0": int(parts[i - 1]),
                    "s1": int(parts[i]),
                    "shift_group_ids": shift_group_ids,
                    "pre_flow_to_u": pre_f2u,
                    "pre_u_rep_bond": pre_rep,
                    "pre_u_tau": pre_tau,
                    "pre_u_base_r": pre_r,
                    "pre_u_df_tr": pre_dftr,
                    "uniq_bond_indices": uniq_b,
                    "bond_to_uniq": b2u,
                    "shifts_by_group": shifts_by_group,
                    "col_indices": col_indices,
                }
                for i in range(1, len(parts))
                if parts[i] > parts[i - 1]
            ]
            process_jobs(jobs, task="fi_stress_scenarios", num_threads=eff_workers, backend="thread")
        else:
            price_cashflow_matrix_scenarios_csr(
                self.offsets,
                self.times,
                self.cashflows,
                self.rates,
                self.day_count_bases,
                self.compoundings,
                self.freqs,
                self.df_truncs,
                self.flow_truncs,
                self.flow_is_truncs,
                self.pv_truncs,
                self.quantities,
                shifts_c,
                self.post_scales,
                self.final_truncs,
                None,
                shift_group_ids,
                pre_f2u,
                pre_rep,
                pre_tau,
                pre_r,
                pre_dftr,
                uniq_b,
                b2u,
                pv_mat,
                totals,
                shifts_by_group,
                col_indices,
            )
        return pv_mat, totals

    def stress_parallel(
        self,
        shifts: Sequence[float],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Avalia múltiplos choques paralelos de taxa sobre a carteira compilada em Cython."""
        shifts_arr = np.ascontiguousarray(shifts, dtype=np.float64)
        shifts_2d = shifts_arr.reshape(-1, 1)
        mat, totals = self._run_matrix_plan(
            shifts_2d,
            self._zero_gids,
            True,
            None,
            None,
            n_jobs=n_jobs,
            mp_batches=mp_batches,
            use_cache=use_cache,
        )
        base_pv = float(np.sum(self._base_pv_vec(use_cache=use_cache)))
        return {
            "shifts": shifts_arr,
            "pv_matrix": mat,
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }

    def _stress_scenarios_into(
        self,
        scen_set: ScenarioSet,
        out_mat_buf: Optional[np.ndarray],
        col_indices: Optional[np.ndarray],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        m = scen_set.n_scenarios
        n_b = self.n_instruments

        sp_base = scen_set.spread_shift
        has_sp_base = bool(np.any(sp_base != 0.0))
        active_c_keys = frozenset(scen_set.curve_shifts.keys()) if scen_set.curve_shifts else frozenset()
        active_s_keys = frozenset(scen_set.spread_shifts.keys()) if scen_set.spread_shifts else frozenset()

        shift_group_ids: Optional[np.ndarray] = None
        group_specs: List[Tuple[Any, ...]] = []
        if n_b >= 2:
            shift_group_ids, group_specs = self._get_shift_group_plan(
                active_c_keys, active_s_keys, has_sp_base, use_cache=use_cache
            )

        if shift_group_ids is not None and group_specs:
            n_grp = len(group_specs)
            shifts_mat = np.broadcast_to(scen_set.rate_shift[:, None], (m, n_grp)).copy()
            for g_i, (ck, crk, tk_k, cred_flag) in enumerate(group_specs):
                if ck is not None:
                    shifts_mat[:, g_i] = scen_set.curve_shifts[ck]
                if has_sp_base and (cred_flag or crk is not None or tk_k is not None):
                    shifts_mat[:, g_i] += sp_base
                if crk is not None:
                    shifts_mat[:, g_i] += scen_set.spread_shifts[crk]
                elif tk_k is not None:
                    shifts_mat[:, g_i] += scen_set.spread_shifts[tk_k]
            shifts_by_group = True
        else:
            shifts_mat = np.broadcast_to(scen_set.rate_shift[:, None], (m, n_b)).copy()
            if scen_set.curve_shifts:
                for ck, sh_vec in scen_set.curve_shifts.items():
                    cols = self._curve_key_groups.get(ck)
                    if cols is not None:
                        shifts_mat[:, cols] = sh_vec[:, None]
            applied_mask = np.zeros(n_b, dtype=bool)
            if len(self._credit_idx) > 0:
                applied_mask[self._credit_idx] = True
                if has_sp_base:
                    shifts_mat[:, self._credit_idx] += sp_base[:, None]
            if scen_set.spread_shifts:
                for ck_cred, sp_vec in scen_set.spread_shifts.items():
                    cols = self._credit_key_groups.get(ck_cred)
                    if cols is not None:
                        if has_sp_base and not np.all(applied_mask[cols]):
                            unmarked = cols[~applied_mask[cols]]
                            shifts_mat[:, unmarked] += sp_base[:, None]
                            applied_mask[unmarked] = True
                        shifts_mat[:, cols] += sp_vec[:, None]
                for tk, sp_vec in scen_set.spread_shifts.items():
                    k_tk = self._ticker_idx.get(tk)
                    if k_tk is not None:
                        ck_cred = self.credit_keys[k_tk]
                        if ck_cred is None or ck_cred not in scen_set.spread_shifts:
                            if has_sp_base and not applied_mask[k_tk]:
                                shifts_mat[:, k_tk] += sp_base
                                applied_mask[k_tk] = True
                            shifts_mat[:, k_tk] += sp_vec
            shifts_by_group = False

        shifts_c = np.ascontiguousarray(shifts_mat, dtype=np.float64)
        return self._run_matrix_plan(
            shifts_c,
            shift_group_ids,
            shifts_by_group,
            out_mat_buf,
            col_indices,
            n_jobs=n_jobs,
            mp_batches=mp_batches,
            use_cache=use_cache,
        )

    def stress_scenarios(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Avalia cenários multi-fator heterogêneos sobre a carteira CSR em Cython (`nogil`),
        com particionamento em moléculas (`lin_parts`) e paralelismo multithread opcional (`n_jobs`).
        """
        scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
        m = scen_set.n_scenarios
        n_b = self.n_instruments
        base_pv_vec = self._base_pv_vec(use_cache=use_cache)
        base_pv = float(np.sum(base_pv_vec))
        if m == 0 or n_b == 0:
            mat_empty = np.zeros((m, n_b), dtype=np.float64)
            return {
                "scenario_names": list(scen_set.names),
                "pv_matrix": mat_empty,
                "pnl_matrix": mat_empty.copy(),
                "total_pv_by_scenario": np.zeros(m, dtype=np.float64),
                "pnl_by_scenario": np.zeros(m, dtype=np.float64),
                "base_pv": base_pv,
            }

        workers = resolve_num_threads(n_jobs)
        if scen_set.raw_shocks is not None:
            pv_mat = np.empty((m, n_b), dtype=np.float64)
            if workers > 1 and m >= 8:
                parts_r = lin_parts(m, workers * max(1, int(mp_batches)))
                jobs_r = [
                    {
                        "func": _run_fi_raw_shocks_molecule,
                        "portfolio": self,
                        "shocks_chunk": scen_set.raw_shocks[int(parts_r[i - 1]) : int(parts_r[i])],
                        "pv_mat": pv_mat,
                        "s0": int(parts_r[i - 1]),
                    }
                    for i in range(1, len(parts_r))
                    if parts_r[i] > parts_r[i - 1]
                ]
                process_jobs(jobs_r, task="fi_raw_shocks", num_threads=workers, backend="thread")
            else:
                for s, sh in enumerate(scen_set.raw_shocks):
                    pv_mat[s, :] = self.price_with_shock(sh, return_df=False)[1]
            totals = np.sum(pv_mat, axis=1)
        else:
            pv_mat, totals = self._stress_scenarios_into(
                scen_set,
                out_mat_buf=None,
                col_indices=None,
                n_jobs=n_jobs,
                mp_batches=mp_batches,
                use_cache=use_cache,
            )

        return {
            "scenario_names": list(scen_set.names),
            "pv_matrix": pv_mat,
            "pnl_matrix": pv_mat - base_pv_vec[None, :],
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }


    def var_full_repricing(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        confidence_levels: Sequence[float] = (0.95, 0.99),
        weights: Optional[Sequence[float]] = None,
        n_jobs: int = 1,
        mp_batches: int = 1,
    ) -> Dict[str, Any]:
        """Calcula VaR e CVaR (Expected Shortfall) por reprecificação integral dos fluxos CSR."""
        return _compute_portfolio_var(
            self.stress_scenarios,
            scenarios,
            self.tickers,
            self.classes,
            confidence_levels=confidence_levels,
            weights=weights,
            n_jobs=n_jobs,
            mp_batches=mp_batches,
        )
