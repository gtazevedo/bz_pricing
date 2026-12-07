import datetime
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.cache import cache_context, get_cache_generation, is_cache_enabled
from bz_pricing.core.credit_core import price_cds_batch, price_cds_scenarios_batch
from bz_pricing.core.curves import Curve, SimpleCurve
from bz_pricing.core.derivatives_core import (
    price_di1_batch,
    price_di1_scenarios_batch,
    price_sofr_futures_batch,
    price_sofr_futures_scenarios_batch,
)
from bz_pricing.core.discount import Compounding, coerce_compounding, resolve_day_count_basis
from bz_pricing.core.options_core import (
    price_bachelier_batch,
    price_bachelier_scenarios_batch,
    price_black76_batch,
    price_black76_scenarios_batch,
    price_capfloor_scenarios_batch,
    price_options_batch,
    price_options_scenarios_batch,
)
from bz_pricing.core.parallel import lin_parts, process_jobs, resolve_num_threads
from bz_pricing.core.portfolio_core import (
    price_cashflow_matrix_scenarios_csr,
    price_cashflow_portfolio_csr,
    reinterpolate_and_price_curve_scenarios_csr,
)
from bz_pricing.core.short_rate_core import hw1f_bond_price, hw1f_bond_risk_metrics, hw1f_bond_scenarios_batch
from bz_pricing.instruments._portfolio_adapters import (
    BUILTIN_CASHFLOW_ADAPTERS,
    CashflowSpec,
    call_user_method,
    coerce_cashflow_spec,
    eval_duck_typed,
    extract_curve_rates,
    rate_source,
)
from bz_pricing.instruments._portfolio_compilers import (
    compile_callable_bonds_soa,
    compile_capfloors_soa,
    compile_cds_soa,
    compile_di1_soa,
    compile_sofr_soa,
    compile_swaptions_soa,
    compile_vanilla_options_soa,
    compute_tabular_times,
)
from bz_pricing.instruments.callable_bonds import CallableBond
from bz_pricing.instruments.cds import CDS
from bz_pricing.instruments.credit import Debenture
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture, USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import OffshoreBond, _to_date
from bz_pricing.instruments.options import (
    CapFloor,
    DI1Option,
    EquityOption,
    FXOption,
    IDIOption,
    Swaption,
)
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet, compute_var_metrics
from bz_pricing.instruments.tpf import LFT, LTN, NTNB, NTNBPrincipal, NTNC, NTNF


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


def _run_compiled_chunk_molecule(
    portfolio: "CompiledPortfolio",
    scen: ScenarioSet,
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
    prepared: Optional[Dict[str, Any]] = None,
) -> None:
    """Avalia uma molécula `[s0:s1]` de cenários não-RF em núcleos Cython `nogil`."""
    portfolio._run_scenarios_chunk(scen, pv_mat, s0, s1, prepared=prepared)


def _run_fallback_molecule(
    portfolio: "CompiledPortfolio",
    scen: ScenarioSet,
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
) -> None:
    """Avalia instrumentos em fallback (opções/exóticos/custom) para uma molécula `[s0:s1]`."""
    for s_idx in range(s0, s1):
        sh_s = MarketShock(
            name=scen.names[s_idx],
            rate_shift=float(scen.rate_shift[s_idx]),
            curve_shifts={k: float(v[s_idx]) for k, v in scen.curve_shifts.items()} or None,
            spread_shift=float(scen.spread_shift[s_idx]),
            spread_shifts={k: float(v[s_idx]) for k, v in scen.spread_shifts.items()} or None,
            equity_shock=float(scen.equity_shock[s_idx]),
            fx_shock=float(scen.fx_shock[s_idx]),
            spot_shocks={k: float(v[s_idx]) for k, v in scen.spot_shocks.items()} or None,
            vol_shift=float(scen.vol_shift[s_idx]),
            vol_rel_shift=float(scen.vol_rel_shift[s_idx]),
            vol_shifts={k: float(v[s_idx]) for k, v in scen.vol_shifts.items()} or None,
            recovery_shift=float(scen.recovery_shift[s_idx]),
        )
        portfolio._fill_options_exotic_and_other(sh_s, pv_mat[s_idx])


def _run_raw_shocks_molecule(
    portfolio: "CompiledPortfolio",
    raw_shocks: Sequence[MarketShock],
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
) -> None:
    """Avalia uma molécula `[s0:s1]` de choques não-escalares em modo PV-only."""
    for s_idx in range(s0, s1):
        portfolio._eval_arrays(shock=raw_shocks[s_idx], pv_only=True, pv_out=pv_mat[s_idx])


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
        scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
        res_stress = self.stress_scenarios(scen_set, n_jobs=n_jobs, mp_batches=mp_batches)
        w_use = np.asarray(weights, dtype=np.float64) / np.sum(weights) if weights is not None else scen_set.weights
        return compute_var_metrics(
            res_stress["pnl_matrix"],
            res_stress["base_pv"],
            confidence_levels=confidence_levels,
            weights=w_use,
            scenario_names=scen_set.names,
            tickers=self.tickers,
            classes=self.classes,
        )


class CompiledPortfolio:
    """
    Representação compilada unificada de carteiras multi-asset em arrays CSR/SoA contíguos,
    reunindo renda fixa, futuros, derivativos de taxa, opções e instrumentos customizados.
    """

    def __init__(
        self,
        base_date: datetime.date,
        n_positions: int,
        tickers: List[str],
        classes: List[str],
        quantities: np.ndarray,
        fixed_income: Optional[CompiledFixedIncomePortfolio] = None,
        fi_indices: Optional[np.ndarray] = None,
        di1_soa: Optional[Dict[str, Any]] = None,
        sofr_soa: Optional[Dict[str, Any]] = None,
        swaption_soa: Optional[Dict[str, Any]] = None,
        capfloor_soa: Optional[Dict[str, Any]] = None,
        bsm_soa: Optional[Dict[str, Any]] = None,
        b76_soa: Optional[Dict[str, Any]] = None,
        cds_soa: Optional[Dict[str, Any]] = None,
        callable_soa: Optional[Dict[str, Any]] = None,
        options_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
        ust_futures_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
        custom_batches: Optional[List[Tuple[Callable[..., pd.DataFrame], List[Tuple[int, Dict[str, Any]]]]]] = None,
        duck_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
    ):
        self.base_date = base_date
        self.n_positions = int(n_positions)
        self.tickers = list(tickers)
        self.classes = list(classes)
        self.quantities = np.ascontiguousarray(quantities, dtype=np.float64)
        self.fixed_income = fixed_income
        self.fi_indices = fi_indices
        self.di1_soa = di1_soa
        self.sofr_soa = sofr_soa
        self.swaption_soa = swaption_soa
        self.capfloor_soa = capfloor_soa
        self.bsm_soa = bsm_soa
        self.b76_soa = b76_soa
        self.cds_soa = cds_soa
        self.callable_soa = callable_soa
        self.options_items = list(options_items or [])
        self.ust_futures_items = list(ust_futures_items or [])
        self.custom_batches = list(custom_batches or [])
        self.duck_items = list(duck_items or [])
        self._cache_gen: int = get_cache_generation()
        self._base_pv_cache: Optional[np.ndarray] = None
        self._n_american_bsm: int = (
            int(np.count_nonzero(self.bsm_soa["is_american"])) if self.bsm_soa is not None else 0
        )

        for blk in (self.di1_soa, self.sofr_soa, self.bsm_soa, self.b76_soa, self.cds_soa, self.callable_soa):
            if blk is not None:
                self._attach_soa_groups(blk)
        for nested in (self.swaption_soa, self.capfloor_soa):
            if nested is not None:
                for blk in nested.values():
                    if blk is not None:
                        self._attach_soa_groups(blk)
        self._custom_batch_specs: List[Tuple[Callable[..., pd.DataFrame], np.ndarray, List[Dict[str, Any]], str]] = []
        for batch_fn, batch_items in self.custom_batches:
            b_idx = np.asarray([ix for ix, _ in batch_items], dtype=np.int32)
            b_pos = [p for _, p in batch_items]
            sig_p = inspect.signature(batch_fn).parameters
            mode = "shock" if "shock" in sig_p else ("rate_shift" if "rate_shift" in sig_p else "none")
            self._custom_batch_specs.append((batch_fn, b_idx, b_pos, mode))
        self._init_soa_templates()

    @staticmethod
    def _attach_soa_groups(blk: Dict[str, Any]) -> None:
        if "indices" in blk and blk["indices"] is not None:
            blk["indices_i32"] = np.ascontiguousarray(blk["indices"], dtype=np.int32)
        if "zeros" in blk and blk["zeros"] is not None:
            blk["zeros_i32"] = np.zeros(len(blk["zeros"]), dtype=np.int32)
        if blk.get("curve_keys") is not None:
            u_ck, ck_idx = _factor_unique_mapping(blk["curve_keys"])
            blk["u_curve_keys"] = u_ck
            blk["curve_col_idx"] = ck_idx
        if blk.get("spot_keys") is not None:
            is_fx = blk.get("is_fx")
            sp_items = [
                (int(is_fx[i] != 0) if is_fx is not None else 0, sk)
                for i, sk in enumerate(blk["spot_keys"])
            ]
            u_sp, sp_idx = _factor_unique_mapping(sp_items)
            blk["u_spot_specs"] = u_sp
            blk["spot_col_idx"] = sp_idx
        if blk.get("vol_keys") is not None:
            base_v = blk.get("sigma") if blk.get("sigma") is not None else blk.get("vol")
            if base_v is not None and len(base_v) == len(blk["vol_keys"]):
                vl_items = [(float(base_v[i]), blk["vol_keys"][i]) for i in range(len(blk["vol_keys"]))]
                u_vl, vl_idx = _factor_unique_mapping(vl_items)
                blk["u_vol_specs"] = u_vl
                blk["vol_col_idx"] = vl_idx
            else:
                u_vk, vk_idx = _factor_unique_mapping(blk["vol_keys"])
                blk["u_vol_keys"] = u_vk
                blk["vol_add_col_idx"] = vk_idx
        if blk.get("credit_keys") is not None:
            u_cr, cr_idx = _factor_unique_mapping(blk["credit_keys"])
            blk["u_credit_keys"] = u_cr
            blk["credit_col_idx"] = cr_idx

    def _init_soa_templates(self) -> None:
        if self.di1_soa is not None:
            d = self.di1_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(d["rates"]),
                lambda j: (d["curve_keys"][j], float(d["rates"][j]), int(d["dus"][j])),
            )
            d["uniq_inst_indices"], d["inst_to_uniq"] = u_i, i2u
        if self.sofr_soa is not None:
            sf = self.sofr_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(sf["t1"]),
                lambda j: (
                    sf["curve_keys"][j],
                    float(sf["t1"][j]),
                    float(sf["t2"][j]),
                    float(sf["df_start"][j]),
                    float(sf["df_end"][j]),
                    float(sf["accrued"][j]),
                    float(sf["sigma_n"][j]),
                    int(sf["is_sr1"][j]),
                    float(sf["tau"][j]),
                ),
            )
            sf["uniq_inst_indices"], sf["inst_to_uniq"] = u_i, i2u
        if self.bsm_soa is not None:
            o = self.bsm_soa
            fx_arr = o.get("is_fx")
            u_i, i2u = _dedup_rows_by_signature(
                len(o["S"]),
                lambda j: (
                    o["curve_keys"][j],
                    o["spot_keys"][j],
                    o["vol_keys"][j],
                    int(fx_arr[j] != 0) if fx_arr is not None else 0,
                    int(o["is_call"][j]),
                    int(o["is_american"][j]),
                    float(o["S"][j]),
                    float(o["K"][j]),
                    float(o["r"][j]),
                    float(o["q"][j]),
                    float(o["T"][j]),
                    float(o["sigma"][j]),
                ),
            )
            o["uniq_inst_indices"], o["inst_to_uniq"] = u_i, i2u
        if self.b76_soa is not None:
            b7 = self.b76_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(b7["K"]),
                lambda j: (
                    b7["curve_keys"][j],
                    b7["spot_keys"][j],
                    b7["vol_keys"][j],
                    int(b7["is_call"][j]),
                    int(b7["is_idi"][j]),
                    float(b7["spot_idi"][j]),
                    float(b7["F"][j]),
                    float(b7["K"][j]),
                    float(b7["r"][j]),
                    float(b7["T"][j]),
                    float(b7["sigma"][j]),
                ),
            )
            b7["uniq_inst_indices"], b7["inst_to_uniq"] = u_i, i2u
        if self.swaption_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.swaption_soa.get(mk)
                if blk is None:
                    continue
                u_i, i2u = _dedup_rows_by_signature(
                    len(blk["F"]),
                    lambda j, blk=blk: (
                        blk["curve_keys"][j],
                        blk["vol_keys"][j],
                        int(blk["is_call"][j]),
                        float(blk["F"][j]),
                        float(blk["K"][j]),
                        float(blk["T"][j]),
                        float(blk["vol"][j]),
                    ),
                )
                blk["uniq_inst_indices"], blk["inst_to_uniq"] = u_i, i2u
        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            cb_items = cb_blk["items"]
            vl_specs = [(float(cb_items[j]["sigma"]), cb_blk["vol_keys"][j]) for j in range(len(cb_items))]
            u_vl, vl_idx = _factor_unique_mapping(vl_specs)
            cb_blk["u_vol_specs"] = u_vl
            cb_blk["vol_col_idx"] = vl_idx
            n_cb = len(cb_items)
            u_i, i2u = _dedup_rows_by_signature(
                n_cb,
                lambda j: (
                    cb_blk["curve_keys"][j],
                    cb_blk["credit_keys"][j],
                    cb_blk["vol_keys"][j],
                    bool(cb_items[j]["empty"]),
                    float(cb_items[j]["mean_reversion"]),
                    float(cb_items[j]["sigma"]),
                    float(cb_items[j]["oas"]),
                    cb_items[j]["t_grid"].tobytes(),
                    cb_items[j]["dfs_grid"].tobytes(),
                    cb_items[j]["cf_grid"].tobytes(),
                    cb_items[j]["call_active"].tobytes(),
                    cb_items[j]["call_dirty"].tobytes(),
                    cb_items[j]["put_active"].tobytes(),
                    cb_items[j]["put_dirty"].tobytes(),
                ),
            )
            rep_list = list(u_i) if u_i is not None else list(range(n_cb))
            uniq_cb = [
                {
                    "item": cb_items[rep_j],
                    "rep_pos": int(rep_j),
                    "r_gid": int(cb_blk["curve_col_idx"][rep_j]),
                    "sp_gid": int(cb_blk["credit_col_idx"][rep_j]),
                    "v_gid": int(vl_idx[rep_j]),
                    "members": [],
                }
                for rep_j in rep_list
            ]
            for j, item in enumerate(cb_items):
                uid = int(i2u[j]) if i2u is not None else j
                uniq_cb[uid]["members"].append((int(item["idx"]), float(item["qty"])))
            cb_blk["uniq_items"] = uniq_cb
        if self.capfloor_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.capfloor_soa.get(mk)
                if blk is None:
                    continue
                off = blk["offsets"]
                u_i, i2u = _dedup_rows_by_signature(
                    len(blk["indices"]),
                    lambda j, blk=blk, off=off: (
                        blk["curve_keys"][j],
                        blk["vol_keys"][j],
                        blk["is_call"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["F"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["K"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["df_pay"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["t_fix"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["vol"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["scale"][int(off[j]):int(off[j + 1])].tobytes(),
                    ),
                )
                blk["uniq_inst_indices"], blk["inst_to_uniq"] = u_i, i2u
        if self.cds_soa is not None:
            cs = self.cds_soa
            n_cs = len(cs["indices"])
            cs["rec_col_idx"] = np.zeros(n_cs, dtype=np.int32)
            sc_off = cs["sched_offsets"]
            df_off = cs["df_offsets"]
            hz_off = cs["hz_offsets"]
            u_i, i2u = _dedup_rows_by_signature(
                n_cs,
                lambda j: (
                    cs["curve_keys"][j],
                    cs["credit_keys"][j],
                    float(cs["notional_eff"][j]),
                    float(cs["running_coupon"][j]),
                    float(cs["recovery_rate"][j]),
                    float(cs["t_prot_start"][j]),
                    float(cs["t_prot_end"][j]),
                    float(cs["t_settle"][j]),
                    float(cs["acc_alpha"][j]),
                    float(cs["base_par_spread"][j]),
                    int(cs["accrued_on_default"][j]),
                    int(cs["half_day_bias"][j]),
                    cs["sched_t_start"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["sched_t_end"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["sched_alpha"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["df_t_grid"][int(df_off[j]):int(df_off[j + 1])].tobytes(),
                    cs["df_vals"][int(df_off[j]):int(df_off[j + 1])].tobytes(),
                    cs["hz_t_nodes"][int(hz_off[j]):int(hz_off[j + 1])].tobytes(),
                    cs["hz_lambdas"][int(hz_off[j]):int(hz_off[j + 1])].tobytes(),
                ),
            )
            cs["uniq_inst_indices"], cs["inst_to_uniq"] = u_i, i2u

    @staticmethod
    def _coerce_shock(rate_shift: float, shock: Optional[Union[MarketShock, Dict[str, Any]]]) -> MarketShock:
        if shock is None:
            return MarketShock(rate_shift=float(rate_shift))
        return shock if isinstance(shock, MarketShock) else MarketShock.from_dict(shock)

    @staticmethod
    def _vec_rate_shift(
        curve_keys: Sequence[str],
        shock: MarketShock,
        tenors: Optional[np.ndarray] = None,
        base_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n = len(curve_keys)
        out = np.full(n, float(shock.rate_shift), dtype=np.float64)
        if not shock.curve_shifts or n == 0:
            return out
        c_shifts = shock.curve_shifts
        if len(c_shifts) == 1:
            ck0, spec0 = next(iter(c_shifts.items()))
            idxs = [i for i, ck in enumerate(curve_keys) if ck == ck0]
            if not idxs:
                return out
            if isinstance(spec0, (int, float)):
                out[idxs] = float(spec0)
                return out
        by_ck: Dict[str, List[int]] = {}
        for i, ck in enumerate(curve_keys):
            if ck in c_shifts:
                by_ck.setdefault(ck, []).append(i)
        for ck, idxs in by_ck.items():
            spec = c_shifts[ck]
            idx_arr = np.asarray(idxs, dtype=np.intp)
            if isinstance(spec, (int, float)):
                out[idx_arr] = float(spec)
            elif isinstance(spec, Curve):
                t_q = np.maximum(1.0, tenors[idx_arr]) if tenors is not None else np.full(len(idx_arr), 252.0, dtype=np.float64)
                r_new = np.asarray(spec.get_rates(t_q), dtype=np.float64) if hasattr(spec, "get_rates") else np.fromiter(
                    (float(spec.get_rate(float(t))) for t in t_q), dtype=np.float64, count=len(idx_arr)
                )
                out[idx_arr] = (r_new - base_rates[idx_arr]) if base_rates is not None else r_new
            else:
                ten_arr, sh_arr = spec
                ten_np = np.asarray(ten_arr, dtype=np.float64)
                sh_np = np.asarray(sh_arr, dtype=np.float64)
                ord_t = np.argsort(ten_np)
                if tenors is not None:
                    out[idx_arr] = np.interp(tenors[idx_arr], ten_np[ord_t], sh_np[ord_t])
                else:
                    out[idx_arr] = float(np.mean(sh_np))
        return out

    @staticmethod
    def _vec_spot_mult(spot_keys: Sequence[str], is_fx: Optional[np.ndarray], shock: MarketShock) -> np.ndarray:
        n = len(spot_keys)
        base_ret = (
            np.where(is_fx != 0, float(shock.fx_shock), float(shock.equity_shock))
            if is_fx is not None
            else np.full(n, float(shock.equity_shock), dtype=np.float64)
        )
        if shock.spot_shocks:
            for i, sk in enumerate(spot_keys):
                if sk in shock.spot_shocks:
                    base_ret[i] = float(shock.spot_shocks[sk])
        return np.maximum(1e-8, 1.0 + base_ret)

    @staticmethod
    def _vec_vol(base_vol: np.ndarray, vol_keys: Sequence[str], shock: MarketShock) -> np.ndarray:
        out = base_vol * (1.0 + float(shock.vol_rel_shift)) + float(shock.vol_shift)
        if shock.vol_shifts:
            for i, vk in enumerate(vol_keys):
                if vk in shock.vol_shifts:
                    out[i] += float(shock.vol_shifts[vk])
        return np.maximum(1e-6, out)

    @staticmethod
    def _vec_spread_shift(credit_keys: Sequence[str], shock: MarketShock) -> np.ndarray:
        out = np.full(len(credit_keys), float(shock.spread_shift), dtype=np.float64)
        if shock.spread_shifts:
            for i, ck in enumerate(credit_keys):
                if ck in shock.spread_shifts:
                    out[i] += float(shock.spread_shifts[ck])
        return out

    def _fill_fixed_income(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.fixed_income is None or self.fi_indices is None:
            return
        idx = self.fi_indices
        if pu_all is None and dv01_all is None:
            if shock.is_zero():
                pv_fi = self.fixed_income._base_pv_vec()
            else:
                pv_fi = self.fixed_income.price_with_shock(shock, return_df=False, pv_only=True)
            pv_all[idx] = pv_fi
            return
        if shock.is_zero():
            pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_arrays(rate_shift=0.0)
        else:
            pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_with_shock(shock, return_df=False)
        if pu_all is not None:
            pu_all[idx] = pu_fi
        pv_all[idx] = pv_fi
        if dv01_all is not None:
            dv01_all[idx] = dv01_fi

    def _fill_cds(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
        cs01_all: Optional[np.ndarray] = None,
    ) -> None:
        if self.cds_soa is None:
            return
        c = self.cds_soa
        n_c = len(c["indices"])
        r_sh = self._vec_rate_shift(c["curve_keys"], shock, tenors=c["t_prot_end"] * 365.0)
        sp_sh = self._vec_spread_shift(c["credit_keys"], shock)
        rec_sh = np.full(n_c, float(shock.recovery_shift), dtype=np.float64)
        calc_sens = (dv01_all is not None) or (cs01_all is not None)
        cl_npv, _, cs01_c, irdv_c, _, _ = price_cds_batch(
            c["notional_eff"],
            c["running_coupon"],
            c["recovery_rate"],
            c["side_sign"],
            c["t_prot_start"],
            c["t_prot_end"],
            c["t_settle"],
            c["acc_alpha"],
            c["base_par_spread"],
            c["accrued_on_default"],
            c["half_day_bias"],
            c["sched_offsets"],
            c["sched_t_start"],
            c["sched_t_end"],
            c["sched_alpha"],
            c["df_offsets"],
            c["df_t_grid"],
            c["df_vals"],
            c["hz_offsets"],
            c["hz_t_nodes"],
            c["hz_lambdas"],
            r_sh,
            sp_sh,
            rec_sh,
            calc_sens,
        )
        idx, qty = c["indices"], c["qty"]
        if pu_all is not None:
            pu_all[idx] = cl_npv
        pv_all[idx] = cl_npv * qty
        if dv01_all is not None:
            dv01_all[idx] = irdv_c * qty
        if cs01_all is not None:
            cs01_all[idx] = cs01_c * qty

    def _fill_callable_bonds(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
        cs01_all: Optional[np.ndarray] = None,
    ) -> None:
        if self.callable_soa is None:
            return
        cb_blk = self.callable_soa
        r_sh = self._vec_rate_shift(cb_blk["curve_keys"], shock)
        sp_sh = self._vec_spread_shift(cb_blk["credit_keys"], shock)
        calc_risk = (dv01_all is not None) or (cs01_all is not None)
        dy_m = 1e-3
        uniq_items = cb_blk.get("uniq_items")
        if uniq_items is not None:
            v_shifts = shock.vol_shifts
            v_rel = float(shock.vol_rel_shift)
            v_sh = float(shock.vol_shift)
            for ug in uniq_items:
                item = ug["item"]
                members = ug["members"]
                if item["empty"]:
                    continue
                pos_k = ug["rep_pos"]
                vk = cb_blk["vol_keys"][pos_k]
                v_add = v_sh + float(v_shifts.get(vk, 0.0) if v_shifts else 0.0)
                sig_eff = max(1e-8, item["sigma"] * (1.0 + v_rel) + v_add)
                oas_eff = item["oas"] + float(r_sh[pos_k]) + float(sp_sh[pos_k])
                if not calc_risk:
                    dirty, _ = hw1f_bond_price(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], sig_eff, oas_eff,
                    )
                    for idx_m, qty_m in members:
                        if pu_all is not None:
                            pu_all[idx_m] = dirty
                        pv_all[idx_m] = dirty * qty_m
                else:
                    dfs_up = np.ascontiguousarray(item["dfs_grid"] * np.exp(-dy_m * item["t_grid"]), dtype=np.float64)
                    dfs_dn = np.ascontiguousarray(item["dfs_grid"] * np.exp(dy_m * item["t_grid"]), dtype=np.float64)
                    dirty, _, _, _, eff_dv01, _, oas_dv01, _, _ = hw1f_bond_risk_metrics(
                        item["t_grid"], item["dfs_grid"], dfs_up, dfs_dn, item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], sig_eff, oas_eff,
                        dy_m, 1e-4, 1e-4,
                    )
                    for idx_m, qty_m in members:
                        if pu_all is not None:
                            pu_all[idx_m] = dirty
                        pv_all[idx_m] = dirty * qty_m
                        if dv01_all is not None:
                            dv01_all[idx_m] = eff_dv01 * qty_m
                        if cs01_all is not None:
                            cs01_all[idx_m] = oas_dv01 * qty_m
            return

        for j, item in enumerate(cb_blk["items"]):
            idx = item["idx"]
            if item["empty"]:
                continue
            vk = cb_blk["vol_keys"][j]
            v_add = float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0)
            sig_eff = max(1e-8, item["sigma"] * (1.0 + float(shock.vol_rel_shift)) + v_add)
            oas_eff = item["oas"] + float(r_sh[j]) + float(sp_sh[j])
            qty = item["qty"]
            if not calc_risk:
                dirty, _ = hw1f_bond_price(
                    item["t_grid"], item["dfs_grid"], item["cf_grid"],
                    item["call_active"], item["call_dirty"],
                    item["put_active"], item["put_dirty"],
                    item["mean_reversion"], sig_eff, oas_eff,
                )
                if pu_all is not None:
                    pu_all[idx] = dirty
                pv_all[idx] = dirty * qty
                continue
            dfs_up = np.ascontiguousarray(item["dfs_grid"] * np.exp(-dy_m * item["t_grid"]), dtype=np.float64)
            dfs_dn = np.ascontiguousarray(item["dfs_grid"] * np.exp(dy_m * item["t_grid"]), dtype=np.float64)
            dirty, _, _, _, eff_dv01, _, oas_dv01, _, _ = hw1f_bond_risk_metrics(
                item["t_grid"], item["dfs_grid"], dfs_up, dfs_dn, item["cf_grid"],
                item["call_active"], item["call_dirty"],
                item["put_active"], item["put_dirty"],
                item["mean_reversion"], sig_eff, oas_eff,
                dy_m, 1e-4, 1e-4,
            )
            if pu_all is not None:
                pu_all[idx] = dirty
            pv_all[idx] = dirty * qty
            if dv01_all is not None:
                dv01_all[idx] = eff_dv01 * qty
            if cs01_all is not None:
                cs01_all[idx] = oas_dv01 * qty

    def _fill_futures(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.di1_soa is not None:
            d = self.di1_soa
            r_sh = self._vec_rate_shift(d["curve_keys"], shock, tenors=d["dus"].astype(np.float64), base_rates=d["rates"])
            pus, dv01s = price_di1_batch(d["rates"] + r_sh, d["dus"], d["qty"])
            idx = d["indices"]
            if pu_all is not None:
                pu_all[idx] = pus
            pv_all[idx] = pus * d["qty"]
            if dv01_all is not None:
                dv01_all[idx] = dv01s

        if self.sofr_soa is not None:
            s = self.sofr_soa
            r_sh = self._vec_rate_shift(s["curve_keys"], shock, tenors=s["t2"] * 365.0)
            df_end = s["df_end"]
            if np.any(r_sh != 0.0):
                df_end = s["df_start"] / np.maximum(
                    1e-12, (s["df_start"] / np.maximum(1e-15, s["df_end"])) + r_sh * s["tau"]
                )
            _, prices_s, _, dv01_s = price_sofr_futures_batch(
                s["t1"], s["t2"], s["df_start"], df_end, s["accrued"],
                s["sigma_n"], s["is_sr1"], s["mult"], s["qty"], 0.0, s["tau"],
            )
            idx = s["indices"]
            if pu_all is not None:
                pu_all[idx] = prices_s
            pv_all[idx] = prices_s * s["mult"] * s["qty"]
            if dv01_all is not None:
                dv01_all[idx] = dv01_s

        for idx, pos in self.ust_futures_items:
            fut: USTreasuryFuture = pos["instrument"]
            qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
            deliv_ref = pos.get("delivery_date")
            deliv_dt = _to_date(deliv_ref) if deliv_ref is not None else fut.delivery_date
            t_q = np.array([max(1.0, float((deliv_dt - self.base_date).days))], dtype=np.float64)
            r_sh_u = float(self._vec_rate_shift([str(pos.get("curve_key", "default"))], shock, tenors=t_q)[0])
            repo_r = float(pos.get("repo_rate", 0.045)) + r_sh_u
            basket, mkt_p = pos.get("basket"), pos.get("market_prices")
            px_fut = pos.get("futures_price")
            if px_fut is None:
                px_fut = fut.fair_price(self.base_date, repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt)
            pv_unit = float(px_fut) * (fut.contract_size / 100.0)
            if pu_all is not None:
                pu_all[idx] = pv_unit
            pv_all[idx] = pv_unit * qty
            if dv01_all is not None:
                ctd = fut.cheapest_to_deliver(
                    self.base_date, float(px_fut), repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt
                )
                dv01_all[idx] = float(ctd["future_dv01"]) * qty

    def _fill_options(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.bsm_soa is not None:
            o = self.bsm_soa
            r_eff = o["r"] + self._vec_rate_shift(o["curve_keys"], shock, tenors=o["T"] * 252.0, base_rates=o["r"])
            s_eff = o["S"] * self._vec_spot_mult(o["spot_keys"], o["is_fx"], shock)
            sig_eff = self._vec_vol(o["sigma"], o["vol_keys"], shock)
            pb, _, _, _, _, rb = price_options_batch(
                o["is_call"], o["is_american"], s_eff, o["K"], r_eff, o["q"], o["T"], sig_eff, o["crr_steps"]
            )
            idx, qty = o["indices"], o["qty"]
            if pu_all is not None:
                pu_all[idx] = pb
            pv_all[idx] = pb * qty
            if dv01_all is not None:
                dv01_all[idx] = rb * qty * 1e-4

        if self.b76_soa is not None:
            b7 = self.b76_soa
            r_sh = self._vec_rate_shift(b7["curve_keys"], shock, tenors=b7["T"] * 252.0, base_rates=b7["r"])
            r_eff = b7["r"] + r_sh
            sp_mult = self._vec_spot_mult(b7["spot_keys"], None, shock)
            sig_eff = self._vec_vol(b7["sigma"], b7["vol_keys"], shock)
            f_eff = np.where(b7["is_idi"] != 0, b7["spot_idi"] * sp_mult * np.exp(r_eff * b7["T"]), b7["F"])
            pb, _, _, _, _, rb = price_black76_batch(b7["is_call"], f_eff, b7["K"], r_eff, b7["T"], sig_eff, b7["scale"])
            idx, qty = b7["indices"], b7["qty"]
            if pu_all is not None:
                pu_all[idx] = pb
            pv_all[idx] = pb * qty
            if dv01_all is not None:
                dv01_all[idx] = rb * qty * 1e-4

        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            opt_pos = [self._shock_option_pos(p, shock, self.base_date) for _, p in self.options_items] if not shock.is_zero() else [p for _, p in self.options_items]
            df_opt = price_options_portfolio(opt_pos, self.base_date)
            if pu_all is not None:
                pu_all[opt_idx] = df_opt["price"].to_numpy(dtype=np.float64)
            pv_all[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
            if dv01_all is not None:
                dv01_all[opt_idx] = df_opt["rho"].to_numpy(dtype=np.float64) * df_opt["quantity"].to_numpy(dtype=np.float64) * 1e-4

    @classmethod
    def _shock_option_pos(cls, pos: Dict[str, Any], shock: MarketShock, base_date: Optional[datetime.date] = None) -> Dict[str, Any]:
        out = dict(pos)
        inst = pos["instrument"]
        tk = str(pos.get("ticker", getattr(inst, "ticker", "")))
        sk = str(pos.get("spot_key", pos.get("underlying", tk)))
        vk = str(pos.get("vol_key", pos.get("underlying", tk)))
        ck = str(pos.get("curve_key", "default"))

        t_q = None
        if base_date is not None and hasattr(inst, "du"):
            t_q = np.array([max(1.0, float(inst.du(base_date)))], dtype=np.float64)
        elif base_date is not None and hasattr(inst, "maturity_date"):
            t_q = np.array([max(1.0, float((inst.maturity_date - base_date).days))], dtype=np.float64)
        pre_src = out.get("pre_rate_or_curve")
        if shock.curve_shifts and ck in shock.curve_shifts and isinstance(shock.curve_shifts[ck], Curve):
            if isinstance(pre_src, Curve):
                out["pre_rate_or_curve"] = shock.curve_shifts[ck]
            else:
                r_sh = float(shock.curve_shifts[ck].get_rate(float(t_q[0]) if t_q is not None else 252.0)) - (float(pre_src) if isinstance(pre_src, (int, float)) else 0.0)
                if isinstance(pre_src, (int, float)):
                    out["pre_rate_or_curve"] = float(pre_src) + r_sh
        else:
            r_sh = float(cls._vec_rate_shift([ck], shock, tenors=t_q)[0])
            if isinstance(pre_src, (int, float)) and r_sh != 0.0:
                out["pre_rate_or_curve"] = float(pre_src) + r_sh
            elif isinstance(pre_src, Curve) and r_sh != 0.0:
                from bz_pricing.core.curves import AdditiveCurve, FlatCurve
                out["pre_rate_or_curve"] = AdditiveCurve([pre_src, FlatCurve(r_sh)])
        if "spot" in out:
            ret_s = float(shock.spot_shocks[sk]) if (shock.spot_shocks and sk in shock.spot_shocks) else float(shock.equity_shock)
            out["spot"] = max(1e-8, float(out["spot"]) * (1.0 + ret_s))
        if "spot_ptax" in out:
            ret_fx = float(shock.spot_shocks[sk]) if (shock.spot_shocks and sk in shock.spot_shocks) else float(shock.fx_shock)
            out["spot_ptax"] = max(1e-8, float(out["spot_ptax"]) * (1.0 + ret_fx))
        if isinstance(out.get("vol"), (int, float)):
            v_add = float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0)
            out["vol"] = max(1e-6, float(out["vol"]) * (1.0 + float(shock.vol_rel_shift)) + v_add)
        return out

    def _fill_swaptions(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.swaption_soa is None:
            return
        for model_key, blk in (("bachelier", self.swaption_soa.get("bachelier")), ("black76", self.swaption_soa.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + self._vec_rate_shift(blk["curve_keys"], shock, tenors=blk.get("tenor_days"))
            vol_eff = self._vec_vol(blk["vol"], blk["vol_keys"], shock)
            if model_key == "bachelier":
                bp, bd, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df"], blk["T"], vol_eff, blk["scale"])
            else:
                bp, bd, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["T"], vol_eff, blk["scale"])
            idx, qty = blk["indices"], blk["qty"]
            if pu_all is not None:
                pu_all[idx] = bp
            pv_all[idx] = bp * qty
            if dv01_all is not None:
                dv01_all[idx] = bd * qty * 1e-4

    def _fill_capfloors(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.capfloor_soa is None:
            return
        for model_key, blk in (("bachelier", self.capfloor_soa.get("bachelier")), ("black76", self.capfloor_soa.get("black76"))):
            if blk is None:
                continue
            offsets = blk["offsets"]
            counts = np.diff(offsets)
            if len(counts) > 0:
                caplet_cks = [ck for ck, cnt in zip(blk["curve_keys"], counts) for _ in range(int(cnt))]
                r_sh_cap = self._vec_rate_shift(caplet_cks, shock, tenors=blk.get("tenor_days"))
            else:
                r_sh_cap = np.empty(0, dtype=np.float64)
            v_add_cap = np.repeat(
                np.array([float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0) for vk in blk["vol_keys"]], dtype=np.float64),
                counts,
            ) if len(counts) > 0 else np.empty(0, dtype=np.float64)
            f_shifted = blk["F"] + r_sh_cap
            vol_eff = np.maximum(1e-6, blk["vol"] * (1.0 + float(shock.vol_rel_shift)) + v_add_cap)
            if model_key == "bachelier":
                cp_p, cp_d, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df_pay"], blk["t_fix"], vol_eff, blk["scale"])
            else:
                cp_p, cp_d, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["t_fix"], vol_eff, blk["scale"])
                cp_p = cp_p * blk["df_pay"]
                cp_d = cp_d * blk["df_pay"]

            cap_pu = np.add.reduceat(cp_p, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            idx, qty = blk["indices"], blk["qty"]
            if pu_all is not None:
                pu_all[idx] = cap_pu
            pv_all[idx] = cap_pu * qty
            if dv01_all is not None:
                cap_dl = np.add.reduceat(cp_d, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
                dv01_all[idx] = cap_dl * qty * 1e-4

    def _fill_custom(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        shift = float(shock.rate_shift)
        for batch_fn, b_idx, b_pos, mode in self._custom_batch_specs:
            if mode == "shock":
                df_b = batch_fn(b_pos, self.base_date, shock=shock)
            elif mode == "rate_shift":
                df_b = batch_fn(b_pos, self.base_date, rate_shift=shift)
            else:
                df_b = batch_fn(b_pos, self.base_date)
            if pu_all is not None:
                pu_all[b_idx] = df_b["pu"].to_numpy(dtype=np.float64)
            pv_all[b_idx] = df_b["pv_total"].to_numpy(dtype=np.float64)
            if dv01_all is not None and "dv01_total" in df_b.columns:
                dv01_all[b_idx] = df_b["dv01_total"].to_numpy(dtype=np.float64)

        for idx, pos in self.duck_items:
            row = eval_duck_typed(pos, self.base_date, rate_shift=shift)
            if pu_all is not None:
                pu_all[idx] = float(row["pu"])
            pv_all[idx] = float(row["pv_total"])
            if dv01_all is not None:
                dv01_all[idx] = float(row["dv01_total"])

    def _eval_arrays(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
        cs01_out: Optional[np.ndarray] = None,
        pv_only: bool = False,
        pv_out: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Avalia todos os blocos compilados diretamente em arrays NumPy sem alocar DataFrames."""
        n = self.n_positions
        pv_all = pv_out if pv_out is not None else np.zeros(n, dtype=np.float64)
        if pv_only:
            if pv_out is not None:
                pv_all.fill(0.0)
            if n == 0:
                empty = np.empty(0, dtype=np.float64)
                return empty, pv_all, empty
            sh = self._coerce_shock(rate_shift, shock)
            self._fill_fixed_income(sh, None, pv_all, None)
            self._fill_cds(sh, None, pv_all, None, cs01_all=cs01_out)
            self._fill_callable_bonds(sh, None, pv_all, None, cs01_all=cs01_out)
            self._fill_futures(sh, None, pv_all, None)
            self._fill_options(sh, None, pv_all, None)
            self._fill_swaptions(sh, None, pv_all, None)
            self._fill_capfloors(sh, None, pv_all, None)
            self._fill_custom(sh, None, pv_all, None)
            empty = np.empty(0, dtype=np.float64)
            return empty, pv_all, empty

        pu_all = np.zeros(n, dtype=np.float64)
        dv01_all = np.zeros(n, dtype=np.float64)
        if n == 0:
            return pu_all, pv_all, dv01_all

        sh = self._coerce_shock(rate_shift, shock)
        self._fill_fixed_income(sh, pu_all, pv_all, dv01_all)
        self._fill_cds(sh, pu_all, pv_all, dv01_all, cs01_all=cs01_out)
        self._fill_callable_bonds(sh, pu_all, pv_all, dv01_all, cs01_all=cs01_out)
        self._fill_futures(sh, pu_all, pv_all, dv01_all)
        self._fill_options(sh, pu_all, pv_all, dv01_all)
        self._fill_swaptions(sh, pu_all, pv_all, dv01_all)
        self._fill_capfloors(sh, pu_all, pv_all, dv01_all)
        self._fill_custom(sh, pu_all, pv_all, dv01_all)
        return pu_all, pv_all, dv01_all

    def price_arrays(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna `(pu, pv_total, dv01_total)` em arrays NumPy contíguos sem DataFrame."""
        return self._eval_arrays(rate_shift=rate_shift, shock=shock)

    def price(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """Avalia todos os blocos compilados em Cython mantendo a ordem de entrada da carteira."""
        if self.n_positions == 0:
            return pd.DataFrame(columns=["ticker", "classe", "quantity", "pu", "pv_total", "dv01_total"])
        pu_all, pv_all, dv01_all = self._eval_arrays(rate_shift=rate_shift, shock=shock)
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "pu": pu_all,
            "pv_total": pv_all,
            "dv01_total": dv01_all,
        })

    def price_with_shock(self, shock: Union[MarketShock, Dict[str, Any]]) -> pd.DataFrame:
        """Retorna comparação entre o valuation base e o cenário de choque com PnL, DV01 e CS01."""
        sh = self._coerce_shock(0.0, shock)
        if self.n_positions == 0:
            return pd.DataFrame(
                columns=["ticker", "classe", "quantity", "base_pu", "shocked_pu", "base_pv", "shocked_pv", "pnl", "dv01_total", "cs01_total"]
            )
        base_pu, base_pv, _ = self._eval_arrays(0.0)
        cs01_sh = np.zeros(self.n_positions, dtype=np.float64)
        sh_pu, sh_pv, sh_dv01 = self._eval_arrays(shock=sh, cs01_out=cs01_sh)
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "base_pu": base_pu,
            "shocked_pu": sh_pu,
            "base_pv": base_pv,
            "shocked_pv": sh_pv,
            "pnl": sh_pv - base_pv,
            "dv01_total": sh_dv01,
            "cs01_total": cs01_sh,
        })

    @staticmethod
    def _mat_rate_shift_compact(
        u_curve_keys: Sequence[str],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_curve_keys)
        mat = np.broadcast_to(scen.rate_shift[s0:s1, None], (c, ng)).copy()
        if scen.curve_shifts:
            for g_i, ck in enumerate(u_curve_keys):
                if ck in scen.curve_shifts:
                    mat[:, g_i] = scen.curve_shifts[ck][s0:s1]
        return np.ascontiguousarray(mat, dtype=np.float64)

    @staticmethod
    def _mat_spot_mult_compact(
        u_spot_specs: Sequence[Tuple[int, str]],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_spot_specs)
        mat = np.empty((c, ng), dtype=np.float64)
        fx_v = scen.fx_shock[s0:s1]
        eq_v = scen.equity_shock[s0:s1]
        st_sh = scen.spot_shocks
        for g_i, (is_fx_f, sk) in enumerate(u_spot_specs):
            if st_sh and sk in st_sh:
                mat[:, g_i] = st_sh[sk][s0:s1]
            else:
                mat[:, g_i] = fx_v if is_fx_f else eq_v
        mat += 1.0
        np.maximum(mat, 1e-8, out=mat)
        return mat

    @staticmethod
    def _mat_vol_compact(
        u_vol_specs: Sequence[Tuple[float, str]],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_vol_specs)
        mat = np.empty((c, ng), dtype=np.float64)
        v_rel = scen.vol_rel_shift[s0:s1]
        v_sh = scen.vol_shift[s0:s1]
        vl_map = scen.vol_shifts
        for g_i, (base_v, vk) in enumerate(u_vol_specs):
            col = base_v * (1.0 + v_rel) + v_sh
            if vl_map and vk in vl_map:
                col += vl_map[vk][s0:s1]
            mat[:, g_i] = col
        np.maximum(mat, 1e-6, out=mat)
        return mat

    @staticmethod
    def _mat_additive_shift_compact(
        u_keys: Sequence[str],
        base_arr: np.ndarray,
        shift_map: Optional[Dict[str, np.ndarray]],
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_keys)
        mat = np.broadcast_to(base_arr[s0:s1, None], (c, ng)).copy()
        if shift_map:
            for g_i, key in enumerate(u_keys):
                if key in shift_map:
                    mat[:, g_i] += shift_map[key][s0:s1]
        return np.ascontiguousarray(mat, dtype=np.float64)

    def _prepare_soa_scenario_matrices(self, scen: ScenarioSet, s0: int, s1: int) -> Dict[str, Any]:
        prep: Dict[str, Any] = {}
        c = s1 - s0
        if self.cds_soa is not None:
            cs = self.cds_soa
            prep["cds"] = {
                "r": self._mat_rate_shift_compact(cs["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_additive_shift_compact(cs["u_credit_keys"], scen.spread_shift, scen.spread_shifts, s0, s1),
                "rec": np.ascontiguousarray(scen.recovery_shift[s0:s1, None], dtype=np.float64),
            }
        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            r_T = np.ascontiguousarray(self._mat_rate_shift_compact(cb_blk["u_curve_keys"], scen, s0, s1).T, dtype=np.float64)
            sp_T = np.ascontiguousarray(
                self._mat_additive_shift_compact(cb_blk["u_credit_keys"], scen.spread_shift, scen.spread_shifts, s0, s1).T,
                dtype=np.float64,
            )
            u_vl = cb_blk["u_vol_specs"]
            v_T = np.empty((len(u_vl), c), dtype=np.float64)
            v_rel = scen.vol_rel_shift[s0:s1]
            v_sh = scen.vol_shift[s0:s1]
            vl_map = scen.vol_shifts
            for g_i, (sig_v, vk) in enumerate(u_vl):
                row_v = sig_v * v_rel + v_sh
                if vl_map and vk in vl_map:
                    row_v = row_v + vl_map[vk][s0:s1]
                np.maximum(row_v, 1e-8 - sig_v, out=v_T[g_i])
            prep["callable"] = {"r_T": r_T, "sp_T": sp_T, "v_T": v_T}
        if self.di1_soa is not None:
            d = self.di1_soa
            prep["di1"] = {"r": self._mat_rate_shift_compact(d["u_curve_keys"], scen, s0, s1)}
        if self.sofr_soa is not None:
            sf = self.sofr_soa
            prep["sofr"] = {"r": self._mat_rate_shift_compact(sf["u_curve_keys"], scen, s0, s1)}
        if self.bsm_soa is not None:
            o = self.bsm_soa
            prep["bsm"] = {
                "r": self._mat_rate_shift_compact(o["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_spot_mult_compact(o["u_spot_specs"], scen, s0, s1),
                "v": self._mat_vol_compact(o["u_vol_specs"], scen, s0, s1),
            }
        if self.b76_soa is not None:
            b7 = self.b76_soa
            prep["b76"] = {
                "r": self._mat_rate_shift_compact(b7["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_spot_mult_compact(b7["u_spot_specs"], scen, s0, s1),
                "v": self._mat_vol_compact(b7["u_vol_specs"], scen, s0, s1),
            }
        if self.swaption_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.swaption_soa.get(mk)
                if blk is not None:
                    prep[f"swp_{mk}"] = {
                        "r": self._mat_rate_shift_compact(blk["u_curve_keys"], scen, s0, s1),
                        "v": self._mat_vol_compact(blk["u_vol_specs"], scen, s0, s1),
                    }
        if self.capfloor_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.capfloor_soa.get(mk)
                if blk is not None and len(blk["indices"]) > 0:
                    prep[f"cf_{mk}"] = {
                        "r": self._mat_rate_shift_compact(blk["u_curve_keys"], scen, s0, s1),
                        "v_add": self._mat_additive_shift_compact(
                            blk["u_vol_keys"], scen.vol_shift, scen.vol_shifts, s0, s1
                        ),
                    }
        return prep

    def _run_scenarios_chunk(
        self,
        scen: ScenarioSet,
        pv_mat: np.ndarray,
        s0: int,
        s1: int,
        prepared: Optional[Dict[str, Any]] = None,
    ) -> None:
        c = s1 - s0
        if prepared is None:
            prep = self._prepare_soa_scenario_matrices(scen, s0, s1)
            ls0, ls1 = 0, c
        else:
            prep = prepared
            ls0, ls1 = s0, s1

        dst_buf = pv_mat[s0:s1, :]
        if self.cds_soa is not None:
            cs = self.cds_soa
            cp_ = prep["cds"]
            price_cds_scenarios_batch(
                cs["notional_eff"], cs["qty"], cs["running_coupon"], cs["recovery_rate"], cs["side_sign"],
                cs["t_prot_start"], cs["t_prot_end"], cs["t_settle"], cs["acc_alpha"], cs["base_par_spread"],
                cs["accrued_on_default"], cs["half_day_bias"],
                cs["sched_offsets"], cs["sched_t_start"], cs["sched_t_end"], cs["sched_alpha"],
                cs["df_offsets"], cs["df_t_grid"], cs["df_vals"],
                cs["hz_offsets"], cs["hz_t_nodes"], cs["hz_lambdas"],
                cp_["r"][ls0:ls1], cp_["sp"][ls0:ls1], cp_["rec"][ls0:ls1],
                cs["curve_col_idx"], cs["credit_col_idx"], cs["rec_col_idx"],
                cs.get("uniq_inst_indices"), cs.get("inst_to_uniq"),
                cs["indices_i32"], dst_buf,
            )

        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            cb_p = prep["callable"]
            r_T = cb_p["r_T"]
            sp_T = cb_p["sp_T"]
            v_T = cb_p["v_T"]
            for ug in cb_blk["uniq_items"]:
                item = ug["item"]
                members = ug["members"]
                if item["empty"]:
                    for idx_m, _ in members:
                        dst_buf[:, idx_m] = 0.0
                    continue
                r_row = r_T[ug["r_gid"], ls0:ls1]
                sp_row = sp_T[ug["sp_gid"], ls0:ls1]
                v_row = v_T[ug["v_gid"], ls0:ls1]
                if len(members) == 1:
                    idx_m, qty_m = members[0]
                    hw1f_bond_scenarios_batch(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], item["sigma"], item["oas"],
                        r_row, sp_row, v_row, qty_m, dst_buf, idx_m,
                    )
                else:
                    px_vec = hw1f_bond_scenarios_batch(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], item["sigma"], item["oas"],
                        r_row, sp_row, v_row,
                    )
                    for idx_m, qty_m in members:
                        dst_buf[:, idx_m] = px_vec * qty_m

        if self.di1_soa is not None:
            d = self.di1_soa
            dp = prep["di1"]
            price_di1_scenarios_batch(
                d["rates"], d["dus"], d["qty"], dp["r"][ls0:ls1],
                d["curve_col_idx"], d.get("uniq_inst_indices"), d.get("inst_to_uniq"),
                d["indices_i32"], dst_buf,
            )

        if self.sofr_soa is not None:
            sf = self.sofr_soa
            sp_ = prep["sofr"]
            price_sofr_futures_scenarios_batch(
                sf["t1"], sf["t2"], sf["df_start"], sf["df_end"], sf["accrued"],
                sf["sigma_n"], sf["is_sr1"], sf["mult"], sf["qty"], sf["tau"], sp_["r"][ls0:ls1], 0.0,
                sf["curve_col_idx"], sf.get("uniq_inst_indices"), sf.get("inst_to_uniq"),
                sf["indices_i32"], dst_buf,
            )

        if self.bsm_soa is not None:
            o = self.bsm_soa
            op = prep["bsm"]
            price_options_scenarios_batch(
                o["is_call"], o["is_american"], o["S"], o["K"], o["r"], o["q"], o["T"], o["qty"],
                op["sp"][ls0:ls1], op["r"][ls0:ls1], op["v"][ls0:ls1], o["crr_steps"],
                o["curve_col_idx"], o["spot_col_idx"], o["vol_col_idx"],
                o.get("uniq_inst_indices"), o.get("inst_to_uniq"),
                o["indices_i32"], dst_buf,
            )

        if self.b76_soa is not None:
            b7 = self.b76_soa
            bp = prep["b76"]
            price_black76_scenarios_batch(
                b7["is_call"], b7["F"], b7["spot_idi"], b7["is_idi"], b7["K"], b7["r"], b7["T"],
                b7["scale"], b7["qty"], bp["sp"][ls0:ls1], bp["r"][ls0:ls1], bp["v"][ls0:ls1], 0,
                b7["curve_col_idx"], b7["spot_col_idx"], b7["vol_col_idx"],
                b7.get("uniq_inst_indices"), b7.get("inst_to_uniq"),
                b7["indices_i32"], dst_buf,
            )

        if self.swaption_soa is not None:
            for model_key, blk in (("bachelier", self.swaption_soa.get("bachelier")), ("black76", self.swaption_soa.get("black76"))):
                if blk is None:
                    continue
                sp_blk = prep[f"swp_{model_key}"]
                r_c = sp_blk["r"][ls0:ls1]
                v_c = sp_blk["v"][ls0:ls1]
                if model_key == "bachelier":
                    price_bachelier_scenarios_batch(
                        blk["is_call"], blk["F"], blk["K"], blk["df"], blk["T"], blk["scale"], blk["qty"], r_c, v_c,
                        blk["curve_col_idx"], blk["vol_col_idx"],
                        blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                        blk["indices_i32"], dst_buf,
                    )
                else:
                    price_black76_scenarios_batch(
                        blk["is_call"], blk["F"], blk["zeros"], blk["zeros_i32"],
                        blk["K"], blk["zeros"], blk["T"], blk["scale"], blk["qty"],
                        r_c, r_c, v_c, 1,
                        blk["curve_col_idx"], blk["curve_col_idx"], blk["vol_col_idx"],
                        blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                        blk["indices_i32"], dst_buf,
                    )

        if self.capfloor_soa is not None:
            v_rel_slice = scen.vol_rel_shift[s0:s1]
            for model_key, blk in (("bachelier", self.capfloor_soa.get("bachelier")), ("black76", self.capfloor_soa.get("black76"))):
                if blk is None or len(blk["indices"]) == 0:
                    continue
                cf_p = prep[f"cf_{model_key}"]
                price_capfloor_scenarios_batch(
                    blk["offsets"], blk["is_call"], blk["F"], blk["K"], blk["df_pay"],
                    blk["t_fix"], blk["scale"], blk["vol"], blk["qty"],
                    cf_p["r"][ls0:ls1], cf_p["v_add"][ls0:ls1], v_rel_slice,
                    model_key == "bachelier",
                    blk["curve_col_idx"], blk["vol_add_col_idx"],
                    blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                    blk["indices_i32"], dst_buf,
                )

    def _run_scenarios_vectorized(
        self,
        scen: ScenarioSet,
        pv_mat: np.ndarray,
        chunk_size: int = 1024,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> None:
        m = scen.n_scenarios
        workers = resolve_num_threads(n_jobs)
        n_batches = max(1, int(mp_batches))

        if self.fixed_income is not None and self.fi_indices is not None:
            self.fixed_income._stress_scenarios_into(
                scen,
                out_mat_buf=pv_mat,
                col_indices=self.fi_indices,
                n_jobs=n_jobs,
                mp_batches=n_batches,
                use_cache=use_cache,
            )

        prepared = self._prepare_soa_scenario_matrices(scen, 0, m)
        non_fi_pos = self.n_positions - (len(self.fi_indices) if self.fi_indices is not None else 0)
        heavy_soa = (
            (self.cds_soa is not None and m * len(self.cds_soa["indices"]) >= 500)
            or (self.callable_soa is not None and m * len(self.callable_soa["indices"]) >= 200)
            or (self._n_american_bsm > 0 and m * self._n_american_bsm >= 200)
        )
        if workers > 1 and m >= 2 and (m * max(1, non_fi_pos) >= 50_000 or heavy_soa):
            parts = lin_parts(m, workers * n_batches)
            jobs = [
                {
                    "func": _run_compiled_chunk_molecule,
                    "portfolio": self,
                    "scen": scen,
                    "pv_mat": pv_mat,
                    "s0": int(parts[i - 1]),
                    "s1": int(parts[i]),
                    "prepared": prepared,
                }
                for i in range(1, len(parts))
                if parts[i] > parts[i - 1]
            ]
            process_jobs(jobs, task="portfolio_scenarios_chunk", num_threads=workers, backend="thread")
        else:
            for s0 in range(0, m, chunk_size):
                self._run_scenarios_chunk(scen, pv_mat, s0, min(m, s0 + chunk_size), prepared=prepared)

        has_fallback = bool(self.options_items or self.ust_futures_items or self.custom_batches or self.duck_items)
        if has_fallback:
            if workers > 1 and m >= 8:
                parts_fb = lin_parts(m, workers * n_batches)
                jobs_fb = [
                    {
                        "func": _run_fallback_molecule,
                        "portfolio": self,
                        "scen": scen,
                        "pv_mat": pv_mat,
                        "s0": int(parts_fb[i - 1]),
                        "s1": int(parts_fb[i]),
                    }
                    for i in range(1, len(parts_fb))
                    if parts_fb[i] > parts_fb[i - 1]
                ]
                process_jobs(jobs_fb, task="portfolio_fallback_scenarios", num_threads=workers, backend="thread")
            else:
                _run_fallback_molecule(self, scen, pv_mat, 0, m)

    def _fill_options_exotic_and_other(self, shock: MarketShock, pv_row: np.ndarray) -> None:
        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            opt_pos = [self._shock_option_pos(p, shock, self.base_date) for _, p in self.options_items]
            df_opt = price_options_portfolio(opt_pos, self.base_date)
            pv_row[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
        if self.ust_futures_items:
            for idx, pos in self.ust_futures_items:
                fut: USTreasuryFuture = pos["instrument"]
                qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
                repo_r = float(pos.get("repo_rate", 0.045)) + float(shock.rate_shift)
                px_fut = pos.get("futures_price")
                if px_fut is None:
                    px_fut = fut.fair_price(self.base_date, repo_rate=repo_r, basket=pos.get("basket"), market_prices=pos.get("market_prices"), delivery_date=pos.get("delivery_date"))
                pv_row[idx] = float(px_fut) * (fut.contract_size / 100.0) * qty
        if self.custom_batches or self.duck_items:
            self._fill_custom(shock, None, pv_row, None)

    def _base_pv_vec(self, use_cache: Optional[bool] = None) -> np.ndarray:
        """Calcula apenas o vetor de PVs base da carteira sem computar gregas descartadas."""
        if self.n_positions == 0:
            return np.zeros(0, dtype=np.float64)
        cache_on = is_cache_enabled(use_cache)
        if cache_on:
            gen = get_cache_generation()
            if gen != self._cache_gen:
                self._base_pv_cache = None
                self._cache_gen = gen
            elif self._base_pv_cache is not None:
                return self._base_pv_cache
        zero_scen = ScenarioSet(names=["BASE"], rate_shift=np.zeros(1, dtype=np.float64))
        buf = np.zeros((1, self.n_positions), dtype=np.float64)
        self._run_scenarios_vectorized(zero_scen, buf, n_jobs=1, use_cache=use_cache)
        pv_vec = buf[0]
        if cache_on:
            self._base_pv_cache = pv_vec
        return pv_vec

    def stress_scenarios(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        chunk_size: int = 1024,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Executa estresse multi-fator com reprecificação integral em lotes Cython (`nogil`) sem DataFrames por cenário."""
        scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
        m = scen_set.n_scenarios
        base_pv_vec = self._base_pv_vec(use_cache=use_cache)
        base_pv = float(np.sum(base_pv_vec))
        pv_mat = np.zeros((m, self.n_positions), dtype=np.float64)

        if m > 0 and self.n_positions > 0:
            if scen_set.raw_shocks is not None:
                raw_shocks = scen_set.raw_shocks
                workers = resolve_num_threads(n_jobs)
                if workers > 1 and m >= 4:
                    parts = lin_parts(m, workers * max(1, int(mp_batches)))
                    jobs = [
                        {
                            "func": _run_raw_shocks_molecule,
                            "portfolio": self,
                            "raw_shocks": raw_shocks,
                            "pv_mat": pv_mat,
                            "s0": int(parts[i - 1]),
                            "s1": int(parts[i]),
                        }
                        for i in range(1, len(parts))
                        if parts[i] > parts[i - 1]
                    ]
                    process_jobs(jobs, task="portfolio_raw_shocks", num_threads=workers, backend="thread")
                else:
                    _run_raw_shocks_molecule(self, raw_shocks, pv_mat, 0, m)
            else:
                self._run_scenarios_vectorized(
                    scen_set,
                    pv_mat,
                    chunk_size=chunk_size,
                    n_jobs=n_jobs,
                    mp_batches=mp_batches,
                    use_cache=use_cache,
                )

        totals = np.sum(pv_mat, axis=1)
        pnl_mat = pv_mat - base_pv_vec[None, :]
        return {
            "scenario_names": list(scen_set.names),
            "pv_matrix": pv_mat,
            "pnl_matrix": pnl_mat,
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }

    def stress_parallel(
        self,
        shifts: Sequence[float],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Avalia choques paralelos sem alocar DataFrames por cenário."""
        shifts_arr = np.ascontiguousarray(shifts, dtype=np.float64)
        scen_set = ScenarioSet(
            names=[f"SHIFT_{sh}" for sh in shifts_arr],
            rate_shift=shifts_arr,
        )
        res = self.stress_scenarios(scen_set, n_jobs=n_jobs, mp_batches=mp_batches, use_cache=use_cache)
        res["shifts"] = shifts_arr
        return res

    def var_full_repricing(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        confidence_levels: Sequence[float] = (0.95, 0.99),
        weights: Optional[Sequence[float]] = None,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Calcula VaR, CVaR (Expected Shortfall) e contribuições marginais por reprecificação integral."""
        scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
        res_stress = self.stress_scenarios(scen_set, n_jobs=n_jobs, mp_batches=mp_batches, use_cache=use_cache)
        w_use = np.asarray(weights, dtype=np.float64) / np.sum(weights) if weights is not None else scen_set.weights
        return compute_var_metrics(
            res_stress["pnl_matrix"],
            res_stress["base_pv"],
            confidence_levels=confidence_levels,
            weights=w_use,
            scenario_names=scen_set.names,
            tickers=self.tickers,
            classes=self.classes,
        )


def _resolve_tabular_rates(
    work_df: pd.DataFrame,
    times_all: np.ndarray,
    offsets: np.ndarray,
    curve_keys: List[str],
    curves: Optional[Union[Curve, float, Dict[str, Union[float, Curve]]]],
) -> np.ndarray:
    rate_col = next((c for c in ("discount_rate", "rate", "ytm") if c in work_df.columns), None)
    rates_all = np.zeros(len(times_all), dtype=np.float64)
    filled = np.zeros(len(times_all), dtype=bool)
    if rate_col is not None:
        r_num = pd.to_numeric(work_df[rate_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_r = np.isfinite(r_num)
        rates_all[valid_r] = r_num[valid_r]
        filled = valid_r

    if not np.any(~filled) or curves is None:
        return rates_all

    missing = ~filled
    if isinstance(curves, (Curve, int, float)):
        rates_all[missing] = extract_curve_rates(times_all[missing], curves)
    elif isinstance(curves, dict):
        row_keys = np.repeat(np.asarray(curve_keys, dtype=object), np.diff(offsets))
        for ck in np.unique(row_keys[missing]):
            c_obj = curves.get(ck)
            if c_obj is None:
                raise KeyError(f"Curva '{ck}' ausente no dicionário `curves`.")
            sub_mask = missing & (row_keys == ck)
            rates_all[sub_mask] = extract_curve_rates(times_all[sub_mask], c_obj)
    else:
        raise TypeError(f"Tipo inválido para `curves`: {type(curves)}")
    return rates_all


class PortfolioPricer:
    """
    Compilador e avaliador em lote de carteiras heterogêneas em `bz_pricing`, usando buffers
    CSR/SoA contíguos em Cython (`nogil`) para renda fixa, futuros e derivativos de taxa,
    com registro aberto de adaptadores, carga tabular direta e suporte a instrumentos do usuário.
    """

    _cashflow_adapters: Dict[type, Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = dict(
        BUILTIN_CASHFLOW_ADAPTERS
    )
    _batch_pricers: Dict[type, Callable[[List[Dict[str, Any]], datetime.date], pd.DataFrame]] = {}

    @staticmethod
    def _lookup_mro(registry: Dict[type, Any], cls_type: type) -> Optional[Any]:
        for base in cls_type.__mro__:
            if base in registry:
                return registry[base]
        return None

    @classmethod
    def register_cashflow_adapter(
        cls,
        instrument_cls: type,
        adapter: Optional[Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = None,
    ):
        """Registra adaptador de fluxos (`CashflowSpec` ou dict) para compilação direta no kernel CSR."""
        def _reg(fn: Callable[..., Any]):
            cls._cashflow_adapters[instrument_cls] = fn
            return fn

        return _reg if adapter is None else _reg(adapter)

    @classmethod
    def unregister_cashflow_adapter(cls, instrument_cls: type) -> None:
        cls._cashflow_adapters.pop(instrument_cls, None)

    @classmethod
    def register_pricer(
        cls,
        instrument_cls: type,
        pricer: Optional[Callable[[List[Dict[str, Any]], datetime.date], pd.DataFrame]] = None,
    ):
        """Registra avaliador vetorial em lote `(positions, base_date) -> DataFrame` por classe."""
        def _reg(fn: Callable[..., pd.DataFrame]):
            cls._batch_pricers[instrument_cls] = fn
            return fn

        return _reg if pricer is None else _reg(pricer)

    @classmethod
    def unregister_pricer(cls, instrument_cls: type) -> None:
        cls._batch_pricers.pop(instrument_cls, None)

    @classmethod
    def _to_cashflow_spec(cls, inst: Any, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
        if inst is None:
            return coerce_cashflow_spec(pos, pos)
        adapter = cls._lookup_mro(cls._cashflow_adapters, type(inst))
        if adapter is not None:
            return coerce_cashflow_spec(adapter(inst, pos, base_dt), pos)
        if hasattr(inst, "to_csr_spec"):
            return coerce_cashflow_spec(call_user_method(inst.to_csr_spec, base_dt, pos), pos)
        if hasattr(inst, "to_cashflows"):
            return coerce_cashflow_spec(call_user_method(inst.to_cashflows, base_dt, pos), pos)
        raise TypeError(
            f"Instrumento '{type(inst).__name__}' não possui adaptador de fluxos. "
            "Implemente 'to_cashflows(base_date)' / 'to_csr_spec(base_date, pos)' ou registre via PortfolioPricer.register_cashflow_adapter."
        )

    @classmethod
    def _supports_csr(cls, inst: Any, pos: Dict[str, Any]) -> bool:
        if inst is None:
            return "times" in pos and "cashflows" in pos
        if cls._lookup_mro(cls._cashflow_adapters, type(inst)) is not None:
            return True
        return hasattr(inst, "to_csr_spec") or hasattr(inst, "to_cashflows")

    @classmethod
    def _spec_memo_key(cls, inst: Any, pos: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
        if inst is None:
            return None
        cls_t = type(inst)
        if cls._lookup_mro(cls._cashflow_adapters, cls_t) is not BUILTIN_CASHFLOW_ADAPTERS.get(cls_t):
            return None
        r_src = rate_source(pos)
        r_key = ("curve", id(r_src)) if isinstance(r_src, Curve) else ("scalar", float(r_src))
        if cls_t in (LTN, NTNF, NTNB, NTNBPrincipal, NTNC, LFT):
            vna_v = pos.get("vna")
            return (
                cls_t,
                getattr(inst, "maturity_date", None),
                getattr(inst, "face_value", None),
                getattr(inst, "coupon_rate", None),
                id(getattr(inst, "calendar", None)),
                None if vna_v is None else float(vna_v),
                bool(pos.get("allow_download", True)),
                r_key,
            )
        if cls_t is OffshoreBond or cls_t.__name__ == "USTreasuryNoteBond":
            return (cls_t, id(inst), r_key)
        return None

    @classmethod
    def compile_fixed_income(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        use_cache: Optional[bool] = None,
    ) -> CompiledFixedIncomePortfolio:
        """Compila posições de renda fixa em `CompiledFixedIncomePortfolio` com arrays CSR contíguos."""
        base_dt = _to_date(base_date)
        offsets: List[int] = [0]
        times_chunks, cf_chunks, rate_chunks = [], [], []
        bases, comps, freqs, df_trs, fl_trs, fl_is_trs, pv_trs = [], [], [], [], [], [], []
        post_scales, fin_trs, qtys, tickers, classes, curve_keys, credit_keys, is_credit = [], [], [], [], [], [], [], []
        memo_on = is_cache_enabled(use_cache)
        local_spec_memo: Dict[Tuple[Any, ...], CashflowSpec] = {}

        with cache_context(enabled=use_cache):
            for idx, pos in enumerate(positions):
                inst = pos.get("instrument")
                m_key = cls._spec_memo_key(inst, pos) if memo_on else None
                spec = local_spec_memo.get(m_key) if m_key is not None else None
                if spec is None:
                    spec = cls._to_cashflow_spec(inst, pos, base_dt)
                    if m_key is not None:
                        local_spec_memo[m_key] = spec
                times_chunks.append(spec.times)
                cf_chunks.append(spec.cashflows)
                rate_chunks.append(spec.rates)
                offsets.append(offsets[-1] + len(spec.times))
                bases.append(spec.day_count_basis)
                comps.append(spec.compounding)
                freqs.append(spec.freq)
                df_trs.append(spec.df_trunc)
                fl_trs.append(spec.flow_trunc)
                fl_is_trs.append(spec.flow_is_trunc)
                pv_trs.append(spec.pv_trunc)
                post_scales.append(spec.post_scale)
                fin_trs.append(spec.final_trunc)
                qtys.append(float(pos.get("quantity", 1.0)))
                tk = str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{idx}")))
                tickers.append(tk)
                classes.append(str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow")))
                curve_keys.append(str(pos.get("curve_key", "default")))
                has_cred = bool(
                    isinstance(inst, (Debenture, OffshoreBond))
                    or pos.get("credit_key") is not None
                    or pos.get("has_credit_spread", False)
                )
                is_credit.append(1 if has_cred else 0)
                credit_keys.append(pos.get("credit_key", pos.get("issuer", tk if has_cred else None)))

        return CompiledFixedIncomePortfolio(
            offsets=np.asarray(offsets, dtype=np.int32),
            times=np.concatenate(times_chunks) if times_chunks else np.empty(0, dtype=np.float64),
            cashflows=np.concatenate(cf_chunks) if cf_chunks else np.empty(0, dtype=np.float64),
            rates=np.concatenate(rate_chunks) if rate_chunks else np.empty(0, dtype=np.float64),
            day_count_bases=np.asarray(bases, dtype=np.float64),
            compoundings=np.asarray(comps, dtype=np.int32),
            freqs=np.asarray(freqs, dtype=np.int32),
            df_truncs=np.asarray(df_trs, dtype=np.int32),
            flow_truncs=np.asarray(fl_trs, dtype=np.int32),
            flow_is_truncs=np.asarray(fl_is_trs, dtype=np.int32),
            pv_truncs=np.asarray(pv_trs, dtype=np.int32),
            quantities=np.asarray(qtys, dtype=np.float64),
            tickers=tickers,
            classes=classes,
            post_scales=np.asarray(post_scales, dtype=np.float64),
            final_truncs=np.asarray(fin_trs, dtype=np.int32),
            curve_keys=curve_keys,
            credit_keys=credit_keys,
            is_credit=np.asarray(is_credit, dtype=np.int32),
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        base_date: Union[datetime.date, str],
        curves: Optional[Union[Curve, float, Dict[str, Union[float, Curve]]]] = None,
        calendar_name: str = "B3",
    ) -> CompiledFixedIncomePortfolio:
        """
        Compila uma carteira tabular de renda fixa (títulos bullet ou agendas com múltiplas linhas
        por ativo) diretamente em buffers CSR/SoA sem instanciar objetos Python de títulos.
        """
        if df is None or df.empty:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            return CompiledFixedIncomePortfolio(
                np.zeros(1, dtype=np.int32), empty_f, empty_f, empty_f, empty_f,
                empty_i, empty_i, empty_i, empty_i, empty_i, empty_i, empty_f, [], [], [],
            )

        base_dt = _to_date(base_date)
        work_df = df.reset_index(drop=True)
        id_col = next((c for c in ("asset_id", "ticker", "id") if c in work_df.columns), None)
        cf_col = next((c for c in ("cashflow", "fluxo", "fluxo_nominal", "amount") if c in work_df.columns), None)
        dc_col = work_df["day_count"] if "day_count" in work_df.columns else None

        if cf_col is not None and id_col is not None:
            codes, uniques = pd.factorize(work_df[id_col], sort=False)
            if not np.all(codes[:-1] <= codes[1:]):
                order = np.argsort(codes, kind="mergesort")
                work_df = work_df.iloc[order].reset_index(drop=True)
                codes = codes[order]
                dc_col = work_df["day_count"] if "day_count" in work_df.columns else None
            times_all = compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            cfs_all = pd.to_numeric(work_df[cf_col], errors="raise").to_numpy(dtype=np.float64)
            starts = np.flatnonzero(np.concatenate(([True], codes[1:] != codes[:-1])))
            offsets = np.append(starts, len(work_df)).astype(np.int32)
            head_df = work_df.iloc[starts].reset_index(drop=True)
            tickers = [str(u) for u in uniques]
        else:
            times_all = compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            face_col = next((c for c in ("face_value", "nominal", "valor_nominal") if c in work_df.columns), None)
            src_col = cf_col if cf_col is not None else face_col
            cfs_all = pd.to_numeric(work_df[src_col], errors="raise").to_numpy(dtype=np.float64) if src_col else np.full(len(work_df), 1000.0, dtype=np.float64)
            offsets = np.arange(0, len(work_df) + 1, dtype=np.int32)
            head_df = work_df
            tickers = head_df[id_col].astype(str).tolist() if id_col else [f"ROW_{i}" for i in range(len(head_df))]

        n_bonds = len(head_df)
        classes = head_df["classe"].astype(str).tolist() if "classe" in head_df.columns else ["TabularBond"] * n_bonds
        qtys = pd.to_numeric(head_df["quantity"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64) if "quantity" in head_df.columns else np.ones(n_bonds, dtype=np.float64)
        curve_keys = head_df["curve_key"].astype(str).tolist() if "curve_key" in head_df.columns else ["default"] * n_bonds

        def_basis = 360.0 if calendar_name.upper() in ("ACTUAL", "US") else 252.0
        bases = np.array([resolve_day_count_basis(v) for v in head_df["day_count"]], dtype=np.float64) if "day_count" in head_df.columns else np.full(n_bonds, def_basis, dtype=np.float64)
        comps = np.array([int(coerce_compounding(v)) for v in head_df["compounding"]], dtype=np.int32) if "compounding" in head_df.columns else np.full(n_bonds, int(Compounding.EXPONENTIAL_B3), dtype=np.int32)
        freqs = pd.to_numeric(head_df["freq"], errors="coerce").fillna(1).to_numpy(dtype=np.int32) if "freq" in head_df.columns else np.ones(n_bonds, dtype=np.int32)

        is_b3 = (np.abs(bases - 252.0) < 1e-9) & (comps == int(Compounding.EXPONENTIAL_B3))
        tr_mask = head_df["truncate"].astype(bool).to_numpy() if "truncate" in head_df.columns else is_b3
        df_trs = np.where(tr_mask, 14, -1).astype(np.int32)
        fl_trs = np.full(n_bonds, -1, dtype=np.int32) if cf_col is None else np.where(tr_mask, 8, -1).astype(np.int32)
        pv_trs = np.where(tr_mask, 6, -1).astype(np.int32)

        rates_all = _resolve_tabular_rates(work_df, times_all, offsets, curve_keys, curves)
        return CompiledFixedIncomePortfolio(
            offsets=offsets,
            times=times_all,
            cashflows=cfs_all,
            rates=rates_all,
            day_count_bases=bases,
            compoundings=comps,
            freqs=freqs,
            df_truncs=df_trs,
            flow_truncs=fl_trs,
            flow_is_truncs=np.ones(n_bonds, dtype=np.int32),
            pv_truncs=pv_trs,
            quantities=qtys,
            tickers=tickers,
            classes=classes,
            curve_keys=curve_keys,
        )

    @classmethod
    def compile(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        crr_steps: int = 200,
        use_cache: Optional[bool] = None,
    ) -> CompiledPortfolio:
        """
        Compila uma carteira multi-asset heterogênea em um `CompiledPortfolio` com buffers
        CSR/SoA contíguos, despachando adaptadores nativos, registradores e tipos do usuário.
        """
        base_dt = _to_date(base_date)
        with cache_context(enabled=use_cache):
            fi_positions, fi_indices = [], []
            di1_items, sofr_items, swaption_items, capfloor_items, cds_items, callable_items = [], [], [], [], [], []
            bsm_items, b76_items, exotic_items, ust_fut_items, duck_items = [], [], [], [], []
            batch_groups: Dict[Callable[..., pd.DataFrame], List[Tuple[int, Dict[str, Any]]]] = {}
            tickers_all, classes_all, qtys_all = [], [], []

            for ix, pos in enumerate(positions):
                inst = pos.get("instrument")
                qty_raw = (
                    float(pos.get("quantity", 1.0)) * float(inst.multiplier)
                    if hasattr(inst, "multiplier") and hasattr(inst, "option_type")
                    else float(pos.get("contracts", pos.get("quantity", 1.0)))
                )
                tickers_all.append(str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{ix}" if inst is None else inst.__class__.__name__))))
                classes_all.append(str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow")))
                qtys_all.append(qty_raw)

                if callable(pos.get("pricer")):
                    duck_items.append((ix, pos))
                    continue

                if inst is not None:
                    batch_fn = cls._lookup_mro(cls._batch_pricers, type(inst))
                    if batch_fn is not None:
                        batch_groups.setdefault(batch_fn, []).append((ix, pos))
                        continue

                if isinstance(inst, CallableBond):
                    callable_items.append((ix, pos))
                elif cls._supports_csr(inst, pos):
                    fi_indices.append(ix)
                    fi_positions.append(pos)
                elif isinstance(inst, CDS):
                    cds_items.append((ix, pos))
                elif isinstance(inst, DI1Future):
                    di1_items.append((ix, pos))
                elif isinstance(inst, SOFRFuture):
                    sofr_items.append((ix, pos))
                elif isinstance(inst, USTreasuryFuture):
                    ust_fut_items.append((ix, pos))
                elif isinstance(inst, Swaption):
                    swaption_items.append((ix, pos))
                elif isinstance(inst, CapFloor):
                    capfloor_items.append((ix, pos))
                elif isinstance(inst, FXOption):
                    bsm_items.append((ix, pos))
                elif isinstance(inst, EquityOption):
                    has_divs = bool(inst.discrete_dividends or inst.prop_dividends or pos.get("discrete_dividends") or pos.get("prop_dividends"))
                    (exotic_items if has_divs else bsm_items).append((ix, pos))
                elif isinstance(inst, (IDIOption, DI1Option)):
                    b76_items.append((ix, pos))
                elif hasattr(inst, "option_type"):
                    exotic_items.append((ix, pos))
                else:
                    duck_items.append((ix, pos))

            bsm_soa, b76_soa = compile_vanilla_options_soa(bsm_items, b76_items, base_dt, crr_steps=crr_steps)
            return CompiledPortfolio(
                base_date=base_dt,
                n_positions=len(positions),
                tickers=tickers_all,
                classes=classes_all,
                quantities=np.asarray(qtys_all, dtype=np.float64),
                fixed_income=cls.compile_fixed_income(fi_positions, base_dt, use_cache=use_cache) if fi_positions else None,
                fi_indices=np.asarray(fi_indices, dtype=np.int32) if fi_indices else None,
                di1_soa=compile_di1_soa(di1_items, base_dt) if di1_items else None,
                sofr_soa=compile_sofr_soa(sofr_items, base_dt) if sofr_items else None,
                swaption_soa=compile_swaptions_soa(swaption_items, base_dt) if swaption_items else None,
                capfloor_soa=compile_capfloors_soa(capfloor_items, base_dt) if capfloor_items else None,
                bsm_soa=bsm_soa,
                b76_soa=b76_soa,
                cds_soa=compile_cds_soa(cds_items, base_dt) if cds_items else None,
                callable_soa=compile_callable_bonds_soa(callable_items, base_dt) if callable_items else None,
                options_items=exotic_items,
                ust_futures_items=ust_fut_items,
                custom_batches=list(batch_groups.items()),
                duck_items=duck_items,
            )

    @classmethod
    def price_mixed(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """
        Compila e precifica uma carteira multi-asset (renda fixa onshore/offshore, crédito privado,
        CDS/CDX, futuros DI1/SOFR/UST, opções, swaptions, caps/floors e ativos customizados) via Cython (`nogil`).
        """
        return cls.compile(positions, base_date).price(rate_shift=rate_shift, shock=shock)
