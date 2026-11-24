import datetime
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.curves import Curve, SimpleCurve
from bz_pricing.core.derivatives_core import price_di1_batch, price_sofr_futures_batch
from bz_pricing.core.discount import Compounding, coerce_compounding, resolve_day_count_basis
from bz_pricing.core.options_core import (
    price_bachelier_batch,
    price_black76_batch,
    price_options_batch,
)
from bz_pricing.core.portfolio_core import (
    price_cashflow_portfolio_csr,
    price_cashflow_scenarios_csr,
)
from bz_pricing.instruments._portfolio_adapters import (
    BUILTIN_CASHFLOW_ADAPTERS,
    CashflowSpec,
    call_user_method,
    coerce_cashflow_spec,
    eval_duck_typed,
    extract_curve_rates,
)
from bz_pricing.instruments._portfolio_compilers import (
    compile_capfloors_soa,
    compile_di1_soa,
    compile_sofr_soa,
    compile_swaptions_soa,
    compile_vanilla_options_soa,
    compute_tabular_times,
)
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture, USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import _to_date
from bz_pricing.instruments.options import (
    CapFloor,
    DI1Option,
    EquityOption,
    FXOption,
    IDIOption,
    Swaption,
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
        self._flow_curve_idx_cache: Optional[Dict[str, np.ndarray]] = None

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
    ) -> Union[pd.DataFrame, Tuple[np.ndarray, ...]]:
        """
        Reavalia os fluxos CSR já compilados contra uma nova curva ou mapa `{curve_key: curva}`
        sem reconstruir objetos ou consultar calendários.
        """
        if len(self.times) == 0:
            rates_new = self.rates
        elif isinstance(curve_or_map, (Curve, int, float)):
            rates_new = extract_curve_rates(self.times, curve_or_map)
        elif isinstance(curve_or_map, dict):
            rates_new = self.rates.copy()
            for ck, f_idx in self._get_flow_indices_by_curve_key().items():
                if ck in curve_or_map:
                    rates_new[f_idx] = extract_curve_rates(self.times[f_idx], curve_or_map[ck])
        else:
            raise TypeError(f"Tipo não suportado em reprice_with_curve: {type(curve_or_map)}")

        arrays = self._run_csr(rates_new, rate_shift)
        return self._build_df(arrays) if return_df else arrays

    def key_rate_dv01(
        self,
        curve: SimpleCurve,
        vertices: Optional[Sequence[float]] = None,
        bump: float = 1e-4,
        curve_key: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Calcula o Key-Rate DV01 por vértice de uma `SimpleCurve` reaproveitando o buffer CSR
        compilado via `reprice_with_curve`.
        """
        if not isinstance(curve, SimpleCurve):
            raise TypeError("key_rate_dv01 requer uma instância de SimpleCurve com nós explícitos.")
        t_nodes = np.asarray(curve.t_nodes, dtype=np.float64)
        y_nodes = np.asarray(curve.y_nodes, dtype=np.float64)
        t_sec = curve.t_sec_nodes
        interp = curve.interpolator
        rd, rm = int(curve.round_decimals), str(curve.round_mode)

        base_arg = curve if curve_key is None else {curve_key: curve}
        base_pv = float(np.sum(self.reprice_with_curve(base_arg, return_df=False)[1]))

        if vertices is None:
            node_indices = list(range(len(t_nodes)))
        else:
            node_indices = list(dict.fromkeys(int(np.argmin(np.abs(t_nodes - float(v)))) for v in vertices))

        scale_bp = 1e-4 / float(bump)
        rows = []
        for idx_node in node_indices:
            y_bumped = y_nodes.copy()
            y_bumped[idx_node] += float(bump)
            crv_bumped = SimpleCurve(t_nodes, y_bumped, interp, t_sec, rd, rm)
            bump_arg = crv_bumped if curve_key is None else {curve_key: crv_bumped}
            pv_up = float(np.sum(self.reprice_with_curve(bump_arg, return_df=False)[1]))
            rows.append({"vertex": float(t_nodes[idx_node]), "krdv01": (base_pv - pv_up) * scale_bp})
        return pd.DataFrame(rows)

    def stress_parallel(self, shifts: Sequence[float]) -> Dict[str, Any]:
        """Avalia múltiplos choques paralelos de taxa sobre a carteira compilada em Cython."""
        shifts_arr = np.ascontiguousarray(shifts, dtype=np.float64)
        mat, totals = price_cashflow_scenarios_csr(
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
            shifts_arr,
            self.post_scales,
            self.final_truncs,
        )
        base_pv = float(np.sum(self.price_arrays(0.0)[1]))
        return {
            "shifts": shifts_arr,
            "pv_matrix": mat,
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }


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
        self.options_items = list(options_items or [])
        self.ust_futures_items = list(ust_futures_items or [])
        self.custom_batches = list(custom_batches or [])
        self.duck_items = list(duck_items or [])

    def _fill_fixed_income(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        if self.fixed_income is None or self.fi_indices is None:
            return
        pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_arrays(rate_shift=shift)
        idx = self.fi_indices
        pu_all[idx], pv_all[idx], dv01_all[idx] = pu_fi, pv_fi, dv01_fi

    def _fill_futures(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        if self.di1_soa is not None:
            d = self.di1_soa
            pus, dv01s = price_di1_batch(d["rates"] + shift, d["dus"], d["qty"])
            idx = d["indices"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = pus, pus * d["qty"], dv01s

        if self.sofr_soa is not None:
            s = self.sofr_soa
            df_end = s["df_end"]
            if shift != 0.0:
                df_end = s["df_start"] / np.maximum(
                    1e-12, (s["df_start"] / np.maximum(1e-15, s["df_end"])) + shift * s["tau"]
                )
            _, prices_s, _, dv01_s = price_sofr_futures_batch(
                s["t1"], s["t2"], s["df_start"], df_end, s["accrued"],
                s["sigma_n"], s["is_sr1"], s["mult"], s["qty"], 0.0, s["tau"],
            )
            idx = s["indices"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = prices_s, prices_s * s["mult"] * s["qty"], dv01_s

        for idx, pos in self.ust_futures_items:
            fut: USTreasuryFuture = pos["instrument"]
            qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
            repo_r = pos.get("repo_rate", 0.045)
            basket, mkt_p, deliv_dt = pos.get("basket"), pos.get("market_prices"), pos.get("delivery_date")
            px_fut = pos.get("futures_price")
            if px_fut is None:
                px_fut = fut.fair_price(self.base_date, repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt)
            ctd = fut.cheapest_to_deliver(
                self.base_date, float(px_fut), repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt
            )
            pv_unit = float(px_fut) * (fut.contract_size / 100.0)
            pu_all[idx], pv_all[idx], dv01_all[idx] = pv_unit, pv_unit * qty, float(ctd["future_dv01"]) * qty

    def _fill_options(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        if self.bsm_soa is not None:
            o = self.bsm_soa
            r_eff = o["r"] + shift if shift != 0.0 else o["r"]
            pb, _, _, _, _, rb = price_options_batch(
                o["is_call"], o["is_american"], o["S"], o["K"], r_eff, o["q"], o["T"], o["sigma"], o["crr_steps"]
            )
            idx, qty = o["indices"], o["qty"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = pb, pb * qty, rb * qty * 1e-4

        if self.b76_soa is not None:
            b7 = self.b76_soa
            r_eff = b7["r"] + shift if shift != 0.0 else b7["r"]
            f_eff = np.where(b7["is_idi"] != 0, b7["spot_idi"] * np.exp(r_eff * b7["T"]), b7["F"]) if (shift != 0.0 and np.any(b7["is_idi"])) else b7["F"]
            pb, _, _, _, _, rb = price_black76_batch(b7["is_call"], f_eff, b7["K"], r_eff, b7["T"], b7["sigma"], b7["scale"])
            idx, qty = b7["indices"], b7["qty"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = pb, pb * qty, rb * qty * 1e-4

        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            df_opt = price_options_portfolio([p for _, p in self.options_items], self.base_date)
            pu_all[opt_idx] = df_opt["price"].to_numpy(dtype=np.float64)
            pv_all[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
            dv01_all[opt_idx] = df_opt["rho"].to_numpy(dtype=np.float64) * df_opt["quantity"].to_numpy(dtype=np.float64) * 1e-4

    def _fill_swaptions(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        if self.swaption_soa is None:
            return
        for model_key, blk in (("bachelier", self.swaption_soa.get("bachelier")), ("black76", self.swaption_soa.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + shift
            if model_key == "bachelier":
                bp, bd, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df"], blk["T"], blk["vol"], blk["scale"])
            else:
                bp, bd, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["T"], blk["vol"], blk["scale"])
            idx, qty = blk["indices"], blk["qty"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = bp, bp * qty, bd * qty * 1e-4

    def _fill_capfloors(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        if self.capfloor_soa is None:
            return
        for model_key, blk in (("bachelier", self.capfloor_soa.get("bachelier")), ("black76", self.capfloor_soa.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + shift
            if model_key == "bachelier":
                cp_p, cp_d, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df_pay"], blk["t_fix"], blk["vol"], blk["scale"])
            else:
                cp_p, cp_d, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["t_fix"], blk["vol"], blk["scale"])
                cp_p = cp_p * blk["df_pay"]
                cp_d = cp_d * blk["df_pay"]

            offsets = blk["offsets"]
            cap_pu = np.add.reduceat(cp_p, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            cap_dl = np.add.reduceat(cp_d, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            idx, qty = blk["indices"], blk["qty"]
            pu_all[idx], pv_all[idx], dv01_all[idx] = cap_pu, cap_pu * qty, cap_dl * qty * 1e-4

    def _fill_custom(self, shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray) -> None:
        for batch_fn, batch_items in self.custom_batches:
            b_idx = np.asarray([ix for ix, _ in batch_items], dtype=np.int32)
            b_pos = [p for _, p in batch_items]
            df_b = batch_fn(b_pos, self.base_date, rate_shift=shift) if "rate_shift" in inspect.signature(batch_fn).parameters else batch_fn(b_pos, self.base_date)
            pu_all[b_idx] = df_b["pu"].to_numpy(dtype=np.float64)
            pv_all[b_idx] = df_b["pv_total"].to_numpy(dtype=np.float64)
            if "dv01_total" in df_b.columns:
                dv01_all[b_idx] = df_b["dv01_total"].to_numpy(dtype=np.float64)

        for idx, pos in self.duck_items:
            row = eval_duck_typed(pos, self.base_date, rate_shift=shift)
            pu_all[idx], pv_all[idx], dv01_all[idx] = float(row["pu"]), float(row["pv_total"]), float(row["dv01_total"])

    def _eval_arrays(self, rate_shift: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Avalia todos os blocos compilados diretamente em arrays NumPy sem alocar DataFrames."""
        n = self.n_positions
        pu_all = np.zeros(n, dtype=np.float64)
        pv_all = np.zeros(n, dtype=np.float64)
        dv01_all = np.zeros(n, dtype=np.float64)
        if n == 0:
            return pu_all, pv_all, dv01_all

        shift = float(rate_shift)
        self._fill_fixed_income(shift, pu_all, pv_all, dv01_all)
        self._fill_futures(shift, pu_all, pv_all, dv01_all)
        self._fill_options(shift, pu_all, pv_all, dv01_all)
        self._fill_swaptions(shift, pu_all, pv_all, dv01_all)
        self._fill_capfloors(shift, pu_all, pv_all, dv01_all)
        self._fill_custom(shift, pu_all, pv_all, dv01_all)
        return pu_all, pv_all, dv01_all

    def price_arrays(self, rate_shift: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna `(pu, pv_total, dv01_total)` em arrays NumPy contíguos sem DataFrame."""
        return self._eval_arrays(rate_shift=rate_shift)

    def price(self, rate_shift: float = 0.0) -> pd.DataFrame:
        """Avalia todos os blocos compilados em Cython mantendo a ordem de entrada da carteira."""
        if self.n_positions == 0:
            return pd.DataFrame(columns=["ticker", "classe", "quantity", "pu", "pv_total", "dv01_total"])
        pu_all, pv_all, dv01_all = self._eval_arrays(rate_shift=rate_shift)
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "pu": pu_all,
            "pv_total": pv_all,
            "dv01_total": dv01_all,
        })

    def stress_parallel(self, shifts: Sequence[float]) -> Dict[str, Any]:
        """Avalia choques paralelos sem alocar DataFrames por cenário."""
        shifts_arr = np.ascontiguousarray(shifts, dtype=np.float64)
        n_scen = len(shifts_arr)
        pv_mat = np.empty((n_scen, self.n_positions), dtype=np.float64)
        totals = np.empty(n_scen, dtype=np.float64)
        _, base_pv_vec, _ = self._eval_arrays(0.0)
        base_pv = float(np.sum(base_pv_vec))
        for i, sh in enumerate(shifts_arr):
            _, pv_vec, _ = self._eval_arrays(float(sh))
            pv_mat[i, :] = pv_vec
            totals[i] = float(np.sum(pv_vec))
        return {
            "shifts": shifts_arr,
            "pv_matrix": pv_mat,
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }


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
    def compile_fixed_income(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
    ) -> CompiledFixedIncomePortfolio:
        """Compila posições de renda fixa em `CompiledFixedIncomePortfolio` com arrays CSR contíguos."""
        base_dt = _to_date(base_date)
        offsets: List[int] = [0]
        times_chunks, cf_chunks, rate_chunks = [], [], []
        bases, comps, freqs, df_trs, fl_trs, fl_is_trs, pv_trs = [], [], [], [], [], [], []
        post_scales, fin_trs, qtys, tickers, classes, curve_keys = [], [], [], [], [], []

        for idx, pos in enumerate(positions):
            inst = pos.get("instrument")
            spec = cls._to_cashflow_spec(inst, pos, base_dt)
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
            tickers.append(str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{idx}"))))
            classes.append(str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow")))
            curve_keys.append(str(pos.get("curve_key", "default")))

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
    ) -> CompiledPortfolio:
        """
        Compila uma carteira multi-asset heterogênea em um `CompiledPortfolio` com buffers
        CSR/SoA contíguos, despachando adaptadores nativos, registradores e tipos do usuário.
        """
        base_dt = _to_date(base_date)
        fi_positions, fi_indices = [], []
        di1_items, sofr_items, swaption_items, capfloor_items = [], [], [], []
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

            if cls._supports_csr(inst, pos):
                fi_indices.append(ix)
                fi_positions.append(pos)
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
            fixed_income=cls.compile_fixed_income(fi_positions, base_dt) if fi_positions else None,
            fi_indices=np.asarray(fi_indices, dtype=np.int32) if fi_indices else None,
            di1_soa=compile_di1_soa(di1_items, base_dt) if di1_items else None,
            sofr_soa=compile_sofr_soa(sofr_items, base_dt) if sofr_items else None,
            swaption_soa=compile_swaptions_soa(swaption_items, base_dt) if swaption_items else None,
            capfloor_soa=compile_capfloors_soa(capfloor_items, base_dt) if capfloor_items else None,
            bsm_soa=bsm_soa,
            b76_soa=b76_soa,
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
    ) -> pd.DataFrame:
        """
        Compila e precifica uma carteira multi-asset (renda fixa onshore/offshore, crédito privado,
        futuros DI1/SOFR/UST, opções, swaptions, caps/floors e ativos customizados) via Cython (`nogil`).
        """
        return cls.compile(positions, base_date).price(rate_shift=rate_shift)
