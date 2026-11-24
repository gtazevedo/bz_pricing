import datetime
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.bonds import GenericCashflowBond
from bz_pricing.core.calendars import bizdays_batch, get_calendar
from bz_pricing.core.curves import Curve, FlatCurve, SimpleCurve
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
from bz_pricing.instruments.credit import Debenture
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture, USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import (
    OffshoreBond,
    TIPS,
    USTreasuryBill,
    USTreasuryNoteBond,
    _curve_zero_rate_and_df,
    _resolve_discount_factor,
    _to_date,
    _year_fraction_bond,
)
from bz_pricing.instruments.options import (
    CapFloor,
    DI1Option,
    EquityOption,
    FXOption,
    IDIOption,
    Swaption,
)
from bz_pricing.instruments.tpf import LFT, LTN, NTNB, NTNBPrincipal, NTNC, NTNF


@dataclass
class CashflowSpec:
    """
    Especificação canônica em arrays contíguos para compilação de fluxos de caixa no motor CSR.
    Permite integrar qualquer título customizado às rotinas `nogil` sem custo de objetos Python.
    """

    times: np.ndarray
    cashflows: np.ndarray
    rates: np.ndarray
    day_count_basis: float = 252.0
    compounding: int = int(Compounding.EXPONENTIAL_B3)
    freq: int = 1
    df_trunc: int = 14
    flow_trunc: int = 8
    flow_is_trunc: int = 1
    pv_trunc: int = 6
    post_scale: float = 1.0
    final_trunc: int = -1


def _extract_curve_rates(times: np.ndarray, curve_or_rate: Union[float, Curve]) -> np.ndarray:
    n = len(times)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if isinstance(curve_or_rate, Curve):
        t_c = np.ascontiguousarray(times, dtype=np.float64)
        out = np.ascontiguousarray(curve_or_rate.get_rates(t_c), dtype=np.float64)
        non_pos = t_c <= 0.0
        if np.any(non_pos):
            out = out.copy()
            out[non_pos] = 0.0
        return out
    return np.full(n, float(curve_or_rate), dtype=np.float64)


def _rate_source(pos: Dict[str, Any]) -> Any:
    return pos.get("discount_rate", pos.get("discount_rate_or_curve", pos.get("curve", pos.get("ytm", 0.0))))


def _coerce_cashflow_spec(raw: Union[CashflowSpec, Dict[str, Any]], pos: Dict[str, Any]) -> CashflowSpec:
    if isinstance(raw, CashflowSpec):
        t_arr = np.ascontiguousarray(raw.times, dtype=np.float64).ravel()
        cf_arr = np.ascontiguousarray(raw.cashflows, dtype=np.float64).ravel()
        r_arr = np.ascontiguousarray(raw.rates, dtype=np.float64).ravel()
        if len(r_arr) == 1 and len(t_arr) > 1:
            r_arr = np.full(len(t_arr), float(r_arr[0]), dtype=np.float64)
        if not (len(t_arr) == len(cf_arr) == len(r_arr)):
            raise ValueError("times, cashflows e rates em CashflowSpec devem possuir o mesmo comprimento.")
        return CashflowSpec(
            times=t_arr,
            cashflows=cf_arr,
            rates=r_arr,
            day_count_basis=float(raw.day_count_basis),
            compounding=int(raw.compounding),
            freq=int(raw.freq),
            df_trunc=int(raw.df_trunc),
            flow_trunc=int(raw.flow_trunc),
            flow_is_trunc=int(raw.flow_is_trunc),
            pv_trunc=int(raw.pv_trunc),
            post_scale=float(raw.post_scale),
            final_trunc=int(raw.final_trunc),
        )

    if not isinstance(raw, dict):
        raise TypeError(f"Retorno de adaptador de fluxos inválido ({type(raw)}). Esperado CashflowSpec ou dict.")

    t_arr = np.ascontiguousarray(raw["times"], dtype=np.float64).ravel()
    cf_arr = np.ascontiguousarray(raw["cashflows"], dtype=np.float64).ravel()
    basis = float(resolve_day_count_basis(raw.get("day_count", raw.get("day_count_basis", "BUS/252"))))
    comp = int(coerce_compounding(raw.get("compounding", "exponential")))
    freq = int(raw.get("freq", 1))

    if raw.get("rates") is not None:
        r_raw = raw["rates"]
        if np.ndim(r_raw) == 0:
            r_arr = np.full(len(t_arr), float(r_raw), dtype=np.float64)
        else:
            r_arr = np.ascontiguousarray(r_raw, dtype=np.float64).ravel()
    else:
        r_src = raw.get("discount_rate", raw.get("curve", _rate_source(pos)))
        r_arr = _extract_curve_rates(t_arr, r_src)

    is_b3 = abs(basis - 252.0) < 1e-9 and comp == int(Compounding.EXPONENTIAL_B3)
    trunc_opt = raw.get("truncate")
    if trunc_opt is False:
        def_df, def_fl, def_pv = -1, -1, -1
    elif trunc_opt is True or is_b3:
        def_df, def_fl, def_pv = 14, 8, 6
    else:
        def_df, def_fl, def_pv = -1, -1, -1

    if not (len(t_arr) == len(cf_arr) == len(r_arr)):
        raise ValueError("Arrays times, cashflows e rates do instrumento devem possuir o mesmo comprimento.")

    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        day_count_basis=basis,
        compounding=comp,
        freq=freq,
        df_trunc=int(raw.get("df_trunc", def_df)),
        flow_trunc=int(raw.get("flow_trunc", def_fl)),
        flow_is_trunc=int(raw.get("flow_is_trunc", 1)),
        pv_trunc=int(raw.get("pv_trunc", def_pv)),
        post_scale=float(raw.get("post_scale", 1.0)),
        final_trunc=int(raw.get("final_trunc", -1)),
    )


def _call_user_method(
    fn: Callable[..., Any],
    base_dt: datetime.date,
    pos: Dict[str, Any],
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    meta_keys = {"instrument", "ticker", "classe", "quantity", "contracts", "pricer", "orig_idx", "curve_key"}
    cand: Dict[str, Any] = {}
    for k, v in pos.items():
        if k not in meta_keys:
            cand[k] = v
    if extra_kwargs:
        cand.update(extra_kwargs)

    if "discount_rate" in pos and "discount_rate_or_curve" not in cand:
        cand["discount_rate_or_curve"] = pos["discount_rate"]
    if "discount_rate" in pos and "rate_or_curve" not in cand:
        cand["rate_or_curve"] = pos["discount_rate"]
    if "discount_rate" in pos and "pre_rate_or_curve" not in cand:
        cand["pre_rate_or_curve"] = pos["discount_rate"]

    pos_names = [
        name for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
    ]

    kwargs: Dict[str, Any] = {}
    args: List[Any] = []
    used_first = False
    if pos_names:
        first = pos_names[0]
        if "base" in first or "date" in first or "dt" in first:
            args.append(base_dt)
            used_first = True

    for name, p in params.items():
        if used_first and name == pos_names[0]:
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in cand:
            kwargs[name] = cand[name]
        elif name in ("pos", "position"):
            kwargs[name] = pos
        elif name in ("base_date", "dt"):
            kwargs[name] = base_dt

    if accepts_var_kw:
        for k, v in cand.items():
            if k not in kwargs and k not in pos_names[: 1 if used_first else 0]:
                kwargs[k] = v

    return fn(*args, **kwargs)


def _adapt_generic_bond(inst: GenericCashflowBond, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    rate_src = _rate_source(pos)
    if "times" in pos and "cashflows" in pos:
        t_arr = np.asarray(pos["times"], dtype=np.float64)
        cf_arr = np.asarray(pos["cashflows"], dtype=np.float64)
        r_arr = _extract_curve_rates(t_arr, rate_src)
    else:
        crv = rate_src if isinstance(rate_src, Curve) else FlatCurve(float(rate_src))
        dets = inst.cashflow_details(crv)
        t_arr = np.array([d[0] for d in dets], dtype=np.float64)
        cf_arr = np.array([d[1] for d in dets], dtype=np.float64)
        r_arr = np.array([d[2] for d in dets], dtype=np.float64)
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        day_count_basis=float(inst.day_count_basis),
        compounding=int(coerce_compounding(inst.compounding)),
        freq=int(inst.freq),
        df_trunc=int(inst.df_trunc_decimals),
        flow_trunc=int(inst.flow_trunc_decimals),
        flow_is_trunc=1,
        pv_trunc=int(inst.pv_trunc_decimals),
    )


def _adapt_ltn(inst: LTN, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    du = float(inst.calendar.bizdays(base_dt, inst.maturity_date))
    t_arr = np.array([du], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([inst.face_value], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    r_arr = _extract_curve_rates(t_arr, _rate_source(pos))
    return CashflowSpec(times=t_arr, cashflows=cf_arr, rates=r_arr, flow_trunc=-1)


def _adapt_ntnf(inst: NTNF, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    cpn_dts = inst.get_coupon_dates(base_dt)
    du_arr = bizdays_batch(inst.calendar, base_dt, cpn_dts)
    t_arr = du_arr.astype(np.float64)
    cpn_amt = round((1000.0 * ((1.0 + inst.coupon_rate) ** 0.5 - 1.0)) * 1e5) / 1e5
    cf_arr = np.full(len(t_arr), cpn_amt, dtype=np.float64)
    if len(cf_arr) > 0:
        cf_arr[-1] += 1000.0
    r_arr = _extract_curve_rates(t_arr, _rate_source(pos))
    return CashflowSpec(times=t_arr, cashflows=cf_arr, rates=r_arr, flow_trunc=9, flow_is_trunc=0, pv_trunc=6)


def _adapt_ntnb_ntnc(inst: Union[NTNB, NTNC], pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    vna_val = (
        float(pos["vna"])
        if pos.get("vna") is not None
        else inst.calculate_vna(base_dt, allow_download=bool(pos.get("allow_download", True)))
    )
    cpn_dts = inst.get_coupon_dates(base_dt)
    du_arr = bizdays_batch(inst.calendar, base_dt, cpn_dts)
    t_arr = du_arr.astype(np.float64)
    cpn_fac = round((((1.0 + inst.coupon_rate) ** 0.5) - 1.0) * 100.0 * 1e6) / 1e6
    cf_arr = np.full(len(t_arr), cpn_fac, dtype=np.float64)
    if len(cf_arr) > 0:
        cf_arr[-1] += 100.0
    r_arr = _extract_curve_rates(t_arr, _rate_source(pos))
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        flow_trunc=10,
        flow_is_trunc=0,
        pv_trunc=4,
        post_scale=vna_val / 100.0,
        final_trunc=6,
    )


def _adapt_vna_bullet(inst: Union[LFT, NTNBPrincipal], pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    vna_val = (
        float(pos["vna"])
        if pos.get("vna") is not None
        else inst.calculate_vna(base_dt, allow_download=bool(pos.get("allow_download", True)))
    )
    du = float(inst.calendar.bizdays(base_dt, inst.maturity_date))
    t_arr = np.array([du], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([100.0], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    r_arr = _extract_curve_rates(t_arr, _rate_source(pos))
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        flow_trunc=-1,
        pv_trunc=4,
        post_scale=vna_val / 100.0,
        final_trunc=6,
    )


def _adapt_ust_or_offshore(inst: USTreasuryNoteBond, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    dts, taus, amts = inst._cashflow_times_and_amounts(base_dt)
    t_arr = np.asarray(taus, dtype=np.float64)
    cf_arr = np.asarray(amts, dtype=np.float64)
    rate_src = _rate_source(pos)
    if isinstance(rate_src, Curve):
        comp = int(Compounding.CONTINUOUS)
        freq = 1
        r_vals = []
        for dt_cf, tau_v in zip(dts, t_arr):
            dc_v = float(max(1, (dt_cf - base_dt).days))
            _, df_v = _curve_zero_rate_and_df(rate_src, dc_v, float(tau_v))
            r_vals.append(-math.log(max(1e-15, df_v)) / max(1e-12, float(tau_v)))
        r_arr = np.asarray(r_vals, dtype=np.float64)
    else:
        comp = int(Compounding.COMPOUND_ANNUAL)
        freq = int(inst.freq)
        r_arr = np.full(len(t_arr), float(rate_src), dtype=np.float64)
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        day_count_basis=1.0,
        compounding=comp,
        freq=freq,
        df_trunc=-1,
        flow_trunc=-1,
        flow_is_trunc=1,
        pv_trunc=-1,
    )


def _adapt_tips(inst: TIPS, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    spec = _adapt_ust_or_offshore(inst, pos, base_dt)
    spec.post_scale = inst._resolve_ir(
        base_dt,
        index_ratio=pos.get("index_ratio"),
        ref_cpi=pos.get("ref_cpi"),
        cpi_history=pos.get("cpi_history"),
    )
    return spec


def _adapt_tbill(inst: USTreasuryBill, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    dc_val = float(inst.dc(base_dt))
    t_arr = np.array([dc_val], dtype=np.float64) if dc_val > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([inst.face_value], dtype=np.float64) if dc_val > 0.0 else np.empty(0, dtype=np.float64)
    rate_src = _rate_source(pos)
    if isinstance(rate_src, Curve) and dc_val > 0.0:
        _, df_val = _curve_zero_rate_and_df(rate_src, dc_val, dc_val / 360.0)
        r_cont = -math.log(max(1e-15, df_val)) / (dc_val / 360.0)
        return CashflowSpec(
            times=t_arr,
            cashflows=cf_arr,
            rates=np.array([r_cont], dtype=np.float64),
            day_count_basis=360.0,
            compounding=int(Compounding.CONTINUOUS),
            freq=1,
            df_trunc=-1,
            flow_trunc=-1,
            pv_trunc=-1,
        )
    r_arr = np.array([float(rate_src)], dtype=np.float64) if len(t_arr) > 0 else np.empty(0, dtype=np.float64)
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=r_arr,
        day_count_basis=360.0,
        compounding=int(Compounding.SIMPLE_LINEAR),
        freq=1,
        df_trunc=-1,
        flow_trunc=-1,
        pv_trunc=-1,
    )


def _adapt_debenture(inst: Debenture, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    vna_pos = pos.get("vna")
    if vna_pos is None and (pos.get("vne") is not None or pos.get("proj") is not None or pos.get("vna_engine") is not None):
        vna_pos = inst.calculate_vna(
            base_date=base_dt,
            vne=pos.get("vne"),
            base_vna_date=pos.get("base_vna_date"),
            proj=pos.get("proj"),
            history=pos.get("history"),
            projections=pos.get("projections"),
            vna_engine=pos.get("vna_engine"),
            allow_download=bool(pos.get("allow_download", True)),
        )
    res = inst._evaluate_cashflows_core(
        base_date=base_dt,
        discount_rate_or_curve=_rate_source(pos),
        vna=vna_pos,
        last_coupon_date=pos.get("last_coupon_date"),
        di_curve=pos.get("di_curve"),
        pu_par_val=pos.get("pu_par_val"),
        fator_di_acumulado=pos.get("fator_di_acumulado"),
        custom_cashflows=pos.get("custom_cashflows"),
        di_daily_rates=pos.get("di_daily_rates"),
        vna_history=pos.get("vna_history"),
        vna_projections=pos.get("vna_projections"),
        vna_proj=pos.get("vna_proj"),
        allow_download=pos.get("allow_download"),
        build_df=False,
    )
    du_arr = res["du_arr"]
    fluxo_arr = res["fluxo_arr"]
    taxa_arr = res["taxa_desc_arr"]
    pv_tr = int(round(math.log10(max(1.0, float(inst._value_scale)))))
    if res["empty"]:
        return CashflowSpec(
            times=np.empty(0, dtype=np.float64),
            cashflows=np.empty(0, dtype=np.float64),
            rates=np.empty(0, dtype=np.float64),
            df_trunc=14,
            flow_trunc=-1,
            pv_trunc=pv_tr,
        )
    return CashflowSpec(
        times=du_arr.astype(np.float64),
        cashflows=np.ascontiguousarray(fluxo_arr, dtype=np.float64),
        rates=np.ascontiguousarray(taxa_arr, dtype=np.float64),
        day_count_basis=252.0,
        compounding=int(Compounding.EXPONENTIAL_B3),
        freq=1,
        df_trunc=14,
        flow_trunc=-1,
        flow_is_trunc=1,
        pv_trunc=pv_tr,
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
            only_key = next(iter(unique_keys))
            self._flow_curve_idx_cache = {only_key: np.arange(n_flows, dtype=np.int32)}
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

    def price_arrays(self, rate_shift: float = 0.0) -> Tuple[np.ndarray, ...]:
        """Executa o kernel Cython retornando arrays NumPy brutos sem alocação de DataFrame."""
        return price_cashflow_portfolio_csr(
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
            float(rate_shift),
            self.post_scales,
            self.final_truncs,
        )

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
        elif isinstance(curve_or_map, Curve):
            rates_new = np.ascontiguousarray(curve_or_map.get_rates(self.times), dtype=np.float64)
            non_pos = self.times <= 0.0
            if np.any(non_pos):
                rates_new = rates_new.copy()
                rates_new[non_pos] = 0.0
        elif isinstance(curve_or_map, (int, float)):
            rates_new = np.full(len(self.times), float(curve_or_map), dtype=np.float64)
        elif isinstance(curve_or_map, dict):
            rates_new = self.rates.copy()
            idx_map = self._get_flow_indices_by_curve_key()
            for ck, f_idx in idx_map.items():
                if ck not in curve_or_map:
                    continue
                c_obj = curve_or_map[ck]
                if isinstance(c_obj, Curve):
                    t_sub = np.ascontiguousarray(self.times[f_idx], dtype=np.float64)
                    r_sub = np.ascontiguousarray(c_obj.get_rates(t_sub), dtype=np.float64)
                    non_pos = t_sub <= 0.0
                    if np.any(non_pos):
                        r_sub[non_pos] = 0.0
                    rates_new[f_idx] = r_sub
                else:
                    rates_new[f_idx] = float(c_obj)
        else:
            raise TypeError(f"Tipo não suportado em reprice_with_curve: {type(curve_or_map)}")

        arrays = price_cashflow_portfolio_csr(
            self.offsets,
            self.times,
            self.cashflows,
            rates_new,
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
        rd = int(curve.round_decimals)
        rm = str(curve.round_mode)

        base_arg: Union[Curve, Dict[str, Curve]] = curve if curve_key is None else {curve_key: curve}
        base_pv = float(np.sum(self.reprice_with_curve(base_arg, return_df=False)[1]))

        if vertices is None:
            node_indices = list(range(len(t_nodes)))
        else:
            node_indices = []
            for v in vertices:
                idx_m = int(np.argmin(np.abs(t_nodes - float(v))))
                if idx_m not in node_indices:
                    node_indices.append(idx_m)

        scale_bp = 1e-4 / float(bump)
        rows = []
        for j in node_indices:
            y_b = y_nodes.copy()
            y_b[j] += float(bump)
            c_b = SimpleCurve(t_nodes, y_b, interp, t_sec, rd, rm)
            bump_arg: Union[Curve, Dict[str, Curve]] = c_b if curve_key is None else {curve_key: c_b}
            pv_up = float(np.sum(self.reprice_with_curve(bump_arg, return_df=False)[1]))
            rows.append({
                "vertex": float(t_nodes[j]),
                "krdv01": (base_pv - pv_up) * scale_bp,
            })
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
    reunindo renda fixa, futuros (DI1, SOFR e UST), derivativos de taxa (Swaptions e Caps/Floors),
    opções listadas e instrumentos customizados definidos pelo usuário.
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

    def _fill_swaptions(
        self, rate_shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray
    ) -> None:
        sw = self.swaption_soa
        if sw is None:
            return
        for model_key, blk in (("bachelier", sw.get("bachelier")), ("black76", sw.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + rate_shift
            if model_key == "bachelier":
                bp, bd, _, _, _ = price_bachelier_batch(
                    blk["is_call"], f_shifted, blk["K"], blk["df"], blk["T"], blk["vol"], blk["scale"]
                )
            else:
                bp, bd, _, _, _, _ = price_black76_batch(
                    blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["T"], blk["vol"], blk["scale"]
                )
            idx = blk["indices"]
            qty = blk["qty"]
            pu_all[idx] = bp
            pv_all[idx] = bp * qty
            dv01_all[idx] = bd * qty * 1e-4

    def _fill_capfloors(
        self, rate_shift: float, pu_all: np.ndarray, pv_all: np.ndarray, dv01_all: np.ndarray
    ) -> None:
        cf = self.capfloor_soa
        if cf is None:
            return
        for model_key, blk in (("bachelier", cf.get("bachelier")), ("black76", cf.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + rate_shift
            if model_key == "bachelier":
                cp_p, cp_d, _, _, _ = price_bachelier_batch(
                    blk["is_call"], f_shifted, blk["K"], blk["df_pay"], blk["t_fix"], blk["vol"], blk["scale"]
                )
            else:
                cp_p, cp_d, _, _, _, _ = price_black76_batch(
                    blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["t_fix"], blk["vol"], blk["scale"]
                )
                cp_p = cp_p * blk["df_pay"]
                cp_d = cp_d * blk["df_pay"]

            offsets = blk["offsets"]
            cap_pu = np.add.reduceat(cp_p, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            cap_dl = np.add.reduceat(cp_d, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            idx = blk["indices"]
            qty = blk["qty"]
            pu_all[idx] = cap_pu
            pv_all[idx] = cap_pu * qty
            dv01_all[idx] = cap_dl * qty * 1e-4

    def _eval_arrays(self, rate_shift: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Avalia todos os blocos compilados diretamente em arrays NumPy sem alocar DataFrames."""
        n = self.n_positions
        pu_all = np.zeros(n, dtype=np.float64)
        pv_all = np.zeros(n, dtype=np.float64)
        dv01_all = np.zeros(n, dtype=np.float64)
        if n == 0:
            return pu_all, pv_all, dv01_all

        shift = float(rate_shift)

        if self.fixed_income is not None and self.fi_indices is not None:
            pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_arrays(rate_shift=shift)
            idx = self.fi_indices
            pu_all[idx] = pu_fi
            pv_all[idx] = pv_fi
            dv01_all[idx] = dv01_fi

        if self.di1_soa is not None:
            d = self.di1_soa
            pus, dv01s = price_di1_batch(d["rates"] + shift, d["dus"], d["qty"])
            idx = d["indices"]
            pu_all[idx] = pus
            pv_all[idx] = pus * d["qty"]
            dv01_all[idx] = dv01s

        if self.sofr_soa is not None:
            s = self.sofr_soa
            df_end = s["df_end"]
            if shift != 0.0:
                df_end = s["df_start"] / np.maximum(
                    1e-12,
                    (s["df_start"] / np.maximum(1e-15, s["df_end"])) + shift * s["tau"],
                )
            _, prices_s, _, dv01_s = price_sofr_futures_batch(
                s["t1"],
                s["t2"],
                s["df_start"],
                df_end,
                s["accrued"],
                s["sigma_n"],
                s["is_sr1"],
                s["mult"],
                s["qty"],
                0.0,
                s["tau"],
            )
            idx = s["indices"]
            pu_all[idx] = prices_s
            pv_all[idx] = prices_s * s["mult"] * s["qty"]
            dv01_all[idx] = dv01_s

        self._fill_swaptions(shift, pu_all, pv_all, dv01_all)
        self._fill_capfloors(shift, pu_all, pv_all, dv01_all)

        if self.bsm_soa is not None:
            o = self.bsm_soa
            r_eff = o["r"] + shift if shift != 0.0 else o["r"]
            pb, _, _, _, _, rb = price_options_batch(
                o["is_call"], o["is_american"], o["S"], o["K"], r_eff, o["q"], o["T"], o["sigma"], o["crr_steps"]
            )
            idx = o["indices"]
            qty = o["qty"]
            pu_all[idx] = pb
            pv_all[idx] = pb * qty
            dv01_all[idx] = rb * qty * 1e-4

        if self.b76_soa is not None:
            b7 = self.b76_soa
            r_eff = b7["r"] + shift if shift != 0.0 else b7["r"]
            f_eff = b7["F"]
            if shift != 0.0 and np.any(b7["is_idi"]):
                f_eff = np.where(b7["is_idi"] != 0, b7["spot_idi"] * np.exp(r_eff * b7["T"]), f_eff)
            pb, _, _, _, _, rb = price_black76_batch(
                b7["is_call"], f_eff, b7["K"], r_eff, b7["T"], b7["sigma"], b7["scale"]
            )
            idx = b7["indices"]
            qty = b7["qty"]
            pu_all[idx] = pb
            pv_all[idx] = pb * qty
            dv01_all[idx] = rb * qty * 1e-4

        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            df_opt = price_options_portfolio([p for _, p in self.options_items], self.base_date)
            p_arr = df_opt["price"].to_numpy(dtype=np.float64)
            q_arr = df_opt["quantity"].to_numpy(dtype=np.float64)
            pu_all[opt_idx] = p_arr
            pv_all[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
            dv01_all[opt_idx] = df_opt["rho"].to_numpy(dtype=np.float64) * q_arr * 1e-4

        if self.ust_futures_items:
            for ix, pos in self.ust_futures_items:
                fut: USTreasuryFuture = pos["instrument"]
                qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
                repo_r = pos.get("repo_rate", 0.045)
                b_arg = pos.get("basket")
                mkt_p = pos.get("market_prices")
                deliv_dt = pos.get("delivery_date")
                px_f = pos.get("futures_price")
                if px_f is None:
                    px_f = fut.fair_price(
                        self.base_date,
                        repo_rate=repo_r,
                        basket=b_arg,
                        market_prices=mkt_p,
                        delivery_date=deliv_dt,
                    )
                ctd_info = fut.cheapest_to_deliver(
                    self.base_date,
                    float(px_f),
                    repo_rate=repo_r,
                    basket=b_arg,
                    market_prices=mkt_p,
                    delivery_date=deliv_dt,
                )
                pv_u = float(px_f) * (fut.contract_size / 100.0)
                pu_all[ix] = pv_u
                pv_all[ix] = pv_u * qty
                dv01_all[ix] = float(ctd_info["future_dv01"]) * qty

        for batch_fn, batch_items in self.custom_batches:
            b_idx = np.asarray([ix for ix, _ in batch_items], dtype=np.int32)
            b_pos = [p for _, p in batch_items]
            sig = inspect.signature(batch_fn)
            if "rate_shift" in sig.parameters:
                df_b = batch_fn(b_pos, self.base_date, rate_shift=shift)
            else:
                df_b = batch_fn(b_pos, self.base_date)
            pu_all[b_idx] = df_b["pu"].to_numpy(dtype=np.float64)
            pv_all[b_idx] = df_b["pv_total"].to_numpy(dtype=np.float64)
            if "dv01_total" in df_b.columns:
                dv01_all[b_idx] = df_b["dv01_total"].to_numpy(dtype=np.float64)

        if self.duck_items:
            for ix, pos in self.duck_items:
                row = _eval_duck_typed(pos, self.base_date, rate_shift=shift)
                pu_all[ix] = float(row["pu"])
                pv_all[ix] = float(row["pv_total"])
                dv01_all[ix] = float(row["dv01_total"])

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


def _eval_duck_typed(pos: Dict[str, Any], base_dt: datetime.date, rate_shift: float = 0.0) -> Dict[str, Any]:
    inst = pos["instrument"]
    qty = float(pos.get("quantity", pos.get("contracts", 1.0)))
    ticker = str(pos.get("ticker", getattr(inst, "ticker", inst.__class__.__name__)))
    cls_name = str(pos.get("classe", inst.__class__.__name__))

    if callable(pos.get("pricer")):
        res = pos["pricer"](inst, pos, base_dt)
        if isinstance(res, dict):
            pu = float(res.get("pu", res.get("price", res.get("present_value", 0.0))))
            dv01_u = float(res.get("dv01_total", float(res.get("dv01", 0.0)) * qty))
        else:
            pu = float(res)
            dv01_u = 0.0
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_u}

    extra_sh = {"rate_shift": rate_shift} if rate_shift != 0.0 else None
    if hasattr(inst, "portfolio_metrics"):
        rm = _call_user_method(inst.portfolio_metrics, base_dt, pos, extra_sh)
        pu = float(rm.get("pu", rm.get("price", rm.get("present_value", 0.0))))
        dv01_u = float(rm.get("dv01_total", float(rm.get("dv01", 0.0)) * qty))
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_u}

    if hasattr(inst, "risk_metrics"):
        rm = _call_user_method(inst.risk_metrics, base_dt, pos, extra_sh)
        pu = float(rm.get("pu", rm.get("price", rm.get("present_value", rm.get("dirty_price", rm.get("mtm", 0.0))))))
        dv01_val = float(rm.get("dv01", 0.0))
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_val * qty}

    if hasattr(inst, "present_value"):
        pu = float(_call_user_method(inst.present_value, base_dt, pos, extra_sh))
    elif hasattr(inst, "price"):
        pu = float(_call_user_method(inst.price, base_dt, pos, extra_sh))
    else:
        raise TypeError(
            f"Instrumento '{type(inst).__name__}' não possui adaptador registrado nem interface compatível "
            "(to_cashflows / to_csr_spec / risk_metrics / present_value / price)."
        )

    dv01_val = float(_call_user_method(inst.dv01, base_dt, pos)) if hasattr(inst, "dv01") else 0.0
    return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_val * qty}


def _resolve_swaption_vols(opt: Swaption, du_exp: int, t_exp: float, fwd_rate: float, pos: Dict[str, Any]) -> float:
    vol_src = pos["vol"]
    if hasattr(vol_src, "price_swaption") and hasattr(vol_src, "get_vol"):
        if pos.get("tenor_years") is not None:
            tenor_yrs = float(pos["tenor_years"])
        elif opt.swap_maturity_date is not None:
            tenor_yrs = max(0.05, float((opt.swap_maturity_date - opt.maturity_date).days) / 365.0)
        else:
            raise ValueError("Informe 'tenor_years' ou 'swap_maturity_date' ao usar SOFRSwaptionVolCube na Swaption.")
        return float(vol_src.get_vol(t_exp, tenor_yrs, strike=opt.strike, forward=fwd_rate))
    return float(opt._resolve_vol(vol_src, du_exp, fwd_rate))


def _resolve_caplet_vol(opt: CapFloor, du_fix: int, t_fix: float, fwd_i: float, vol_src: Any) -> float:
    if hasattr(vol_src, "effective_time") and hasattr(vol_src, "get_vol"):
        return float(vol_src.get_vol(t_fix, strike=opt.strike, forward=fwd_i))
    return float(opt._resolve_vol(vol_src, max(1, du_fix), fwd_i))


def _compute_tabular_times(
    df: pd.DataFrame,
    base_dt: datetime.date,
    calendar_name: str,
    day_count_col: Optional[pd.Series],
) -> np.ndarray:
    if "time" in df.columns:
        return pd.to_numeric(df["time"], errors="raise").to_numpy(dtype=np.float64)
    if "du" in df.columns:
        return pd.to_numeric(df["du"], errors="raise").to_numpy(dtype=np.float64)

    date_col = next(
        (c for c in ("maturity_date", "data_vencimento", "payment_date", "data_pagamento", "date") if c in df.columns),
        None,
    )
    if date_col is None:
        raise ValueError("Informe coluna 'du', 'time' ou 'maturity_date'/'payment_date' no DataFrame.")

    raw_vals = df[date_col]
    if pd.api.types.is_datetime64_any_dtype(raw_vals):
        ts = raw_vals.dt.date.tolist()
    else:
        parsed = pd.to_datetime(raw_vals, dayfirst=raw_vals.astype(str).str.contains("/").any())
        ts = parsed.dt.date.tolist()
    ords = np.fromiter((d.toordinal() for d in ts), dtype=np.int64, count=len(ts))

    if day_count_col is None:
        cal = get_calendar(calendar_name)
        return bizdays_batch(cal, base_dt, ords).astype(np.float64)

    dc_vals = day_count_col.astype(str).str.strip().str.upper().to_numpy()
    out = np.empty(len(ords), dtype=np.float64)
    is_bus = np.isin(dc_vals, ["BUS/252", "DU/252", "252", "252.0"])
    if np.any(is_bus):
        cal = get_calendar(calendar_name)
        out[is_bus] = bizdays_batch(cal, base_dt, ords[is_bus]).astype(np.float64)
    if np.any(~is_bus):
        out[~is_bus] = np.maximum(0, ords[~is_bus] - base_dt.toordinal()).astype(np.float64)
    return out


class PortfolioPricer:
    """
    Compilador e avaliador em lote de carteiras heterogêneas em `bz_pricing`, usando buffers
    CSR/SoA contíguos em Cython (`nogil`) para renda fixa, futuros e derivativos de taxa,
    com registro aberto de adaptadores, carga tabular direta e suporte a instrumentos do usuário.
    """

    _cashflow_adapters: Dict[type, Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = {
        GenericCashflowBond: _adapt_generic_bond,
        LTN: _adapt_ltn,
        NTNF: _adapt_ntnf,
        NTNB: _adapt_ntnb_ntnc,
        NTNC: _adapt_ntnb_ntnc,
        LFT: _adapt_vna_bullet,
        NTNBPrincipal: _adapt_vna_bullet,
        USTreasuryNoteBond: _adapt_ust_or_offshore,
        OffshoreBond: _adapt_ust_or_offshore,
        TIPS: _adapt_tips,
        USTreasuryBill: _adapt_tbill,
        Debenture: _adapt_debenture,
    }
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
        """
        Registra uma função ou decorador que converte um instrumento de renda fixa em `CashflowSpec`
        para compilação direta no motor CSR em Cython.
        """
        def _reg(fn: Callable[..., Any]):
            cls._cashflow_adapters[instrument_cls] = fn
            return fn

        if adapter is None:
            return _reg
        return _reg(adapter)

    @classmethod
    def unregister_cashflow_adapter(cls, instrument_cls: type) -> None:
        cls._cashflow_adapters.pop(instrument_cls, None)

    @classmethod
    def register_pricer(
        cls,
        instrument_cls: type,
        pricer: Optional[Callable[[List[Dict[str, Any]], datetime.date], pd.DataFrame]] = None,
    ):
        """
        Registra um avaliador vetorial em lote `(positions, base_date) -> DataFrame` para uma
        classe de ativo customizada.
        """
        def _reg(fn: Callable[..., pd.DataFrame]):
            cls._batch_pricers[instrument_cls] = fn
            return fn

        if pricer is None:
            return _reg
        return _reg(pricer)

    @classmethod
    def unregister_pricer(cls, instrument_cls: type) -> None:
        cls._batch_pricers.pop(instrument_cls, None)

    @classmethod
    def _to_cashflow_spec(cls, inst: Any, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
        if inst is None:
            return _coerce_cashflow_spec(pos, pos)
        adapter = cls._lookup_mro(cls._cashflow_adapters, type(inst))
        if adapter is not None:
            return _coerce_cashflow_spec(adapter(inst, pos, base_dt), pos)
        if hasattr(inst, "to_csr_spec"):
            return _coerce_cashflow_spec(_call_user_method(inst.to_csr_spec, base_dt, pos), pos)
        if hasattr(inst, "to_cashflows"):
            return _coerce_cashflow_spec(_call_user_method(inst.to_cashflows, base_dt, pos), pos)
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
        times_chunks: List[np.ndarray] = []
        cf_chunks: List[np.ndarray] = []
        rate_chunks: List[np.ndarray] = []
        bases: List[float] = []
        comps: List[int] = []
        freqs: List[int] = []
        df_trs: List[int] = []
        fl_trs: List[int] = []
        fl_is_trs: List[int] = []
        pv_trs: List[int] = []
        p_scales: List[float] = []
        fin_trs: List[int] = []
        qtys: List[float] = []
        tickers: List[str] = []
        classes: List[str] = []
        c_keys: List[str] = []

        for idx, pos in enumerate(positions):
            inst = pos.get("instrument")
            spec = cls._to_cashflow_spec(inst, pos, base_dt)
            qty = float(pos.get("quantity", 1.0))
            ticker = str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{idx}")))
            cls_name = str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow"))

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
            p_scales.append(spec.post_scale)
            fin_trs.append(spec.final_trunc)
            qtys.append(qty)
            tickers.append(ticker)
            classes.append(cls_name)
            c_keys.append(str(pos.get("curve_key", "default")))

        all_t = np.concatenate(times_chunks) if times_chunks else np.empty(0, dtype=np.float64)
        all_cf = np.concatenate(cf_chunks) if cf_chunks else np.empty(0, dtype=np.float64)
        all_r = np.concatenate(rate_chunks) if rate_chunks else np.empty(0, dtype=np.float64)

        return CompiledFixedIncomePortfolio(
            offsets=np.asarray(offsets, dtype=np.int32),
            times=all_t,
            cashflows=all_cf,
            rates=all_r,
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
            post_scales=np.asarray(p_scales, dtype=np.float64),
            final_truncs=np.asarray(fin_trs, dtype=np.int32),
            curve_keys=c_keys,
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
            return CompiledFixedIncomePortfolio(
                offsets=np.zeros(1, dtype=np.int32),
                times=np.empty(0, dtype=np.float64),
                cashflows=np.empty(0, dtype=np.float64),
                rates=np.empty(0, dtype=np.float64),
                day_count_bases=np.empty(0, dtype=np.float64),
                compoundings=np.empty(0, dtype=np.int32),
                freqs=np.empty(0, dtype=np.int32),
                df_truncs=np.empty(0, dtype=np.int32),
                flow_truncs=np.empty(0, dtype=np.int32),
                flow_is_truncs=np.empty(0, dtype=np.int32),
                pv_truncs=np.empty(0, dtype=np.int32),
                quantities=np.empty(0, dtype=np.float64),
                tickers=[],
                classes=[],
                curve_keys=[],
            )

        base_dt = _to_date(base_date)
        work_df = df.reset_index(drop=True)
        id_col = next((c for c in ("asset_id", "ticker", "id") if c in work_df.columns), None)
        cf_col = next((c for c in ("cashflow", "fluxo", "fluxo_nominal", "amount") if c in work_df.columns), None)
        dc_col = work_df["day_count"] if "day_count" in work_df.columns else None

        if cf_col is not None and id_col is not None:
            # Garante blocos contiguos por ativo preservando a ordem de primeira aparicao
            codes, uniques = pd.factorize(work_df[id_col], sort=False)
            if not np.all(codes[:-1] <= codes[1:]):
                order = np.argsort(codes, kind="mergesort")
                work_df = work_df.iloc[order].reset_index(drop=True)
                codes = codes[order]
                dc_col = work_df["day_count"] if "day_count" in work_df.columns else None

            times_all = _compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            cfs_all = pd.to_numeric(work_df[cf_col], errors="raise").to_numpy(dtype=np.float64)
            starts = np.flatnonzero(np.concatenate(([True], codes[1:] != codes[:-1])))
            offsets = np.append(starts, len(work_df)).astype(np.int32)
            head_df = work_df.iloc[starts].reset_index(drop=True)
            tickers = [str(u) for u in uniques]
        else:
            times_all = _compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            face_col = next((c for c in ("face_value", "nominal", "valor_nominal") if c in work_df.columns), None)
            if cf_col is not None:
                cfs_all = pd.to_numeric(work_df[cf_col], errors="raise").to_numpy(dtype=np.float64)
            elif face_col is not None:
                cfs_all = pd.to_numeric(work_df[face_col], errors="raise").to_numpy(dtype=np.float64)
            else:
                cfs_all = np.full(len(work_df), 1000.0, dtype=np.float64)
            offsets = np.arange(0, len(work_df) + 1, dtype=np.int32)
            head_df = work_df
            tickers = (
                head_df[id_col].astype(str).tolist()
                if id_col is not None
                else [f"ROW_{i}" for i in range(len(head_df))]
            )

        n_bonds = len(head_df)
        classes = head_df["classe"].astype(str).tolist() if "classe" in head_df.columns else ["TabularBond"] * n_bonds
        qtys = (
            pd.to_numeric(head_df["quantity"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
            if "quantity" in head_df.columns
            else np.ones(n_bonds, dtype=np.float64)
        )
        c_keys = (
            head_df["curve_key"].astype(str).tolist()
            if "curve_key" in head_df.columns
            else ["default"] * n_bonds
        )

        if "day_count" in head_df.columns:
            bases = np.array([resolve_day_count_basis(v) for v in head_df["day_count"]], dtype=np.float64)
        else:
            def_b = 360.0 if calendar_name.upper() in ("ACTUAL", "US") else 252.0
            bases = np.full(n_bonds, def_b, dtype=np.float64)

        if "compounding" in head_df.columns:
            comps = np.array([int(coerce_compounding(v)) for v in head_df["compounding"]], dtype=np.int32)
        else:
            comps = np.full(n_bonds, int(Compounding.EXPONENTIAL_B3), dtype=np.int32)

        freqs = (
            pd.to_numeric(head_df["freq"], errors="coerce").fillna(1).to_numpy(dtype=np.int32)
            if "freq" in head_df.columns
            else np.ones(n_bonds, dtype=np.int32)
        )

        is_b3 = (np.abs(bases - 252.0) < 1e-9) & (comps == int(Compounding.EXPONENTIAL_B3))
        if "truncate" in head_df.columns:
            tr_mask = head_df["truncate"].astype(bool).to_numpy()
        else:
            tr_mask = is_b3

        df_trs = np.where(tr_mask, 14, -1).astype(np.int32)
        if cf_col is None:
            fl_trs = np.full(n_bonds, -1, dtype=np.int32)
        else:
            fl_trs = np.where(tr_mask, 8, -1).astype(np.int32)
        fl_is_trs = np.ones(n_bonds, dtype=np.int32)
        pv_trs = np.where(tr_mask, 6, -1).astype(np.int32)

        # Resolve taxas em bloco sobre times_all
        rate_col = next((c for c in ("discount_rate", "rate", "ytm") if c in work_df.columns), None)
        rates_all = np.zeros(len(times_all), dtype=np.float64)
        filled = np.zeros(len(times_all), dtype=bool)
        if rate_col is not None:
            r_num = pd.to_numeric(work_df[rate_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_r = np.isfinite(r_num)
            rates_all[valid_r] = r_num[valid_r]
            filled = valid_r

        if np.any(~filled) and curves is not None:
            miss = ~filled
            if isinstance(curves, Curve):
                rates_all[miss] = _extract_curve_rates(times_all[miss], curves)
            elif isinstance(curves, (int, float)):
                rates_all[miss] = float(curves)
            elif isinstance(curves, dict):
                row_keys = np.repeat(np.asarray(c_keys, dtype=object), np.diff(offsets))
                for ck in np.unique(row_keys[miss]):
                    c_obj = curves.get(ck)
                    if c_obj is None:
                        raise KeyError(f"Curva '{ck}' ausente no dicionário `curves`.")
                    sub_m = miss & (row_keys == ck)
                    rates_all[sub_m] = _extract_curve_rates(times_all[sub_m], c_obj)
            else:
                raise TypeError(f"Tipo inválido para `curves`: {type(curves)}")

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
            flow_is_truncs=fl_is_trs,
            pv_truncs=pv_trs,
            quantities=qtys,
            tickers=tickers,
            classes=classes,
            curve_keys=c_keys,
        )

    @staticmethod
    def _compile_swaptions(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
        buckets: Dict[str, Dict[str, List[Any]]] = {}
        for ix, pos in items:
            opt: Swaption = pos["instrument"]
            mdl = str(pos.get("model", "black76")).strip().lower()
            if mdl not in ("bachelier", "black76"):
                raise ValueError(f"Modelo inválido para Swaption: {mdl}. Use 'black76' ou 'bachelier'.")
            du_exp, t_exp, fwd_r, ann_eff = opt._resolve_swap_params(
                base_dt,
                pos["pre_rate_or_curve"],
                forward_swap_rate=pos.get("forward_swap_rate"),
                annuity=pos.get("annuity"),
            )
            vol_v = _resolve_swaption_vols(opt, du_exp, t_exp, fwd_r, pos)
            b = buckets.setdefault(mdl, {
                "indices": [], "is_call": [], "F": [], "K": [], "T": [], "vol": [], "scale": [], "qty": [],
            })
            b["indices"].append(ix)
            b["is_call"].append(1 if opt.option_type == "CALL" else 0)
            b["F"].append(float(fwd_r))
            b["K"].append(float(opt.strike))
            b["T"].append(float(t_exp))
            b["vol"].append(float(vol_v))
            b["scale"].append(float(opt.notional) * float(ann_eff))
            b["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))

        compiled: Dict[str, Any] = {}
        for mdl, b in buckets.items():
            n = len(b["indices"])
            compiled[mdl] = {
                "indices": np.asarray(b["indices"], dtype=np.int32),
                "is_call": np.asarray(b["is_call"], dtype=np.int32),
                "F": np.asarray(b["F"], dtype=np.float64),
                "K": np.asarray(b["K"], dtype=np.float64),
                "df": np.ones(n, dtype=np.float64),
                "zeros": np.zeros(n, dtype=np.float64),
                "T": np.asarray(b["T"], dtype=np.float64),
                "vol": np.asarray(b["vol"], dtype=np.float64),
                "scale": np.asarray(b["scale"], dtype=np.float64),
                "qty": np.asarray(b["qty"], dtype=np.float64),
            }
        return compiled

    @staticmethod
    def _compile_capfloors(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
        buckets: Dict[str, Dict[str, Any]] = {}
        for ix, pos in items:
            opt: CapFloor = pos["instrument"]
            mdl = str(pos.get("model", "black76")).strip().lower()
            if mdl not in ("bachelier", "black76"):
                raise ValueError(f"Modelo inválido para CapFloor: {mdl}. Use 'black76' ou 'bachelier'.")
            pre_src = pos["pre_rate_or_curve"]
            vol_src = pos["vol"]
            fwd_ov = pos.get("forward_rates")
            is_bus252 = opt.day_count == "BUS/252"
            use_b3 = is_bus252 and opt.rate_compounding == "auto" and not opt._is_non_b3_curve(pre_src)

            b = buckets.setdefault(mdl, {
                "indices": [], "qty": [], "offsets": [0],
                "is_call": [], "F": [], "K": [], "df_pay": [], "t_fix": [], "vol": [], "scale": [],
            })
            b["indices"].append(ix)
            b["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))

            n_cpls = 0
            for c_idx, (f_dt, p_dt) in enumerate(zip(opt.fixing_dates, opt.payment_dates)):
                if p_dt <= base_dt:
                    continue
                du_fix = max(0, int(opt.calendar.bizdays(base_dt, f_dt)))
                du_pay = max(du_fix + 1, int(opt.calendar.bizdays(base_dt, p_dt)))
                if is_bus252:
                    t_fix = du_fix / 252.0
                    tau = (du_pay - du_fix) / 252.0
                else:
                    t_fix = _year_fraction_bond(base_dt, f_dt, opt.day_count, freq=1)
                    tau = _year_fraction_bond(f_dt, p_dt, opt.day_count, freq=1)

                if use_b3:
                    r_fix = opt._get_rate_for_du(pre_src, max(1, du_fix))
                    df_fix = (1.0 + r_fix) ** (-du_fix / 252.0) if du_fix > 0 else 1.0
                    r_pay = opt._get_rate_for_du(pre_src, du_pay)
                    df_pay = (1.0 + r_pay) ** (-du_pay / 252.0)
                else:
                    _, df_fix = _resolve_discount_factor(
                        pre_src, base_dt, f_dt, opt.calendar, opt.day_count, opt.rate_compounding
                    )
                    _, df_pay = _resolve_discount_factor(
                        pre_src, base_dt, p_dt, opt.calendar, opt.day_count, opt.rate_compounding
                    )

                fwd_i = float(fwd_ov[c_idx]) if fwd_ov is not None else (((df_fix / df_pay) - 1.0) / max(1e-12, tau))
                vol_i = _resolve_caplet_vol(opt, du_fix, t_fix, fwd_i, vol_src)
                b["is_call"].append(1 if opt.option_type == "CALL" else 0)
                b["F"].append(float(fwd_i))
                b["K"].append(float(opt.strike))
                b["df_pay"].append(float(df_pay))
                b["t_fix"].append(float(t_fix))
                b["vol"].append(float(vol_i))
                b["scale"].append(float(opt.notional) * float(tau))
                n_cpls += 1

            if n_cpls == 0:
                b["is_call"].append(1)
                b["F"].append(0.0)
                b["K"].append(float(opt.strike))
                b["df_pay"].append(0.0)
                b["t_fix"].append(0.0)
                b["vol"].append(0.0)
                b["scale"].append(0.0)
                n_cpls = 1

            b["offsets"].append(b["offsets"][-1] + n_cpls)

        compiled: Dict[str, Any] = {}
        for mdl, b in buckets.items():
            m = len(b["F"])
            compiled[mdl] = {
                "indices": np.asarray(b["indices"], dtype=np.int32),
                "qty": np.asarray(b["qty"], dtype=np.float64),
                "offsets": np.asarray(b["offsets"], dtype=np.int32),
                "is_call": np.asarray(b["is_call"], dtype=np.int32),
                "F": np.asarray(b["F"], dtype=np.float64),
                "K": np.asarray(b["K"], dtype=np.float64),
                "df_pay": np.asarray(b["df_pay"], dtype=np.float64),
                "zeros": np.zeros(m, dtype=np.float64),
                "t_fix": np.asarray(b["t_fix"], dtype=np.float64),
                "vol": np.asarray(b["vol"], dtype=np.float64),
                "scale": np.asarray(b["scale"], dtype=np.float64),
            }
        return compiled

    @staticmethod
    def _compile_vanilla_options(
        bsm_items: List[Tuple[int, Dict[str, Any]]],
        b76_items: List[Tuple[int, Dict[str, Any]]],
        base_dt: datetime.date,
        crr_steps: int = 200,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        bsm_soa = None
        if bsm_items:
            idx_l, ic_l, ia_l, s_l, k_l, r_l, q_l, t_l, sg_l, qty_l = [], [], [], [], [], [], [], [], [], []
            for ix, p in bsm_items:
                opt = p["instrument"]
                if isinstance(opt, FXOption):
                    spot_ptax = float(p["spot_ptax"])
                    _, _, t_n, r_c, q_c, sig_eff = opt._resolve_fx_params(
                        base_dt,
                        p["pre_rate_or_curve"],
                        p["cupom_limpo_or_curve"],
                        p["vol"],
                        fixing_vol_adjust=bool(p.get("fixing_vol_adjust", False)),
                        spot_ptax=spot_ptax,
                    )
                    is_am = 0
                    S_val = spot_ptax
                else:
                    du_n = opt.du(base_dt)
                    dc_n = opt.dc(base_dt)
                    t_n = du_n / 252.0
                    r_c = opt._resolve_cont_rate(p["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
                    q_c = opt._resolve_cont_rate(p.get("carry_or_div_yield", 0.0), du_n, dc_n, default_conv="exp_252")
                    S_val = float(p["spot"])
                    fwd_est = S_val * math.exp((r_c - q_c) * t_n)
                    sig_eff = opt._resolve_vol(p["vol"], du_n, fwd_est)
                    is_am = 1 if opt.exercise == "AMERICAN" else 0

                idx_l.append(ix)
                ic_l.append(1 if opt.option_type == "CALL" else 0)
                ia_l.append(is_am)
                s_l.append(S_val)
                k_l.append(float(opt.strike))
                r_l.append(float(r_c))
                q_l.append(float(q_c))
                t_l.append(float(t_n))
                sg_l.append(float(sig_eff))
                qty_l.append(float(p.get("quantity", 1.0)) * float(opt.multiplier))

            bsm_soa = {
                "indices": np.asarray(idx_l, dtype=np.int32),
                "is_call": np.asarray(ic_l, dtype=np.int32),
                "is_american": np.asarray(ia_l, dtype=np.int32),
                "S": np.asarray(s_l, dtype=np.float64),
                "K": np.asarray(k_l, dtype=np.float64),
                "r": np.asarray(r_l, dtype=np.float64),
                "q": np.asarray(q_l, dtype=np.float64),
                "T": np.asarray(t_l, dtype=np.float64),
                "sigma": np.asarray(sg_l, dtype=np.float64),
                "qty": np.asarray(qty_l, dtype=np.float64),
                "crr_steps": int(crr_steps),
            }

        b76_soa = None
        if b76_items:
            idx_l, ic_l, f_l, k_l, r_l, t_l, sg_l, sc_l, qty_l, idi_f_l, idi_s_l = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            for ix, p in b76_items:
                opt = p["instrument"]
                if isinstance(opt, IDIOption):
                    du_n = opt.du(base_dt)
                    dc_n = opt.dc(base_dt)
                    t_n = du_n / 252.0
                    r_c = opt._resolve_cont_rate(p["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
                    spot_idi = float(p["idi_spot"])
                    fwd = spot_idi * math.exp(r_c * t_n)
                    sig = opt._resolve_vol(p["vol"], du_n, fwd)
                    k_val = float(opt.strike)
                    sc_val = 1.0
                    is_idi = 1
                else:
                    t_n, fwd, k_val, sc_val = opt._resolve_di1_params(base_dt, p["pu_c"], p["pu_l"])
                    du_n = opt.du(base_dt)
                    r_c = 0.0
                    sig = opt._resolve_vol(p["vol"], du_n, fwd)
                    spot_idi = 0.0
                    is_idi = 0

                idx_l.append(ix)
                ic_l.append(1 if opt.option_type == "CALL" else 0)
                f_l.append(float(fwd))
                k_l.append(float(k_val))
                r_l.append(float(r_c))
                t_l.append(float(t_n))
                sg_l.append(float(sig))
                sc_l.append(float(sc_val))
                qty_l.append(float(p.get("quantity", 1.0)) * float(opt.multiplier))
                idi_f_l.append(is_idi)
                idi_s_l.append(spot_idi)

            b76_soa = {
                "indices": np.asarray(idx_l, dtype=np.int32),
                "is_call": np.asarray(ic_l, dtype=np.int32),
                "F": np.asarray(f_l, dtype=np.float64),
                "K": np.asarray(k_l, dtype=np.float64),
                "r": np.asarray(r_l, dtype=np.float64),
                "T": np.asarray(t_l, dtype=np.float64),
                "sigma": np.asarray(sg_l, dtype=np.float64),
                "scale": np.asarray(sc_l, dtype=np.float64),
                "qty": np.asarray(qty_l, dtype=np.float64),
                "is_idi": np.asarray(idi_f_l, dtype=np.int32),
                "spot_idi": np.asarray(idi_s_l, dtype=np.float64),
            }

        return bsm_soa, b76_soa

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

        fi_positions: List[Dict[str, Any]] = []
        fi_indices: List[int] = []
        di1_items: List[Tuple[int, Dict[str, Any]]] = []
        sofr_items: List[Tuple[int, Dict[str, Any]]] = []
        swaption_items: List[Tuple[int, Dict[str, Any]]] = []
        capfloor_items: List[Tuple[int, Dict[str, Any]]] = []
        bsm_items: List[Tuple[int, Dict[str, Any]]] = []
        b76_items: List[Tuple[int, Dict[str, Any]]] = []
        exotic_option_items: List[Tuple[int, Dict[str, Any]]] = []
        ust_fut_items: List[Tuple[int, Dict[str, Any]]] = []
        batch_groups: Dict[Callable[..., pd.DataFrame], List[Tuple[int, Dict[str, Any]]]] = {}
        duck_items: List[Tuple[int, Dict[str, Any]]] = []

        tickers_all: List[str] = []
        classes_all: List[str] = []
        qtys_all: List[float] = []

        for ix, pos in enumerate(positions):
            inst = pos.get("instrument")
            qty_raw = float(pos.get("contracts", pos.get("quantity", 1.0)))
            if hasattr(inst, "multiplier") and hasattr(inst, "option_type") and not isinstance(inst, (Swaption, CapFloor)):
                qty_raw = float(pos.get("quantity", 1.0)) * float(inst.multiplier)
            elif isinstance(inst, (Swaption, CapFloor)):
                qty_raw = float(pos.get("quantity", 1.0)) * float(inst.multiplier)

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
                has_divs = bool(
                    inst.discrete_dividends
                    or inst.prop_dividends
                    or pos.get("discrete_dividends")
                    or pos.get("prop_dividends")
                )
                if has_divs:
                    exotic_option_items.append((ix, pos))
                else:
                    bsm_items.append((ix, pos))
            elif isinstance(inst, (IDIOption, DI1Option)):
                b76_items.append((ix, pos))
            elif hasattr(inst, "option_type"):
                exotic_option_items.append((ix, pos))
            else:
                duck_items.append((ix, pos))

        compiled_fi = cls.compile_fixed_income(fi_positions, base_dt) if fi_positions else None
        fi_idx_arr = np.asarray(fi_indices, dtype=np.int32) if fi_indices else None

        di1_soa = None
        if di1_items:
            dus_l, r_l, qty_l, ix_l = [], [], [], []
            for ix, p in di1_items:
                f_di: DI1Future = p["instrument"]
                du_v = int(f_di._du(base_dt))
                r_src = p["rate_or_curve"]
                r_v = float(r_src.get_rate(du_v)) if isinstance(r_src, Curve) else float(r_src)
                dus_l.append(du_v)
                r_l.append(r_v)
                qty_l.append(float(p.get("contracts", p.get("quantity", 1.0))))
                ix_l.append(ix)
            di1_soa = {
                "indices": np.asarray(ix_l, dtype=np.int32),
                "dus": np.asarray(dus_l, dtype=np.int32),
                "rates": np.asarray(r_l, dtype=np.float64),
                "qty": np.asarray(qty_l, dtype=np.float64),
            }

        sofr_soa = None
        if sofr_items:
            t1_l, t2_l, dfs_l, dfe_l, tau_l, acc_l, sig_l, sr1_l, mult_l, qty_l, ix_l = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            for ix, p in sofr_items:
                f_sofr: SOFRFuture = p["instrument"]
                crv = p.get("sofr_curve", p.get("discount_rate", 0.0))
                t1 = max(0.0, (f_sofr.start_date - base_dt).days / 365.0)
                t2 = max(t1, (f_sofr.end_date - base_dt).days / 365.0)
                tau_f = max(1e-12, float((f_sofr.end_date - f_sofr.start_date).days) / 360.0)
                _, df_e = _resolve_discount_factor(
                    crv, base_dt, f_sofr.end_date, f_sofr.calendar, "ACT/360", f_sofr.rate_compounding
                )
                if base_dt < f_sofr.start_date:
                    _, df_s = _resolve_discount_factor(
                        crv, base_dt, f_sofr.start_date, f_sofr.calendar, "ACT/360", f_sofr.rate_compounding
                    )
                else:
                    df_s = 1.0
                t1_l.append(t1)
                t2_l.append(t2)
                dfs_l.append(df_s)
                dfe_l.append(df_e)
                tau_l.append(tau_f)
                acc_l.append(float(p.get("accrued_factor", 1.0)))
                sig_l.append(float(p.get("sigma_n", 0.0)))
                sr1_l.append(1 if f_sofr.contract_type == "SR1" else 0)
                mult_l.append(float(f_sofr.MULTIPLIER))
                qty_l.append(float(p.get("contracts", p.get("quantity", 1.0))))
                ix_l.append(ix)
            sofr_soa = {
                "indices": np.asarray(ix_l, dtype=np.int32),
                "t1": np.asarray(t1_l, dtype=np.float64),
                "t2": np.asarray(t2_l, dtype=np.float64),
                "df_start": np.asarray(dfs_l, dtype=np.float64),
                "df_end": np.asarray(dfe_l, dtype=np.float64),
                "tau": np.asarray(tau_l, dtype=np.float64),
                "accrued": np.asarray(acc_l, dtype=np.float64),
                "sigma_n": np.asarray(sig_l, dtype=np.float64),
                "is_sr1": np.asarray(sr1_l, dtype=np.int32),
                "mult": np.asarray(mult_l, dtype=np.float64),
                "qty": np.asarray(qty_l, dtype=np.float64),
            }

        swaption_soa = cls._compile_swaptions(swaption_items, base_dt) if swaption_items else None
        capfloor_soa = cls._compile_capfloors(capfloor_items, base_dt) if capfloor_items else None
        bsm_soa, b76_soa = cls._compile_vanilla_options(bsm_items, b76_items, base_dt, crr_steps=crr_steps)
        custom_batches = list(batch_groups.items())

        return CompiledPortfolio(
            base_date=base_dt,
            n_positions=len(positions),
            tickers=tickers_all,
            classes=classes_all,
            quantities=np.asarray(qtys_all, dtype=np.float64),
            fixed_income=compiled_fi,
            fi_indices=fi_idx_arr,
            di1_soa=di1_soa,
            sofr_soa=sofr_soa,
            swaption_soa=swaption_soa,
            capfloor_soa=capfloor_soa,
            bsm_soa=bsm_soa,
            b76_soa=b76_soa,
            options_items=exotic_option_items,
            ust_futures_items=ust_fut_items,
            custom_batches=custom_batches,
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
