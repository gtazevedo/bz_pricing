import datetime
from functools import lru_cache
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from bz_pricing.core.bonds import GenericCashflowBond
from bz_pricing.core.cache import cached_curve_rates
from bz_pricing.core.calendars import bizdays_batch
from bz_pricing.core.curves import Curve, FlatCurve
from bz_pricing.core.discount import Compounding, coerce_compounding, resolve_day_count_basis
from bz_pricing.instruments.credit import Debenture
from bz_pricing.instruments.offshore_bonds import (
    OffshoreBond,
    TIPS,
    USTreasuryBill,
    USTreasuryNoteBond,
    _curve_zero_rate_and_df,
)
from bz_pricing.instruments.tpf import LFT, LTN, NTNB, NTNBPrincipal, NTNC, NTNF


@dataclass
class CashflowSpec:
    """
    Especificação canônica em arrays contíguos para compilação de fluxos no motor CSR.
    Permite integrar qualquer título customizado às rotinas `nogil` sem objetos Python.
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


def rate_source(pos: Dict[str, Any]) -> Any:
    """Extrai a fonte de taxa ou curva a partir das chaves aceitas na posição."""
    for key in ("discount_rate", "discount_rate_or_curve", "curve", "ytm"):
        if key in pos and pos[key] is not None:
            return pos[key]
    return 0.0


def extract_curve_rates(
    times: np.ndarray,
    curve_or_rate: Union[float, Curve],
    use_cache: Optional[bool] = None,
) -> np.ndarray:
    """Avalia taxas para um vetor de prazos via `Curve.get_rates` com cache opcional limitado em memória."""
    n = len(times)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if isinstance(curve_or_rate, Curve):
        return cached_curve_rates(curve_or_rate, np.ascontiguousarray(times, dtype=np.float64), use_cache=use_cache)
    return np.full(n, float(curve_or_rate), dtype=np.float64)


def coerce_cashflow_spec(raw: Union[CashflowSpec, Dict[str, Any]], pos: Dict[str, Any]) -> CashflowSpec:
    """Normaliza um `CashflowSpec` ou dicionário do usuário para buffers contíguos validados."""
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
        r_arr = np.full(len(t_arr), float(r_raw), dtype=np.float64) if np.ndim(r_raw) == 0 else np.ascontiguousarray(r_raw, dtype=np.float64).ravel()
    else:
        r_src = raw.get("discount_rate", raw.get("curve", rate_source(pos)))
        r_arr = extract_curve_rates(t_arr, r_src)

    is_b3 = abs(basis - 252.0) < 1e-9 and comp == int(Compounding.EXPONENTIAL_B3)
    trunc_opt = raw.get("truncate")
    use_trunc = (trunc_opt is True) or (trunc_opt is None and is_b3)
    def_df, def_fl, def_pv = (14, 8, 6) if use_trunc else (-1, -1, -1)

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


@lru_cache(maxsize=512)
def _inspect_method_spec(fn: Any) -> tuple:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pos_names = tuple(
        name for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
    )
    param_kinds = tuple((name, p.kind) for name, p in params.items())
    first_is_base = bool(pos_names and any(tok in pos_names[0] for tok in ("base", "date", "dt")))
    return pos_names, param_kinds, accepts_var_kw, first_is_base


def call_user_method(
    fn: Callable[..., Any],
    base_dt: datetime.date,
    pos: Dict[str, Any],
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Invoca métodos de instrumentos customizados mapeando argumentos da posição por assinatura."""
    fn_key = fn.__func__ if hasattr(fn, "__func__") else fn
    try:
        pos_names, param_kinds, accepts_var_kw, first_is_base = _inspect_method_spec(fn_key)
    except TypeError:
        pos_names, param_kinds, accepts_var_kw, first_is_base = _inspect_method_spec.__wrapped__(fn)

    meta_keys = {"instrument", "ticker", "classe", "quantity", "contracts", "pricer", "orig_idx", "curve_key"}
    cand = {k: v for k, v in pos.items() if k not in meta_keys}
    if extra_kwargs:
        cand.update(extra_kwargs)

    if "discount_rate" in pos:
        for alias in ("discount_rate_or_curve", "rate_or_curve", "pre_rate_or_curve"):
            cand.setdefault(alias, pos["discount_rate"])

    args = []
    used_first = False
    if first_is_base:
        args.append(base_dt)
        used_first = True

    kwargs: Dict[str, Any] = {}
    first_name = pos_names[0] if used_first else None
    for name, kind in param_kinds:
        if used_first and name == first_name:
            continue
        if kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in cand:
            kwargs[name] = cand[name]
        elif name in ("pos", "position"):
            kwargs[name] = pos
        elif name in ("base_date", "dt"):
            kwargs[name] = base_dt

    if accepts_var_kw:
        for key, val in cand.items():
            if key not in kwargs and key != first_name:
                kwargs[key] = val

    return fn(*args, **kwargs)


def eval_duck_typed(pos: Dict[str, Any], base_dt: datetime.date, rate_shift: float = 0.0) -> Dict[str, Any]:
    """Avalia instrumentos customizados sem adaptador via pricer ad-hoc ou duck-typing."""
    inst = pos["instrument"]
    qty = float(pos.get("quantity", pos.get("contracts", 1.0)))
    ticker = str(pos.get("ticker", getattr(inst, "ticker", inst.__class__.__name__)))
    cls_name = str(pos.get("classe", inst.__class__.__name__))

    if callable(pos.get("pricer")):
        res = pos["pricer"](inst, pos, base_dt)
        if isinstance(res, dict):
            pu = float(res.get("pu", res.get("price", res.get("present_value", 0.0))))
            dv01_tot = float(res.get("dv01_total", float(res.get("dv01", 0.0)) * qty))
        else:
            pu = float(res)
            dv01_tot = 0.0
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_tot}

    extra_shift = {"rate_shift": rate_shift} if rate_shift != 0.0 else None
    if hasattr(inst, "portfolio_metrics"):
        rm = call_user_method(inst.portfolio_metrics, base_dt, pos, extra_shift)
        pu = float(rm.get("pu", rm.get("price", rm.get("present_value", 0.0))))
        dv01_tot = float(rm.get("dv01_total", float(rm.get("dv01", 0.0)) * qty))
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_tot}

    if hasattr(inst, "risk_metrics"):
        rm = call_user_method(inst.risk_metrics, base_dt, pos, extra_shift)
        pu = float(rm.get("pu", rm.get("price", rm.get("present_value", rm.get("dirty_price", rm.get("mtm", 0.0))))))
        dv01_val = float(rm.get("dv01", 0.0))
        return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_val * qty}

    if hasattr(inst, "present_value"):
        pu = float(call_user_method(inst.present_value, base_dt, pos, extra_shift))
    elif hasattr(inst, "price"):
        pu = float(call_user_method(inst.price, base_dt, pos, extra_shift))
    else:
        raise TypeError(
            f"Instrumento '{type(inst).__name__}' não possui adaptador registrado nem interface compatível "
            "(to_cashflows / to_csr_spec / risk_metrics / present_value / price)."
        )

    dv01_val = float(call_user_method(inst.dv01, base_dt, pos)) if hasattr(inst, "dv01") else 0.0
    return {"ticker": ticker, "classe": cls_name, "quantity": qty, "pu": pu, "pv_total": pu * qty, "dv01_total": dv01_val * qty}


def adapt_generic_bond(inst: GenericCashflowBond, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    rate_src = rate_source(pos)
    if "times" in pos and "cashflows" in pos:
        t_arr = np.asarray(pos["times"], dtype=np.float64)
        cf_arr = np.asarray(pos["cashflows"], dtype=np.float64)
        r_arr = extract_curve_rates(t_arr, rate_src)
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


def adapt_ltn(inst: LTN, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    du = float(inst.calendar.bizdays(base_dt, inst.maturity_date))
    t_arr = np.array([du], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([inst.face_value], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    return CashflowSpec(times=t_arr, cashflows=cf_arr, rates=extract_curve_rates(t_arr, rate_source(pos)), flow_trunc=-1)


def adapt_ntnf(inst: NTNF, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    cpn_dts = inst.get_coupon_dates(base_dt)
    t_arr = bizdays_batch(inst.calendar, base_dt, cpn_dts).astype(np.float64)
    cpn_amt = round((1000.0 * ((1.0 + inst.coupon_rate) ** 0.5 - 1.0)) * 1e5) / 1e5
    cf_arr = np.full(len(t_arr), cpn_amt, dtype=np.float64)
    if len(cf_arr) > 0:
        cf_arr[-1] += 1000.0
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=extract_curve_rates(t_arr, rate_source(pos)),
        flow_trunc=9,
        flow_is_trunc=0,
        pv_trunc=6,
    )


def _resolve_vna_from_pos(inst: Any, pos: Dict[str, Any], base_dt: datetime.date) -> float:
    if pos.get("vna") is not None:
        return float(pos["vna"])
    return float(inst.calculate_vna(base_dt, allow_download=bool(pos.get("allow_download", True))))


def adapt_ntnb_ntnc(inst: Union[NTNB, NTNC], pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    vna_val = _resolve_vna_from_pos(inst, pos, base_dt)
    cpn_dts = inst.get_coupon_dates(base_dt)
    t_arr = bizdays_batch(inst.calendar, base_dt, cpn_dts).astype(np.float64)
    cpn_fac = round((((1.0 + inst.coupon_rate) ** 0.5) - 1.0) * 100.0 * 1e6) / 1e6
    cf_arr = np.full(len(t_arr), cpn_fac, dtype=np.float64)
    if len(cf_arr) > 0:
        cf_arr[-1] += 100.0
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=extract_curve_rates(t_arr, rate_source(pos)),
        flow_trunc=10,
        flow_is_trunc=0,
        pv_trunc=4,
        post_scale=vna_val / 100.0,
        final_trunc=6,
    )


def adapt_vna_bullet(inst: Union[LFT, NTNBPrincipal], pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    vna_val = _resolve_vna_from_pos(inst, pos, base_dt)
    du = float(inst.calendar.bizdays(base_dt, inst.maturity_date))
    t_arr = np.array([du], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([100.0], dtype=np.float64) if du > 0.0 else np.empty(0, dtype=np.float64)
    return CashflowSpec(
        times=t_arr,
        cashflows=cf_arr,
        rates=extract_curve_rates(t_arr, rate_source(pos)),
        flow_trunc=-1,
        pv_trunc=4,
        post_scale=vna_val / 100.0,
        final_trunc=6,
    )


def adapt_ust_or_offshore(inst: USTreasuryNoteBond, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    rate_src = rate_source(pos)
    if isinstance(rate_src, Curve):
        comp = int(Compounding.CONTINUOUS)
        freq = 1
        evaluated = inst._evaluate_cashflow_arrays(base_dt, rate_src)
        if evaluated is None:
            t_arr = np.empty(0, dtype=np.float64)
            cf_arr = np.empty(0, dtype=np.float64)
            r_arr = np.empty(0, dtype=np.float64)
        else:
            _, _, t_arr, cf_arr, _, df_arr, _ = evaluated
            r_arr = np.ascontiguousarray(
                -np.log(np.maximum(1e-15, df_arr)) / np.maximum(1e-12, t_arr),
                dtype=np.float64,
            )
    else:
        _, taus, amts = inst._cashflow_times_and_amounts(base_dt)
        t_arr = np.asarray(taus, dtype=np.float64)
        cf_arr = np.asarray(amts, dtype=np.float64)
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


def adapt_tips(inst: TIPS, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    spec = adapt_ust_or_offshore(inst, pos, base_dt)
    spec.post_scale = inst._resolve_ir(
        base_dt,
        index_ratio=pos.get("index_ratio"),
        ref_cpi=pos.get("ref_cpi"),
        cpi_history=pos.get("cpi_history"),
    )
    return spec


def adapt_tbill(inst: USTreasuryBill, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
    dc_val = float(inst.dc(base_dt))
    t_arr = np.array([dc_val], dtype=np.float64) if dc_val > 0.0 else np.empty(0, dtype=np.float64)
    cf_arr = np.array([inst.face_value], dtype=np.float64) if dc_val > 0.0 else np.empty(0, dtype=np.float64)
    rate_src = rate_source(pos)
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


def adapt_debenture(inst: Debenture, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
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
        discount_rate_or_curve=rate_source(pos),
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
        times=res["du_arr"].astype(np.float64),
        cashflows=np.ascontiguousarray(res["fluxo_arr"], dtype=np.float64),
        rates=np.ascontiguousarray(res["taxa_desc_arr"], dtype=np.float64),
        day_count_basis=252.0,
        compounding=int(Compounding.EXPONENTIAL_B3),
        freq=1,
        df_trunc=14,
        flow_trunc=-1,
        flow_is_trunc=1,
        pv_trunc=pv_tr,
    )


BUILTIN_CASHFLOW_ADAPTERS: Dict[type, Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = {
    GenericCashflowBond: adapt_generic_bond,
    LTN: adapt_ltn,
    NTNF: adapt_ntnf,
    NTNB: adapt_ntnb_ntnc,
    NTNC: adapt_ntnb_ntnc,
    LFT: adapt_vna_bullet,
    NTNBPrincipal: adapt_vna_bullet,
    USTreasuryNoteBond: adapt_ust_or_offshore,
    OffshoreBond: adapt_ust_or_offshore,
    TIPS: adapt_tips,
    USTreasuryBill: adapt_tbill,
    Debenture: adapt_debenture,
}
