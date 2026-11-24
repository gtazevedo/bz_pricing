import datetime
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bz_pricing.core.calendars import bizdays_batch, get_calendar
from bz_pricing.core.curves import Curve
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture
from bz_pricing.instruments.offshore_bonds import _resolve_discount_factor, _year_fraction_bond
from bz_pricing.instruments.options import (
    CapFloor,
    DI1Option,
    FXOption,
    IDIOption,
    Swaption,
)

# Offset entre epoch UNIX (1970-01-01) e datetime.date.toordinal()
_UNIX_EPOCH_ORDINAL = 719163


def _dates_series_to_ordinals(raw_vals: pd.Series) -> np.ndarray:
    """Converte coluna de datas em ordinais `int64` sem materializar `datetime.date` por linha."""
    if pd.api.types.is_datetime64_any_dtype(raw_vals):
        return raw_vals.to_numpy(dtype="datetime64[D]").astype(np.int64) + _UNIX_EPOCH_ORDINAL

    first = raw_vals.iloc[0] if len(raw_vals) > 0 else None
    if isinstance(first, datetime.date) and not isinstance(first, datetime.datetime):
        return np.fromiter((d.toordinal() for d in raw_vals.tolist()), dtype=np.int64, count=len(raw_vals))

    has_slash = raw_vals.astype(str).str.contains("/", regex=False).any()
    parsed = pd.to_datetime(raw_vals, dayfirst=bool(has_slash))
    return parsed.to_numpy(dtype="datetime64[D]").astype(np.int64) + _UNIX_EPOCH_ORDINAL


def compute_tabular_times(
    df: pd.DataFrame,
    base_dt: datetime.date,
    calendar_name: str,
    day_count_col: Optional[pd.Series],
) -> np.ndarray:
    """Resolve prazos (`du` ou `dc`) diretamente em lote sobre o `DataFrame` de entrada."""
    if "time" in df.columns:
        return pd.to_numeric(df["time"], errors="raise").to_numpy(dtype=np.float64)
    if "du" in df.columns:
        return pd.to_numeric(df["du"], errors="raise").to_numpy(dtype=np.float64)

    date_col = next(
        (col for col in ("maturity_date", "data_vencimento", "payment_date", "data_pagamento", "date") if col in df.columns),
        None,
    )
    if date_col is None:
        raise ValueError("Informe coluna 'du', 'time' ou 'maturity_date'/'payment_date' no DataFrame.")

    ords = _dates_series_to_ordinals(df[date_col])
    if day_count_col is None:
        return bizdays_batch(get_calendar(calendar_name), base_dt, ords).astype(np.float64)

    dc_vals = day_count_col.astype(str).str.strip().str.upper().to_numpy()
    out = np.empty(len(ords), dtype=np.float64)
    is_bus = np.isin(dc_vals, ["BUS/252", "DU/252", "252", "252.0"])
    if np.any(is_bus):
        out[is_bus] = bizdays_batch(get_calendar(calendar_name), base_dt, ords[is_bus]).astype(np.float64)
    if np.any(~is_bus):
        out[~is_bus] = np.maximum(0, ords[~is_bus] - base_dt.toordinal()).astype(np.float64)
    return out


def compile_di1_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, np.ndarray]:
    """Compila contratos futuros `DI1Future` em arrays SoA contíguos."""
    indices, dus, rates, quantities = [], [], [], []
    for pos_idx, pos in items:
        fut: DI1Future = pos["instrument"]
        du_val = int(fut._du(base_dt))
        rate_src = pos["rate_or_curve"]
        rate_val = float(rate_src.get_rate(du_val)) if isinstance(rate_src, Curve) else float(rate_src)
        indices.append(pos_idx)
        dus.append(du_val)
        rates.append(rate_val)
        quantities.append(float(pos.get("contracts", pos.get("quantity", 1.0))))
    return {
        "indices": np.asarray(indices, dtype=np.int32),
        "dus": np.asarray(dus, dtype=np.int32),
        "rates": np.asarray(rates, dtype=np.float64),
        "qty": np.asarray(quantities, dtype=np.float64),
    }


def compile_sofr_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, np.ndarray]:
    """Compila futuros SOFR (`SR3` e `SR1`) em buffers SoA contíguos para avaliação `nogil`."""
    indices, t1_list, t2_list = [], [], []
    df_starts, df_ends, taus = [], [], []
    accrueds, sigmas, is_sr1, multipliers, quantities = [], [], [], [], []

    for pos_idx, pos in items:
        fut: SOFRFuture = pos["instrument"]
        crv = pos.get("sofr_curve", pos.get("discount_rate", 0.0))
        t1 = max(0.0, (fut.start_date - base_dt).days / 365.0)
        t2 = max(t1, (fut.end_date - base_dt).days / 365.0)
        tau = max(1e-12, float((fut.end_date - fut.start_date).days) / 360.0)
        _, df_end = _resolve_discount_factor(
            crv, base_dt, fut.end_date, fut.calendar, "ACT/360", fut.rate_compounding
        )
        if base_dt < fut.start_date:
            _, df_start = _resolve_discount_factor(
                crv, base_dt, fut.start_date, fut.calendar, "ACT/360", fut.rate_compounding
            )
        else:
            df_start = 1.0

        indices.append(pos_idx)
        t1_list.append(t1)
        t2_list.append(t2)
        df_starts.append(df_start)
        df_ends.append(df_end)
        taus.append(tau)
        accrueds.append(float(pos.get("accrued_factor", 1.0)))
        sigmas.append(float(pos.get("sigma_n", 0.0)))
        is_sr1.append(1 if fut.contract_type == "SR1" else 0)
        multipliers.append(float(fut.MULTIPLIER))
        quantities.append(float(pos.get("contracts", pos.get("quantity", 1.0))))

    return {
        "indices": np.asarray(indices, dtype=np.int32),
        "t1": np.asarray(t1_list, dtype=np.float64),
        "t2": np.asarray(t2_list, dtype=np.float64),
        "df_start": np.asarray(df_starts, dtype=np.float64),
        "df_end": np.asarray(df_ends, dtype=np.float64),
        "tau": np.asarray(taus, dtype=np.float64),
        "accrued": np.asarray(accrueds, dtype=np.float64),
        "sigma_n": np.asarray(sigmas, dtype=np.float64),
        "is_sr1": np.asarray(is_sr1, dtype=np.int32),
        "mult": np.asarray(multipliers, dtype=np.float64),
        "qty": np.asarray(quantities, dtype=np.float64),
    }


def _resolve_swaption_vol(opt: Swaption, du_exp: int, t_exp: float, fwd_rate: float, pos: Dict[str, Any]) -> float:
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


def _resolve_caplet_vol(opt: CapFloor, du_fix: int, t_fix: float, fwd_rate: float, vol_src: Any) -> float:
    if hasattr(vol_src, "effective_time") and hasattr(vol_src, "get_vol"):
        return float(vol_src.get_vol(t_fix, strike=opt.strike, forward=fwd_rate))
    return float(opt._resolve_vol(vol_src, max(1, du_fix), fwd_rate))


def compile_swaptions_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila swaptions por modelo (`bachelier` e `black76`) em arrays SoA contíguos."""
    buckets: Dict[str, Dict[str, List[Any]]] = {}
    for pos_idx, pos in items:
        opt: Swaption = pos["instrument"]
        mdl = str(pos.get("model", "black76")).strip().lower()
        if mdl not in ("bachelier", "black76"):
            raise ValueError(f"Modelo inválido para Swaption: {mdl}. Use 'black76' ou 'bachelier'.")
        du_exp, t_exp, fwd_rate, ann_eff = opt._resolve_swap_params(
            base_dt,
            pos["pre_rate_or_curve"],
            forward_swap_rate=pos.get("forward_swap_rate"),
            annuity=pos.get("annuity"),
        )
        vol_val = _resolve_swaption_vol(opt, du_exp, t_exp, fwd_rate, pos)
        bucket = buckets.setdefault(
            mdl,
            {"indices": [], "is_call": [], "F": [], "K": [], "T": [], "vol": [], "scale": [], "qty": []},
        )
        bucket["indices"].append(pos_idx)
        bucket["is_call"].append(1 if opt.option_type == "CALL" else 0)
        bucket["F"].append(float(fwd_rate))
        bucket["K"].append(float(opt.strike))
        bucket["T"].append(float(t_exp))
        bucket["vol"].append(float(vol_val))
        bucket["scale"].append(float(opt.notional) * float(ann_eff))
        bucket["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))

    compiled: Dict[str, Any] = {}
    for mdl, bucket in buckets.items():
        n = len(bucket["indices"])
        compiled[mdl] = {
            "indices": np.asarray(bucket["indices"], dtype=np.int32),
            "is_call": np.asarray(bucket["is_call"], dtype=np.int32),
            "F": np.asarray(bucket["F"], dtype=np.float64),
            "K": np.asarray(bucket["K"], dtype=np.float64),
            "df": np.ones(n, dtype=np.float64),
            "zeros": np.zeros(n, dtype=np.float64),
            "T": np.asarray(bucket["T"], dtype=np.float64),
            "vol": np.asarray(bucket["vol"], dtype=np.float64),
            "scale": np.asarray(bucket["scale"], dtype=np.float64),
            "qty": np.asarray(bucket["qty"], dtype=np.float64),
        }
    return compiled


def _append_caplets(opt: CapFloor, pos: Dict[str, Any], base_dt: datetime.date, bucket: Dict[str, Any]) -> int:
    pre_src = pos["pre_rate_or_curve"]
    vol_src = pos["vol"]
    fwd_override = pos.get("forward_rates")
    is_bus252 = opt.day_count == "BUS/252"
    use_b3 = is_bus252 and opt.rate_compounding == "auto" and not opt._is_non_b3_curve(pre_src)

    n_caplets = 0
    for c_idx, (fix_dt, pay_dt) in enumerate(zip(opt.fixing_dates, opt.payment_dates)):
        if pay_dt <= base_dt:
            continue
        du_fix = max(0, int(opt.calendar.bizdays(base_dt, fix_dt)))
        du_pay = max(du_fix + 1, int(opt.calendar.bizdays(base_dt, pay_dt)))
        if is_bus252:
            t_fix = du_fix / 252.0
            tau = (du_pay - du_fix) / 252.0
        else:
            t_fix = _year_fraction_bond(base_dt, fix_dt, opt.day_count, freq=1)
            tau = _year_fraction_bond(fix_dt, pay_dt, opt.day_count, freq=1)

        if use_b3:
            r_fix = opt._get_rate_for_du(pre_src, max(1, du_fix))
            df_fix = (1.0 + r_fix) ** (-du_fix / 252.0) if du_fix > 0 else 1.0
            r_pay = opt._get_rate_for_du(pre_src, du_pay)
            df_pay = (1.0 + r_pay) ** (-du_pay / 252.0)
        else:
            _, df_fix = _resolve_discount_factor(
                pre_src, base_dt, fix_dt, opt.calendar, opt.day_count, opt.rate_compounding
            )
            _, df_pay = _resolve_discount_factor(
                pre_src, base_dt, pay_dt, opt.calendar, opt.day_count, opt.rate_compounding
            )

        fwd_rate = float(fwd_override[c_idx]) if fwd_override is not None else (((df_fix / df_pay) - 1.0) / max(1e-12, tau))
        vol_val = _resolve_caplet_vol(opt, du_fix, t_fix, fwd_rate, vol_src)
        bucket["is_call"].append(1 if opt.option_type == "CALL" else 0)
        bucket["F"].append(float(fwd_rate))
        bucket["K"].append(float(opt.strike))
        bucket["df_pay"].append(float(df_pay))
        bucket["t_fix"].append(float(t_fix))
        bucket["vol"].append(float(vol_val))
        bucket["scale"].append(float(opt.notional) * float(tau))
        n_caplets += 1

    if n_caplets == 0:
        bucket["is_call"].append(1)
        bucket["F"].append(0.0)
        bucket["K"].append(float(opt.strike))
        bucket["df_pay"].append(0.0)
        bucket["t_fix"].append(0.0)
        bucket["vol"].append(0.0)
        bucket["scale"].append(0.0)
        return 1
    return n_caplets


def compile_capfloors_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila cestas de caplets/floorlets em SoA contíguo indexado por offsets CSR."""
    buckets: Dict[str, Dict[str, Any]] = {}
    for pos_idx, pos in items:
        opt: CapFloor = pos["instrument"]
        mdl = str(pos.get("model", "black76")).strip().lower()
        if mdl not in ("bachelier", "black76"):
            raise ValueError(f"Modelo inválido para CapFloor: {mdl}. Use 'black76' ou 'bachelier'.")
        bucket = buckets.setdefault(
            mdl,
            {
                "indices": [], "qty": [], "offsets": [0],
                "is_call": [], "F": [], "K": [], "df_pay": [], "t_fix": [], "vol": [], "scale": [],
            },
        )
        bucket["indices"].append(pos_idx)
        bucket["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))
        n_caplets = _append_caplets(opt, pos, base_dt, bucket)
        bucket["offsets"].append(bucket["offsets"][-1] + n_caplets)

    compiled: Dict[str, Any] = {}
    for mdl, bucket in buckets.items():
        n_flows = len(bucket["F"])
        compiled[mdl] = {
            "indices": np.asarray(bucket["indices"], dtype=np.int32),
            "qty": np.asarray(bucket["qty"], dtype=np.float64),
            "offsets": np.asarray(bucket["offsets"], dtype=np.int32),
            "is_call": np.asarray(bucket["is_call"], dtype=np.int32),
            "F": np.asarray(bucket["F"], dtype=np.float64),
            "K": np.asarray(bucket["K"], dtype=np.float64),
            "df_pay": np.asarray(bucket["df_pay"], dtype=np.float64),
            "zeros": np.zeros(n_flows, dtype=np.float64),
            "t_fix": np.asarray(bucket["t_fix"], dtype=np.float64),
            "vol": np.asarray(bucket["vol"], dtype=np.float64),
            "scale": np.asarray(bucket["scale"], dtype=np.float64),
        }
    return compiled


def compile_vanilla_options_soa(
    bsm_items: List[Tuple[int, Dict[str, Any]]],
    b76_items: List[Tuple[int, Dict[str, Any]]],
    base_dt: datetime.date,
    crr_steps: int = 200,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Compila opções BSM/CRR (`EquityOption`, `FXOption`) e Black-76 (`IDIOption`, `DI1Option`)."""
    bsm_soa = None
    if bsm_items:
        indices, is_call, is_american = [], [], []
        spots, strikes, r_conts, q_conts, maturities, vols, quantities = [], [], [], [], [], [], []
        for pos_idx, pos in bsm_items:
            opt = pos["instrument"]
            if isinstance(opt, FXOption):
                spot = float(pos["spot_ptax"])
                _, _, t_exp, r_cont, q_cont, vol_val = opt._resolve_fx_params(
                    base_dt,
                    pos["pre_rate_or_curve"],
                    pos["cupom_limpo_or_curve"],
                    pos["vol"],
                    fixing_vol_adjust=bool(pos.get("fixing_vol_adjust", False)),
                    spot_ptax=spot,
                )
                am_flag = 0
            else:
                du_n = opt.du(base_dt)
                dc_n = opt.dc(base_dt)
                t_exp = du_n / 252.0
                r_cont = opt._resolve_cont_rate(pos["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
                q_cont = opt._resolve_cont_rate(pos.get("carry_or_div_yield", 0.0), du_n, dc_n, default_conv="exp_252")
                spot = float(pos["spot"])
                fwd_est = spot * math.exp((r_cont - q_cont) * t_exp)
                vol_val = opt._resolve_vol(pos["vol"], du_n, fwd_est)
                am_flag = 1 if opt.exercise == "AMERICAN" else 0

            indices.append(pos_idx)
            is_call.append(1 if opt.option_type == "CALL" else 0)
            is_american.append(am_flag)
            spots.append(spot)
            strikes.append(float(opt.strike))
            r_conts.append(float(r_cont))
            q_conts.append(float(q_cont))
            maturities.append(float(t_exp))
            vols.append(float(vol_val))
            quantities.append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))

        bsm_soa = {
            "indices": np.asarray(indices, dtype=np.int32),
            "is_call": np.asarray(is_call, dtype=np.int32),
            "is_american": np.asarray(is_american, dtype=np.int32),
            "S": np.asarray(spots, dtype=np.float64),
            "K": np.asarray(strikes, dtype=np.float64),
            "r": np.asarray(r_conts, dtype=np.float64),
            "q": np.asarray(q_conts, dtype=np.float64),
            "T": np.asarray(maturities, dtype=np.float64),
            "sigma": np.asarray(vols, dtype=np.float64),
            "qty": np.asarray(quantities, dtype=np.float64),
            "crr_steps": int(crr_steps),
        }

    b76_soa = None
    if b76_items:
        indices, is_call, forwards, strikes, r_conts = [], [], [], [], []
        maturities, vols, scales, quantities, is_idi_flags, idi_spots = [], [], [], [], [], []
        for pos_idx, pos in b76_items:
            opt = pos["instrument"]
            if isinstance(opt, IDIOption):
                du_n = opt.du(base_dt)
                dc_n = opt.dc(base_dt)
                t_exp = du_n / 252.0
                r_cont = opt._resolve_cont_rate(pos["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
                spot_idi = float(pos["idi_spot"])
                fwd = spot_idi * math.exp(r_cont * t_exp)
                vol_val = opt._resolve_vol(pos["vol"], du_n, fwd)
                strike_val = float(opt.strike)
                scale_val = 1.0
                idi_flag = 1
            else:
                t_exp, fwd, strike_val, scale_val = opt._resolve_di1_params(base_dt, pos["pu_c"], pos["pu_l"])
                r_cont = 0.0
                vol_val = opt._resolve_vol(pos["vol"], opt.du(base_dt), fwd)
                spot_idi = 0.0
                idi_flag = 0

            indices.append(pos_idx)
            is_call.append(1 if opt.option_type == "CALL" else 0)
            forwards.append(float(fwd))
            strikes.append(float(strike_val))
            r_conts.append(float(r_cont))
            maturities.append(float(t_exp))
            vols.append(float(vol_val))
            scales.append(float(scale_val))
            quantities.append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))
            is_idi_flags.append(idi_flag)
            idi_spots.append(spot_idi)

        b76_soa = {
            "indices": np.asarray(indices, dtype=np.int32),
            "is_call": np.asarray(is_call, dtype=np.int32),
            "F": np.asarray(forwards, dtype=np.float64),
            "K": np.asarray(strikes, dtype=np.float64),
            "r": np.asarray(r_conts, dtype=np.float64),
            "T": np.asarray(maturities, dtype=np.float64),
            "sigma": np.asarray(vols, dtype=np.float64),
            "scale": np.asarray(scales, dtype=np.float64),
            "qty": np.asarray(quantities, dtype=np.float64),
            "is_idi": np.asarray(is_idi_flags, dtype=np.int32),
            "spot_idi": np.asarray(idi_spots, dtype=np.float64),
        }

    return bsm_soa, b76_soa
