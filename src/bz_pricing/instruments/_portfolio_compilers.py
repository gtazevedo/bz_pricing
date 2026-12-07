import datetime
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bz_pricing.core.calendars import bizdays_batch, get_calendar
from bz_pricing.core.credit_core import cds_flat_hazard_from_spread as _cy_cds_flat_hazard
from bz_pricing.core.curves import Curve
from bz_pricing.instruments.callable_bonds import CallableBond
from bz_pricing.instruments.cds import (
    CDS,
    _cds_timing_params,
    _hazard_nodes_act365,
    extract_df_grid_act365,
    generate_imm_cds_schedule,
)
from bz_pricing.instruments.credit import HazardRateCurve
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture
from bz_pricing.instruments.offshore_bonds import (
    _ShiftedCurve,
    _curve_zero_rates_and_dfs,
    _resolve_discount_factor,
    _year_fraction_bond,
)
from bz_pricing.instruments.options import (
    CapFloor,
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


def compile_di1_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila contratos futuros `DI1Future` em arrays SoA contíguos."""
    from bz_pricing.core.calendars import bizdays_batch

    n = len(items)
    indices = np.empty(n, dtype=np.int32)
    dus = np.empty(n, dtype=np.int32)
    rates = np.empty(n, dtype=np.float64)
    quantities = np.empty(n, dtype=np.float64)
    curve_keys: List[str] = [""] * n
    curve_groups: Dict[int, Tuple[Curve, List[int]]] = {}
    cal_groups: Dict[int, Tuple[Any, List[datetime.date], List[int]]] = {}

    for k, (pos_idx, pos) in enumerate(items):
        fut: DI1Future = pos["instrument"]
        indices[k] = pos_idx
        quantities[k] = float(pos.get("contracts", pos.get("quantity", 1.0)))
        curve_keys[k] = str(pos.get("curve_key", "default"))
        cal_id = id(fut.calendar)
        grp_c = cal_groups.get(cal_id)
        if grp_c is None:
            cal_groups[cal_id] = (fut.calendar, [fut.maturity_date], [k])
        else:
            grp_c[1].append(fut.maturity_date)
            grp_c[2].append(k)
        rate_src = pos["rate_or_curve"]
        if isinstance(rate_src, Curve):
            cid = id(rate_src)
            if cid not in curve_groups:
                curve_groups[cid] = (rate_src, [])
            curve_groups[cid][1].append(k)
        else:
            rates[k] = float(rate_src)

    for cal_obj, mat_list, pos_list in cal_groups.values():
        du_batch = np.maximum(0, bizdays_batch(cal_obj, base_dt, mat_list))
        if len(pos_list) == n:
            dus[:] = du_batch
        else:
            dus[pos_list] = du_batch

    for crv_obj, idxs in curve_groups.values():
        if len(idxs) == n:
            rates[:] = np.asarray(crv_obj.get_rates(dus.astype(np.float64)), dtype=np.float64)
        else:
            idx_arr = np.asarray(idxs, dtype=np.intp)
            rates[idx_arr] = np.asarray(crv_obj.get_rates(dus[idx_arr].astype(np.float64)), dtype=np.float64)

    return {
        "indices": indices,
        "dus": dus,
        "rates": rates,
        "qty": quantities,
        "curve_keys": curve_keys,
    }


def compile_sofr_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila futuros SOFR (`SR3` e `SR1`) em buffers SoA contíguos para avaliação `nogil`."""
    n = len(items)
    indices = np.empty(n, dtype=np.int32)
    t1_arr = np.empty(n, dtype=np.float64)
    t2_arr = np.empty(n, dtype=np.float64)
    df_starts = np.ones(n, dtype=np.float64)
    df_ends = np.empty(n, dtype=np.float64)
    taus = np.empty(n, dtype=np.float64)
    accrueds = np.empty(n, dtype=np.float64)
    sigmas = np.empty(n, dtype=np.float64)
    is_sr1 = np.empty(n, dtype=np.int32)
    multipliers = np.empty(n, dtype=np.float64)
    quantities = np.empty(n, dtype=np.float64)
    curve_keys: List[str] = [""] * n

    curve_end_tasks: Dict[Tuple[int, str], Tuple[Any, Any, List[int], List[datetime.date], List[float]]] = {}
    curve_start_tasks: Dict[Tuple[int, str], Tuple[Any, Any, List[int], List[datetime.date], List[float]]] = {}

    for k, (pos_idx, pos) in enumerate(items):
        fut: SOFRFuture = pos["instrument"]
        crv = pos.get("sofr_curve", pos.get("discount_rate", 0.0))
        t1 = max(0.0, (fut.start_date - base_dt).days / 365.0)
        t2 = max(t1, (fut.end_date - base_dt).days / 365.0)
        tau = max(1e-12, float((fut.end_date - fut.start_date).days) / 360.0)

        indices[k] = pos_idx
        t1_arr[k] = t1
        t2_arr[k] = t2
        taus[k] = tau
        accrueds[k] = float(pos.get("accrued_factor", 1.0))
        sigmas[k] = float(pos.get("sigma_n", 0.0))
        is_sr1[k] = 1 if fut.contract_type == "SR1" else 0
        multipliers[k] = float(fut.MULTIPLIER)
        quantities[k] = float(pos.get("contracts", pos.get("quantity", 1.0)))
        curve_keys[k] = str(pos.get("curve_key", "default"))

        comp_str = str(fut.rate_compounding).strip().lower()
        can_batch = isinstance(crv, Curve) and comp_str in ("auto", "continuous", "cont") and hasattr(crv, "get_rates")
        interp = getattr(crv, "interpolator", None) if isinstance(crv, Curve) else None
        if can_batch and (interp is None or interp.__class__.__name__ != "FlatForward252LinearInterpolator"):
            gkey = (id(crv), comp_str)
            dc_e = float((fut.end_date - base_dt).days)
            if dc_e <= 0.0:
                df_ends[k] = 1.0
            else:
                grp = curve_end_tasks.get(gkey)
                if grp is None:
                    grp = (crv, fut.calendar, [], [], [])
                    curve_end_tasks[gkey] = grp
                grp[2].append(k)
                grp[3].append(fut.end_date)
                grp[4].append(dc_e)
            if base_dt < fut.start_date:
                dc_s = float((fut.start_date - base_dt).days)
                grp_s = curve_start_tasks.get(gkey)
                if grp_s is None:
                    grp_s = (crv, fut.calendar, [], [], [])
                    curve_start_tasks[gkey] = grp_s
                grp_s[2].append(k)
                grp_s[3].append(fut.start_date)
                grp_s[4].append(dc_s)
        else:
            df_ends[k] = _resolve_discount_factor(
                crv, base_dt, fut.end_date, fut.calendar, "ACT/360", fut.rate_compounding
            )[1]
            if base_dt < fut.start_date:
                df_starts[k] = _resolve_discount_factor(
                    crv, base_dt, fut.start_date, fut.calendar, "ACT/360", fut.rate_compounding
                )[1]

    for task_map, target_arr in ((curve_end_tasks, df_ends), (curve_start_tasks, df_starts)):
        for crv, _cal, idxs, _dts, dc_list in task_map.values():
            dc_arr = np.ascontiguousarray(dc_list, dtype=np.float64)
            tau_arr = dc_arr / 360.0
            has_conv = getattr(crv, "has_convention", False) or isinstance(crv, _ShiftedCurve)
            interp = getattr(crv, "interpolator", None)
            basis_meta = getattr(crv, "day_count_basis", None) or (getattr(interp, "day_count_basis", None) if interp is not None else None)
            comp_meta = getattr(crv, "compounding", None) or (getattr(interp, "compounding", None) if interp is not None else None)
            is_non_b3 = (
                isinstance(crv, _ShiftedCurve)
                or (basis_meta is not None and abs(float(basis_meta) - 252.0) > 1e-6)
                or (comp_meta is not None and str(comp_meta).strip().lower() not in ("exponential", "exponential_b3", "exp_252", "b3"))
            )
            if has_conv and is_non_b3:
                _, dfs_b = _curve_zero_rates_and_dfs(crv, dc_arr, tau_arr)
            else:
                r_arr = np.asarray(crv.get_rates(np.maximum(1.0, dc_arr), dc_arr), dtype=np.float64)
                dfs_b = np.exp(-r_arr * tau_arr)
            target_arr[np.asarray(idxs, dtype=np.intp)] = dfs_b

    return {
        "indices": indices,
        "t1": t1_arr,
        "t2": t2_arr,
        "df_start": df_starts,
        "df_end": df_ends,
        "tau": taus,
        "accrued": accrueds,
        "sigma_n": sigmas,
        "is_sr1": is_sr1,
        "mult": multipliers,
        "qty": quantities,
        "curve_keys": curve_keys,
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
        basis_swp = 252.0 if opt.day_count == "BUS/252" else 365.0
        if pos.get("tenor_years") is not None:
            tenor_yr = float(pos["tenor_years"])
        elif opt.swap_maturity_date is not None:
            tenor_yr = max(0.05, float((opt.swap_maturity_date - opt.maturity_date).days) / 365.0)
        elif getattr(opt, "payment_dates", None):
            tenor_yr = max(0.05, float((opt.payment_dates[-1] - opt.maturity_date).days) / 365.0)
        else:
            tenor_yr = 1.0
        mid_tenor_days = max(1.0, (float(t_exp) + 0.5 * tenor_yr) * basis_swp)
        vol_val = _resolve_swaption_vol(opt, du_exp, t_exp, fwd_rate, pos)
        bucket = buckets.setdefault(
            mdl,
            {"indices": [], "is_call": [], "F": [], "K": [], "T": [], "tenor_days": [], "vol": [], "scale": [], "qty": [], "curve_keys": [], "vol_keys": []},
        )
        bucket["indices"].append(pos_idx)
        bucket["is_call"].append(1 if opt.option_type == "CALL" else 0)
        bucket["F"].append(float(fwd_rate))
        bucket["K"].append(float(opt.strike))
        bucket["T"].append(float(t_exp))
        bucket["tenor_days"].append(mid_tenor_days)
        bucket["vol"].append(float(vol_val))
        bucket["scale"].append(float(opt.notional) * float(ann_eff))
        bucket["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))
        bucket["curve_keys"].append(str(pos.get("curve_key", "default")))
        bucket["vol_keys"].append(str(pos.get("vol_key", pos.get("ticker", opt.ticker))))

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
            "tenor_days": np.asarray(bucket["tenor_days"], dtype=np.float64),
            "vol": np.asarray(bucket["vol"], dtype=np.float64),
            "scale": np.asarray(bucket["scale"], dtype=np.float64),
            "qty": np.asarray(bucket["qty"], dtype=np.float64),
            "curve_keys": bucket["curve_keys"],
            "vol_keys": bucket["vol_keys"],
        }
    return compiled


def _append_caplets(opt: CapFloor, pos: Dict[str, Any], base_dt: datetime.date, bucket: Dict[str, Any]) -> int:
    pre_src = pos["pre_rate_or_curve"]
    vol_src = pos["vol"]
    fwd_override = pos.get("forward_rates")
    is_bus252 = opt.day_count == "BUS/252"
    use_b3 = is_bus252 and opt.rate_compounding == "auto" and not opt._is_non_b3_curve(pre_src)

    fut_pairs = [
        (c_idx, f_dt, p_dt)
        for c_idx, (f_dt, p_dt) in enumerate(zip(opt.fixing_dates, opt.payment_dates))
        if p_dt > base_dt
    ]
    n_caplets = len(fut_pairs)
    if n_caplets == 0:
        bucket["is_call"].append(1)
        bucket["F"].append(0.0)
        bucket["K"].append(float(opt.strike))
        bucket["df_pay"].append(0.0)
        bucket["t_fix"].append(0.0)
        bucket["tenor_days"].append(0.0)
        bucket["vol"].append(0.0)
        bucket["scale"].append(0.0)
        return 1

    f_dts = [x[1] for x in fut_pairs]
    p_dts = [x[2] for x in fut_pairs]
    du_fixes = np.maximum(0, bizdays_batch(opt.calendar, base_dt, f_dts))
    du_pays = np.maximum(du_fixes + 1, bizdays_batch(opt.calendar, base_dt, p_dts))

    if use_b3:
        if isinstance(pre_src, Curve):
            r_fix_arr = np.asarray(pre_src.get_rates(np.maximum(1, du_fixes).astype(np.float64)), dtype=np.float64)
            r_pay_arr = np.asarray(pre_src.get_rates(du_pays.astype(np.float64)), dtype=np.float64)
        else:
            r_scalar = float(pre_src)
            r_fix_arr = np.full(n_caplets, r_scalar, dtype=np.float64)
            r_pay_arr = r_fix_arr
        df_fix_arr = np.where(du_fixes > 0, np.power(1.0 + r_fix_arr, -du_fixes / 252.0), 1.0)
        df_pay_arr = np.power(1.0 + r_pay_arr, -du_pays / 252.0)

    is_call_flag = 1 if opt.option_type == "CALL" else 0
    strike_f = float(opt.strike)
    scale_base = float(opt.notional)

    for k, (c_idx, fix_dt, pay_dt) in enumerate(fut_pairs):
        du_fix = int(du_fixes[k])
        du_pay = int(du_pays[k])
        if is_bus252:
            t_fix = du_fix / 252.0
            tau = (du_pay - du_fix) / 252.0
            tenor_d = float(du_pay)
        else:
            t_fix = _year_fraction_bond(base_dt, fix_dt, opt.day_count, freq=1)
            tau = _year_fraction_bond(fix_dt, pay_dt, opt.day_count, freq=1)
            tenor_d = float(max(1, (pay_dt - base_dt).days))

        if use_b3:
            df_fix = float(df_fix_arr[k])
            df_pay = float(df_pay_arr[k])
        else:
            _, df_fix = _resolve_discount_factor(
                pre_src, base_dt, fix_dt, opt.calendar, opt.day_count, opt.rate_compounding
            )
            _, df_pay = _resolve_discount_factor(
                pre_src, base_dt, pay_dt, opt.calendar, opt.day_count, opt.rate_compounding
            )

        fwd_rate = float(fwd_override[c_idx]) if fwd_override is not None else (((df_fix / df_pay) - 1.0) / max(1e-12, tau))
        vol_val = _resolve_caplet_vol(opt, du_fix, t_fix, fwd_rate, vol_src)
        bucket["is_call"].append(is_call_flag)
        bucket["F"].append(float(fwd_rate))
        bucket["K"].append(strike_f)
        bucket["df_pay"].append(float(df_pay))
        bucket["t_fix"].append(float(t_fix))
        bucket["tenor_days"].append(tenor_d)
        bucket["vol"].append(float(vol_val))
        bucket["scale"].append(scale_base * float(tau))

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
                "indices": [], "qty": [], "offsets": [0], "curve_keys": [], "vol_keys": [],
                "is_call": [], "F": [], "K": [], "df_pay": [], "t_fix": [], "tenor_days": [], "vol": [], "scale": [],
            },
        )
        bucket["indices"].append(pos_idx)
        bucket["qty"].append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))
        bucket["curve_keys"].append(str(pos.get("curve_key", "default")))
        bucket["vol_keys"].append(str(pos.get("vol_key", pos.get("ticker", opt.ticker))))
        n_caplets = _append_caplets(opt, pos, base_dt, bucket)
        bucket["offsets"].append(bucket["offsets"][-1] + n_caplets)

    compiled: Dict[str, Any] = {}
    for mdl, bucket in buckets.items():
        n_flows = len(bucket["F"])
        compiled[mdl] = {
            "indices": np.asarray(bucket["indices"], dtype=np.int32),
            "qty": np.asarray(bucket["qty"], dtype=np.float64),
            "offsets": np.asarray(bucket["offsets"], dtype=np.int32),
            "curve_keys": bucket["curve_keys"],
            "vol_keys": bucket["vol_keys"],
            "is_call": np.asarray(bucket["is_call"], dtype=np.int32),
            "F": np.asarray(bucket["F"], dtype=np.float64),
            "K": np.asarray(bucket["K"], dtype=np.float64),
            "df_pay": np.asarray(bucket["df_pay"], dtype=np.float64),
            "zeros": np.zeros(n_flows, dtype=np.float64),
            "t_fix": np.asarray(bucket["t_fix"], dtype=np.float64),
            "tenor_days": np.asarray(bucket["tenor_days"], dtype=np.float64),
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
        indices, is_call, is_american, is_fx = [], [], [], []
        spots, strikes, r_conts, q_conts, maturities, vols, quantities = [], [], [], [], [], [], []
        curve_keys, spot_keys, vol_keys = [], [], []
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
                fx_flag = 1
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
                fx_flag = 0

            tk = str(pos.get("ticker", getattr(opt, "ticker", f"OPT_{pos_idx}")))
            indices.append(pos_idx)
            is_call.append(1 if opt.option_type == "CALL" else 0)
            is_american.append(am_flag)
            is_fx.append(fx_flag)
            spots.append(spot)
            strikes.append(float(opt.strike))
            r_conts.append(float(r_cont))
            q_conts.append(float(q_cont))
            maturities.append(float(t_exp))
            vols.append(float(vol_val))
            quantities.append(float(pos.get("quantity", 1.0)) * float(opt.multiplier))
            curve_keys.append(str(pos.get("curve_key", "default")))
            spot_keys.append(str(pos.get("spot_key", pos.get("underlying", tk))))
            vol_keys.append(str(pos.get("vol_key", pos.get("underlying", tk))))

        bsm_soa = {
            "indices": np.asarray(indices, dtype=np.int32),
            "is_call": np.asarray(is_call, dtype=np.int32),
            "is_american": np.asarray(is_american, dtype=np.int32),
            "is_fx": np.asarray(is_fx, dtype=np.int32),
            "S": np.asarray(spots, dtype=np.float64),
            "K": np.asarray(strikes, dtype=np.float64),
            "r": np.asarray(r_conts, dtype=np.float64),
            "q": np.asarray(q_conts, dtype=np.float64),
            "T": np.asarray(maturities, dtype=np.float64),
            "sigma": np.asarray(vols, dtype=np.float64),
            "qty": np.asarray(quantities, dtype=np.float64),
            "curve_keys": curve_keys,
            "spot_keys": spot_keys,
            "vol_keys": vol_keys,
            "crr_steps": int(crr_steps),
        }

    b76_soa = None
    if b76_items:
        indices, is_call, forwards, strikes, r_conts = [], [], [], [], []
        maturities, vols, scales, quantities, is_idi_flags, idi_spots = [], [], [], [], [], []
        curve_keys, spot_keys, vol_keys = [], [], []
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
                t_exp, fwd, strike_val, scale_val, du_n = opt._resolve_di1_params_with_du(base_dt, pos["pu_c"], pos["pu_l"])
                r_cont = 0.0
                vol_val = opt._resolve_vol(pos["vol"], du_n, fwd)
                spot_idi = 0.0
                idi_flag = 0

            tk = str(pos.get("ticker", getattr(opt, "ticker", f"OPT76_{pos_idx}")))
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
            curve_keys.append(str(pos.get("curve_key", "default")))
            spot_keys.append(str(pos.get("spot_key", pos.get("underlying", tk))))
            vol_keys.append(str(pos.get("vol_key", pos.get("underlying", tk))))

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
            "curve_keys": curve_keys,
            "spot_keys": spot_keys,
            "vol_keys": vol_keys,
        }

    return bsm_soa, b76_soa


def compile_cds_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila contratos CDS e índices CDX em buffers CSR/SoA contíguos para avaliação `nogil`."""
    indices, qty, not_eff, r_cpn, rec_arr, side_arr = [], [], [], [], [], []
    t_ps_list, t_pe_list, t_st_list, acc_a_list, base_sp_list = [], [], [], [], []
    aod_flags, hdb_flags, curve_keys, credit_keys = [], [], [], []
    sched_offsets, s_chunks, e_chunks, a_chunks = [0], [], [], []
    df_offsets, df_t_chunks, df_v_chunks = [0], [], []
    hz_offsets, hz_t_chunks, hz_l_chunks = [0], [], []

    sched_df_memo: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, np.ndarray, np.ndarray]] = {}
    flat_hz_memo: Dict[Tuple[Any, ...], float] = {}
    base_ord = base_dt.toordinal()

    for pos_idx, pos in items:
        cds: CDS = pos["instrument"]
        disc_crv = pos.get("discount_curve", pos.get("discount_rate", pos.get("curve", 0.0)))
        sp_or_hz = pos.get("hazard_curve", pos.get("spread_or_hazard", pos.get("spread", pos.get("quoted_spread", cds.running_coupon))))

        crv_key = ("curve", id(disc_crv)) if isinstance(disc_crv, Curve) else ("scalar", float(disc_crv))
        memo_key = (
            cds.maturity_date,
            cds.freq,
            cds.calendar_name,
            cds.imm_schedule,
            cds.step_in_days,
            cds.cash_settle_days,
            cds.half_day_bias,
            crv_key,
        )
        cached_sd = sched_df_memo.get(memo_key)
        if cached_sd is not None:
            s_arr, e_arr, a_arr, t_ps, t_pe, t_st, acc_alpha, df_t_grid, df_vals = cached_sd
        else:
            periods = generate_imm_cds_schedule(
                base_dt, cds.maturity_date, freq=cds.freq, calendar_name=cds.calendar_name, imm_schedule=cds.imm_schedule
            )
            t_ps, t_pe, t_st, acc_alpha = _cds_timing_params(
                base_dt,
                cds.maturity_date,
                periods[0][0] if periods else None,
                cds.calendar,
                cds.step_in_days,
                cds.cash_settle_days,
                cds.half_day_bias,
            )

            if periods:
                s_arr = np.fromiter(((s.toordinal() - base_ord) / 365.0 for s, _, _, _ in periods), dtype=np.float64, count=len(periods))
                e_arr = np.fromiter(((e.toordinal() - base_ord) / 365.0 for _, e, _, _ in periods), dtype=np.float64, count=len(periods))
                a_arr = np.fromiter((a for _, _, _, a in periods), dtype=np.float64, count=len(periods))
                max_dt = max(periods[-1][1], cds.maturity_date + datetime.timedelta(days=2))
            else:
                s_arr = np.empty(0, dtype=np.float64)
                e_arr = np.empty(0, dtype=np.float64)
                a_arr = np.empty(0, dtype=np.float64)
                max_dt = base_dt + datetime.timedelta(days=30)

            df_t_grid, df_vals = extract_df_grid_act365(base_dt, max_dt, disc_crv, cds.calendar, rate_shock=0.0)
            sched_df_memo[memo_key] = (s_arr, e_arr, a_arr, t_ps, t_pe, t_st, acc_alpha, df_t_grid, df_vals)

        s_chunks.append(s_arr)
        e_chunks.append(e_arr)
        a_chunks.append(a_arr)
        sched_offsets.append(sched_offsets[-1] + len(s_arr))

        df_t_chunks.append(df_t_grid)
        df_v_chunks.append(df_vals)
        df_offsets.append(df_offsets[-1] + len(df_t_grid))

        if isinstance(sp_or_hz, HazardRateCurve):
            hz_t, hz_l = _hazard_nodes_act365(sp_or_hz)
            hz_t_chunks.append(hz_t)
            hz_l_chunks.append(hz_l)
            hz_offsets.append(hz_offsets[-1] + len(hz_t))
            rec_val = float(sp_or_hz.recovery_rate)
            base_sp = -1.0
        else:
            sp_f = max(0.0, float(sp_or_hz))
            rec_val = float(cds.recovery_rate)
            hz_key = (memo_key, sp_f, float(cds.running_coupon), rec_val, bool(cds.accrued_on_default), bool(cds.half_day_bias))
            lam_f = flat_hz_memo.get(hz_key)
            if lam_f is None:
                lam_f = float(
                    _cy_cds_flat_hazard(
                        sp_f, s_arr, e_arr, a_arr, df_t_grid, df_vals,
                        t_ps, t_pe, t_st, cds.running_coupon, rec_val, acc_alpha, 0.0,
                        cds.accrued_on_default, cds.half_day_bias,
                    )
                ) if len(s_arr) > 0 else 0.0
                flat_hz_memo[hz_key] = lam_f
            hz_t_chunks.append(np.array([max(1.0, t_pe)], dtype=np.float64))
            hz_l_chunks.append(np.array([lam_f], dtype=np.float64))
            hz_offsets.append(hz_offsets[-1] + 1)
            base_sp = sp_f

        tk = str(pos.get("ticker", cds.ticker))
        indices.append(pos_idx)
        qty.append(float(pos.get("contracts", pos.get("quantity", 1.0))))
        not_eff.append(float(cds._effective_notional()))
        r_cpn.append(float(cds.running_coupon))
        rec_arr.append(rec_val)
        side_arr.append(float(cds.side_sign))
        t_ps_list.append(t_ps)
        t_pe_list.append(t_pe)
        t_st_list.append(t_st)
        acc_a_list.append(acc_alpha)
        base_sp_list.append(base_sp)
        aod_flags.append(1 if cds.accrued_on_default else 0)
        hdb_flags.append(1 if cds.half_day_bias else 0)
        curve_keys.append(str(pos.get("curve_key", "default")))
        credit_keys.append(str(pos.get("credit_key", pos.get("issuer", tk))))

    return {
        "indices": np.asarray(indices, dtype=np.int32),
        "qty": np.asarray(qty, dtype=np.float64),
        "notional_eff": np.asarray(not_eff, dtype=np.float64),
        "running_coupon": np.asarray(r_cpn, dtype=np.float64),
        "recovery_rate": np.asarray(rec_arr, dtype=np.float64),
        "side_sign": np.asarray(side_arr, dtype=np.float64),
        "t_prot_start": np.asarray(t_ps_list, dtype=np.float64),
        "t_prot_end": np.asarray(t_pe_list, dtype=np.float64),
        "t_settle": np.asarray(t_st_list, dtype=np.float64),
        "acc_alpha": np.asarray(acc_a_list, dtype=np.float64),
        "base_par_spread": np.asarray(base_sp_list, dtype=np.float64),
        "accrued_on_default": np.asarray(aod_flags, dtype=np.int32),
        "half_day_bias": np.asarray(hdb_flags, dtype=np.int32),
        "sched_offsets": np.asarray(sched_offsets, dtype=np.int32),
        "sched_t_start": np.concatenate(s_chunks) if s_chunks else np.empty(0, dtype=np.float64),
        "sched_t_end": np.concatenate(e_chunks) if e_chunks else np.empty(0, dtype=np.float64),
        "sched_alpha": np.concatenate(a_chunks) if a_chunks else np.empty(0, dtype=np.float64),
        "df_offsets": np.asarray(df_offsets, dtype=np.int32),
        "df_t_grid": np.concatenate(df_t_chunks) if df_t_chunks else np.empty(0, dtype=np.float64),
        "df_vals": np.concatenate(df_v_chunks) if df_v_chunks else np.empty(0, dtype=np.float64),
        "hz_offsets": np.asarray(hz_offsets, dtype=np.int32),
        "hz_t_nodes": np.concatenate(hz_t_chunks) if hz_t_chunks else np.empty(0, dtype=np.float64),
        "hz_lambdas": np.concatenate(hz_l_chunks) if hz_l_chunks else np.empty(0, dtype=np.float64),
        "curve_keys": curve_keys,
        "credit_keys": credit_keys,
    }


def compile_callable_bonds_soa(items: List[Tuple[int, Dict[str, Any]]], base_dt: datetime.date) -> Dict[str, Any]:
    """Compila títulos com call e/ou put embutidas em grades alinhadas para avaliação `nogil` em árvore HW1F."""
    compiled_items: List[Dict[str, Any]] = []
    indices: List[int] = []
    qty_list: List[float] = []
    curve_keys: List[str] = []
    credit_keys: List[str] = []
    vol_keys: List[str] = []

    for pos_idx, pos in items:
        bond: CallableBond = pos["instrument"]
        rate_or_curve = pos.get(
            "discount_curve",
            pos.get("discount_rate", pos.get("curve", pos.get("rate_or_curve", 0.0))),
        )
        grid_steps = int(pos.get("grid_steps", 120))
        inp = bond.prepare_tree_inputs(base_dt, rate_or_curve, grid_steps=grid_steps)
        qty_val = float(pos.get("quantity", 1.0))
        tk = str(pos.get("ticker", bond.ticker))
        ck = str(pos.get("curve_key", "default"))
        cr_k = str(pos.get("credit_key", pos.get("issuer", tk)))
        vk = str(pos.get("vol_key", tk))
        compiled_items.append({
            "idx": pos_idx,
            "qty": qty_val,
            "empty": bool(inp["empty"]),
            "t_grid": inp["t_grid"],
            "dfs_grid": inp["dfs_grid"],
            "cf_grid": inp["cf_grid"],
            "call_active": inp["call_active"],
            "call_dirty": inp["call_dirty"],
            "put_active": inp["put_active"],
            "put_dirty": inp["put_dirty"],
            "mean_reversion": float(pos.get("mean_reversion", 0.03)),
            "sigma": float(pos.get("sigma", pos.get("vol", 0.01))),
            "oas": float(pos.get("oas", pos.get("spread", 0.0))),
        })
        indices.append(pos_idx)
        qty_list.append(qty_val)
        curve_keys.append(ck)
        credit_keys.append(cr_k)
        vol_keys.append(vk)

    return {
        "indices": np.asarray(indices, dtype=np.int32),
        "qty": np.asarray(qty_list, dtype=np.float64),
        "items": compiled_items,
        "curve_keys": curve_keys,
        "credit_keys": credit_keys,
        "vol_keys": vol_keys,
    }
