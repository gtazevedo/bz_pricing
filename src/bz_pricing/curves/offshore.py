import calendar
import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bz_pricing.core.calendars import coerce_date
from bz_pricing.core.curves import (
    Curve,
    NelsonSiegelCurve,
    SimpleCurve,
    SvenssonCurve,
)
from bz_pricing.core.derivatives_core import sofr_convexity_adjustment_hw
from bz_pricing.core.discount import (
    df_from_zero_rate,
    resolve_day_count_basis,
    zero_rate_from_df,
)
from bz_pricing.core.interpolators import (
    Interpolator,
    Linear360Interpolator,
    LogCubicDiscountInterpolator,
    LogLinearDiscountInterpolator,
    MonotoneConvexInterpolator,
)


def make_offshore_interpolator(
    method: str = "monotone_convex",
    day_count_basis: float = 365.0,
    compounding: str = "continuous",
    freq: int = 1,
    extrap_left: int = 0,
    extrap_right: int = 1,
) -> Interpolator:
    """Instancia o interpolador Cython correspondente ao método offshore solicitado."""
    m = str(method).strip().lower()
    if m in ("monotone_convex", "hagan_west", "mc"):
        return MonotoneConvexInterpolator(
            extrap_left=extrap_left,
            extrap_right=extrap_right,
            day_count_basis=float(day_count_basis),
            compounding=compounding,
            freq=int(freq),
        )
    if m in ("log_linear", "loglinear", "log_linear_discount", "piecewise_loglinear"):
        return LogLinearDiscountInterpolator(
            extrap_left=extrap_left,
            extrap_right=extrap_right,
            day_count_basis=float(day_count_basis),
            compounding=compounding,
            freq=int(freq),
        )
    if m in ("log_cubic", "logcubic", "monotonic_log_cubic", "log_cubic_discount"):
        return LogCubicDiscountInterpolator(
            extrap_left=extrap_left,
            extrap_right=extrap_right,
            day_count_basis=float(day_count_basis),
            compounding=compounding,
            freq=int(freq),
        )
    if m in ("linear_360", "lin_360", "linear360"):
        return Linear360Interpolator(extrap_left=extrap_left, extrap_right=extrap_right)
    raise ValueError(
        f"Método de interpolação offshore '{method}' inválido; use 'monotone_convex', "
        "'log_linear', 'log_cubic', 'linear_360', 'nelson_siegel' ou 'svensson'."
    )


def _df_from_zero_rate(rate: float, dc: float, basis: float, compounding: str, freq: int = 1) -> float:
    return float(df_from_zero_rate(float(rate), float(dc), float(basis), compounding, int(freq)))


def _zero_rate_from_df(df: float, dc: float, basis: float, compounding: str, freq: int = 1) -> float:
    return float(zero_rate_from_df(float(df), float(dc), float(basis), compounding, int(freq)))


def _normalize_dc_and_rates(
    pillars_dc: Sequence[Union[float, int, datetime.date, str]],
    rates: Sequence[float],
    base_date: Optional[Union[datetime.date, str]] = None,
    return_dates: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[float, datetime.date]]]:
    if len(pillars_dc) != len(rates) or len(pillars_dc) == 0:
        raise ValueError("pillars_dc e rates devem ter o mesmo comprimento não nulo.")

    base_dt = coerce_date(base_date) if base_date is not None else None
    dcs: List[float] = []
    date_map: Dict[float, datetime.date] = {}
    for p in pillars_dc:
        if isinstance(p, (datetime.date, datetime.datetime, pd.Timestamp, str)):
            if base_dt is None:
                try:
                    dcs.append(float(p))
                    continue
                except (TypeError, ValueError) as exc:
                    raise ValueError("Informe base_date ao fornecer pilares como datas.") from exc
            p_dt = pd.to_datetime(p).date()
            dc_v = float((p_dt - base_dt).days)
            dcs.append(dc_v)
            if dc_v > 0.0:
                date_map[dc_v] = p_dt
        else:
            dcs.append(float(p))

    r_arr = np.asarray(rates, dtype=np.float64)
    dc_arr = np.asarray(dcs, dtype=np.float64)
    valid = dc_arr > 0.0
    dc_arr = dc_arr[valid]
    r_arr = r_arr[valid]
    if len(dc_arr) == 0:
        raise ValueError("São necessários vértices com prazo positivo em dias corridos.")
    order = np.argsort(dc_arr)
    dc_sorted, uniq_idx = np.unique(dc_arr[order], return_index=True)
    r_sorted = r_arr[order][uniq_idx].astype(np.float64)
    if return_dates:
        return dc_sorted.astype(np.float64), r_sorted, date_map
    return dc_sorted.astype(np.float64), r_sorted


def _add_months_cal(dt: datetime.date, months: int, end_of_month: bool) -> datetime.date:
    total = (dt.year * 12 + (dt.month - 1)) + int(months)
    yr = total // 12
    mo = (total % 12) + 1
    last_day = calendar.monthrange(yr, mo)[1]
    day = last_day if end_of_month else min(dt.day, last_day)
    return datetime.date(yr, mo, day)


def _calendar_coupon_schedule_dc(base_dt: datetime.date, maturity_dt: datetime.date, freq: int) -> List[float]:
    """Gera agenda regressiva de cupons em dias corridos alinhada às datas contratuais ICMA."""
    step_m = 12 // max(1, int(freq))
    last_dom = calendar.monthrange(maturity_dt.year, maturity_dt.month)[1]
    eom = maturity_dt.day == last_dom
    dates: List[datetime.date] = []
    k = 0
    while True:
        d = _add_months_cal(maturity_dt, -k * step_m, eom)
        if d <= base_dt:
            break
        dates.append(d)
        k += 1
        if k > 1200:
            raise RuntimeError("Loop excedido ao gerar agenda calendário de cupons.")
    dates.reverse()
    return [float((d - base_dt).days) for d in dates]


def _coupon_schedule_dc(maturity_dc: float, freq_per_year: float, basis: float) -> List[float]:
    """Gera agenda de datas de pagamento até maturity_dc respeitando convenções de ano civil e base."""
    if freq_per_year <= 0.0:
        return [float(maturity_dc)]
    single_max = max(float(basis), 365.25) / float(freq_per_year) + 1.5
    if maturity_dc <= single_max:
        return [float(maturity_dc)]

    step_basis = float(basis) / float(freq_per_year)
    step_cal = 365.0 / float(freq_per_year)
    n_basis = int(round(maturity_dc / step_basis))
    n_cal = max(1, int(round(maturity_dc / step_cal)))

    if n_basis >= 1 and abs(maturity_dc - n_basis * step_basis) <= 1.5:
        step_use = step_basis
    elif abs(maturity_dc - n_cal * step_cal) <= 5.0 * n_cal:
        step_use = maturity_dc / float(n_cal)
    else:
        step_use = step_cal

    pts: List[float] = []
    cur = float(maturity_dc)
    while cur > 1e-6:
        pts.append(cur)
        cur -= float(step_use)
    pts.reverse()
    return pts


def _df_from_zero_rate_vec(r_arr: np.ndarray, dc_arr: np.ndarray, basis: float, compounding: str, freq: int = 1) -> np.ndarray:
    comp = str(compounding).strip().lower()
    tau = dc_arr / float(basis)
    if comp in ("continuous", "cont"):
        return np.exp(-r_arr * tau)
    if comp in ("simple", "linear", "simple_linear"):
        return 1.0 / (1.0 + r_arr * tau)
    if comp in ("exponential", "exponential_b3", "exp_252", "b3", "compounded"):
        return np.power(1.0 + r_arr, -tau)
    if comp in ("compound_annual", "annual", "semi_annual", "semiannual"):
        f = float(max(1, int(freq)))
        return np.power(1.0 + r_arr / f, -f * tau)
    return np.fromiter(
        (_df_from_zero_rate(float(rv), float(dv), basis, compounding, freq) for rv, dv in zip(r_arr, dc_arr)),
        dtype=np.float64,
        count=len(r_arr),
    )


def _solve_pillar_zero_rate(
    settled_dc: List[float],
    settled_y: List[float],
    target_dc: float,
    cashflow_schedule: List[Tuple[float, float]],
    basis: float,
    compounding: str,
    freq: int,
    interp: Interpolator,
    init_y_guess: Optional[float] = None,
) -> float:
    """Resolve via interpolação e busca de raiz o zero-rate no vértice que garante PV par igual a 1,0."""
    cf_dc_arr = np.ascontiguousarray([float(x[0]) for x in cashflow_schedule], dtype=np.float64)
    cf_amt_arr = np.ascontiguousarray([float(x[1]) for x in cashflow_schedule], dtype=np.float64)
    t_arr = np.ascontiguousarray(settled_dc + [target_dc], dtype=np.float64)
    y_arr = np.empty(len(t_arr), dtype=np.float64)
    if settled_y:
        y_arr[:-1] = settled_y
    y_arr[-1] = float(init_y_guess) if init_y_guess is not None else (settled_y[-1] if settled_y else 0.04)

    crv = SimpleCurve(t_arr, y_arr, interp)
    y_buf = crv.y_nodes

    def _pv_error(y_cand: float) -> float:
        y_buf[-1] = y_cand
        r_cfs = np.asarray(crv.get_rates(cf_dc_arr), dtype=np.float64)
        dfs = _df_from_zero_rate_vec(r_cfs, cf_dc_arr, basis, compounding, freq)
        return float(np.dot(cf_amt_arr, dfs) - 1.0)

    # Tentativa em bracket estreito quando há warm-start, com fallback para busca ampla
    init_y = float(init_y_guess) if init_y_guess is not None else (settled_y[-1] if settled_y else 0.04)
    if init_y_guess is not None:
        lo_n = max(-0.08, init_y - 0.015)
        hi_n = init_y + 0.015
        if _pv_error(lo_n) * _pv_error(hi_n) <= 0.0:
            return float(brentq(_pv_error, lo_n, hi_n, xtol=1e-13))

    lo = max(-0.08, init_y - 0.03)
    hi = init_y + 0.03
    f_lo = _pv_error(lo)
    f_hi = _pv_error(hi)
    if f_lo * f_hi > 0.0:
        lo = max(-0.08, init_y - 0.15)
        hi = init_y + 0.25
        f_lo = _pv_error(lo)
        f_hi = _pv_error(hi)
        tries = 0
        while f_lo * f_hi > 0.0 and tries < 10:
            lo -= 0.10
            hi += 0.20
            f_lo = _pv_error(lo)
            f_hi = _pv_error(hi)
            tries += 1
        if f_lo * f_hi > 0.0:
            raise ValueError(f"Não foi possível enquadrar raiz para o vértice DC={target_dc}.")
    return float(brentq(_pv_error, lo, hi, xtol=1e-13))


def _polish_sparse_schedules(
    settled_dc: List[float],
    settled_y: List[float],
    schedules_by_idx: Dict[int, List[Tuple[float, float]]],
    basis: float,
    compounding: str,
    interp: Interpolator,
    n_passes: int = 3,
) -> List[float]:
    """Refina nós acoplados por interpolação intermediária para garantir PV par exato (< 1e-12)."""
    if not schedules_by_idx or len(settled_dc) < 2:
        return settled_y
    y_work = np.array(settled_y, dtype=np.float64)
    t_arr = np.ascontiguousarray(settled_dc, dtype=np.float64)
    crv = SimpleCurve(t_arr, y_work.copy(), interp)
    y_buf = crv.y_nodes
    sched_arrays = [
        (
            idx,
            np.ascontiguousarray([float(x[0]) for x in sched], dtype=np.float64),
            np.ascontiguousarray([float(x[1]) for x in sched], dtype=np.float64),
        )
        for idx, sched in sorted(schedules_by_idx.items())
    ]

    for _ in range(n_passes):
        max_upd = 0.0
        for idx, cf_dc_arr, cf_amt_arr in sched_arrays:
            np.copyto(y_buf, y_work)

            def _err(y_cand: float) -> float:
                y_buf[idx] = y_cand
                r_cfs = np.asarray(crv.get_rates(cf_dc_arr), dtype=np.float64)
                dfs = _df_from_zero_rate_vec(r_cfs, cf_dc_arr, basis, compounding, 1)
                return float(np.dot(cf_amt_arr, dfs) - 1.0)

            cur_y = float(y_work[idx])
            lo_w, hi_w = cur_y - 0.01, cur_y + 0.01
            if _err(lo_w) * _err(hi_w) > 0.0:
                lo_w, hi_w = cur_y - 0.05, cur_y + 0.05
            new_y = float(brentq(_err, lo_w, hi_w, xtol=1e-13))
            max_upd = max(max_upd, abs(new_y - cur_y))
            y_work[idx] = new_y
            y_buf[idx] = new_y
        if max_upd < 1e-13:
            break
    return y_work.tolist()


def _solve_scheduled_pillar(
    settled_dc: List[float],
    settled_y: List[float],
    dc_v: float,
    schedule: List[Tuple[float, float]],
    basis: float,
    compounding: str,
    interp: Any,
    init_y_guess: Optional[float] = None,
) -> float:
    """Resolve a taxa zero de um vértice com cronograma de cupons dado o prefixo já calibrado."""
    last_settled = settled_dc[-1] if settled_dc else 0.0
    if len(schedule) > 1 and all(d_p <= last_settled + 1e-9 for d_p, _ in schedule[:-1]) and settled_dc:
        temp_crv = SimpleCurve(
            np.asarray(settled_dc, dtype=np.float64),
            np.asarray(settled_y, dtype=np.float64),
            interp,
        )
        cpn_dc_arr = np.ascontiguousarray([float(d_p) for d_p, _ in schedule[:-1]], dtype=np.float64)
        cpn_amt_arr = np.ascontiguousarray([float(amt_p) for _, amt_p in schedule[:-1]], dtype=np.float64)
        r_cpns = np.asarray(temp_crv.get_rates(cpn_dc_arr), dtype=np.float64)
        df_cpns = _df_from_zero_rate_vec(r_cpns, cpn_dc_arr, basis, compounding, 1)
        pv_cpns = float(np.dot(cpn_amt_arr, df_cpns))
        df_v = (1.0 - pv_cpns) / schedule[-1][1]
        return _zero_rate_from_df(df_v, dc_v, basis, compounding)
    return _solve_pillar_zero_rate(
        settled_dc, settled_y, dc_v, schedule, basis, compounding, 1, interp, init_y_guess=init_y_guess
    )


def _resolve_initial_guess_for_dcs(
    initial_guess: Optional[Any],
    dc_vals: Sequence[float],
) -> Tuple[Optional[Dict[float, float]], Optional[Any]]:
    """Converte `initial_guess` (Curva, dicionário ou sequência numérica) em mapa por DC e chute paramétrico."""
    if initial_guess is None:
        return None, None
    dc_arr = np.ascontiguousarray([float(d) for d in dc_vals], dtype=np.float64)
    if hasattr(initial_guess, "get_rates"):
        vals = np.asarray(initial_guess.get_rates(dc_arr), dtype=np.float64)
        return {float(d): float(v) for d, v in zip(dc_arr, vals)}, initial_guess
    if isinstance(initial_guess, dict):
        if not initial_guess:
            return None, None
        keys = sorted(float(k) for k in initial_guess.keys())
        vals = [float(initial_guess[k]) for k in keys]
        interp_vals = np.interp(dc_arr, keys, vals)
        return {float(d): float(v) for d, v in zip(dc_arr, interp_vals)}, None
    seq = np.asarray(initial_guess, dtype=np.float64)
    if seq.ndim == 1 and len(seq) == len(dc_arr) and len(dc_arr) not in (4, 6):
        return {float(d): float(v) for d, v in zip(dc_arr, seq)}, None
    if seq.ndim == 1 and len(seq) == len(dc_arr):
        return {float(d): float(v) for d, v in zip(dc_arr, seq)}, seq
    return None, seq


def _finalize_bootstrapped_curve(
    settled_dc: List[float],
    settled_y: List[float],
    schedules_by_idx: Dict[int, List[Tuple[float, float]]],
    basis: float,
    compounding: str,
    method_low: str,
    interp: Any,
    round_decimals: int,
    round_mode: str,
    param_guess: Optional[Any] = None,
) -> Curve:
    """Refina nós esparsos e instancia a `Curve` final conforme o método escolhido."""
    polished_y = _polish_sparse_schedules(settled_dc, settled_y, schedules_by_idx, basis, compounding, interp)
    t_nodes = np.asarray(settled_dc, dtype=np.float64)
    y_nodes = np.asarray(polished_y, dtype=np.float64)
    if method_low == "svensson":
        return SvenssonCurve.fit(t_nodes, y_nodes, day_count_basis=basis, compounding=compounding, initial_guess=param_guess)
    if method_low == "nelson_siegel":
        return NelsonSiegelCurve.fit(t_nodes, y_nodes, day_count_basis=basis, compounding=compounding, initial_guess=param_guess)
    return SimpleCurve(t_nodes, y_nodes, interp, round_decimals=round_decimals, round_mode=round_mode)


def bootstrap_ois_curve(
    pillars_dc: Sequence[Union[float, int, datetime.date, str]],
    par_rates: Sequence[float],
    convention: Union[str, float, int] = "ACT/360",
    payment_freq_months: int = 12,
    method: str = "monotone_convex",
    compounding: str = "continuous",
    futures_pillars: Optional[Sequence[Tuple[Any, ...]]] = None,
    base_date: Optional[Union[datetime.date, str]] = None,
    round_decimals: int = -1,
    round_mode: str = "round",
    convexity_sigma: float = 0.0,
    convexity_mean_reversion: float = 0.0,
    convexity_in_arrears: bool = True,
    convexity_adj_fn: Optional[Any] = None,
    initial_guess: Optional[Any] = None,
) -> Curve:
    """
    Constrói curva zero cupom OIS (SOFR, €STR, SONIA, F-TIIE) por bootstrapping
    exato de taxas de curto prazo, contratos futuros de 3M (opcional) e swaps OIS.

    Parâmetros:
    -----------
    pillars_dc : sequência de prazos em dias corridos (DC) ou datas se `base_date` informado.
    par_rates : taxas par dos instrumentos OIS em formato decimal (ex.: 0.045 para 4,50%).
    convention : 'ACT/360' (SOFR/€STR/F-TIIE), 'ACT/365' (SONIA) ou base numérica anual.
    payment_freq_months : periodicidade de pagamentos dos swaps OIS em meses (padrão: 12).
    method : 'monotone_convex' (padrão Hagan-West), 'log_linear' (padrão CME/LCH),
             'log_cubic', 'linear_360', 'nelson_siegel' ou 'svensson'.
    compounding : regime de representação da taxa zero retornada ('continuous', 'simple', 'compounded').
    futures_pillars : sequência opcional de tuplas `(dc_inicio, dc_fim, taxa_forward_ou_preco)` ou
                      `(dc_inicio, dc_fim, taxa_forward_ou_preco, accrued_factor)` para contratos em curso.
                      Se valor > 20, interpreta como preço futuro (100 - taxa_pct).
    convexity_sigma : volatilidade normal anual (ex.: 0.01 para 100 bps) usada no cálculo automático
                      do ajuste de convexidade Hull-White 1F sobre `futures_pillars`.
    convexity_mean_reversion : parâmetro de reversão à média `a` de Hull-White 1F (0.0 para Ho-Lee).
    convexity_in_arrears : True para futuros compostos in-arrears (SOFR SR3) ou False para forward-looking.
    convexity_adj_fn : função opcional `(dc_start, dc_end, fut_rate) -> ajuste` em decimal.
    """
    basis = resolve_day_count_basis(convention)
    dc_arr, r_arr = _normalize_dc_and_rates(pillars_dc, par_rates, base_date=base_date)

    method_low = str(method).strip().lower()
    raw_method = "monotone_convex" if method_low in ("nelson_siegel", "svensson") else method_low
    extrap_r = 0 if raw_method == "linear_360" else 1
    interp = make_offshore_interpolator(
        raw_method, day_count_basis=basis, compounding=compounding, extrap_left=0, extrap_right=extrap_r
    )

    freq_per_year = (12.0 / float(payment_freq_months)) if payment_freq_months > 0 else 0.0
    single_max = (max(basis, 365.25) / freq_per_year + 1.5) if freq_per_year > 0.0 else 1e9

    settled_dc: List[float] = []
    settled_y: List[float] = []
    schedules_by_idx: Dict[int, List[Tuple[float, float]]] = {}

    # Processamento sequencial dos futuros OIS caso fornecidos para a ponta curta/média
    fut_map: Dict[float, Tuple[float, float, float]] = {}
    if futures_pillars:
        for entry in sorted(futures_pillars, key=lambda x: float(x[1])):
            dc_s, dc_e, val = float(entry[0]), float(entry[1]), float(entry[2])
            acc_fac = float(entry[3]) if len(entry) >= 4 and entry[3] is not None else 1.0
            fwd_rate = (100.0 - val) / 100.0 if val > 20.0 else val
            fut_map[dc_e] = (dc_s, fwd_rate, acc_fac)

    # Combina vértices de futuros e swaps ordenados por maturidade final
    all_nodes: List[Tuple[float, str, Any]] = []
    fut_ends = set(fut_map.keys())
    for dc_v, rate_v in zip(dc_arr, r_arr):
        if float(dc_v) not in fut_ends:
            all_nodes.append((float(dc_v), "ois", float(rate_v)))
    for dc_e, (dc_s, fwd_r, acc_fac) in sorted(fut_map.items()):
        all_nodes.append((dc_e, "fut", (dc_s, fwd_r, acc_fac)))
    all_nodes.sort(key=lambda x: x[0])

    guess_map, param_guess = _resolve_initial_guess_for_dcs(initial_guess, [n[0] for n in all_nodes])

    for dc_v, kind, payload in all_nodes:
        if kind == "fut":
            dc_s, fwd_r, acc_fac = payload
            t1_ca = max(0.0, float(dc_s)) / 365.0
            t2_ca = max(t1_ca, float(dc_v) / 365.0)
            ca = 0.0
            if convexity_adj_fn is not None:
                ca = float(convexity_adj_fn(dc_s, dc_v, fwd_r))
            elif convexity_sigma > 0.0:
                ca = float(
                    sofr_convexity_adjustment_hw(
                        t1_ca,
                        t2_ca,
                        float(convexity_sigma),
                        float(convexity_mean_reversion),
                        float(fwd_r),
                        bool(convexity_in_arrears),
                        True,
                    )
                )
            eff_fwd = fwd_r - ca
            if dc_s <= 0.0:
                # Contrato spot ou já iniciado (front stub): desconta o fator total contra o accrued realizado
                df_end = float(acc_fac) / max(1e-12, 1.0 + eff_fwd * ((dc_v - dc_s) / basis))
            else:
                if not settled_dc:
                    df_start = 1.0 / (1.0 + eff_fwd * (dc_s / basis))
                else:
                    temp_crv = SimpleCurve(np.asarray(settled_dc, dtype=np.float64), np.asarray(settled_y, dtype=np.float64), interp)
                    df_start = _df_from_zero_rate(temp_crv.get_rate(dc_s), dc_s, basis, compounding)
                df_end = df_start / (1.0 + eff_fwd * ((dc_v - dc_s) / basis))
            y_sol = _zero_rate_from_df(df_end, dc_v, basis, compounding)
        else:
            par_r = float(payload)
            if dc_v <= single_max:
                df_v = 1.0 / (1.0 + par_r * (dc_v / basis))
                y_sol = _zero_rate_from_df(df_v, dc_v, basis, compounding)
            else:
                pay_dates = _coupon_schedule_dc(dc_v, freq_per_year, basis)
                schedule: List[Tuple[float, float]] = []
                prev_d = 0.0
                for j, d_pay in enumerate(pay_dates):
                    alpha = (d_pay - prev_d) / basis
                    amt = par_r * alpha + (1.0 if j == len(pay_dates) - 1 else 0.0)
                    schedule.append((d_pay, amt))
                    prev_d = d_pay

                y_sol = _solve_scheduled_pillar(
                    settled_dc,
                    settled_y,
                    dc_v,
                    schedule,
                    basis,
                    compounding,
                    interp,
                    init_y_guess=(guess_map.get(dc_v) if guess_map else None),
                )
                schedules_by_idx[len(settled_dc)] = schedule

        settled_dc.append(dc_v)
        settled_y.append(y_sol)

    return _finalize_bootstrapped_curve(
        settled_dc,
        settled_y,
        schedules_by_idx,
        basis,
        compounding,
        method_low,
        interp,
        round_decimals,
        round_mode,
        param_guess=param_guess,
    )


def bootstrap_treasury_curve(
    pillars_dc: Sequence[Union[float, int, datetime.date, str]],
    par_yields: Sequence[float],
    coupon_freq: int = 2,
    day_count_basis: Union[str, float, int] = 365.0,
    method: str = "monotone_convex",
    compounding: str = "continuous",
    base_date: Optional[Union[datetime.date, str]] = None,
    round_decimals: int = -1,
    round_mode: str = "round",
    coupon_convention: str = "auto",
    initial_guess: Optional[Any] = None,
) -> Curve:
    """
    Constrói a curva soberana de Treasuries a partir de taxas par (Bills de curto prazo e
    Notes/Bonds com cupom periódico), utilizando Monotone Convex (padrão do Tesouro dos EUA),
    Svensson (padrão do Federal Reserve Board / BCE), Nelson-Siegel, Log-Linear ou Log-Cubic.
    """
    basis = resolve_day_count_basis(day_count_basis)
    dc_arr, y_arr, mat_dates_by_dc = _normalize_dc_and_rates(
        pillars_dc, par_yields, base_date=base_date, return_dates=True
    )
    conv_cpn = str(coupon_convention).strip().lower()
    if conv_cpn not in ("auto", "icma", "proportional"):
        raise ValueError("coupon_convention deve ser 'auto', 'icma' ou 'proportional'.")
    base_dt = coerce_date(base_date) if base_date is not None else None
    use_icma = (conv_cpn == "icma") or (conv_cpn == "auto" and base_dt is not None and bool(mat_dates_by_dc))

    method_low = str(method).strip().lower()
    raw_method = "monotone_convex" if method_low in ("nelson_siegel", "svensson") else method_low
    extrap_r = 0 if raw_method == "linear_360" else 1
    interp = make_offshore_interpolator(
        raw_method, day_count_basis=basis, compounding=compounding, extrap_left=0, extrap_right=extrap_r
    )

    freq_per_year = float(max(1, int(coupon_freq)))
    single_max = max(basis, 365.25) / freq_per_year + 1.5
    settled_dc: List[float] = []
    settled_y: List[float] = []
    schedules_by_idx: Dict[int, List[Tuple[float, float]]] = {}
    guess_map, param_guess = _resolve_initial_guess_for_dcs(initial_guess, dc_arr)

    for dc_v, y_par in zip(dc_arr, y_arr):
        if dc_v <= single_max:
            # Título de período único / zero-cupom (Treasury Bill ou par de 6M)
            df_v = 1.0 / (1.0 + float(y_par) * (dc_v / basis))
            y_sol = _zero_rate_from_df(df_v, dc_v, basis, compounding)
        else:
            if use_icma and base_dt is not None and float(dc_v) in mat_dates_by_dc:
                pay_dates = _calendar_coupon_schedule_dc(base_dt, mat_dates_by_dc[float(dc_v)], int(coupon_freq))
            else:
                pay_dates = _coupon_schedule_dc(dc_v, freq_per_year, basis)
            schedule: List[Tuple[float, float]] = []
            prev_d = 0.0
            for j, d_pay in enumerate(pay_dates):
                if use_icma:
                    cpn_amt = float(y_par) / freq_per_year
                else:
                    alpha = (d_pay - prev_d) / basis
                    cpn_amt = float(y_par) * alpha
                amt = cpn_amt + (1.0 if j == len(pay_dates) - 1 else 0.0)
                schedule.append((d_pay, amt))
                prev_d = d_pay

            y_sol = _solve_scheduled_pillar(
                settled_dc,
                settled_y,
                dc_v,
                schedule,
                basis,
                compounding,
                interp,
                init_y_guess=(guess_map.get(float(dc_v)) if guess_map else None),
            )
            schedules_by_idx[len(settled_dc)] = schedule

        settled_dc.append(float(dc_v))
        settled_y.append(float(y_sol))

    return _finalize_bootstrapped_curve(
        settled_dc,
        settled_y,
        schedules_by_idx,
        basis,
        compounding,
        method_low,
        interp,
        round_decimals,
        round_mode,
        param_guess=param_guess,
    )
