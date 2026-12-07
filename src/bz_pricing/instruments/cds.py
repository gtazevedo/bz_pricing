import datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import bizdays
from bz_pricing.core.calendars import get_calendar
from bz_pricing.core.credit_core import (
    cds_flat_hazard_from_spread as _cy_cds_flat_hazard,
    cds_legs_isda as _cy_cds_legs,
    price_cds_batch as _cy_price_cds_batch,
)
from bz_pricing.core.curves import Curve, FlatCurve
from bz_pricing.instruments.credit import HazardRateCurve
from bz_pricing.instruments.offshore_bonds import (
    _ShiftedCurve,
    _curve_zero_rates_and_dfs,
    _resolve_discount_factor,
    _to_date,
)

_IMM_MONTHS = (3, 6, 9, 12)


def _normalize_cds_side(side: str) -> Tuple[str, float]:
    s = side.strip().upper().replace(" ", "_")
    if s in ("BUY", "BUYER", "BUY_PROTECTION", "LONG_PROTECTION", "PAYER"):
        return "BUY_PROTECTION", 1.0
    if s in ("SELL", "SELLER", "SELL_PROTECTION", "SHORT_PROTECTION", "RECEIVER"):
        return "SELL_PROTECTION", -1.0
    raise ValueError(f"Lado inválido para CDS/CDX: '{side}'. Use BUY_PROTECTION ou SELL_PROTECTION.")


def _prev_or_equal_imm_date(ref_date: datetime.date) -> datetime.date:
    """Retorna a data IMM (dia 20 de mar/jun/set/dez) imediatamente anterior ou igual a `ref_date`."""
    cands = [datetime.date(ref_date.year - 1, 12, 20)]
    for m in _IMM_MONTHS:
        cands.append(datetime.date(ref_date.year, m, 20))
    return max(d for d in cands if d <= ref_date)


def resolve_imm_maturity(base_date: Union[datetime.date, str], tenor_years: float = 5.0) -> datetime.date:
    """
    Resolve a data de vencimento padrão ISDA CDS2015 a partir da data-base e do prazo em anos.
    Considera ciclos semestrais de roll em 20 de março e 20 de setembro com vencimentos em 20 de junho e 20 de dezembro.
    """
    base_dt = _to_date(base_date)
    tenor_f = float(tenor_years)
    if tenor_f <= 0.0:
        raise ValueError("tenor_years deve ser estritamente positivo.")

    mar20 = datetime.date(base_dt.year, 3, 20)
    sep20 = datetime.date(base_dt.year, 9, 20)
    if mar20 <= base_dt < sep20:
        anchor = datetime.date(base_dt.year, 6, 20)
    elif base_dt >= sep20:
        anchor = datetime.date(base_dt.year, 12, 20)
    else:
        anchor = datetime.date(base_dt.year - 1, 12, 20)

    months_add = int(round(tenor_f * 12.0))
    tot_months = (anchor.year * 12 + (anchor.month - 1)) + months_add
    y_out, m0 = divmod(tot_months, 12)
    return datetime.date(y_out, m0 + 1, 20)


def generate_imm_cds_schedule(
    base_date: Union[datetime.date, str],
    maturity_date: Union[datetime.date, str],
    freq: int = 4,
    calendar_name: str = "WeekendsOnly",
    imm_schedule: bool = True,
) -> List[Tuple[datetime.date, datetime.date, int, float]]:
    """
    Gera a agenda de períodos de prêmio `(start_date, end_date, accrual_days, alpha_act360)` para CDS/CDX.
    Segue a convenção ISDA com datas trimestrais IMM (dia 20 de mar/jun/set/dez), ajuste `Following`
    nas datas intermediárias e acréscimo de 1 dia no último período de contagem ACT/360.
    """
    base_dt = _to_date(base_date)
    mat_dt = _to_date(maturity_date)
    if mat_dt <= base_dt:
        return []

    cal = get_calendar(calendar_name)
    months_step = max(1, 12 // max(1, int(freq)))
    raw_dates: List[datetime.date] = []

    if imm_schedule:
        first_unadj = _prev_or_equal_imm_date(base_dt)
        cur = first_unadj
        while cur < mat_dt:
            raw_dates.append(cur)
            tot_m = (cur.year * 12 + (cur.month - 1)) + months_step
            y_n, m0 = divmod(tot_m, 12)
            cur = datetime.date(y_n, m0 + 1, 20)
        raw_dates.append(mat_dt)
    else:
        rev: List[datetime.date] = [mat_dt]
        cur = mat_dt
        while cur > base_dt:
            tot_m = (cur.year * 12 + (cur.month - 1)) - months_step
            y_n, m0 = divmod(tot_m, 12)
            day_c = min(cur.day, 28) if (m0 + 1 == 2) else min(cur.day, 30 if (m0 + 1 in (4, 6, 9, 11)) else 31)
            cur = datetime.date(y_n, m0 + 1, day_c)
            rev.append(cur)
        raw_dates = list(reversed(rev))

    n_dates = len(raw_dates)
    if n_dates < 2:
        return []

    adj_dates: List[datetime.date] = []
    for idx, d_raw in enumerate(raw_dates):
        if idx == n_dates - 1:
            adj_dates.append(_to_date(d_raw))
        else:
            adj_dates.append(_to_date(cal.following(d_raw)))

    periods: List[Tuple[datetime.date, datetime.date, int, float]] = []
    for j in range(n_dates - 1):
        s_d = adj_dates[j]
        e_d = adj_dates[j + 1]
        if e_d <= base_dt:
            continue
        days_cnt = (e_d - s_d).days + (1 if j == n_dates - 2 else 0)
        periods.append((s_d, e_d, days_cnt, days_cnt / 360.0))
    return periods


def _cds_timing_params(
    base_dt: datetime.date,
    maturity_date: datetime.date,
    first_period_start: Optional[datetime.date],
    calendar: bizdays.Calendar,
    step_in_days: int,
    cash_settle_days: int,
    half_day_bias: bool,
) -> Tuple[float, float, float, float]:
    """Calcula `(t_prot_start, t_prot_end, t_settle, acc_alpha)` na convenção ISDA padrão."""
    stepin_dt = base_dt + datetime.timedelta(days=int(step_in_days))
    settle_dt = _to_date(calendar.offset(base_dt, int(cash_settle_days)))
    if half_day_bias:
        t_ps = max(0.0, ((stepin_dt - base_dt).days - 1) / 365.0)
        t_pe = max(t_ps, (maturity_date - base_dt).days / 365.0)
    else:
        t_ps = max(0.0, (stepin_dt - base_dt).days / 365.0)
        t_pe = max(t_ps, ((maturity_date + datetime.timedelta(days=1)) - base_dt).days / 365.0)
    t_st = max(0.0, (settle_dt - base_dt).days / 365.0)
    if first_period_start is not None and stepin_dt >= first_period_start:
        acc_days = (stepin_dt - first_period_start).days + 1
    else:
        acc_days = 0
    return t_ps, t_pe, t_st, acc_days / 360.0


def extract_df_grid_act365(
    base_date: datetime.date,
    max_date: datetime.date,
    discount_curve: Union[float, Curve],
    calendar: bizdays.Calendar,
    rate_shock: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrai grade `(t_years_act365, df_vals)` para integração ISDA em Cython."""
    max_days = max(30, (max_date - base_date).days + 10)
    max_years = max_days / 365.0

    if isinstance(discount_curve, (int, float)):
        r_eff = float(discount_curve) + float(rate_shock)
        t_grid = np.array([max_years], dtype=np.float64)
        df_grid = np.array([math.exp(-r_eff * max_years)], dtype=np.float64)
        return t_grid, df_grid

    if isinstance(discount_curve, FlatCurve):
        dummy_dt = base_date + datetime.timedelta(days=365)
        _, df_1y = _resolve_discount_factor(discount_curve, base_date, dummy_dt, calendar, "ACT/365", "auto")
        r_cont = -math.log(max(1e-15, df_1y)) + float(rate_shock)
        t_grid = np.array([max_years], dtype=np.float64)
        df_grid = np.array([math.exp(-r_cont * max_years)], dtype=np.float64)
        return t_grid, df_grid

    grid_days = list(range(1, min(32, max_days + 1), 7))
    for step_d in range(30, max_days + 1, 90):
        grid_days.append(step_d)
    if grid_days[-1] < max_days:
        grid_days.append(max_days)
    grid_days = sorted(set(grid_days))

    dc_arr = np.ascontiguousarray(grid_days, dtype=np.float64)
    t_grid = np.ascontiguousarray(dc_arr / 365.0, dtype=np.float64)

    has_conv = getattr(discount_curve, "has_convention", False) or isinstance(discount_curve, _ShiftedCurve)
    interp = getattr(discount_curve, "interpolator", None)
    basis_meta = getattr(discount_curve, "day_count_basis", None)
    if basis_meta is None and interp is not None:
        basis_meta = getattr(interp, "day_count_basis", None)
    comp_meta = getattr(discount_curve, "compounding", None)
    if comp_meta is None and interp is not None:
        comp_meta = getattr(interp, "compounding", None)
    is_non_b3 = (
        isinstance(discount_curve, _ShiftedCurve)
        or (basis_meta is not None and abs(float(basis_meta) - 252.0) > 1e-6)
        or (
            comp_meta is not None
            and str(comp_meta).strip().lower() not in ("exponential", "exponential_b3", "exp_252", "b3")
        )
    )

    if (has_conv and is_non_b3 and not (interp is not None and interp.__class__.__name__ == "FlatForward252LinearInterpolator")) and hasattr(discount_curve, "get_rates"):
        _, df_arr = _curve_zero_rates_and_dfs(discount_curve, dc_arr, t_grid)
    elif (not (has_conv and is_non_b3)) and hasattr(discount_curve, "get_rates"):
        t_query = np.ascontiguousarray(np.maximum(1.0, dc_arr), dtype=np.float64)
        r_arr = np.asarray(discount_curve.get_rates(t_query, dc_arr), dtype=np.float64)
        df_arr = np.exp(-r_arr * t_grid)
    else:
        df_arr = np.fromiter(
            (
                float(_resolve_discount_factor(discount_curve, base_date, base_date + datetime.timedelta(days=int(dc_i)), calendar, "ACT/365", "auto")[1])
                for dc_i in grid_days
            ),
            dtype=np.float64,
            count=len(grid_days),
        )

    if rate_shock != 0.0:
        df_arr = df_arr * np.exp(-float(rate_shock) * t_grid)
    df_grid = np.ascontiguousarray(np.maximum(1e-15, df_arr), dtype=np.float64)
    return t_grid, df_grid


def _hazard_nodes_act365(hazard_curve: HazardRateCurve) -> Tuple[np.ndarray, np.ndarray]:
    # Mantém a relação de tempo consistente quando a curva já está em ACT/365 (fator 1.0)
    if abs(float(hazard_curve.day_count_basis) - 365.0) < 1e-9:
        return (
            np.ascontiguousarray(hazard_curve.t_nodes, dtype=np.float64),
            np.ascontiguousarray(hazard_curve.lambda_nodes, dtype=np.float64),
        )
    if abs(float(hazard_curve.day_count_basis) - 252.0) < 1e-9:
        # Converte tempo útil/base para escala anual compatível com o eixo ACT/365 do ISDA
        t_scaled = np.ascontiguousarray(hazard_curve.t_nodes, dtype=np.float64)
        lam_scaled = np.ascontiguousarray(hazard_curve.lambda_nodes, dtype=np.float64)
        return t_scaled, lam_scaled
    t_out = np.ascontiguousarray(hazard_curve.t_nodes * (float(hazard_curve.day_count_basis) / 365.0), dtype=np.float64)
    lam_out = np.ascontiguousarray(hazard_curve.lambda_nodes * (365.0 / float(hazard_curve.day_count_basis)), dtype=np.float64)
    return t_out, lam_out


class CDS:
    """
    Credit Default Swap (Single-Name) precificado pelo modelo padrão ISDA em Cython (`nogil`).
    Suporta agenda trimestral IMM, acréscimo de cupom sobre default, liquidação D+1 / D+3,
    precificação por spread par ou `HazardRateCurve`, conversão upfront <-> spread e CS01.
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        running_coupon: float = 0.01,
        notional: float = 10_000_000.0,
        side: str = "BUY_PROTECTION",
        recovery_rate: float = 0.40,
        freq: int = 4,
        day_count: str = "ACT/360",
        calendar_name: str = "WeekendsOnly",
        imm_schedule: bool = True,
        accrued_on_default: bool = True,
        step_in_days: int = 1,
        cash_settle_days: int = 3,
        half_day_bias: bool = True,
    ):
        self.ticker = str(ticker).strip()
        self.maturity_date = _to_date(maturity_date)
        self.running_coupon = float(running_coupon)
        self.notional = float(notional)
        self.side, self.side_sign = _normalize_cds_side(side)
        self.recovery_rate = float(recovery_rate)
        self.freq = int(freq)
        self.day_count = str(day_count).strip().upper()
        self.calendar_name = str(calendar_name)
        self.calendar = get_calendar(self.calendar_name)
        self.imm_schedule = bool(imm_schedule)
        self.accrued_on_default = bool(accrued_on_default)
        self.step_in_days = int(step_in_days)
        self.cash_settle_days = int(cash_settle_days)
        self.half_day_bias = bool(half_day_bias)

    @classmethod
    def from_tenor(
        cls,
        ticker: str,
        base_date: Union[datetime.date, str],
        tenor_years: float = 5.0,
        running_coupon: float = 0.01,
        notional: float = 10_000_000.0,
        side: str = "BUY_PROTECTION",
        recovery_rate: float = 0.40,
        **kwargs: Any,
    ) -> "CDS":
        """Constrói um CDS padrão IMM calculando a data de vencimento pela convenção CDS2015."""
        mat_dt = resolve_imm_maturity(base_date, tenor_years=tenor_years)
        return cls(
            ticker=ticker,
            maturity_date=mat_dt,
            running_coupon=running_coupon,
            notional=notional,
            side=side,
            recovery_rate=recovery_rate,
            **kwargs,
        )

    def _effective_notional(self) -> float:
        return self.notional

    def schedule(self, base_date: Union[datetime.date, str]) -> pd.DataFrame:
        """Retorna a agenda de períodos de prêmio do CDS a partir da data-base."""
        periods = generate_imm_cds_schedule(
            base_date=base_date,
            maturity_date=self.maturity_date,
            freq=self.freq,
            calendar_name=self.calendar_name,
            imm_schedule=self.imm_schedule,
        )
        return pd.DataFrame(
            [
                {"start_date": s, "end_date": e, "accrual_days": d, "alpha": a}
                for s, e, d, a in periods
            ]
        )

    def _prepare_arrays(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        rate_shock: float = 0.0,
    ) -> Dict[str, Any]:
        base_dt = _to_date(base_date)
        periods = generate_imm_cds_schedule(
            base_date=base_dt,
            maturity_date=self.maturity_date,
            freq=self.freq,
            calendar_name=self.calendar_name,
            imm_schedule=self.imm_schedule,
        )
        if not periods:
            return {"empty": True, "base_dt": base_dt}

        s_arr = np.array([(s - base_dt).days / 365.0 for s, _, _, _ in periods], dtype=np.float64)
        e_arr = np.array([(e - base_dt).days / 365.0 for _, e, _, _ in periods], dtype=np.float64)
        a_arr = np.array([a for _, _, _, a in periods], dtype=np.float64)

        t_prot_start, t_prot_end, t_settle, acc_alpha = _cds_timing_params(
            base_dt,
            self.maturity_date,
            periods[0][0],
            self.calendar,
            self.step_in_days,
            self.cash_settle_days,
            self.half_day_bias,
        )

        max_dt = max(periods[-1][1], self.maturity_date + datetime.timedelta(days=2))
        df_t_grid, df_vals = extract_df_grid_act365(base_dt, max_dt, discount_curve, self.calendar, rate_shock=rate_shock)

        return {
            "empty": False,
            "base_dt": base_dt,
            "s_arr": s_arr,
            "e_arr": e_arr,
            "a_arr": a_arr,
            "df_t": df_t_grid,
            "df_v": df_vals,
            "t_prot_start": t_prot_start,
            "t_prot_end": t_prot_end,
            "t_settle": t_settle,
            "acc_alpha": acc_alpha,
        }

    def accrued_premium(self, base_date: Union[datetime.date, str]) -> float:
        """Calcula o prêmio acruado não descontado até a data de step-in na moeda do contrato."""
        base_dt = _to_date(base_date)
        periods = generate_imm_cds_schedule(
            base_date=base_dt,
            maturity_date=self.maturity_date,
            freq=self.freq,
            calendar_name=self.calendar_name,
            imm_schedule=self.imm_schedule,
        )
        if not periods:
            return 0.0
        _, _, _, acc_alpha = _cds_timing_params(
            base_dt,
            self.maturity_date,
            periods[0][0],
            self.calendar,
            self.step_in_days,
            self.cash_settle_days,
            self.half_day_bias,
        )
        return self._effective_notional() * self.running_coupon * acc_alpha

    def _eval_legs(
        self,
        prep: Dict[str, Any],
        spread_or_hazard: Union[float, HazardRateCurve],
        spread_shock: float = 0.0,
        recovery_shock: float = 0.0,
    ) -> Tuple[float, float, float, float, float, float, float, float, float]:
        rec_eff = min(0.9999, max(0.0, self.recovery_rate + float(recovery_shock)))
        not_eff = self._effective_notional()

        if isinstance(spread_or_hazard, HazardRateCurve):
            hz_t, hz_l = _hazard_nodes_act365(spread_or_hazard)
            if isinstance(spread_or_hazard, HazardRateCurve) and recovery_shock == 0.0:
                rec_eff = min(0.9999, max(0.0, spread_or_hazard.recovery_rate))
            if abs(float(spread_shock)) <= 1e-15:
                vals = _cy_cds_legs(
                    prep["s_arr"], prep["e_arr"], prep["a_arr"],
                    prep["df_t"], prep["df_v"], hz_t, hz_l,
                    prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
                    not_eff, self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
                    self.accrued_on_default, self.half_day_bias,
                )
                lam_rep = float(hz_l[0]) if len(hz_l) > 0 else 0.0
                return (*vals, lam_rep)

            # Curva de hazard multi-pilar com choque de spread: ajusta delta_lam para deslocar o par spread exatamente
            base_vals = _cy_cds_legs(
                prep["s_arr"], prep["e_arr"], prep["a_arr"],
                prep["df_t"], prep["df_v"], hz_t, hz_l,
                prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
                not_eff, self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
                self.accrued_on_default, self.half_day_bias,
            )
            target_sp = max(0.0, float(base_vals[5]) + float(spread_shock))
            lgd = max(1e-6, 1.0 - rec_eff)
            d_guess = float(spread_shock) / lgd

            def _err_dl(dl: float) -> float:
                hz_sh = np.maximum(0.0, hz_l + dl)
                sp_v = _cy_cds_legs(
                    prep["s_arr"], prep["e_arr"], prep["a_arr"],
                    prep["df_t"], prep["df_v"], hz_t, hz_sh,
                    prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
                    not_eff, self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
                    self.accrued_on_default, self.half_day_bias,
                )[5]
                return float(sp_v) - target_sp

            span = max(0.05, 3.0 * abs(d_guess))
            lo, hi = d_guess - span, d_guess + span
            while _err_dl(lo) > 0.0:
                lo -= span
            while _err_dl(hi) < 0.0:
                hi += span
            dl_opt = float(brentq(_err_dl, lo, hi, xtol=1e-12))
            hz_sh = np.ascontiguousarray(np.maximum(0.0, hz_l + dl_opt), dtype=np.float64)
            vals = _cy_cds_legs(
                prep["s_arr"], prep["e_arr"], prep["a_arr"],
                prep["df_t"], prep["df_v"], hz_t, hz_sh,
                prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
                not_eff, self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
                self.accrued_on_default, self.half_day_bias,
            )
            return (*vals, float(hz_sh[0]) if len(hz_sh) > 0 else 0.0)

        target_sp = max(0.0, float(spread_or_hazard) + float(spread_shock))
        lam_flat = float(
            _cy_cds_flat_hazard(
                target_sp, prep["s_arr"], prep["e_arr"], prep["a_arr"],
                prep["df_t"], prep["df_v"],
                prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
                self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
                self.accrued_on_default, self.half_day_bias,
            )
        )
        hz_t = np.array([max(1.0, prep["t_prot_end"])], dtype=np.float64)
        hz_l = np.array([lam_flat], dtype=np.float64)
        vals = _cy_cds_legs(
            prep["s_arr"], prep["e_arr"], prep["a_arr"],
            prep["df_t"], prep["df_v"], hz_t, hz_l,
            prep["t_prot_start"], prep["t_prot_end"], prep["t_settle"],
            not_eff, self.running_coupon, rec_eff, prep["acc_alpha"], 0.0,
            self.accrued_on_default, self.half_day_bias,
        )
        return (*vals, lam_flat)

    def price(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        spread_or_hazard: Union[float, HazardRateCurve],
        spread_shock: float = 0.0,
        rate_shock: float = 0.0,
        recovery_shock: float = 0.0,
        clean: bool = True,
    ) -> float:
        """Retorna o valor presente líquido (clean ou dirty MtM) na perspectiva da ponta do contrato."""
        prep = self._prepare_arrays(base_date, discount_curve, rate_shock=rate_shock)
        if prep["empty"]:
            return 0.0
        vals = self._eval_legs(prep, spread_or_hazard, spread_shock=spread_shock, recovery_shock=recovery_shock)
        npv_buyer = vals[7] if clean else vals[6]
        return float(self.side_sign * npv_buyer)

    def present_value(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        spread_or_hazard: Union[float, HazardRateCurve],
        spread_shock: float = 0.0,
        rate_shock: float = 0.0,
        recovery_shock: float = 0.0,
        clean: bool = True,
    ) -> float:
        return self.price(
            base_date,
            discount_curve,
            spread_or_hazard,
            spread_shock=spread_shock,
            rate_shock=rate_shock,
            recovery_shock=recovery_shock,
            clean=clean,
        )

    def par_spread(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        hazard_curve: Union[float, HazardRateCurve],
        rate_shock: float = 0.0,
        recovery_shock: float = 0.0,
    ) -> float:
        """Retorna o spread par que zera o MtM clean do contrato."""
        prep = self._prepare_arrays(base_date, discount_curve, rate_shock=rate_shock)
        if prep["empty"]:
            return 0.0
        return float(self._eval_legs(prep, hazard_curve, recovery_shock=recovery_shock)[5])

    def upfront_from_spread(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        quoted_spread: float,
        clean: bool = True,
    ) -> Dict[str, float]:
        """Converte spread par cotado em upfront financeiro e percentual do nocional."""
        prep = self._prepare_arrays(base_date, discount_curve)
        if prep["empty"]:
            return {"upfront": 0.0, "upfront_pct": 0.0, "clean_npv": 0.0, "dirty_npv": 0.0, "accrued_premium": 0.0, "rpv01": 0.0, "implied_hazard": 0.0}
        prot_pv, fee_dirty, fee_clean, acc_pv, rpv01, par_sp, dirty_b, clean_b, lam = self._eval_legs(prep, quoted_spread)
        not_eff = max(1e-12, self._effective_notional())
        upf_b = clean_b if clean else dirty_b
        return {
            "upfront": float(self.side_sign * upf_b),
            "upfront_pct": float((self.side_sign * upf_b) / not_eff),
            "clean_npv": float(self.side_sign * clean_b),
            "dirty_npv": float(self.side_sign * dirty_b),
            "accrued_premium": float(acc_pv),
            "rpv01": float(rpv01),
            "par_spread": float(par_sp),
            "implied_hazard": float(lam),
        }

    def spread_from_upfront(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        upfront_pct: float,
        clean: bool = True,
        initial_guess: Optional[float] = None,
    ) -> float:
        """Inverte o spread par cotado a partir do percentual de upfront (clean ou dirty)."""
        prep = self._prepare_arrays(base_date, discount_curve)
        if prep["empty"]:
            return 0.0
        target_pct = float(upfront_pct) * self.side_sign
        not_eff = max(1e-12, self._effective_notional())

        def _err(sp: float) -> float:
            vals = self._eval_legs(prep, max(0.0, sp))
            npv_b = vals[7] if clean else vals[6]
            return (npv_b / not_eff) - target_pct

        if initial_guess is not None:
            g = float(initial_guess)
            lo_n = max(1e-10, g * 0.70 - 1e-4)
            hi_n = min(5.0, g * 1.30 + 1e-4)
            if hi_n > lo_n and _err(lo_n) * _err(hi_n) <= 0.0:
                return float(brentq(_err, lo_n, hi_n, xtol=1e-11))

        lo, hi = 1e-6, 0.50
        while _err(lo) > 0.0 and lo > 1e-10:
            lo *= 0.1
        while _err(hi) < 0.0 and hi < 5.0:
            hi *= 2.0
        return float(brentq(_err, lo, hi, xtol=1e-11))

    def cs01(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        spread_or_hazard: Union[float, HazardRateCurve],
        bump_bp: float = 1.0,
        spread_shock: float = 0.0,
        rate_shock: float = 0.0,
    ) -> float:
        """Calcula o CS01 (variação do MtM para +1 bp no spread par)."""
        prep = self._prepare_arrays(base_date, discount_curve, rate_shock=rate_shock)
        if prep["empty"]:
            return 0.0
        bump_dec = float(bump_bp) * 1e-4
        base_npv = self._eval_legs(prep, spread_or_hazard, spread_shock=spread_shock)[7]
        up_npv = self._eval_legs(prep, spread_or_hazard, spread_shock=spread_shock + bump_dec)[7]
        return float(self.side_sign * ((up_npv - base_npv) / float(bump_bp)))

    def bucketed_cs01(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        pillar_tenors: Sequence[Union[int, float, datetime.date, str]],
        pillar_spreads: Sequence[float],
        bump_bp: float = 1.0,
    ) -> pd.DataFrame:
        """Calcula o CS01 por vértice via re-bootstrap completo da curva de hazard rate ISDA."""
        base_dt = _to_date(base_date)
        prep = self._prepare_arrays(base_dt, discount_curve)
        hz_base = HazardRateCurve.from_cds_quotes(
            base_dt,
            pillar_tenors,
            pillar_spreads,
            discount_curve,
            recovery_rate=self.recovery_rate,
            running_coupon=self.running_coupon,
            freq=self.freq,
            calendar_name=self.calendar_name,
            imm_schedule=self.imm_schedule,
            accrued_on_default=self.accrued_on_default,
            step_in_days=self.step_in_days,
            cash_settle_days=self.cash_settle_days,
        )
        base_pv = 0.0 if prep["empty"] else float(self.side_sign * self._eval_legs(prep, hz_base)[7])
        bump_dec = float(bump_bp) * 1e-4
        base_sp_list = [float(x) for x in pillar_spreads]
        rows = []
        for idx_p, (ten_p, sp_p) in enumerate(zip(pillar_tenors, pillar_spreads)):
            bumped_sp = list(base_sp_list)
            bumped_sp[idx_p] += bump_dec
            hz_up = HazardRateCurve.from_cds_quotes(
                base_dt,
                pillar_tenors,
                bumped_sp,
                discount_curve,
                recovery_rate=self.recovery_rate,
                running_coupon=self.running_coupon,
                freq=self.freq,
                calendar_name=self.calendar_name,
                imm_schedule=self.imm_schedule,
                accrued_on_default=self.accrued_on_default,
                step_in_days=self.step_in_days,
                cash_settle_days=self.cash_settle_days,
            )
            up_pv = 0.0 if prep["empty"] else float(self.side_sign * self._eval_legs(prep, hz_up)[7])
            rows.append({
                "pillar": str(ten_p),
                "quote_spread": float(sp_p),
                "cs01": (up_pv - base_pv) / float(bump_bp),
            })
        return pd.DataFrame(rows)

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        spread_or_hazard: Union[float, HazardRateCurve],
        spread_shock: float = 0.0,
        rate_shock: float = 0.0,
        recovery_shock: float = 0.0,
        bump_bp: float = 1.0,
    ) -> Dict[str, float]:
        """Retorna painel completo de valuation, pernas ISDA, RPV01, par spread, CS01, IR DV01 e JTD."""
        prep = self._prepare_arrays(base_date, discount_curve, rate_shock=rate_shock)
        if prep["empty"]:
            return {
                "clean_npv": 0.0, "dirty_npv": 0.0, "upfront": 0.0, "upfront_pct": 0.0,
                "clean_price_pct": 1.0, "protection_leg_pv": 0.0, "premium_leg_pv": 0.0,
                "accrued_premium": 0.0, "rpv01": 0.0, "par_spread": 0.0,
                "implied_hazard": 0.0, "cs01": 0.0, "ir_dv01": 0.0, "jtd": 0.0,
            }
        prot_pv, fee_dirty, fee_clean, acc_pv, rpv01, par_sp, dirty_b, clean_b, lam = self._eval_legs(
            prep, spread_or_hazard, spread_shock=spread_shock, recovery_shock=recovery_shock
        )
        not_eff = self._effective_notional()
        bump_dec = float(bump_bp) * 1e-4

        up_sp = self._eval_legs(prep, spread_or_hazard, spread_shock=spread_shock + bump_dec, recovery_shock=recovery_shock)[7]
        cs01_val = self.side_sign * ((up_sp - clean_b) / float(bump_bp))

        df_v_up = np.ascontiguousarray(
            np.maximum(1e-15, prep["df_v"] * np.exp(-1e-4 * prep["df_t"])),
            dtype=np.float64,
        )
        prep_ir = {**prep, "df_v": df_v_up}
        up_ir = self._eval_legs(prep_ir, spread_or_hazard, spread_shock=spread_shock, recovery_shock=recovery_shock)[7]
        ir_dv01 = self.side_sign * (up_ir - clean_b)

        rec_eff = min(0.9999, max(0.0, (spread_or_hazard.recovery_rate if isinstance(spread_or_hazard, HazardRateCurve) else self.recovery_rate) + float(recovery_shock)))
        clean_signed = self.side_sign * clean_b
        dirty_signed = self.side_sign * dirty_b
        jtd = self.side_sign * not_eff * (1.0 - rec_eff) - clean_signed

        return {
            "clean_npv": float(clean_signed),
            "dirty_npv": float(dirty_signed),
            "upfront": float(clean_signed),
            "upfront_pct": float(clean_signed / max(1e-12, not_eff)),
            "clean_price_pct": float(1.0 - (clean_b / max(1e-12, not_eff))),
            "protection_leg_pv": float(prot_pv),
            "premium_leg_pv": float(fee_clean),
            "accrued_premium": float(acc_pv),
            "rpv01": float(rpv01),
            "par_spread": float(par_sp),
            "implied_hazard": float(lam),
            "cs01": float(cs01_val),
            "ir_dv01": float(ir_dv01),
            "jtd": float(jtd),
        }

    def shock_spread(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        spread_or_hazard: Union[float, HazardRateCurve],
        spread_shocks_bps: Sequence[float],
    ) -> pd.DataFrame:
        """Avalia uma grade de choques de spread (em bps) e retorna MtM, PnL e CS01."""
        prep = self._prepare_arrays(base_date, discount_curve)
        base_clean = 0.0 if prep["empty"] else float(self.side_sign * self._eval_legs(prep, spread_or_hazard)[7])
        rows = []
        for sh_bp in spread_shocks_bps:
            sh_dec = float(sh_bp) * 1e-4
            if prep["empty"]:
                rows.append({"shock_bps": float(sh_bp), "par_spread": 0.0, "clean_npv": 0.0, "dirty_npv": 0.0, "pnl": 0.0})
                continue
            vals = self._eval_legs(prep, spread_or_hazard, spread_shock=sh_dec)
            c_npv = float(self.side_sign * vals[7])
            d_npv = float(self.side_sign * vals[6])
            rows.append({
                "shock_bps": float(sh_bp),
                "par_spread": float(vals[5]),
                "clean_npv": c_npv,
                "dirty_npv": d_npv,
                "pnl": c_npv - base_clean,
            })
        return pd.DataFrame(rows)


class CDX(CDS):
    """
    Índice padronizado de Credit Default Swaps (CDX.NA.IG, CDX.NA.HY, CDX.EM, iTraxx)
    com suporte a fator de índice por defaults acumulados e avaliação intrínseca por constituintes.
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        running_coupon: float = 0.01,
        notional: float = 10_000_000.0,
        side: str = "BUY_PROTECTION",
        recovery_rate: float = 0.40,
        series: Optional[int] = None,
        version: int = 1,
        index_factor: Optional[float] = None,
        n_constituents: int = 125,
        defaulted_count: int = 0,
        constituents: Optional[Union[Sequence[Dict[str, Any]], pd.DataFrame]] = None,
        freq: int = 4,
        day_count: str = "ACT/360",
        calendar_name: str = "WeekendsOnly",
        imm_schedule: bool = True,
        accrued_on_default: bool = True,
        step_in_days: int = 1,
        cash_settle_days: int = 3,
        half_day_bias: bool = True,
    ):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            running_coupon=running_coupon,
            notional=notional,
            side=side,
            recovery_rate=recovery_rate,
            freq=freq,
            day_count=day_count,
            calendar_name=calendar_name,
            imm_schedule=imm_schedule,
            accrued_on_default=accrued_on_default,
            step_in_days=step_in_days,
            cash_settle_days=cash_settle_days,
            half_day_bias=half_day_bias,
        )
        self.series = series
        self.version = int(version)
        self.n_constituents = max(1, int(n_constituents))
        self.defaulted_count = max(0, int(defaulted_count))
        self.constituents_df = self._normalize_constituents(constituents)

        if index_factor is not None:
            self.index_factor = min(1.0, max(0.0, float(index_factor)))
        elif self.constituents_df is not None and not self.constituents_df.empty:
            active_w = self.constituents_df.loc[~self.constituents_df["defaulted"], "weight"].sum()
            tot_w = self.constituents_df["weight"].sum()
            self.index_factor = min(1.0, max(0.0, float(active_w / tot_w) if tot_w > 0.0 else 0.0))
        else:
            self.index_factor = max(0.0, float(self.n_constituents - self.defaulted_count) / float(self.n_constituents))

    def _normalize_constituents(
        self,
        constituents: Optional[Union[Sequence[Dict[str, Any]], pd.DataFrame]],
    ) -> Optional[pd.DataFrame]:
        if constituents is None:
            return None
        df = constituents.copy() if isinstance(constituents, pd.DataFrame) else pd.DataFrame(list(constituents))
        if df.empty:
            return None
        if "ticker" not in df.columns:
            df["ticker"] = [f"NAME_{i}" for i in range(len(df))]
        if "weight" not in df.columns:
            df["weight"] = 1.0 / len(df)
        if "defaulted" not in df.columns:
            df["defaulted"] = False
        df["defaulted"] = df["defaulted"].astype(bool)
        if "recovery" not in df.columns:
            df["recovery"] = self.recovery_rate
        if "spread" not in df.columns:
            df["spread"] = np.nan
        return df.reset_index(drop=True)

    @property
    def effective_notional(self) -> float:
        return self.notional * self.index_factor

    def _effective_notional(self) -> float:
        return self.effective_notional

    def apply_default(
        self,
        constituent_name: Optional[str] = None,
        count: int = 1,
        auction_recovery: Optional[float] = None,
    ) -> Tuple[float, "CDX"]:
        """
        Registra o evento de crédito de um ou mais constituintes e retorna
        `(cash_settlement_amount, novo_cdx)` com fator de índice ajustado.
        """
        rec_use = float(self.recovery_rate if auction_recovery is None else auction_recovery)
        if self.constituents_df is not None and not self.constituents_df.empty:
            df_new = self.constituents_df.copy()
            tot_w = float(df_new["weight"].sum())
            if constituent_name is not None:
                mask = (df_new["ticker"] == constituent_name) & (~df_new["defaulted"])
            else:
                active_idx = df_new.index[~df_new["defaulted"]][: int(count)]
                mask = df_new.index.isin(active_idx)
            lost_w = float(df_new.loc[mask, "weight"].sum())
            df_new.loc[mask, "defaulted"] = True
            frac_lost = lost_w / tot_w if tot_w > 0.0 else 0.0
            new_factor = max(0.0, self.index_factor - frac_lost)
            new_def_cnt = int(df_new["defaulted"].sum())
        else:
            df_new = None
            step_cnt = max(0, int(count))
            frac_lost = min(self.index_factor, step_cnt / float(self.n_constituents))
            new_factor = max(0.0, self.index_factor - frac_lost)
            new_def_cnt = min(self.n_constituents, self.defaulted_count + step_cnt)

        cash_settlement = self.side_sign * (self.notional * frac_lost) * (1.0 - rec_use)
        updated = CDX(
            ticker=self.ticker,
            maturity_date=self.maturity_date,
            running_coupon=self.running_coupon,
            notional=self.notional,
            side=self.side,
            recovery_rate=self.recovery_rate,
            series=self.series,
            version=self.version + 1,
            index_factor=new_factor,
            n_constituents=self.n_constituents,
            defaulted_count=new_def_cnt,
            constituents=df_new,
            freq=self.freq,
            day_count=self.day_count,
            calendar_name=self.calendar_name,
            imm_schedule=self.imm_schedule,
            accrued_on_default=self.accrued_on_default,
            step_in_days=self.step_in_days,
            cash_settle_days=self.cash_settle_days,
            half_day_bias=self.half_day_bias,
        )
        return float(cash_settlement), updated

    def intrinsic_valuation(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        constituent_spreads: Optional[Union[Sequence[float], Dict[str, float]]] = None,
        spread_shock: float = 0.0,
        rate_shock: float = 0.0,
        recovery_shock: float = 0.0,
        _prep: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Avalia o valor intrínseco do CDX somando a precificação em lote Cython dos constituintes ativos."""
        prep = _prep if _prep is not None else self._prepare_arrays(base_date, discount_curve, rate_shock=0.0)
        if prep["empty"]:
            return {
                "intrinsic_clean_npv": 0.0, "intrinsic_dirty_npv": 0.0,
                "intrinsic_par_spread": 0.0, "intrinsic_cs01": 0.0,
                "active_constituents": 0, "defaulted_constituents": self.defaulted_count,
                "constituents_df": pd.DataFrame(),
            }

        if self.constituents_df is not None and not self.constituents_df.empty:
            df_c = self.constituents_df.copy()
        else:
            n_c = self.n_constituents
            df_c = pd.DataFrame({
                "ticker": [f"{self.ticker}_C{i}" for i in range(n_c)],
                "weight": np.full(n_c, 1.0 / n_c, dtype=np.float64),
                "defaulted": np.arange(n_c) < self.defaulted_count,
                "recovery": np.full(n_c, self.recovery_rate, dtype=np.float64),
                "spread": np.full(n_c, np.nan, dtype=np.float64),
            })

        if isinstance(constituent_spreads, dict):
            df_c["spread"] = df_c["ticker"].map(constituent_spreads).fillna(df_c["spread"])
        elif constituent_spreads is not None:
            sp_arr = np.asarray(constituent_spreads, dtype=np.float64)
            if len(sp_arr) != len(df_c):
                raise ValueError("constituent_spreads deve possuir o mesmo tamanho que o número de constituintes.")
            df_c["spread"] = sp_arr

        active_df = df_c[~df_c["defaulted"]].copy()
        if active_df.empty:
            return {
                "intrinsic_clean_npv": 0.0, "intrinsic_dirty_npv": 0.0,
                "intrinsic_par_spread": 0.0, "intrinsic_cs01": 0.0,
                "active_constituents": 0, "defaulted_constituents": int(df_c["defaulted"].sum()),
                "constituents_df": pd.DataFrame(),
            }

        tot_w = float(df_c["weight"].sum())
        not_arr = np.ascontiguousarray(self.notional * (active_df["weight"].to_numpy(dtype=np.float64) / tot_w), dtype=np.float64)
        rec_arr = np.ascontiguousarray(active_df["recovery"].to_numpy(dtype=np.float64), dtype=np.float64)
        sp_arr = np.ascontiguousarray(np.nan_to_num(active_df["spread"].to_numpy(dtype=np.float64), nan=self.running_coupon), dtype=np.float64)

        m_act = len(active_df)
        n_per = len(prep["s_arr"])
        sched_offsets = np.arange(0, (m_act + 1) * n_per, n_per, dtype=np.int32)
        df_len = len(prep["df_t"])
        df_offsets = np.arange(0, (m_act + 1) * df_len, df_len, dtype=np.int32)
        hz_offsets = np.zeros(m_act + 1, dtype=np.int32)

        cl_arr, dt_arr, cs_arr, _, rpv_arr, _ = _cy_price_cds_batch(
            not_arr,
            np.full(m_act, self.running_coupon, dtype=np.float64),
            rec_arr,
            np.full(m_act, self.side_sign, dtype=np.float64),
            np.full(m_act, prep["t_prot_start"], dtype=np.float64),
            np.full(m_act, prep["t_prot_end"], dtype=np.float64),
            np.full(m_act, prep["t_settle"], dtype=np.float64),
            np.full(m_act, prep["acc_alpha"], dtype=np.float64),
            sp_arr,
            np.full(m_act, 1 if self.accrued_on_default else 0, dtype=np.int32),
            np.full(m_act, 1 if self.half_day_bias else 0, dtype=np.int32),
            sched_offsets,
            np.tile(prep["s_arr"], m_act),
            np.tile(prep["e_arr"], m_act),
            np.tile(prep["a_arr"], m_act),
            df_offsets,
            np.tile(prep["df_t"], m_act),
            np.tile(prep["df_v"], m_act),
            hz_offsets,
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.full(m_act, float(rate_shock), dtype=np.float64),
            np.full(m_act, float(spread_shock), dtype=np.float64),
            np.full(m_act, float(recovery_shock), dtype=np.float64),
            True,
        )

        # Par spread intrínseco agregado preserva igualdade soma(NPV_i) = 0 no par spread do índice
        tot_clean = float(np.sum(cl_arr))
        tot_dirty = float(np.sum(dt_arr))
        tot_cs01 = float(np.sum(cs_arr))
        weighted_rpv01 = float(np.sum(not_arr * rpv_arr))
        intrinsic_sp = (
            self.running_coupon + ((self.side_sign * tot_clean) / weighted_rpv01)
            if weighted_rpv01 > 1e-12
            else 0.0
        )

        active_df["clean_npv"] = cl_arr
        active_df["dirty_npv"] = dt_arr
        active_df["cs01"] = cs_arr
        active_df["rpv01"] = rpv_arr
        return {
            "intrinsic_clean_npv": tot_clean,
            "intrinsic_dirty_npv": tot_dirty,
            "intrinsic_par_spread": float(intrinsic_sp),
            "intrinsic_cs01": tot_cs01,
            "active_constituents": m_act,
            "defaulted_constituents": int(df_c["defaulted"].sum()),
            "constituents_df": active_df,
        }

    def index_basis(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        index_spread: float,
        constituent_spreads: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    ) -> Dict[str, float]:
        """Compara o spread e o MtM cotados do índice contra a cesta intrínseca de constituintes."""
        prep = self._prepare_arrays(base_date, discount_curve, rate_shock=0.0)
        idx_npv = 0.0 if prep["empty"] else float(self.side_sign * self._eval_legs(prep, float(index_spread))[7])
        intr = self.intrinsic_valuation(
            base_date,
            discount_curve,
            constituent_spreads=constituent_spreads,
            _prep=prep,
        )
        intr_sp = float(intr["intrinsic_par_spread"])
        return {
            "index_spread": float(index_spread),
            "intrinsic_spread": intr_sp,
            "basis_bps": float((float(index_spread) - intr_sp) * 1e4),
            "index_npv": float(idx_npv),
            "intrinsic_npv": float(intr["intrinsic_clean_npv"]),
            "basis_pv": float(idx_npv - intr["intrinsic_clean_npv"]),
        }
