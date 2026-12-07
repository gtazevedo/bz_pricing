import calendar
import datetime
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from bz_pricing.core.calendars import coerce_date as _to_date, get_calendar
from bz_pricing.core.credit_core import risky_bond_pv as _cy_risky_bond_pv
from bz_pricing.core.curves import Curve
from bz_pricing.core.discount import (
    Compounding,
    df_from_zero_rate,
    evaluate_cashflows_flat_rate,
)
from bz_pricing.instruments._solver_utils import brentq_warm


def _is_end_of_month(d: datetime.date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _add_months(d: datetime.date, months: int, end_of_month: bool = False) -> datetime.date:
    total_m = (d.year * 12 + (d.month - 1)) + months
    year = total_m // 12
    month = (total_m % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if (end_of_month or d.day > last_day) else d.day
    return datetime.date(year, month, day)


def _days_30_360_us(d1: datetime.date, d2: datetime.date) -> int:
    dd1 = 30 if d1.day == 31 else d1.day
    dd2 = 30 if (d2.day == 31 and dd1 == 30) else d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _normalize_day_count(convention: str) -> str:
    c = str(convention).strip().upper().replace(" ", "_")
    aliases = {
        "ACT/ACT": "ACT/ACT_ICMA",
        "ACT/ACT_ISMA": "ACT/ACT_ICMA",
        "ACT/ACT_ICMA": "ACT/ACT_ICMA",
        "ISMA": "ACT/ACT_ICMA",
        "ICMA": "ACT/ACT_ICMA",
        "30/360": "30/360",
        "THIRTY_360": "30/360",
        "30/360_US": "30/360",
        "ACT/365": "ACT/365",
        "ACT/365F": "ACT/365",
        "ACT/365_FIXED": "ACT/365",
        "ACT/360": "ACT/360",
    }
    if c not in aliases:
        raise ValueError(
            f"Convenção de contagem de dias '{convention}' não suportada. "
            "Use 'ACT/ACT_ICMA', '30/360', 'ACT/365' ou 'ACT/360'."
        )
    return aliases[c]


def _year_fraction_bond(
    d1: datetime.date,
    d2: datetime.date,
    day_count: str,
    freq: int,
    ref_start: Optional[datetime.date] = None,
    ref_end: Optional[datetime.date] = None,
) -> float:
    if d2 <= d1:
        return 0.0
    dc = _normalize_day_count(day_count)
    if dc == "ACT/360":
        return float((d2 - d1).days) / 360.0
    if dc == "ACT/365":
        return float((d2 - d1).days) / 365.0
    if dc == "30/360":
        return float(_days_30_360_us(d1, d2)) / 360.0
    # ACT/ACT_ICMA: fração do período contratual dividida pela frequência anual
    if ref_start is not None and ref_end is not None and ref_end > ref_start:
        denom = float((ref_end - ref_start).days)
        return float((d2 - d1).days) / (denom * float(freq))
    return float((d2 - d1).days) / 365.25


def _modified_following(cal: Any, dt: datetime.date) -> datetime.date:
    adj = _to_date(cal.following(dt))
    if adj.month != dt.month:
        # Volta para o último dia útil anterior dentro do mesmo mês
        prev_fn = getattr(cal, "preceding", None)
        if prev_fn is not None:
            return _to_date(prev_fn(dt))
        cur = dt - datetime.timedelta(days=1)
        while not cal.isbizday(cur):
            cur -= datetime.timedelta(days=1)
        return cur
    return adj


def _generate_schedule_dates(
    start_date: datetime.date,
    maturity_date: datetime.date,
    payment_freq_months: int,
    cal: Any = None,
    date_adjustment: str = "modified_following",
) -> List[datetime.date]:
    """Gera sequência de datas [start_date, ..., maturity_date] regressivamente pelo período em meses."""
    if payment_freq_months <= 0:
        dates = [start_date, maturity_date]
    else:
        eom = _is_end_of_month(maturity_date)
        raw: List[datetime.date] = [maturity_date]
        k = 1
        while True:
            prev_dt = _add_months(maturity_date, -k * int(payment_freq_months), end_of_month=eom)
            if prev_dt <= start_date:
                break
            raw.append(prev_dt)
            k += 1
        raw.append(start_date)
        raw.reverse()
        dates = raw

    adj_norm = str(date_adjustment).strip().lower()
    if cal is None or adj_norm in ("unadjusted", "none"):
        return sorted(set(dates))

    out: List[datetime.date] = [dates[0]]
    for d in dates[1:]:
        if adj_norm == "following":
            adj = _to_date(cal.following(d))
        else:
            adj = _modified_following(cal, d)
        if adj > out[-1]:
            out.append(adj)
    return out


class _ShiftedCurve(Curve):
    """Envoltório leve de deslocamento paralelo (+shift) preservando metadados de convenção."""

    def __init__(self, base_curve: Curve, shift: float, default_basis: float = 365.0):
        super().__init__()
        self._base = base_curve
        self._shift = float(shift)
        self._default_basis = float(default_basis)

    @property
    def has_convention(self):
        return bool(getattr(self._base, "has_convention", False) or self.day_count_basis is not None)

    @property
    def interpolator(self):
        return getattr(self._base, "interpolator", None)

    @property
    def day_count_basis(self):
        b = getattr(self._base, "day_count_basis", None)
        if b is not None:
            return float(b)
        interp = self.interpolator
        if interp is not None and hasattr(interp, "day_count_basis"):
            return float(interp.day_count_basis)
        return None

    @property
    def compounding(self):
        c = getattr(self._base, "compounding", None)
        if c is not None:
            return c
        interp = self.interpolator
        if interp is not None and hasattr(interp, "compounding"):
            return interp.compounding
        return None

    @property
    def freq(self):
        f = getattr(self._base, "freq", None)
        if f is not None:
            return f
        interp = self.interpolator
        if interp is not None and hasattr(interp, "freq"):
            return interp.freq
        return 1

    def get_rate(self, t: float, t_sec: float = 0.0) -> float:
        return float(self._base.get_rate(t, t_sec)) + self._shift

    def discount_factor(self, t: float, t_sec: float = 0.0) -> float:
        if t <= 0.0:
            return 1.0
        interp = self.interpolator
        if interp is not None and interp.__class__.__name__ == "FlatForward252LinearInterpolator":
            r_sh = self.get_rate(float(t), float(t_sec))
            dc_use = float(t_sec) if float(t_sec) > 0.0 else float(t)
            return 1.0 / max(1e-12, 1.0 + r_sh * (dc_use / 360.0))
        basis = self.day_count_basis or self._default_basis
        tau = float(t) / float(basis)
        _, df_base = _curve_zero_rate_and_df(self._base, float(t), tau)
        return float(df_base) * math.exp(-self._shift * tau)


def _resolve_discount_factor(
    rate_or_curve: Union[float, Curve],
    base_dt: datetime.date,
    target_dt: datetime.date,
    cal: Any,
    day_count: str = "ACT/360",
    rate_compounding: str = "auto",
) -> Tuple[float, float]:
    """Calcula (taxa, fator_desconto) entre base_dt e target_dt em convenções onshore ou offshore."""
    if target_dt <= base_dt:
        return 0.0, 1.0
    dc_upper = str(day_count).strip().upper()
    is_bus252 = dc_upper in ("BUS/252", "DU/252")
    dc_days = float((target_dt - base_dt).days)
    if is_bus252:
        du_days = max(0, int(cal.bizdays(base_dt, target_dt)))
        tau = float(du_days) / 252.0
    else:
        du_days = 0
        tau = _year_fraction_bond(base_dt, target_dt, day_count, freq=1)

    comp = str(rate_compounding).strip().lower()
    if isinstance(rate_or_curve, Curve):
        has_conv = getattr(rate_or_curve, "has_convention", False) or isinstance(rate_or_curve, _ShiftedCurve)
        interp = getattr(rate_or_curve, "interpolator", None)
        basis_meta = getattr(rate_or_curve, "day_count_basis", None)
        if basis_meta is None and interp is not None:
            basis_meta = getattr(interp, "day_count_basis", None)
        comp_meta = getattr(rate_or_curve, "compounding", None)
        if comp_meta is None and interp is not None:
            comp_meta = getattr(interp, "compounding", None)
        is_non_b3 = (
            isinstance(rate_or_curve, _ShiftedCurve)
            or (basis_meta is not None and abs(float(basis_meta) - 252.0) > 1e-6)
            or (
                comp_meta is not None
                and str(comp_meta).strip().lower() not in ("exponential", "exponential_b3", "exp_252", "b3")
            )
        )
        if has_conv and is_non_b3:
            if interp is not None and interp.__class__.__name__ == "FlatForward252LinearInterpolator":
                du_q = max(1, int(cal.bizdays(base_dt, target_dt)))
                r_val = float(rate_or_curve.get_rate(float(du_q), dc_days))
                return r_val, float(rate_or_curve.discount_factor(float(du_q), dc_days))
            return _curve_zero_rate_and_df(rate_or_curve, dc_days, tau)

        t_query = float(max(1, du_days)) if is_bus252 else float(max(1.0, dc_days))
        r_val = float(rate_or_curve.get_rate(t_query, dc_days))
    else:
        r_val = float(rate_or_curve)

    if comp == "auto":
        comp_eff = "exponential_252" if is_bus252 else "continuous"
    else:
        comp_eff = comp

    if comp_eff not in (
        "continuous", "cont", "simple", "simple_linear", "linear",
        "exponential_252", "exponential", "exponential_b3", "exp_252", "b3",
    ):
        raise ValueError(
            f"rate_compounding inválido: '{rate_compounding}'. "
            "Use 'auto', 'exponential_252', 'continuous' ou 'simple'."
        )
    df = float(df_from_zero_rate(r_val, tau, 1.0, comp_eff, 1))
    return r_val, df


def _curve_zero_rate_and_df(curve: Curve, dc: float, tau_fallback: float) -> Tuple[float, float]:
    """Avalia a curva zero offshore (SimpleCurve, ParametricCurve ou FlatCurve) no prazo dc."""
    if dc <= 0.0:
        return 0.0, 1.0
    if getattr(curve, "has_convention", False) or isinstance(curve, _ShiftedCurve):
        df = float(curve.discount_factor(float(dc)))
        r = float(curve.get_rate(float(dc), float(dc)))
        return r, df

    interp = getattr(curve, "interpolator", None)
    if interp is not None and hasattr(interp, "day_count_basis"):
        basis = float(interp.day_count_basis)
        comp = str(interp.compounding).strip().lower()
        freq = int(getattr(interp, "freq", 1))
        r = float(curve.get_rate(float(dc), float(dc)))
        return r, float(df_from_zero_rate(r, float(dc), basis, comp, freq))

    r = float(curve.get_rate(float(dc), float(dc)))
    return r, float(df_from_zero_rate(r, max(0.0, tau_fallback), 1.0, "continuous", 1))


def _curve_zero_rates_and_dfs(
    curve: Curve, dc_arr: np.ndarray, tau_fallback_arr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Avalia taxas zero e fatores de desconto em lote na curva offshore."""
    n = len(dc_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    dc_f = np.ascontiguousarray(dc_arr, dtype=np.float64)
    r_arr = np.ascontiguousarray(curve.get_rates(dc_f), dtype=np.float64)
    if getattr(curve, "has_convention", False) or isinstance(curve, _ShiftedCurve):
        if hasattr(curve, "discount_factors"):
            df_arr = np.ascontiguousarray(curve.discount_factors(dc_f), dtype=np.float64)
        else:
            df_arr = np.fromiter(
                (float(curve.discount_factor(float(d))) for d in dc_f),
                dtype=np.float64,
                count=n,
            )
    else:
        interp = getattr(curve, "interpolator", None)
        if interp is not None and hasattr(interp, "day_count_basis"):
            basis = float(interp.day_count_basis)
            comp = str(interp.compounding).strip().lower()
            freq = int(getattr(interp, "freq", 1))
            if comp in ("continuous", "cont"):
                df_arr = np.exp(-r_arr * (dc_f / basis))
            elif comp == "simple":
                df_arr = 1.0 / (1.0 + r_arr * (dc_f / basis))
            elif comp == "compound_annual":
                df_arr = np.power(1.0 + r_arr / float(freq), -float(freq) * (dc_f / basis))
            else:
                df_arr = np.fromiter(
                    (float(df_from_zero_rate(float(rv), float(dv), basis, comp, freq)) for rv, dv in zip(r_arr, dc_f)),
                    dtype=np.float64,
                    count=n,
                )
        else:
            df_arr = np.exp(-r_arr * np.maximum(0.0, np.asarray(tau_fallback_arr, dtype=np.float64)))

    zero_mask = dc_f <= 0.0
    if np.any(zero_mask):
        r_arr[zero_mask] = 0.0
        df_arr[zero_mask] = 1.0
    return r_arr, df_arr


def _coerce_cpi_series(cpi_history: Any) -> pd.Series:
    if isinstance(cpi_history, pd.Series):
        s = cpi_history.copy()
        s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    elif isinstance(cpi_history, dict):
        s = pd.Series(list(cpi_history.values()), index=pd.to_datetime(list(cpi_history.keys())), dtype=float)
        s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    elif isinstance(cpi_history, pd.DataFrame):
        d_col = next((c for c in cpi_history.columns if str(c).lower() in ("date", "data", "month", "mes")), cpi_history.columns[0])
        v_col = next((c for c in cpi_history.columns if str(c).lower() in ("value", "valor", "cpi", "index", "indice")), cpi_history.columns[-1])
        s = pd.Series(cpi_history[v_col].astype(float).values, index=pd.to_datetime(cpi_history[d_col]).dt.to_period("M").dt.to_timestamp())
    else:
        raise TypeError(f"Formato não suportado para cpi_history: {type(cpi_history)}")
    return s[~s.index.duplicated(keep="last")].astype(float).sort_index()


def _interpolate_ust_par_curve(curve_or_points: Any, target_years: float, target_dc: float) -> float:
    if isinstance(curve_or_points, (int, float)):
        return float(curve_or_points)
    if hasattr(curve_or_points, "get_rate"):
        # Curva zerada ou par em dias corridos
        if getattr(curve_or_points, "has_convention", False) or (
            getattr(curve_or_points, "interpolator", None) is not None
            and hasattr(curve_or_points.interpolator, "day_count_basis")
        ):
            return float(curve_or_points.get_rate(float(target_dc), float(target_dc)))
        return float(curve_or_points.get_rate(float(target_dc)))
    if isinstance(curve_or_points, dict):
        pts = sorted((float(k), float(v)) for k, v in curve_or_points.items())
    elif isinstance(curve_or_points, (pd.Series, pd.DataFrame)):
        if isinstance(curve_or_points, pd.Series):
            pts = sorted((float(k), float(v)) for k, v in curve_or_points.items())
        else:
            x_c = next((c for c in curve_or_points.columns if str(c).lower() in ("years", "tenor", "prazo", "dc", "maturity")), curve_or_points.columns[0])
            y_c = next((c for c in curve_or_points.columns if str(c).lower() in ("yield", "rate", "taxa", "par")), curve_or_points.columns[-1])
            pts = sorted((float(r[x_c]), float(r[y_c])) for _, r in curve_or_points.iterrows())
    else:
        pts = sorted((float(x), float(y)) for x, y in curve_or_points)
    if not pts:
        raise ValueError("Série de rendimentos do benchmark Treasury não pode estar vazia.")
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    # Se eixo estiver em dias (> 50), usa target_dc; caso contrário, anos
    query_x = float(target_dc) if xs.max() > 50.0 else float(target_years)
    return float(np.interp(query_x, xs, ys))


class USTreasuryBill:
    """
    Treasury Bill dos EUA precificada integralmente offline em base ACT/360.
    Suporta conversão entre taxa de desconto bancário, preço limpo/sujo por 100 de face,
    rendimento Money Market, Bond Equivalent Yield (31 CFR Part 356) e desconto por curva zero.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        face_value: float = 100.0,
        calendar_name: str = "US",
        holidays: Any = None,
    ):
        self.maturity_date = _to_date(maturity_date)
        self.face_value = float(face_value)
        self.calendar = get_calendar(calendar_name, holidays=holidays)

    def settlement_date(self, trade_date: Union[datetime.date, str], settlement_days: int = 1) -> datetime.date:
        return _to_date(self.calendar.offset(_to_date(trade_date), int(settlement_days)))

    def dc(self, base_date: Union[datetime.date, str]) -> int:
        return max(0, int((self.maturity_date - _to_date(base_date)).days))

    def price_per_100(self, base_date: Union[datetime.date, str], discount_rate: float) -> float:
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return 100.0
        return 100.0 * (1.0 - float(discount_rate) * (dc_val / 360.0))

    def discount_rate_from_price(self, base_date: Union[datetime.date, str], price_per_100: float) -> float:
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return 0.0
        return (1.0 - float(price_per_100) / 100.0) * (360.0 / float(dc_val))

    def money_market_yield(self, base_date: Union[datetime.date, str], discount_rate: float) -> float:
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return 0.0
        denom = 1.0 - float(discount_rate) * (dc_val / 360.0)
        if denom <= 0.0:
            raise ValueError("Taxa de desconto resulta em preço não positivo para o prazo informado.")
        return float(discount_rate) / denom

    def bond_equivalent_yield(self, base_date: Union[datetime.date, str], discount_rate: float) -> float:
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return 0.0
        p100 = self.price_per_100(base_date, discount_rate)
        if p100 <= 0.0:
            raise ValueError("Preço implícito não positivo para cálculo de BEY.")
        if dc_val <= 182:
            return ((100.0 - p100) / p100) * (365.0 / float(dc_val))
        t = float(dc_val) / 365.0
        disc_term = t * t - (2.0 * t - 1.0) * (1.0 - 100.0 / p100)
        if disc_term < 0.0:
            raise ValueError("Não há raiz real para o Bond Equivalent Yield neste preço.")
        return (-2.0 * t + 2.0 * math.sqrt(disc_term)) / (2.0 * t - 1.0)

    def cashflow_table(
        self,
        base_date: Union[datetime.date, str],
        discount_rate: Optional[float] = None,
        discount_curve: Optional[Curve] = None,
    ) -> pd.DataFrame:
        base_dt = _to_date(base_date)
        dc_val = self.dc(base_dt)
        if dc_val <= 0:
            return pd.DataFrame(columns=["data_fluxo", "dc", "tipo", "fluxo_nominal", "taxa", "fator_desconto", "valor_presente"])

        if discount_curve is not None:
            r_val, df_val = _curve_zero_rate_and_df(discount_curve, float(dc_val), dc_val / 360.0)
        elif discount_rate is not None:
            r_val = float(discount_rate)
            df_val = max(0.0, 1.0 - r_val * (dc_val / 360.0))
        else:
            raise ValueError("Informe 'discount_rate' ou 'discount_curve'.")

        pv = self.face_value * df_val
        return pd.DataFrame([{
            "data_fluxo": self.maturity_date,
            "dc": dc_val,
            "tipo": "Principal",
            "fluxo_nominal": self.face_value,
            "taxa": r_val,
            "fator_desconto": df_val,
            "valor_presente": pv,
        }])

    def present_value(
        self,
        base_date: Union[datetime.date, str],
        discount_rate: Optional[float] = None,
        discount_curve: Optional[Curve] = None,
    ) -> float:
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return self.face_value
        if discount_curve is not None:
            _, df_val = _curve_zero_rate_and_df(discount_curve, float(dc_val), dc_val / 360.0)
            return self.face_value * df_val
        if discount_rate is not None:
            return self.face_value * (self.price_per_100(base_date, discount_rate) / 100.0)
        raise ValueError("Informe 'discount_rate' ou 'discount_curve'.")

    def dv01(self, base_date: Union[datetime.date, str], discount_rate: float) -> float:
        """Sensibilidade do PV por 1 bp na taxa de desconto bancário ACT/360."""
        dc_val = self.dc(base_date)
        if dc_val <= 0:
            return 0.0
        return self.face_value * (dc_val / 360.0) * 1e-4

    def risk_metrics(self, base_date: Union[datetime.date, str], discount_rate: float) -> Dict[str, float]:
        dc_val = self.dc(base_date)
        p100 = self.price_per_100(base_date, discount_rate)
        bey = self.bond_equivalent_yield(base_date, discount_rate)
        mm = self.money_market_yield(base_date, discount_rate)
        pv = self.face_value * (p100 / 100.0)
        return {
            "dc": float(dc_val),
            "price_per_100": float(p100),
            "present_value": float(pv),
            "discount_rate": float(discount_rate),
            "money_market_yield": float(mm),
            "bond_equivalent_yield": float(bey),
            "dv01_discount": float(self.dv01(base_date, discount_rate)),
        }


class USTreasuryNoteBond:
    """
    US Treasury Note ou Bond prefixada com cupons semestrais em convenção ACT/ACT ICMA.
    Suporta preço limpo/sujo, juros acruados exatos, Street YTM, duration, convexidade e curva zero.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        coupon_rate: float,
        issue_date: Optional[Union[datetime.date, str]] = None,
        face_value: float = 100.0,
        freq: int = 2,
        day_count: str = "ACT/ACT_ICMA",
        calendar_name: str = "US",
        end_of_month: Optional[bool] = None,
        holidays: Any = None,
        yield_convention: str = "street",
    ):
        if int(freq) not in (1, 2, 4, 12):
            raise ValueError("freq deve ser 1, 2, 4 ou 12.")
        yc_norm = str(yield_convention).strip().lower()
        if yc_norm not in ("street", "treasury"):
            raise ValueError("yield_convention deve ser 'street' ou 'treasury'.")
        self.maturity_date = _to_date(maturity_date)
        self.issue_date = _to_date(issue_date) if issue_date is not None else None
        self.coupon_rate = float(coupon_rate)
        self.face_value = float(face_value)
        self.freq = int(freq)
        self.day_count = _normalize_day_count(day_count)
        self.calendar = get_calendar(calendar_name, holidays=holidays)
        self.end_of_month = bool(end_of_month) if end_of_month is not None else _is_end_of_month(self.maturity_date)
        self.yield_convention = yc_norm

    def settlement_date(self, trade_date: Union[datetime.date, str], settlement_days: int = 1) -> datetime.date:
        return _to_date(self.calendar.offset(_to_date(trade_date), int(settlement_days)))

    def _full_nominal_schedule(self, base_date: datetime.date) -> List[datetime.date]:
        """Gera a sequência regressiva de datas contratuais cobrindo [prev_cpn, ..., maturity]."""
        step_months = 12 // self.freq
        dates: List[datetime.date] = []
        k = 0
        lower_bound = min(base_date, self.issue_date) if self.issue_date is not None else base_date
        while True:
            dt = _add_months(self.maturity_date, -k * step_months, end_of_month=self.end_of_month)
            dates.append(dt)
            if dt <= lower_bound and dt <= base_date:
                break
            k += 1
            if k > 1200:
                raise RuntimeError("Loop excedido ao gerar agenda de cupons.")
        dates.reverse()
        return dates

    def _schedule_context(self, base_date: datetime.date) -> Dict[str, Any]:
        sig = (
            base_date,
            self.maturity_date,
            self.issue_date,
            self.coupon_rate,
            self.face_value,
            self.freq,
            self.day_count,
            self.end_of_month,
        )
        cached = getattr(self, "_sched_cache", None)
        if cached is not None and cached["sig"] == sig:
            return cached

        sched = self._full_nominal_schedule(base_date)
        future = [d for d in sched if d > base_date]
        past_or_eq = [d for d in sched if d <= base_date]
        prev_cpn = past_or_eq[-1] if past_or_eq else sched[0]

        if base_date >= self.maturity_date or not future:
            w = 0.0
            taus: List[float] = []
            amounts: List[float] = []
        else:
            next_cpn = future[0]
            if self.issue_date is not None and base_date < self.issue_date:
                w = 1.0
            elif self.day_count == "ACT/ACT_ICMA":
                span = (next_cpn - prev_cpn).days
                w = float((next_cpn - base_date).days) / float(span) if span > 0 else 0.0
            else:
                acc_yf = _year_fraction_bond(prev_cpn, base_date, self.day_count, self.freq, prev_cpn, next_cpn)
                w = max(0.0, 1.0 - float(self.freq) * acc_yf)

            cpn_amt = self.face_value * (self.coupon_rate / float(self.freq))
            taus = []
            amounts = []
            n_fut = len(future)
            for idx, d in enumerate(future):
                prev_d = prev_cpn if idx == 0 else future[idx - 1]
                if self.day_count == "ACT/ACT_ICMA":
                    tau_k = (float(idx) + w) / float(self.freq)
                    amt_cpn = cpn_amt
                elif self.day_count in ("ACT/365", "ACT/360"):
                    tau_k = _year_fraction_bond(base_date, d, self.day_count, self.freq, prev_d, d)
                    amt_cpn = self.face_value * self.coupon_rate * _year_fraction_bond(prev_d, d, self.day_count, self.freq, prev_d, d)
                else:
                    tau_k = _year_fraction_bond(base_date, d, self.day_count, self.freq, prev_d, d)
                    amt_cpn = cpn_amt
                amt = amt_cpn + (self.face_value if idx == n_fut - 1 else 0.0)
                taus.append(tau_k)
                amounts.append(amt)

        ctx = {
            "sig": sig,
            "prev_cpn": prev_cpn,
            "future": future,
            "w": w,
            "taus": taus,
            "amounts": amounts,
            "taus_arr": np.asarray(taus, dtype=np.float64),
            "amounts_arr": np.asarray(amounts, dtype=np.float64),
        }
        self._sched_cache = ctx
        return ctx

    def _period_bounds(self, base_date: datetime.date) -> Tuple[datetime.date, List[datetime.date]]:
        ctx = self._schedule_context(base_date)
        return ctx["prev_cpn"], list(ctx["future"])

    def get_coupon_dates(self, base_date: Union[datetime.date, str]) -> List[datetime.date]:
        return list(self._schedule_context(_to_date(base_date))["future"])

    def payment_date(self, nominal_date: datetime.date) -> datetime.date:
        return _to_date(self.calendar.following(nominal_date))

    def fractional_period(self, base_date: Union[datetime.date, str]) -> float:
        return float(self._schedule_context(_to_date(base_date))["w"])

    def accrued_interest(self, base_date: Union[datetime.date, str]) -> float:
        base_dt = _to_date(base_date)
        if base_dt >= self.maturity_date or (self.issue_date is not None and base_dt <= self.issue_date):
            return 0.0
        ctx = self._schedule_context(base_dt)
        prev_cpn = ctx["prev_cpn"]
        next_cpn = ctx["future"][0]
        yf_acc = _year_fraction_bond(prev_cpn, base_dt, self.day_count, self.freq, prev_cpn, next_cpn)
        return self.face_value * self.coupon_rate * yf_acc

    def _cashflow_times_and_amounts(self, base_dt: datetime.date) -> Tuple[List[datetime.date], List[float], List[float]]:
        ctx = self._schedule_context(base_dt)
        return list(ctx["future"]), list(ctx["taus"]), list(ctx["amounts"])

    def _resolve_yield_convention(self, yield_convention: Optional[str]) -> str:
        yc = self.yield_convention if yield_convention is None else str(yield_convention).strip().lower()
        if yc not in ("street", "treasury"):
            raise ValueError("yield_convention deve ser 'street' ou 'treasury'.")
        return yc

    def _eval_ytm_metrics(
        self,
        base_dt: datetime.date,
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> Tuple[float, float, float, float, float]:
        if base_dt >= self.maturity_date:
            return float(self.face_value), 0.0, 0.0, 0.0, 0.0
        ctx = self._schedule_context(base_dt)
        taus_arr = ctx["taus_arr"]
        if len(taus_arr) == 0:
            return float(self.face_value), 0.0, 0.0, 0.0, 0.0
        amounts = ctx["amounts"]
        amounts_arr = ctx["amounts_arr"]
        yc = self._resolve_yield_convention(yield_convention)
        w = ctx["w"]
        if yc == "treasury" and 0.0 < w < 1.0 - 1e-12:
            # 31 CFR Part 356 Appendix B: desconto simples no período fracionário inicial e composto nos períodos inteiros
            f = float(self.freq)
            x = float(ytm) / f
            d0 = 1.0 / (1.0 + w * x)
            base_c = 1.0 + x
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for k, amt in enumerate(amounts):
                a_f = float(amt)
                s0 += a_f * math.pow(base_c, -k)
                if k > 0:
                    s1 += float(k) * a_f * math.pow(base_c, -(k + 1))
                    s2 += float(k * (k + 1)) * a_f * math.pow(base_c, -(k + 2))
            pv = d0 * s0
            dp_dy = -(w * (d0 * d0) * s0 + d0 * s1) / f
            d2p_dy2 = (2.0 * (w * w) * (d0 ** 3) * s0 + 2.0 * w * (d0 * d0) * s1 + d0 * s2) / (f * f)
            mod_dur = -dp_dy / pv if pv != 0.0 else 0.0
            mac_dur = mod_dur * base_c
            dv01 = pv * mod_dur * 1e-4
            conv = d2p_dy2 / pv if pv != 0.0 else 0.0
            return float(pv), float(mac_dur), float(mod_dur), float(dv01), float(conv)

        pv, _, mac_dur, mod_dur, dv01, conv = evaluate_cashflows_flat_rate(
            taus_arr,
            amounts_arr,
            float(ytm),
            day_count_basis=1.0,
            compounding=Compounding.COMPOUND_ANNUAL,
            freq=self.freq,
            df_trunc_decimals=-1,
            flow_precision_decimals=-1,
            pv_precision_decimals=-1,
        )
        return float(pv), float(mac_dur), float(mod_dur), float(dv01), float(conv)

    def dirty_price(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self._eval_ytm_metrics(_to_date(base_date), ytm, yield_convention=yield_convention)[0]

    def clean_price(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self.dirty_price(base_date, ytm, yield_convention=yield_convention) - self.accrued_interest(base_date)

    def _evaluate_cashflow_arrays(
        self,
        base_dt: datetime.date,
        yield_or_curve: Union[float, Curve],
    ) -> Optional[Tuple[List[datetime.date], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        ctx = self._schedule_context(base_dt)
        future = ctx["future"]
        if not future:
            return None
        taus_arr = ctx["taus_arr"]
        amounts_arr = ctx["amounts_arr"]
        base_ord = base_dt.toordinal()
        dc_arr = np.fromiter((d.toordinal() - base_ord for d in future), dtype=np.float64, count=len(future))
        is_crv = isinstance(yield_or_curve, Curve)
        if is_crv:
            r_arr, df_arr = _curve_zero_rates_and_dfs(yield_or_curve, dc_arr, taus_arr)
        else:
            f = float(self.freq)
            w = ctx["w"]
            use_tsy = (self.yield_convention == "treasury") and (0.0 < w < 1.0 - 1e-12)
            r_k = float(yield_or_curve)
            r_arr = np.full(len(future), r_k, dtype=np.float64)
            if use_tsy:
                idx_arr = np.arange(len(future), dtype=np.float64)
                df_arr = np.power(1.0 + r_k / f, -idx_arr) / (1.0 + w * (r_k / f))
            else:
                df_arr = np.power(1.0 + r_k / f, -f * taus_arr)
        pv_arr = amounts_arr * df_arr
        return future, dc_arr, taus_arr, amounts_arr, r_arr, df_arr, pv_arr

    def present_value(
        self,
        base_date: Union[datetime.date, str],
        yield_or_curve: Union[float, Curve],
        return_cashflows: bool = False,
    ) -> Union[float, Tuple[float, pd.DataFrame]]:
        if return_cashflows:
            df_cf = self.cashflow_table(base_date, yield_or_curve)
            pv = self.face_value if df_cf.empty else float(df_cf["valor_presente"].sum())
            return pv, df_cf
        base_dt = _to_date(base_date)
        evaluated = self._evaluate_cashflow_arrays(base_dt, yield_or_curve)
        if evaluated is None:
            return float(self.face_value)
        return float(np.sum(evaluated[6]))

    def cashflow_table(
        self,
        base_date: Union[datetime.date, str],
        yield_or_curve: Union[float, Curve],
    ) -> pd.DataFrame:
        base_dt = _to_date(base_date)
        evaluated = self._evaluate_cashflow_arrays(base_dt, yield_or_curve)
        if evaluated is None:
            return pd.DataFrame(
                columns=["data_nominal", "data_pagamento", "dc", "tau", "tipo", "fluxo_nominal", "taxa", "fator_desconto", "valor_presente"]
            )
        future, dc_arr, taus_arr, amounts_arr, r_arr, df_arr, pv_arr = evaluated
        n = len(future)
        tipos = ["Cupom"] * (n - 1) + ["Cupom + Principal"]
        return pd.DataFrame({
            "data_nominal": future,
            "data_pagamento": [self.payment_date(d_nom) for d_nom in future],
            "dc": dc_arr.astype(np.int64),
            "tau": taus_arr,
            "tipo": tipos,
            "fluxo_nominal": amounts_arr,
            "taxa": r_arr,
            "fator_desconto": df_arr,
            "valor_presente": pv_arr,
        })

    def ytm_from_dirty_price(
        self,
        base_date: Union[datetime.date, str],
        target_dirty_price: float,
        xtol: float = 1e-12,
        yield_convention: Optional[str] = None,
        initial_guess: Optional[float] = None,
    ) -> float:
        base_dt = _to_date(base_date)
        if base_dt >= self.maturity_date:
            return 0.0
        target = float(target_dirty_price)
        if target <= 0.0:
            raise ValueError("target_dirty_price deve ser estritamente positivo.")

        ctx = self._schedule_context(base_dt)
        taus_arr = ctx["taus_arr"]
        if len(taus_arr) == 0:
            return float(brentq(lambda _y: float(self.face_value) - target, -0.50, 2.0, xtol=xtol))
        amounts_arr = ctx["amounts_arr"]
        yc = self._resolve_yield_convention(yield_convention)
        w = ctx["w"]
        f = float(self.freq)
        if yc == "treasury" and 0.0 < w < 1.0 - 1e-12:
            k_arr = np.arange(len(amounts_arr), dtype=np.float64)

            def _obj(y: float) -> float:
                x = float(y) / f
                pv = float(np.sum(amounts_arr * np.power(1.0 + x, -k_arr))) / (1.0 + w * x)
                return pv - target
        else:
            def _obj(y: float) -> float:
                pv = evaluate_cashflows_flat_rate(
                    taus_arr,
                    amounts_arr,
                    float(y),
                    day_count_basis=1.0,
                    compounding=Compounding.COMPOUND_ANNUAL,
                    freq=self.freq,
                    df_trunc_decimals=-1,
                    flow_precision_decimals=-1,
                    pv_precision_decimals=-1,
                )[0]
                return float(pv - target)

        return brentq_warm(_obj, -0.50, 2.0, initial_guess=initial_guess, half_width=0.02, xtol=xtol)

    def ytm_from_clean_price(
        self,
        base_date: Union[datetime.date, str],
        target_clean_price: float,
        xtol: float = 1e-12,
        yield_convention: Optional[str] = None,
        initial_guess: Optional[float] = None,
    ) -> float:
        dirty = float(target_clean_price) + self.accrued_interest(base_date)
        return self.ytm_from_dirty_price(
            base_date, dirty, xtol=xtol, yield_convention=yield_convention, initial_guess=initial_guess
        )

    def macaulay_duration(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self._eval_ytm_metrics(_to_date(base_date), ytm, yield_convention=yield_convention)[1]

    def modified_duration(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self._eval_ytm_metrics(_to_date(base_date), ytm, yield_convention=yield_convention)[2]

    def dv01(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self._eval_ytm_metrics(_to_date(base_date), ytm, yield_convention=yield_convention)[3]

    def convexity(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> float:
        return self._eval_ytm_metrics(_to_date(base_date), ytm, yield_convention=yield_convention)[4]

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        ytm: float,
        yield_convention: Optional[str] = None,
    ) -> Dict[str, float]:
        ai = self.accrued_interest(base_date)
        dirty, d_mac, d_mod, dv01_val, conv_val = self._eval_ytm_metrics(
            _to_date(base_date), ytm, yield_convention=yield_convention
        )
        clean = dirty - ai
        return {
            "clean_price": float(clean),
            "accrued_interest": float(ai),
            "dirty_price": float(dirty),
            "ytm": float(ytm),
            "macaulay_duration": float(d_mac),
            "modified_duration": float(d_mod),
            "dv01": float(dv01_val),
            "convexity": float(conv_val),
        }


class TIPS(USTreasuryNoteBond):
    """
    Treasury Inflation-Protected Securities (TIPS) dos EUA conforme 31 CFR Part 356:
    interpolação linear da Referência de CPI-U com defasagem 3M/2M e piso contra deflação no vencimento.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        coupon_rate: float,
        issue_cpi: float,
        issue_date: Optional[Union[datetime.date, str]] = None,
        face_value: float = 100.0,
        calendar_name: str = "US",
        end_of_month: Optional[bool] = None,
        round_ref_cpi: bool = True,
        round_index_ratio: bool = True,
        holidays: Any = None,
        yield_convention: str = "street",
    ):
        super().__init__(
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            face_value=face_value,
            freq=2,
            day_count="ACT/ACT_ICMA",
            calendar_name=calendar_name,
            end_of_month=end_of_month,
            holidays=holidays,
            yield_convention=yield_convention,
        )
        if float(issue_cpi) <= 0.0:
            raise ValueError("issue_cpi deve ser estritamente positivo.")
        self.issue_cpi = float(issue_cpi)
        self.round_ref_cpi = bool(round_ref_cpi)
        self.round_index_ratio = bool(round_index_ratio)

    @staticmethod
    def _month_offset(d: datetime.date, delta_months: int) -> pd.Timestamp:
        total_m = (d.year * 12 + (d.month - 1)) + delta_months
        return pd.Timestamp(year=total_m // 12, month=(total_m % 12) + 1, day=1)

    def reference_cpi(self, target_date: Union[datetime.date, str], cpi_history: Any) -> float:
        """Calcula o Reference CPI na data por interpolação linear entre os meses t-3 e t-2."""
        dt = _to_date(target_date)
        s_cpi = _coerce_cpi_series(cpi_history)
        ts_m3 = self._month_offset(dt, -3)
        ts_m2 = self._month_offset(dt, -2)
        if ts_m3 not in s_cpi.index or ts_m2 not in s_cpi.index:
            raise KeyError(
                f"Séries de CPI ausentes para {ts_m3.strftime('%Y-%m')} e {ts_m2.strftime('%Y-%m')}."
            )
        cpi_m3 = float(s_cpi.loc[ts_m3])
        cpi_m2 = float(s_cpi.loc[ts_m2])
        days_in_month = float(calendar.monthrange(dt.year, dt.month)[1])
        ref = cpi_m3 + ((dt.day - 1) / days_in_month) * (cpi_m2 - cpi_m3)
        return round(ref, 5) if self.round_ref_cpi else float(ref)

    def index_ratio(
        self,
        base_date: Union[datetime.date, str],
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
    ) -> float:
        if ref_cpi is None:
            if cpi_history is None:
                raise ValueError("Informe 'ref_cpi', 'cpi_history' ou 'index_ratio' diretamente.")
            ref_val = self.reference_cpi(base_date, cpi_history)
        else:
            ref_val = float(ref_cpi)
        ir = ref_val / self.issue_cpi
        return round(ir, 5) if self.round_index_ratio else float(ir)

    def _resolve_ir(
        self,
        base_date: Union[datetime.date, str],
        index_ratio: Optional[float] = None,
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
    ) -> float:
        if index_ratio is not None:
            return round(float(index_ratio), 5) if self.round_index_ratio else float(index_ratio)
        if ref_cpi is not None or cpi_history is not None:
            return self.index_ratio(base_date, ref_cpi=ref_cpi, cpi_history=cpi_history)
        return 1.0

    def adjusted_accrued_interest(
        self,
        base_date: Union[datetime.date, str],
        index_ratio: Optional[float] = None,
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
    ) -> float:
        ir = self._resolve_ir(base_date, index_ratio=index_ratio, ref_cpi=ref_cpi, cpi_history=cpi_history)
        return self.accrued_interest(base_date) * ir

    def adjusted_clean_price(
        self,
        base_date: Union[datetime.date, str],
        real_ytm: float,
        index_ratio: Optional[float] = None,
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
        yield_convention: Optional[str] = None,
    ) -> float:
        ir = self._resolve_ir(base_date, index_ratio=index_ratio, ref_cpi=ref_cpi, cpi_history=cpi_history)
        return self.clean_price(base_date, real_ytm, yield_convention=yield_convention) * ir

    def adjusted_dirty_price(
        self,
        base_date: Union[datetime.date, str],
        real_ytm: float,
        index_ratio: Optional[float] = None,
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
        yield_convention: Optional[str] = None,
    ) -> float:
        ir = self._resolve_ir(base_date, index_ratio=index_ratio, ref_cpi=ref_cpi, cpi_history=cpi_history)
        return self.dirty_price(base_date, real_ytm, yield_convention=yield_convention) * ir

    def deflation_floor_principal(
        self,
        terminal_index_ratio: Optional[float] = None,
        terminal_ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
    ) -> float:
        """Retorna o principal corrigido no vencimento com piso par (max(Index Ratio, 1))."""
        if terminal_index_ratio is not None:
            ir_t = float(terminal_index_ratio)
        elif terminal_ref_cpi is not None:
            ir_t = float(terminal_ref_cpi) / self.issue_cpi
        elif cpi_history is not None:
            ir_t = self.index_ratio(self.maturity_date, cpi_history=cpi_history)
        else:
            ir_t = 1.0
        return self.face_value * max(1.0, ir_t)

    def real_ytm_from_clean_price(
        self,
        base_date: Union[datetime.date, str],
        real_clean_price: float,
        xtol: float = 1e-12,
        yield_convention: Optional[str] = None,
        initial_guess: Optional[float] = None,
    ) -> float:
        return self.ytm_from_clean_price(
            base_date, real_clean_price, xtol=xtol, yield_convention=yield_convention, initial_guess=initial_guess
        )

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        real_ytm: float,
        index_ratio: Optional[float] = None,
        ref_cpi: Optional[float] = None,
        cpi_history: Any = None,
        yield_convention: Optional[str] = None,
    ) -> Dict[str, float]:
        ir = self._resolve_ir(base_date, index_ratio=index_ratio, ref_cpi=ref_cpi, cpi_history=cpi_history)
        real_m = super().risk_metrics(base_date, real_ytm, yield_convention=yield_convention)
        return {
            "index_ratio": float(ir),
            "real_clean_price": real_m["clean_price"],
            "real_accrued_interest": real_m["accrued_interest"],
            "real_dirty_price": real_m["dirty_price"],
            "adjusted_clean_price": real_m["clean_price"] * ir,
            "adjusted_accrued_interest": real_m["accrued_interest"] * ir,
            "adjusted_dirty_price": real_m["dirty_price"] * ir,
            "real_ytm": float(real_ytm),
            "real_macaulay_duration": real_m["macaulay_duration"],
            "real_modified_duration": real_m["modified_duration"],
            "real_dv01": real_m["dv01"],
            "adjusted_dv01": real_m["dv01"] * ir,
            "real_convexity": real_m["convexity"],
        }


class OffshoreBond(USTreasuryNoteBond):
    """
    Título Corporativo ou Soberano Global/Eurobond offline.
    Suporta convenções 30/360, ACT/ACT_ICMA, ACT/365 e ACT/360, G-Spread sobre curva
    Treasury, Z-Spread sobre curvas OIS offshore e valor presente ajustado ao risco de crédito.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        coupon_rate: float,
        issue_date: Optional[Union[datetime.date, str]] = None,
        face_value: float = 100.0,
        freq: int = 2,
        day_count: str = "30/360",
        calendar_name: str = "US",
        end_of_month: Optional[bool] = None,
        holidays: Any = None,
    ):
        super().__init__(
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            face_value=face_value,
            freq=freq,
            day_count=day_count,
            calendar_name=calendar_name,
            end_of_month=end_of_month,
            holidays=holidays,
        )

    def g_spread(
        self,
        base_date: Union[datetime.date, str],
        ytm_or_clean_price: float,
        treasury_benchmark: Any,
        price_input: bool = False,
    ) -> float:
        """Calcula o G-Spread (YTM do título menos a taxa Treasury interpolada no prazo)."""
        base_dt = _to_date(base_date)
        bond_ytm = (
            self.ytm_from_clean_price(base_dt, ytm_or_clean_price)
            if price_input
            else float(ytm_or_clean_price)
        )
        dc_mat = float(max(1, (self.maturity_date - base_dt).days))
        years_mat = dc_mat / 365.25
        bench_y = _interpolate_ust_par_curve(treasury_benchmark, years_mat, dc_mat)
        return float(bond_ytm - bench_y)

    def z_spread(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        zero_curve: Curve,
        clean_input: bool = True,
        spread_compounding: str = "continuous",
        xtol: float = 1e-11,
        initial_guess: Optional[float] = None,
    ) -> float:
        """
        Calcula o Z-Spread aditivo constante sobre a curva zero offshore (ex.: SOFR_OIS ou ESTR_OIS)
        de forma que a soma dos fluxos descontados iguale o preço sujo alvo.
        """
        base_dt = _to_date(base_date)
        target_dirty = float(target_price) + (self.accrued_interest(base_dt) if clean_input else 0.0)
        if target_dirty <= 0.0:
            raise ValueError("Preço alvo sujo deve ser estritamente positivo.")

        evaluated = self._evaluate_cashflow_arrays(base_dt, zero_curve)
        if evaluated is None:
            return 0.0
        _, dc_arr, taus_cf, cfs, _, base_dfs, _ = evaluated

        curve_basis = getattr(zero_curve, "day_count_basis", None)
        if curve_basis is None:
            interp = getattr(zero_curve, "interpolator", None)
            if interp is not None and hasattr(interp, "day_count_basis"):
                curve_basis = float(interp.day_count_basis)
        if curve_basis is not None and float(curve_basis) > 0.0:
            taus = dc_arr / float(curve_basis)
        else:
            taus = taus_cf
        comp = str(spread_compounding).strip().lower()
        f = float(self.freq)
        base_pv_weights = cfs * base_dfs

        def _pv_err(z: float) -> float:
            if comp in ("continuous", "cont"):
                adj = np.exp(-float(z) * taus)
            else:
                adj = np.power(1.0 + float(z) / f, -f * taus)
            return float(np.sum(base_pv_weights * adj) - target_dirty)

        return brentq_warm(_pv_err, -0.50, 1.50, initial_guess=initial_guess, half_width=0.02, xtol=xtol)

    def _prepare_risky_arrays(
        self,
        base_dt: datetime.date,
        risk_free_rate_or_curve: Union[float, Curve],
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        evaluated = self._evaluate_cashflow_arrays(base_dt, risk_free_rate_or_curve)
        if evaluated is None:
            return None
        _, _, taus, cfs, _, dfs, _ = evaluated
        outstanding_arr = np.full(len(cfs), float(self.face_value), dtype=np.float64)
        return taus, cfs, dfs, outstanding_arr

    def risky_present_value(
        self,
        base_date: Union[datetime.date, str],
        risk_free_rate_or_curve: Union[float, Curve],
        hazard_curve: Any = None,
        hazard_rate: Optional[float] = None,
        recovery_rate: float = 0.40,
    ) -> Dict[str, float]:
        """Calcula o Valor Presente ajustado ao risco de crédito em convenção de anos offshore."""
        base_dt = _to_date(base_date)
        prep = self._prepare_risky_arrays(base_dt, risk_free_rate_or_curve)
        if prep is None:
            return {"pv_risky": 0.0, "pv_risk_free": 0.0, "cva": 0.0, "expected_loss_pct": 0.0, "survival_at_maturity": 1.0}

        taus, cfs, dfs, outstanding_arr = prep
        if hazard_curve is not None:
            recovery_rate = float(hazard_curve.recovery_rate)
            q_arr = np.fromiter((hazard_curve.survival_prob_time(float(t)) for t in taus), dtype=np.float64, count=len(taus))
        else:
            lam = 0.0 if hazard_rate is None else max(0.0, float(hazard_rate))
            q_arr = np.exp(-lam * taus)

        pv_r, pv_rf, cva = _cy_risky_bond_pv(
            cfs, dfs, q_arr, float(recovery_rate), float(self.face_value), outstanding_arr
        )

        return {
            "pv_risky": float(pv_r),
            "pv_risk_free": float(pv_rf),
            "cva": float(cva),
            "expected_loss_pct": float((cva / pv_rf) * 100.0) if pv_rf > 0.0 else 0.0,
            "survival_at_maturity": float(q_arr[-1]),
        }

    def implied_hazard_rate(
        self,
        base_date: Union[datetime.date, str],
        market_dirty_price: float,
        risk_free_rate_or_curve: Union[float, Curve],
        recovery_rate: float = 0.40,
        xtol: float = 1e-10,
        initial_guess: Optional[float] = None,
    ) -> float:
        base_dt = _to_date(base_date)
        target = float(market_dirty_price)
        prep = self._prepare_risky_arrays(base_dt, risk_free_rate_or_curve)
        if prep is None:
            return 0.0 if abs(-target) <= 1e-10 else float("nan")

        taus, cfs, dfs, outstanding_arr = prep
        face = float(self.face_value)
        rec = float(recovery_rate)

        def _obj(lam: float) -> float:
            q_arr = np.exp(-max(0.0, float(lam)) * taus)
            pv_r, _, _ = _cy_risky_bond_pv(cfs, dfs, q_arr, rec, face, outstanding_arr)
            return float(pv_r - target)

        f0 = _obj(0.0)
        if abs(f0) <= 1e-10:
            return 0.0
        if f0 < -1e-10:
            return float("nan")
        return brentq_warm(_obj, 0.0, 2.0, initial_guess=initial_guess, half_width=0.02, xtol=xtol, expand_high=True, max_high=20.0)
