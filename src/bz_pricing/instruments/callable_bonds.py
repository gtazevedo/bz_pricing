from bisect import bisect_right
import datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

from bz_pricing.core.calendars import coerce_date, get_calendar
from bz_pricing.core.curves import Curve
from bz_pricing.core.discount import Compounding, evaluate_cashflows_flat_rate
from bz_pricing.core.short_rate_core import (
    hw1f_bond_oas,
    hw1f_bond_price,
    hw1f_bond_risk_metrics,
)
from bz_pricing.instruments.offshore_bonds import (
    USTreasuryNoteBond,
    _ShiftedCurve,
    _normalize_day_count,
    _resolve_discount_factor,
    _year_fraction_bond,
)


def _normalize_callable_day_count(day_count: str) -> str:
    dc = str(day_count).strip().upper().replace(" ", "_")
    if dc in ("BUS/252", "DU/252", "BUS_252"):
        return "BUS/252"
    return _normalize_day_count(day_count)


def _normalize_exercise_style(style: str) -> str:
    s = str(style).strip().lower()
    if s not in ("bermudan", "european", "american"):
        raise ValueError(f"Estilo de exercício inválido '{style}'. Use 'bermudan', 'european' ou 'american'.")
    return s


def _parse_option_schedule(
    schedule: Optional[Sequence[Union[Tuple[Union[datetime.date, str], float], Dict[str, Any]]]],
    default_price_type: str = "clean",
) -> List[Tuple[datetime.date, float, str]]:
    """Normaliza cronograma de call/put em lista ordenada `(data, strike, price_type)`."""
    if not schedule:
        return []
    parsed: List[Tuple[datetime.date, float, str]] = []
    def_pt = str(default_price_type).strip().lower()
    if def_pt not in ("clean", "dirty"):
        raise ValueError("price_type deve ser 'clean' ou 'dirty'.")
    for item in schedule:
        if isinstance(item, dict):
            dt = coerce_date(item["date"])
            px = float(item["price"])
            pt = str(item.get("price_type", def_pt)).strip().lower()
        else:
            dt = coerce_date(item[0])
            px = float(item[1])
            pt = str(item[2]).strip().lower() if len(item) >= 3 else def_pt
        if pt not in ("clean", "dirty"):
            raise ValueError(f"price_type inválido '{pt}'. Use 'clean' ou 'dirty'.")
        parsed.append((dt, px, pt))
    parsed.sort(key=lambda x: x[0])
    return parsed


class CallableBond:
    """
    Título de renda fixa multi-mercado com opções embutidas de resgate antecipado pelo emissor
    (*callable*) e/ou venda antecipada pelo investidor (*putable*), nos estilos Europeu, Bermudano
    ou Americano. Precificação via árvore trinomial de Hull-White 1-Fator em Cython (`nogil`), com
    suporte a OAS, duration/convexidade efetivas, YTC/YTP/YTW e estresse/VaR de carteiras.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        coupon_rate: float = 0.0,
        issue_date: Optional[Union[datetime.date, str]] = None,
        face_value: float = 100.0,
        freq: int = 2,
        day_count: str = "30/360",
        calendar_name: Optional[str] = None,
        call_schedule: Optional[Sequence[Any]] = None,
        put_schedule: Optional[Sequence[Any]] = None,
        call_style: str = "bermudan",
        put_style: str = "bermudan",
        option_price_type: str = "clean",
        end_of_month: Optional[bool] = None,
        holidays: Any = None,
        yield_convention: str = "street",
        custom_cashflows: Optional[Sequence[Tuple[Union[datetime.date, str], float]]] = None,
        ticker: Optional[str] = None,
    ):
        self.maturity_date = coerce_date(maturity_date)
        self.issue_date = coerce_date(issue_date) if issue_date is not None else None
        self.coupon_rate = float(coupon_rate)
        self.face_value = float(face_value)
        self.freq = int(freq)
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq deve ser 1, 2, 4 ou 12.")
        self.day_count = _normalize_callable_day_count(day_count)
        cal_use = calendar_name if calendar_name is not None else ("B3" if self.day_count == "BUS/252" else "US")
        self.calendar_name = str(cal_use)
        self.calendar = get_calendar(self.calendar_name, holidays=holidays)
        self.yield_convention = str(yield_convention).strip().lower()
        self.call_schedule = _parse_option_schedule(call_schedule, default_price_type=option_price_type)
        self.put_schedule = _parse_option_schedule(put_schedule, default_price_type=option_price_type)
        self.call_style = _normalize_exercise_style(call_style)
        self.put_style = _normalize_exercise_style(put_style)
        self.ticker = str(ticker) if ticker is not None else f"CALLABLE_{self.maturity_date.isoformat()}"

        self.custom_cashflows: Optional[List[Tuple[datetime.date, float]]] = None
        self._base_bond: Optional[USTreasuryNoteBond] = None
        if custom_cashflows is not None:
            grouped: Dict[datetime.date, float] = {}
            for dt_raw, amt_raw in custom_cashflows:
                dt_c = coerce_date(dt_raw)
                grouped[dt_c] = grouped.get(dt_c, 0.0) + float(amt_raw)
            self.custom_cashflows = sorted(grouped.items(), key=lambda x: x[0])
        elif self.day_count != "BUS/252":
            self._base_bond = USTreasuryNoteBond(
                maturity_date=self.maturity_date,
                coupon_rate=self.coupon_rate,
                issue_date=self.issue_date,
                face_value=self.face_value,
                freq=self.freq,
                day_count=self.day_count,
                calendar_name=self.calendar_name,
                end_of_month=end_of_month,
                holidays=holidays,
                yield_convention=self.yield_convention,
            )

    @classmethod
    def from_bond(
        cls,
        bond: Any,
        base_date: Union[datetime.date, str],
        call_schedule: Optional[Sequence[Any]] = None,
        put_schedule: Optional[Sequence[Any]] = None,
        call_style: str = "bermudan",
        put_style: str = "bermudan",
        option_price_type: str = "clean",
    ) -> "CallableBond":
        """Constrói um `CallableBond` reutilizando a agenda de fluxos de qualquer título do pacote."""
        base_dt = coerce_date(base_date)
        if isinstance(bond, USTreasuryNoteBond):
            return cls(
                maturity_date=bond.maturity_date,
                coupon_rate=bond.coupon_rate,
                issue_date=bond.issue_date,
                face_value=bond.face_value,
                freq=bond.freq,
                day_count=bond.day_count,
                calendar_name=getattr(bond.calendar, "name", "US"),
                call_schedule=call_schedule,
                put_schedule=put_schedule,
                call_style=call_style,
                put_style=put_style,
                option_price_type=option_price_type,
                end_of_month=bond.end_of_month,
                yield_convention=bond.yield_convention,
            )
        if hasattr(bond, "cashflow_table"):
            df_cf = bond.cashflow_table(base_dt, 0.0)
            d_col = "data_pagamento" if "data_pagamento" in df_cf.columns else "data_nominal"
            v_col = "fluxo_nominal" if "fluxo_nominal" in df_cf.columns else "valor_fluxo"
            flows = [(coerce_date(d), float(v)) for d, v in zip(df_cf[d_col], df_cf[v_col])]
            mat_dt = coerce_date(getattr(bond, "maturity_date", flows[-1][0] if flows else base_dt))
            dc = getattr(bond, "day_count", "BUS/252")
            cal_n = getattr(getattr(bond, "calendar", None), "name", "B3" if str(dc).upper().startswith("BUS") else "US")
            return cls(
                maturity_date=mat_dt,
                coupon_rate=float(getattr(bond, "coupon_rate", 0.0)),
                face_value=float(getattr(bond, "face_value", getattr(bond, "nominal_value", 100.0))),
                day_count=dc,
                calendar_name=cal_n,
                call_schedule=call_schedule,
                put_schedule=put_schedule,
                call_style=call_style,
                put_style=put_style,
                option_price_type=option_price_type,
                custom_cashflows=flows,
                ticker=getattr(bond, "ticker", None),
            )
        raise TypeError(f"Tipo de título '{type(bond).__name__}' não suportado em CallableBond.from_bond.")

    def _bus252_coupon_dates(self, base_dt: datetime.date) -> Tuple[datetime.date, List[datetime.date]]:
        sig = (self.maturity_date, self.issue_date, self.freq)
        lower = min(base_dt, self.issue_date) if self.issue_date is not None else base_dt
        cache = getattr(self, "_bus252_dates_cache", None)
        if cache is not None and cache[0] == sig and cache[1] <= lower:
            dates = cache[2]
        else:
            step_months = 12 // self.freq
            dates_list: List[datetime.date] = []
            k = 0
            while True:
                tot_m = (self.maturity_date.year * 12 + (self.maturity_date.month - 1)) - k * step_months
                y, m0 = divmod(tot_m, 12)
                m = m0 + 1
                d_max = (datetime.date(y + (m // 12), (m % 12) + 1, 1) - datetime.timedelta(days=1)).day
                dt = datetime.date(y, m, min(self.maturity_date.day, d_max))
                dates_list.append(dt)
                if dt <= lower and dt <= base_dt:
                    break
                k += 1
            dates_list.reverse()
            dates = tuple(dates_list)
            self._bus252_dates_cache = (sig, lower, dates)
        pos = bisect_right(dates, base_dt)
        prev_cpn = dates[pos - 1] if pos > 0 else dates[0]
        return prev_cpn, list(dates[pos:])

    def _cashflow_schedule(self, base_dt: datetime.date) -> Tuple[List[datetime.date], List[float]]:
        """Retorna `(future_dates, amounts)` futuros estritamente após `base_dt`."""
        if self.custom_cashflows is not None:
            fut = [(d, a) for d, a in self.custom_cashflows if d > base_dt]
            return [d for d, _ in fut], [a for _, a in fut]
        if self._base_bond is not None:
            future, _, amounts = self._base_bond._cashflow_times_and_amounts(base_dt)
            return future, amounts

        # Renda fixa B3 BUS/252 com cupons compostos semestrais/anuais
        prev_cpn, future = self._bus252_coupon_dates(base_dt)
        if not future:
            return [], []
        amounts = []
        for idx, d in enumerate(future):
            p_prev = prev_cpn if idx == 0 else future[idx - 1]
            du_cpn = max(1, int(self.calendar.bizdays(p_prev, d)))
            cpn_factor = (1.0 + self.coupon_rate) ** (du_cpn / 252.0) - 1.0
            amt = self.face_value * cpn_factor + (self.face_value if idx == len(future) - 1 else 0.0)
            amounts.append(amt)
        return future, amounts

    def accrued_interest(self, base_date: Union[datetime.date, str]) -> float:
        """Retorna os juros acumulados (*accrued interest*) na data-base."""
        base_dt = coerce_date(base_date)
        if self.custom_cashflows is not None:
            return 0.0
        if self._base_bond is not None:
            return float(self._base_bond.accrued_interest(base_dt))
        if base_dt >= self.maturity_date or (self.issue_date is not None and base_dt <= self.issue_date):
            return 0.0
        prev_cpn, future = self._bus252_coupon_dates(base_dt)
        if not future:
            return 0.0
        du_acc = max(0, int(self.calendar.bizdays(prev_cpn, base_dt)))
        return float(self.face_value * ((1.0 + self.coupon_rate) ** (du_acc / 252.0) - 1.0))

    def _date_to_tree_time(self, base_dt: datetime.date, target_dt: datetime.date, time_basis: float) -> float:
        if target_dt <= base_dt:
            return 0.0
        if self.day_count == "BUS/252":
            return float(max(0, int(self.calendar.bizdays(base_dt, target_dt)))) / 252.0
        return float((target_dt - base_dt).days) / time_basis

    def _resolve_curve_time_basis(self, rate_or_curve: Union[float, Curve]) -> float:
        if self.day_count == "BUS/252":
            return 252.0
        if isinstance(rate_or_curve, Curve):
            b = getattr(rate_or_curve, "day_count_basis", None)
            if b is None:
                interp = getattr(rate_or_curve, "interpolator", None)
                b = getattr(interp, "day_count_basis", None) if interp is not None else None
            if b is not None and float(b) > 0.0:
                return float(b)
        return 360.0 if self.day_count == "ACT/360" else 365.0

    def _discount_at_tree_time(
        self,
        base_dt: datetime.date,
        t_val: float,
        time_basis: float,
        rate_or_curve: Union[float, Curve],
    ) -> float:
        if t_val <= 0.0:
            return 1.0
        if isinstance(rate_or_curve, Curve):
            if self.day_count == "BUS/252":
                du_q = max(1e-8, t_val * 252.0)
                return float(rate_or_curve.discount_factor(du_q, t_val * 365.0))
            dc_q = max(1e-8, t_val * time_basis)
            if getattr(rate_or_curve, "has_convention", False) or isinstance(rate_or_curve, _ShiftedCurve):
                return float(rate_or_curve.discount_factor(dc_q, dc_q))
            return math.exp(-float(rate_or_curve.get_rate(dc_q, dc_q)) * t_val)
        # Taxa escalar direta (contínua offshore ou exponencial 252 onshore)
        r_f = float(rate_or_curve)
        if self.day_count == "BUS/252":
            return (1.0 + r_f) ** (-t_val)
        return math.exp(-r_f * t_val)

    def _resolve_active_option_on_grid(
        self,
        base_dt: datetime.date,
        t_grid: np.ndarray,
        cf_grid: np.ndarray,
        time_basis: float,
        schedule: List[Tuple[datetime.date, float, str]],
        style: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_pts = len(t_grid)
        active = np.zeros(n_pts, dtype=np.int32)
        dirty_px = np.zeros(n_pts, dtype=np.float64)
        fut_sched = [(d, px, pt) for d, px, pt in schedule if base_dt < d < self.maturity_date]
        if not fut_sched or n_pts <= 1:
            return active, dirty_px

        sched_eff = [fut_sched[0]] if style == "european" else fut_sched
        ev_items: List[Tuple[float, float, str]] = [
            (self._date_to_tree_time(base_dt, d, time_basis), px, pt)
            for d, px, pt in sched_eff
        ]
        ev_items = [(t, px, pt) for t, px, pt in ev_items if 0.0 < t < float(t_grid[-1]) - 1e-11]
        if not ev_items:
            return active, dirty_px

        def _dirty_strike(idx_node: int, px_val: float, pt_str: str) -> float:
            if cf_grid[idx_node] != 0.0 or pt_str == "dirty":
                return px_val
            d_node = base_dt + datetime.timedelta(days=int(round(float(t_grid[idx_node]) * time_basis)))
            return px_val + self.accrued_interest(d_node)

        if style in ("bermudan", "european"):
            for t_ev, px, pt in ev_items:
                idx = int(np.argmin(np.abs(t_grid - t_ev)))
                if 0 < idx < n_pts - 1:
                    active[idx] = 1
                    dirty_px[idx] = _dirty_strike(idx, px, pt)
            return active, dirty_px

        # Estilo americano: exercício contínuo em todos os nós da árvore entre primeira e última data
        t_first = ev_items[0][0]
        t_last = ev_items[-1][0]
        ev_t_arr = np.asarray([x[0] for x in ev_items], dtype=np.float64)
        for i in range(1, n_pts - 1):
            t_i = float(t_grid[i])
            if t_i < t_first - 1e-9 or t_i > t_last + 1e-9:
                continue
            pos = int(np.searchsorted(ev_t_arr, t_i, side="right")) - 1
            pos = max(0, min(len(ev_items) - 1, pos))
            _, px, pt = ev_items[pos]
            active[i] = 1
            dirty_px[i] = _dirty_strike(i, px, pt)
        return active, dirty_px

    def prepare_tree_inputs(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        grid_steps: int = 120,
    ) -> Dict[str, Any]:
        """
        Constrói arrays contíguos da grade temporal alinhada aos eventos contratuais (cupons,
        vencimento e datas de call/put) para avaliação em árvore trinomial Cython (`nogil`).
        """
        base_dt = coerce_date(base_date)
        time_basis = self._resolve_curve_time_basis(rate_or_curve)
        fut_dates, fut_amts = self._cashflow_schedule(base_dt)
        if not fut_dates:
            return {
                "empty": True,
                "base_dt": base_dt,
                "time_basis": time_basis,
                "t_grid": np.array([0.0], dtype=np.float64),
                "dfs_grid": np.array([1.0], dtype=np.float64),
                "cf_grid": np.array([0.0], dtype=np.float64),
                "call_active": np.array([0], dtype=np.int32),
                "call_dirty": np.array([0.0], dtype=np.float64),
                "put_active": np.array([0], dtype=np.int32),
                "put_dirty": np.array([0.0], dtype=np.float64),
            }

        cf_by_t: Dict[float, float] = {}
        crit_map: Dict[float, datetime.date] = {}
        for d_cf, amt_cf in zip(fut_dates, fut_amts):
            t_c = round(self._date_to_tree_time(base_dt, d_cf, time_basis), 9)
            if t_c > 0.0:
                cf_by_t[t_c] = cf_by_t.get(t_c, 0.0) + float(amt_cf)
                crit_map[t_c] = d_cf

        for d_ex, _, _ in self.call_schedule + self.put_schedule:
            if base_dt < d_ex < self.maturity_date:
                t_e = round(self._date_to_tree_time(base_dt, d_ex, time_basis), 9)
                if t_e > 0.0 and t_e not in crit_map:
                    crit_map[t_e] = d_ex

        sorted_t = sorted(crit_map.keys())
        t_max = sorted_t[-1]
        n_target = max(len(sorted_t), int(grid_steps))
        dt_target = t_max / float(n_target)

        grid_times: List[float] = [0.0]
        grid_dates: List[Optional[datetime.date]] = [base_dt]
        t_prev = 0.0
        for t_ev in sorted_t:
            span = t_ev - t_prev
            if span <= 1e-8:
                continue
            m_sub = max(1, int(math.ceil(span / max(1e-6, dt_target))))
            for s in range(1, m_sub):
                grid_times.append(t_prev + span * (float(s) / float(m_sub)))
                grid_dates.append(None)
            grid_times.append(t_ev)
            grid_dates.append(crit_map[t_ev])
            t_prev = t_ev

        n_pts = len(grid_times)
        t_grid = np.ascontiguousarray(grid_times, dtype=np.float64)
        dfs_grid = self._dfs_for_tree_grid(base_dt, t_grid, grid_dates, time_basis, rate_or_curve)
        cf_grid = np.zeros(n_pts, dtype=np.float64)
        for i in range(1, n_pts):
            t_key = round(float(t_grid[i]), 9)
            if t_key in cf_by_t:
                cf_grid[i] = cf_by_t[t_key]

        call_active, call_dirty = self._resolve_active_option_on_grid(
            base_dt, t_grid, cf_grid, time_basis, self.call_schedule, self.call_style
        )
        put_active, put_dirty = self._resolve_active_option_on_grid(
            base_dt, t_grid, cf_grid, time_basis, self.put_schedule, self.put_style
        )

        return {
            "empty": False,
            "base_dt": base_dt,
            "time_basis": time_basis,
            "t_grid": t_grid,
            "grid_dates": grid_dates,
            "dfs_grid": np.ascontiguousarray(dfs_grid, dtype=np.float64),
            "cf_grid": np.ascontiguousarray(cf_grid, dtype=np.float64),
            "call_active": np.ascontiguousarray(call_active, dtype=np.int32),
            "call_dirty": np.ascontiguousarray(call_dirty, dtype=np.float64),
            "put_active": np.ascontiguousarray(put_active, dtype=np.int32),
            "put_dirty": np.ascontiguousarray(put_dirty, dtype=np.float64),
        }

    def _dfs_for_tree_grid(
        self,
        base_dt: datetime.date,
        t_grid: np.ndarray,
        grid_dates: List[Optional[datetime.date]],
        time_basis: float,
        rate_or_curve: Union[float, Curve],
    ) -> np.ndarray:
        n_pts = len(t_grid)
        if not isinstance(rate_or_curve, Curve):
            r_f = float(rate_or_curve)
            if self.day_count == "BUS/252":
                dfs_grid = np.power(1.0 + r_f, -t_grid)
            else:
                dfs_grid = np.exp(-r_f * t_grid)
            dfs_grid[0] = 1.0
            return np.ascontiguousarray(dfs_grid, dtype=np.float64)

        t_pos = t_grid[1:]
        if self.day_count == "BUS/252":
            du_q = np.maximum(1e-8, t_pos * 252.0)
            dc_q = t_pos * 365.0
            if hasattr(rate_or_curve, "discount_factors"):
                tail_dfs = np.ascontiguousarray(rate_or_curve.discount_factors(du_q, dc_q), dtype=np.float64)
            else:
                tail_dfs = np.fromiter(
                    (float(rate_or_curve.discount_factor(float(u), float(c))) for u, c in zip(du_q, dc_q)),
                    dtype=np.float64,
                    count=len(t_pos),
                )
        else:
            dc_q = np.maximum(1e-8, t_pos * time_basis)
            if getattr(rate_or_curve, "has_convention", False) or isinstance(rate_or_curve, _ShiftedCurve):
                if hasattr(rate_or_curve, "discount_factors"):
                    tail_dfs = np.ascontiguousarray(rate_or_curve.discount_factors(dc_q, dc_q), dtype=np.float64)
                else:
                    tail_dfs = np.fromiter(
                        (float(rate_or_curve.discount_factor(float(c), float(c))) for c in dc_q),
                        dtype=np.float64,
                        count=len(t_pos),
                    )
            else:
                if hasattr(rate_or_curve, "get_rates"):
                    r_arr = np.asarray(rate_or_curve.get_rates(dc_q, dc_q), dtype=np.float64)
                else:
                    r_arr = np.fromiter(
                        (float(rate_or_curve.get_rate(float(c), float(c))) for c in dc_q),
                        dtype=np.float64,
                        count=len(t_pos),
                    )
                tail_dfs = np.exp(-r_arr * t_pos)

        dfs_grid = np.empty(n_pts, dtype=np.float64)
        dfs_grid[0] = 1.0
        dfs_grid[1:] = tail_dfs
        if self.day_count != "BUS/252":
            for i in range(1, n_pts):
                d_i = grid_dates[i]
                if d_i is not None:
                    _, df_i = _resolve_discount_factor(
                        rate_or_curve, base_dt, d_i, self.calendar, self.day_count, "auto"
                    )
                    dfs_grid[i] = float(df_i)
        return dfs_grid

    def dirty_price(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        oas: float = 0.0,
        grid_steps: int = 120,
    ) -> float:
        """Calcula o preço sujo considerando opções de call e/ou put embutidas."""
        inp = self.prepare_tree_inputs(base_date, rate_or_curve, grid_steps=grid_steps)
        if inp["empty"]:
            return 0.0
        dirty, _ = hw1f_bond_price(
            inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
            inp["call_active"], inp["call_dirty"],
            inp["put_active"], inp["put_dirty"],
            float(mean_reversion), float(sigma), float(oas),
        )
        return float(dirty)

    def clean_price(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        oas: float = 0.0,
        grid_steps: int = 120,
    ) -> float:
        """Calcula o preço limpo deduzindo os juros acumulados na data-base."""
        return self.dirty_price(
            base_date, rate_or_curve,
            mean_reversion=mean_reversion, sigma=sigma, oas=oas, grid_steps=grid_steps,
        ) - self.accrued_interest(base_date)

    def present_value(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        oas: float = 0.0,
        grid_steps: int = 120,
    ) -> float:
        """Alias institucional para `dirty_price`."""
        return self.dirty_price(
            base_date, rate_or_curve,
            mean_reversion=mean_reversion, sigma=sigma, oas=oas, grid_steps=grid_steps,
        )

    def straight_price(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        oas: float = 0.0,
    ) -> Dict[str, float]:
        """Calcula o preço sem opções embutidas descontado à curva (com OAS opcional)."""
        inp = self.prepare_tree_inputs(base_date, rate_or_curve, grid_steps=1)
        if inp["empty"]:
            return {"dirty_price": 0.0, "clean_price": 0.0}
        pv_dirty = float(np.sum(inp["cf_grid"] * inp["dfs_grid"] * np.exp(-float(oas) * inp["t_grid"])))
        acc = self.accrued_interest(base_date)
        return {"dirty_price": pv_dirty, "clean_price": pv_dirty - acc}

    def option_value(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        oas: float = 0.0,
        grid_steps: int = 120,
    ) -> Dict[str, float]:
        """Decompõe o valor da opção embutida (call vendida pelo investidor e/ou put comprada)."""
        inp = self.prepare_tree_inputs(base_date, rate_or_curve, grid_steps=grid_steps)
        if inp["empty"]:
            return {
                "dirty_price": 0.0, "straight_dirty_price": 0.0,
                "embedded_option_value": 0.0, "call_option_value": 0.0, "put_option_value": 0.0,
            }
        mr, sig, oas_f = float(mean_reversion), float(sigma), float(oas)
        dirty, straight = hw1f_bond_price(
            inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
            inp["call_active"], inp["call_dirty"],
            inp["put_active"], inp["put_dirty"],
            mr, sig, oas_f,
        )
        z_act = np.zeros_like(inp["call_active"])
        z_px = np.zeros_like(inp["call_dirty"])
        if np.any(inp["call_active"] != 0):
            p_call_only, _ = hw1f_bond_price(
                inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
                inp["call_active"], inp["call_dirty"], z_act, z_px, mr, sig, oas_f,
            )
            call_val = float(straight - p_call_only)
        else:
            call_val = 0.0
        if np.any(inp["put_active"] != 0):
            p_put_only, _ = hw1f_bond_price(
                inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
                z_act, z_px, inp["put_active"], inp["put_dirty"], mr, sig, oas_f,
            )
            put_val = float(p_put_only - straight)
        else:
            put_val = 0.0
        return {
            "dirty_price": float(dirty),
            "straight_dirty_price": float(straight),
            "embedded_option_value": float(dirty - straight),
            "call_option_value": call_val,
            "put_option_value": put_val,
        }

    def oas(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        rate_or_curve: Union[float, Curve],
        clean_input: bool = True,
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        grid_steps: int = 120,
        xtol: float = 1e-10,
        initial_guess: Optional[float] = None,
    ) -> float:
        """Calcula o *Option-Adjusted Spread* (OAS contínuo) implícito no preço de mercado."""
        inp = self.prepare_tree_inputs(base_date, rate_or_curve, grid_steps=grid_steps)
        if inp["empty"]:
            return 0.0
        target_dirty = float(target_price) + (self.accrued_interest(base_date) if clean_input else 0.0)
        if initial_guess is not None:
            g = float(initial_guess)
            res_n = float(
                hw1f_bond_oas(
                    target_dirty,
                    inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
                    inp["call_active"], inp["call_dirty"],
                    inp["put_active"], inp["put_dirty"],
                    float(mean_reversion), float(sigma),
                    max(-0.50, g - 0.05), min(1.50, g + 0.05), float(xtol), 100,
                )
            )
            if not math.isnan(res_n):
                return res_n
        return float(
            hw1f_bond_oas(
                target_dirty,
                inp["t_grid"], inp["dfs_grid"], inp["cf_grid"],
                inp["call_active"], inp["call_dirty"],
                inp["put_active"], inp["put_dirty"],
                float(mean_reversion), float(sigma),
                -0.50, 1.50, float(xtol), 100,
            )
        )

    @staticmethod
    def _bumped_rate_or_curve(rate_or_curve: Union[float, Curve], dy: float, default_basis: float) -> Union[float, Curve]:
        if isinstance(rate_or_curve, Curve):
            return _ShiftedCurve(rate_or_curve, float(dy), default_basis=default_basis)
        return float(rate_or_curve) + float(dy)

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        rate_or_curve: Union[float, Curve],
        mean_reversion: float = 0.03,
        sigma: float = 0.01,
        oas: float = 0.0,
        grid_steps: int = 120,
        dy: float = 1e-3,
        ds: float = 1e-4,
        dvol: float = 1e-4,
    ) -> Dict[str, float]:
        """
        Retorna preço sujo/limpo, valor da opção embutida, effective duration, effective DV01,
        effective convexity, OAS DV01, spread duration e vega em árvore Hull-White Cython (`nogil`).
        """
        inp = self.prepare_tree_inputs(base_date, rate_or_curve, grid_steps=grid_steps)
        acc = self.accrued_interest(base_date)
        if inp["empty"]:
            return {
                "dirty_price": 0.0, "clean_price": 0.0, "accrued_interest": acc,
                "straight_dirty_price": 0.0, "straight_clean_price": 0.0,
                "embedded_option_value": 0.0, "effective_duration": 0.0,
                "effective_dv01": 0.0, "effective_convexity": 0.0,
                "oas_dv01": 0.0, "spread_duration": 0.0, "vega": 0.0, "oas": float(oas),
            }

        basis = float(inp["time_basis"])
        base_dt = inp["base_dt"]
        t_grid = inp["t_grid"]
        grid_dates = inp["grid_dates"]
        dfs_up = self._dfs_for_tree_grid(
            base_dt, t_grid, grid_dates, basis, self._bumped_rate_or_curve(rate_or_curve, dy, basis)
        )
        dfs_dn = self._dfs_for_tree_grid(
            base_dt, t_grid, grid_dates, basis, self._bumped_rate_or_curve(rate_or_curve, -dy, basis)
        )

        dirty, straight, opt_val, eff_dur, eff_dv01, eff_conv, oas_dv01, spread_dur, vega = hw1f_bond_risk_metrics(
            inp["t_grid"], inp["dfs_grid"], dfs_up, dfs_dn, inp["cf_grid"],
            inp["call_active"], inp["call_dirty"],
            inp["put_active"], inp["put_dirty"],
            float(mean_reversion), float(sigma), float(oas),
            float(dy), float(ds), float(dvol),
        )
        return {
            "dirty_price": float(dirty),
            "clean_price": float(dirty - acc),
            "accrued_interest": float(acc),
            "straight_dirty_price": float(straight),
            "straight_clean_price": float(straight - acc),
            "embedded_option_value": float(opt_val),
            "effective_duration": float(eff_dur),
            "effective_dv01": float(eff_dv01),
            "effective_convexity": float(eff_conv),
            "oas_dv01": float(oas_dv01),
            "spread_duration": float(spread_dur),
            "vega": float(vega),
            "oas": float(oas),
        }

    def _solve_yield_for_horizon(
        self,
        base_dt: datetime.date,
        target_dirty: float,
        horizon_dt: datetime.date,
        redemption_strike: Optional[float] = None,
        strike_price_type: str = "clean",
        _schedule: Optional[Tuple[List[datetime.date], List[float]]] = None,
    ) -> float:
        """Resolve a taxa interna de retorno para maturidade ou exercício antecipado."""
        fut_dates, fut_amts = _schedule if _schedule is not None else self._cashflow_schedule(base_dt)
        if not fut_dates:
            return 0.0

        times: List[float] = []
        flows: List[float] = []
        basis = 252.0 if self.day_count == "BUS/252" else 1.0
        comp = Compounding.EXPONENTIAL_B3 if self.day_count == "BUS/252" else Compounding.COMPOUND_ANNUAL
        freq_use = 1 if self.day_count == "BUS/252" else self.freq

        found_horizon_coupon = False
        for d_cf, amt_cf in zip(fut_dates, fut_amts):
            if d_cf > horizon_dt:
                break
            t_k = (
                float(max(0, int(self.calendar.bizdays(base_dt, d_cf))))
                if self.day_count == "BUS/252"
                else _year_fraction_bond(base_dt, d_cf, self.day_count, self.freq)
            )
            if d_cf == horizon_dt:
                found_horizon_coupon = True
                if redemption_strike is not None:
                    amt_use = (
                        float(amt_cf)
                        if d_cf == self.maturity_date
                        else (float(redemption_strike) if strike_price_type == "dirty" else (float(amt_cf) + float(redemption_strike)))
                    )
                else:
                    amt_use = float(amt_cf)
            else:
                amt_use = float(amt_cf)
            times.append(t_k)
            flows.append(amt_use)

        if not found_horizon_coupon and redemption_strike is not None:
            t_h = (
                float(max(0, int(self.calendar.bizdays(base_dt, horizon_dt))))
                if self.day_count == "BUS/252"
                else _year_fraction_bond(base_dt, horizon_dt, self.day_count, self.freq)
            )
            acc_h = 0.0 if strike_price_type == "dirty" else self.accrued_interest(horizon_dt)
            times.append(t_h)
            flows.append(float(redemption_strike) + acc_h)

        t_arr = np.ascontiguousarray(times, dtype=np.float64)
        f_arr = np.ascontiguousarray(flows, dtype=np.float64)

        def _err(y: float) -> float:
            pv = evaluate_cashflows_flat_rate(
                t_arr, f_arr, float(y),
                day_count_basis=basis, compounding=comp, freq=freq_use,
                df_trunc_decimals=-1, flow_precision_decimals=-1, pv_precision_decimals=-1,
            )[0]
            return float(pv - target_dirty)

        return float(brentq(_err, -0.50, 2.00, xtol=1e-11))

    def yield_to_maturity(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        clean_input: bool = True,
    ) -> float:
        """Calcula o Yield-to-Maturity (YTM) considerando a convenção do título."""
        base_dt = coerce_date(base_date)
        if self._base_bond is not None and clean_input:
            return float(self._base_bond.ytm_from_clean_price(base_dt, float(target_price)))
        target_dirty = float(target_price) + (self.accrued_interest(base_dt) if clean_input else 0.0)
        return self._solve_yield_for_horizon(base_dt, target_dirty, self.maturity_date)

    def _yields_for_schedule(
        self,
        base_dt: datetime.date,
        target_dirty: float,
        schedule: List[Tuple[datetime.date, float, str]],
        style: str,
        _cashflow_sched: Optional[Tuple[List[datetime.date], List[float]]] = None,
    ) -> List[Dict[str, Any]]:
        valid = [(d, px, pt) for d, px, pt in schedule if base_dt < d < self.maturity_date]
        if style == "european" and valid:
            valid = [valid[0]]
        if not valid:
            return []
        cf_sched = _cashflow_sched if _cashflow_sched is not None else self._cashflow_schedule(base_dt)
        return [
            {
                "date": d_ex,
                "strike_price": float(px),
                "price_type": pt,
                "yield": self._solve_yield_for_horizon(base_dt, target_dirty, d_ex, px, pt, _schedule=cf_sched),
            }
            for d_ex, px, pt in valid
        ]

    def yield_to_call(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        clean_input: bool = True,
    ) -> List[Dict[str, Any]]:
        """Calcula o Yield-to-Call (YTC) para todas as janelas futuras de resgate."""
        base_dt = coerce_date(base_date)
        target_dirty = float(target_price) + (self.accrued_interest(base_dt) if clean_input else 0.0)
        return self._yields_for_schedule(base_dt, target_dirty, self.call_schedule, self.call_style)

    def yield_to_put(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        clean_input: bool = True,
    ) -> List[Dict[str, Any]]:
        """Calcula o Yield-to-Put (YTP) para todas as janelas futuras de venda antecipada."""
        base_dt = coerce_date(base_date)
        target_dirty = float(target_price) + (self.accrued_interest(base_dt) if clean_input else 0.0)
        return self._yields_for_schedule(base_dt, target_dirty, self.put_schedule, self.put_style)

    def yield_to_worst(
        self,
        base_date: Union[datetime.date, str],
        target_price: float,
        clean_input: bool = True,
    ) -> Dict[str, Any]:
        """Calcula o Yield-to-Worst (menor retorno entre YTM e todos os YTC)."""
        base_dt = coerce_date(base_date)
        ai = self.accrued_interest(base_dt) if clean_input else 0.0
        target_dirty = float(target_price) + ai
        cf_sched = self._cashflow_schedule(base_dt)
        if self._base_bond is not None and clean_input:
            ytm = float(self._base_bond.ytm_from_clean_price(base_dt, float(target_price)))
        else:
            ytm = self._solve_yield_for_horizon(base_dt, target_dirty, self.maturity_date, _schedule=cf_sched)
        calls = self._yields_for_schedule(base_dt, target_dirty, self.call_schedule, self.call_style, _cashflow_sched=cf_sched)
        puts = self._yields_for_schedule(base_dt, target_dirty, self.put_schedule, self.put_style, _cashflow_sched=cf_sched)

        best_y = float(ytm)
        worst_dt = self.maturity_date
        worst_ev = "MATURITY"
        for item in calls:
            if item["yield"] < best_y:
                best_y = float(item["yield"])
                worst_dt = item["date"]
                worst_ev = "CALL"
        return {
            "yield_to_worst": best_y,
            "worst_date": worst_dt,
            "worst_event": worst_ev,
            "ytm": float(ytm),
            "calls": calls,
            "puts": puts,
        }


class PutableBond(CallableBond):
    """
    Atalho semântico para títulos de renda fixa com opção embutida de venda antecipada (*put*).
    Aceita opcionalmente também `call_schedule` para estruturas híbridas *callable/putable*.
    """

    def __init__(
        self,
        maturity_date: Union[datetime.date, str],
        coupon_rate: float = 0.0,
        put_schedule: Optional[Sequence[Any]] = None,
        call_schedule: Optional[Sequence[Any]] = None,
        issue_date: Optional[Union[datetime.date, str]] = None,
        face_value: float = 100.0,
        freq: int = 2,
        day_count: str = "30/360",
        calendar_name: Optional[str] = None,
        put_style: str = "bermudan",
        call_style: str = "bermudan",
        option_price_type: str = "clean",
        end_of_month: Optional[bool] = None,
        holidays: Any = None,
        yield_convention: str = "street",
        custom_cashflows: Optional[Sequence[Tuple[Union[datetime.date, str], float]]] = None,
        ticker: Optional[str] = None,
    ):
        super().__init__(
            maturity_date=maturity_date,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            face_value=face_value,
            freq=freq,
            day_count=day_count,
            calendar_name=calendar_name,
            call_schedule=call_schedule,
            put_schedule=put_schedule,
            call_style=call_style,
            put_style=put_style,
            option_price_type=option_price_type,
            end_of_month=end_of_month,
            holidays=holidays,
            yield_convention=yield_convention,
            custom_cashflows=custom_cashflows,
            ticker=ticker or f"PUTABLE_{coerce_date(maturity_date).isoformat()}",
        )


CallablePutableBond = CallableBond
