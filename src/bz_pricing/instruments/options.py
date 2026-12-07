import datetime
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.calendars import get_calendar
from bz_pricing.core.curves import Curve
from bz_pricing.core.discount import df_from_zero_rate
from bz_pricing.core.options_core import (
    asian_price_greeks as _cy_asian_greeks,
    bachelier_price as _cy_bachelier_price,
    bachelier_price_greeks as _cy_bachelier,
    barrier_bsm_price_greeks as _cy_barrier_bsm_greeks,
    black76_price as _cy_black76_price,
    black76_price_greeks as _cy_black76,
    bsm_price_greeks as _cy_bsm,
    corrado_su_price_greeks as _cy_corrado_su_greeks,
    crr_american_discrete_div_price_greeks as _cy_crr_discrete_greeks,
    crr_american_price as _cy_crr_american_price,
    crr_american_price_greeks as _cy_crr_american_greeks,
    implied_vol_bachelier as _cy_iv_bachelier,
    implied_vol_black76 as _cy_iv_black76,
    implied_vol_bsm as _cy_iv_bsm,
    price_bachelier_batch as _cy_price_bac_batch,
    price_black76_batch as _cy_price_b76_batch,
    price_options_batch as _cy_price_batch,
)
from bz_pricing.instruments.offshore_bonds import (
    _generate_schedule_dates,
    _normalize_day_count,
    _resolve_discount_factor,
    _year_fraction_bond,
)


class _BaseOption:
    """Classe base para contratos de opções listadas e de balcão (padrão B3 / Bloomberg)."""

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        strike: float,
        option_type: str = "CALL",
        exercise: str = "EUROPEAN",
        calendar_name: str = "B3",
        multiplier: float = 1.0,
        holidays: Any = None,
    ):
        self.ticker = ticker.strip().upper()
        self.maturity_date = self._normalize_date(maturity_date)
        self.strike = float(strike)
        opt_t = option_type.strip().upper()
        if opt_t not in ("CALL", "PUT"):
            raise ValueError(f"option_type inválido: {option_type}. Use 'CALL' ou 'PUT'.")
        self.option_type = opt_t

        ex_t = exercise.strip().upper()
        if ex_t not in ("EUROPEAN", "AMERICAN"):
            raise ValueError(f"exercise inválido: {exercise}. Use 'EUROPEAN' ou 'AMERICAN'.")
        self.exercise = ex_t
        self.calendar = get_calendar(calendar_name, holidays=holidays)
        self.multiplier = float(multiplier)

    @staticmethod
    def _normalize_date(d: Union[datetime.date, str]) -> datetime.date:
        from bz_pricing.core.calendars import coerce_date
        return coerce_date(d)

    @staticmethod
    def _get_rate_for_du(rate_or_curve: Union[float, Curve], du: int, dc: int = 0) -> float:
        if isinstance(rate_or_curve, Curve):
            interp = getattr(rate_or_curve, "interpolator", None)
            basis = getattr(rate_or_curve, "day_count_basis", None)
            if basis is None and interp is not None:
                basis = getattr(interp, "day_count_basis", None)
            if basis is not None and abs(float(basis) - 252.0) > 1e-6:
                t_query = float(dc) if dc > 0 else float(du)
                return float(rate_or_curve.get_rate(max(1.0, t_query), float(dc)))
            return float(rate_or_curve.get_rate(max(1, int(du)), max(0, int(dc))))
        return float(rate_or_curve)

    @staticmethod
    def _is_non_b3_curve(rate_or_curve: Any) -> bool:
        if not isinstance(rate_or_curve, Curve):
            return False
        interp = getattr(rate_or_curve, "interpolator", None)
        basis = getattr(rate_or_curve, "day_count_basis", None)
        if basis is None and interp is not None:
            basis = getattr(interp, "day_count_basis", None)
        comp = getattr(rate_or_curve, "compounding", None)
        if comp is None and interp is not None:
            comp = getattr(interp, "compounding", None)
        if basis is not None and abs(float(basis) - 252.0) > 1e-6:
            return True
        if comp is not None and str(comp).strip().lower() not in ("exponential", "exponential_b3", "exp_252", "b3"):
            return True
        return False

    @staticmethod
    def _resolve_cont_rate(
        rate_or_curve: Union[float, Curve],
        du: int,
        dc: int = 0,
        default_conv: str = "exp_252",
    ) -> float:
        if du <= 0:
            return 0.0
        t_du = du / 252.0
        if isinstance(rate_or_curve, Curve):
            interp = getattr(rate_or_curve, "interpolator", None)
            basis_val = getattr(rate_or_curve, "day_count_basis", None)
            comp_val = getattr(rate_or_curve, "compounding", None)
            freq_val = getattr(rate_or_curve, "freq", 1)
            if basis_val is None and interp is not None:
                basis_val = getattr(interp, "day_count_basis", None)
                comp_val = getattr(interp, "compounding", comp_val)
                freq_val = getattr(interp, "freq", freq_val)
            if basis_val is not None and comp_val is not None:
                basis = float(basis_val)
                comp = str(comp_val).strip().lower()
                freq = int(freq_val)
                if abs(basis - 252.0) > 1e-6:
                    dc_eff = float(dc) if dc > 0 else float(du) * (basis / 252.0)
                    r_val = float(rate_or_curve.get_rate(max(1.0, dc_eff), float(dc_eff)))
                    tau = dc_eff / basis
                else:
                    r_val = float(rate_or_curve.get_rate(max(1, int(du)), max(0, int(dc))))
                    tau = t_du
                df = float(df_from_zero_rate(r_val, tau, 1.0, comp, freq))
                return -math.log(max(1e-12, df)) / t_du

        r_raw = _BaseOption._get_rate_for_du(rate_or_curve, du, dc)
        if default_conv == "simple_360":
            dc_eff = float(dc) if dc > 0 else float(du)
            return math.log(max(1e-8, 1.0 + r_raw * (dc_eff / 360.0))) / t_du
        return math.log(1.0 + max(-0.99, r_raw))

    def _resolve_vol(self, vol_or_surface: Any, du: int, forward: float) -> float:
        if hasattr(vol_or_surface, "get_vol"):
            return float(vol_or_surface.get_vol(max(1, int(du)), strike=self.strike, forward=float(forward)))
        return float(vol_or_surface)

    def du(self, base_date: Union[datetime.date, str]) -> int:
        base_dt = self._normalize_date(base_date)
        return max(0, int(self.calendar.bizdays(base_dt, self.maturity_date)))

    def dc(self, base_date: Union[datetime.date, str]) -> int:
        base_dt = self._normalize_date(base_date)
        return max(0, (self.maturity_date - base_dt).days)

    def time_to_maturity(self, base_date: Union[datetime.date, str]) -> float:
        return self.du(base_date) / 252.0


class EquityOption(_BaseOption):
    """
    Opção sobre ação, ETF ou índice (Manual de Apreçamento de Opções B3 / Bloomberg):
    - r_n = ln(1 + T_PreDI1_n)
    - q_n = ln(1 + T_CY_n) (custo de carrego / dividend yield contínuo)
    - Exercício europeu por Black-Scholes-Merton ou americano via árvore binomial CRR em Cython,
      com suporte opcional a dividendos discretos em dinheiro (`discrete_dividends`) e proporcionais
      (`prop_dividends`).
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        strike: float,
        option_type: str = "CALL",
        exercise: str = "EUROPEAN",
        calendar_name: str = "B3",
        multiplier: float = 1.0,
        holidays: Any = None,
        discrete_dividends: Any = None,
        prop_dividends: Any = None,
    ):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            strike=strike,
            option_type=option_type,
            exercise=exercise,
            calendar_name=calendar_name,
            multiplier=multiplier,
            holidays=holidays,
        )
        self.discrete_dividends = discrete_dividends
        self.prop_dividends = prop_dividends

    def _prepare_dividend_arrays(
        self, base_dt: datetime.date, t_n: float, divs: Any
    ):
        if not divs:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        items = list(divs.items()) if isinstance(divs, dict) else list(divs)
        ts: List[float] = []
        vals: List[float] = []
        for k_t, amt in items:
            if isinstance(k_t, (int, float)):
                t_val = float(k_t)
            else:
                dt_ex = self._normalize_date(k_t)
                if dt_ex <= base_dt:
                    continue
                t_val = float(self.calendar.bizdays(base_dt, dt_ex)) / 252.0
            if 0.0 < t_val <= t_n + 1e-9 and float(amt) > 0.0:
                ts.append(min(t_n, t_val))
                vals.append(float(amt))
        return np.asarray(ts, dtype=np.float64), np.asarray(vals, dtype=np.float64)

    def _resolve_params(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ):
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        q_cont = self._resolve_cont_rate(carry_or_div_yield, du_n, dc_n, default_conv="exp_252")
        return du_n, t_n, r_cont, q_cont

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: float,
        carry_or_div_yield: Union[float, Curve] = 0.0,
        crr_steps: int = 200,
        discrete_dividends: Any = None,
        prop_dividends: Any = None,
    ) -> Dict[str, float]:
        base_dt = self._normalize_date(base_date)
        du_n, t_n, r_cont, q_cont = self._resolve_params(base_dt, pre_rate_or_curve, carry_or_div_yield)
        is_call = self.option_type == "CALL"

        d_src = discrete_dividends if discrete_dividends is not None else self.discrete_dividends
        p_src = prop_dividends if prop_dividends is not None else self.prop_dividends
        div_t, div_a = self._prepare_dividend_arrays(base_dt, t_n, d_src)
        prop_t, prop_y = self._prepare_dividend_arrays(base_dt, t_n, p_src)
        has_divs = (len(div_t) > 0) or (len(prop_t) > 0)

        pv_div = float(np.sum(div_a * np.exp(-r_cont * div_t))) if len(div_t) else 0.0
        prod_prop = float(np.prod(1.0 - np.clip(prop_y, 0.0, 0.999))) if len(prop_t) else 1.0
        spot_eff = max(1e-8, (float(spot) - pv_div) * prod_prop)
        fwd_est = spot_eff * math.exp((r_cont - q_cont) * t_n)
        vol_val = self._resolve_vol(vol, du_n, fwd_est)

        if self.exercise == "EUROPEAN":
            price, delta_u, gamma_u, vega, theta, rho, vanna, volga = _cy_bsm(
                spot_eff, self.strike, r_cont, q_cont, t_n, vol_val, is_call
            )
            delta = delta_u * prod_prop
            gamma = gamma_u * prod_prop * prod_prop
            if len(div_t) > 0:
                d_s_eff_dr = prod_prop * float(np.sum(div_t * div_a * np.exp(-r_cont * div_t)))
                rho += delta_u * d_s_eff_dr
        else:
            _, _, _, _, _, _, vanna, volga = _cy_bsm(
                float(spot), self.strike, r_cont, q_cont, t_n, vol_val, is_call
            )
            if has_divs:
                price, delta, gamma, vega, theta, rho = _cy_crr_discrete_greeks(
                    float(spot),
                    self.strike,
                    r_cont,
                    q_cont,
                    t_n,
                    vol_val,
                    is_call,
                    int(crr_steps),
                    div_t,
                    div_a,
                    prop_t,
                    prop_y,
                )
            else:
                price, delta, gamma, vega, theta, rho = _cy_crr_american_greeks(
                    float(spot), self.strike, r_cont, q_cont, t_n, vol_val, is_call, int(crr_steps)
                )

        return {
            "du": float(du_n),
            "T": t_n,
            "r_cont": r_cont,
            "q_cont": q_cont,
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "vega_1pct": float(vega * 0.01),
            "theta": float(theta),
            "theta_du": float(theta / 252.0),
            "rho": float(rho),
            "vanna": float(vanna),
            "volga": float(volga),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: float,
        carry_or_div_yield: Union[float, Curve] = 0.0,
        crr_steps: int = 200,
        discrete_dividends: Any = None,
        prop_dividends: Any = None,
    ) -> float:
        base_dt = self._normalize_date(base_date)
        du_n, t_n, r_cont, q_cont = self._resolve_params(base_dt, pre_rate_or_curve, carry_or_div_yield)
        is_call = self.option_type == "CALL"
        d_src = discrete_dividends if discrete_dividends is not None else self.discrete_dividends
        p_src = prop_dividends if prop_dividends is not None else self.prop_dividends
        div_t, div_a = self._prepare_dividend_arrays(base_dt, t_n, d_src)
        prop_t, prop_y = self._prepare_dividend_arrays(base_dt, t_n, p_src)
        has_divs = (len(div_t) > 0) or (len(prop_t) > 0)

        pv_div = float(np.sum(div_a * np.exp(-r_cont * div_t))) if len(div_t) else 0.0
        prod_prop = float(np.prod(1.0 - np.clip(prop_y, 0.0, 0.999))) if len(prop_t) else 1.0
        spot_eff = max(1e-8, (float(spot) - pv_div) * prod_prop)
        fwd_est = spot_eff * math.exp((r_cont - q_cont) * t_n)
        vol_val = self._resolve_vol(vol, du_n, fwd_est)

        if self.exercise == "EUROPEAN":
            return float(_cy_bsm(spot_eff, self.strike, r_cont, q_cont, t_n, vol_val, is_call)[0])
        if has_divs:
            return float(
                _cy_crr_discrete_greeks(
                    float(spot), self.strike, r_cont, q_cont, t_n, vol_val,
                    is_call, int(crr_steps), div_t, div_a, prop_t, prop_y,
                )[0]
            )
        return float(_cy_crr_american_price(float(spot), self.strike, r_cont, q_cont, t_n, vol_val, is_call, int(crr_steps)))

    def implied_volatility(
        self,
        base_date: Union[datetime.date, str],
        market_price: float,
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        carry_or_div_yield: Union[float, Curve] = 0.0,
        discrete_dividends: Any = None,
        prop_dividends: Any = None,
        crr_steps: int = 200,
    ) -> float:
        base_dt = self._normalize_date(base_date)
        _, t_n, r_cont, q_cont = self._resolve_params(base_dt, pre_rate_or_curve, carry_or_div_yield)
        is_call = self.option_type == "CALL"
        d_src = discrete_dividends if discrete_dividends is not None else self.discrete_dividends
        p_src = prop_dividends if prop_dividends is not None else self.prop_dividends
        div_t, div_a = self._prepare_dividend_arrays(base_dt, t_n, d_src)
        prop_t, prop_y = self._prepare_dividend_arrays(base_dt, t_n, p_src)
        if self.exercise == "EUROPEAN":
            pv_div = float(np.sum(div_a * np.exp(-r_cont * div_t))) if len(div_t) else 0.0
            prod_prop = float(np.prod(1.0 - np.clip(prop_y, 0.0, 0.999))) if len(prop_t) else 1.0
            spot_eff = max(1e-8, (float(spot) - pv_div) * prod_prop)
            return float(_cy_iv_bsm(float(market_price), spot_eff, self.strike, r_cont, q_cont, t_n, is_call))
        from scipy.optimize import brentq

        steps_val = max(2, int(crr_steps))
        spot_f = float(spot)
        strike_f = float(self.strike)
        target_px = float(market_price)
        has_divs = (len(div_t) > 0) or (len(prop_t) > 0)
        s_lo = max(1e-4, abs(r_cont - q_cont) * math.sqrt(max(0.0, t_n) / float(steps_val)) * 1.05 + 1e-4)

        if has_divs:
            def _obj(s: float) -> float:
                p_val = _cy_crr_discrete_greeks(
                    spot_f, strike_f, r_cont, q_cont, t_n, float(s),
                    is_call, steps_val, div_t, div_a, prop_t, prop_y,
                )[0]
                return float(p_val) - target_px
        else:
            def _obj(s: float) -> float:
                p_val = _cy_crr_american_price(
                    spot_f, strike_f, r_cont, q_cont, t_n, float(s), is_call, steps_val
                )
                return float(p_val) - target_px

        f_lo = _obj(s_lo)
        f_hi = _obj(5.0)
        if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo > 0.0 or f_hi < 0.0:
            return float("nan")
        return float(brentq(_obj, s_lo, 5.0, xtol=1e-8))


class FXOption(_BaseOption):
    """
    Opção sobre taxa de câmbio BRL/USD (Garman-Kohlhagen, padrão B3):
    - r_n = ln(1 + T_PreDI1_n)
    - q_n = (252 / DU_n) * ln(1 + T_PreDDI_n * DC_n / 360)
    - Suporte opcional ao ajuste de volatilidade de fixing t-1: sigma_adj = sigma * sqrt(DU / (DU + 1)).
    """

    def _resolve_fx_params(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        cupom_limpo_or_curve: Union[float, Curve],
        vol: Any,
        fixing_vol_adjust: bool = False,
        spot_ptax: Optional[float] = None,
    ):
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        q_cont = self._resolve_cont_rate(cupom_limpo_or_curve, du_n, dc_n, default_conv="simple_360")
        fwd_est = float(spot_ptax) * math.exp((r_cont - q_cont) * t_n) if spot_ptax is not None else self.strike
        vol_val = self._resolve_vol(vol, du_n, fwd_est)
        if du_n > 0:
            sigma_eff = vol_val * math.sqrt(du_n / (du_n + 1.0)) if fixing_vol_adjust else vol_val
        else:
            sigma_eff = vol_val
        return du_n, dc_n, t_n, r_cont, q_cont, sigma_eff

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        spot_ptax: float,
        pre_rate_or_curve: Union[float, Curve],
        cupom_limpo_or_curve: Union[float, Curve],
        vol: Any,
        fixing_vol_adjust: bool = False,
    ) -> Dict[str, float]:
        du_n, dc_n, t_n, r_cont, q_cont, sigma_eff = self._resolve_fx_params(
            base_date,
            pre_rate_or_curve,
            cupom_limpo_or_curve,
            vol,
            fixing_vol_adjust=fixing_vol_adjust,
            spot_ptax=spot_ptax,
        )
        is_call = self.option_type == "CALL"
        price, delta, gamma, vega, theta, rho, vanna, volga = _cy_bsm(
            float(spot_ptax), self.strike, r_cont, q_cont, t_n, sigma_eff, is_call
        )
        return {
            "du": float(du_n),
            "dc": float(dc_n),
            "T": t_n,
            "r_cont": r_cont,
            "q_cont": q_cont,
            "vol_eff": sigma_eff,
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "vega_1pct": float(vega * 0.01),
            "theta": float(theta),
            "theta_du": float(theta / 252.0),
            "rho": float(rho),
            "vanna": float(vanna),
            "volga": float(volga),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        spot_ptax: float,
        pre_rate_or_curve: Union[float, Curve],
        cupom_limpo_or_curve: Union[float, Curve],
        vol: float,
        fixing_vol_adjust: bool = False,
    ) -> float:
        return self.risk_metrics(
            base_date, spot_ptax, pre_rate_or_curve, cupom_limpo_or_curve, vol, fixing_vol_adjust
        )["price"]

    def implied_volatility(
        self,
        base_date: Union[datetime.date, str],
        market_price: float,
        spot_ptax: float,
        pre_rate_or_curve: Union[float, Curve],
        cupom_limpo_or_curve: Union[float, Curve],
        fixing_vol_adjust: bool = False,
    ) -> float:
        du_n, _, t_n, r_cont, q_cont, _ = self._resolve_fx_params(
            base_date,
            pre_rate_or_curve,
            cupom_limpo_or_curve,
            0.15,
            fixing_vol_adjust=False,
            spot_ptax=spot_ptax,
        )
        iv_eff = float(
            _cy_iv_bsm(
                float(market_price),
                float(spot_ptax),
                self.strike,
                r_cont,
                q_cont,
                t_n,
                self.option_type == "CALL",
            )
        )
        if fixing_vol_adjust and du_n > 0 and not math.isnan(iv_eff):
            return iv_eff / math.sqrt(du_n / (du_n + 1.0))
        return iv_eff


class IDIOption(_BaseOption):
    """
    Opção sobre Índice de Taxa Média de Depósitos Interfinanceiros (IDI - B3):
    - S_n = IDI_0 * exp(r_n * T_n)
    - Black-76 lognormal ou modelo Normal de Bachelier descontado por exp(-r_n * T_n).
    """

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        idi_spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: float,
        model: str = "black76",
        idi_forward: Optional[float] = None,
    ) -> Dict[str, float]:
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        idi_fwd = float(idi_forward) if idi_forward is not None else float(idi_spot) * math.exp(r_cont * t_n)
        vol_val = self._resolve_vol(vol, du_n, idi_fwd)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()

        if mdl == "bachelier":
            df_r = math.exp(-r_cont * t_n)
            price, delta, gamma, vega, theta = _cy_bachelier(
                idi_fwd, self.strike, df_r, t_n, vol_val, is_call
            )
            return {
                "du": float(du_n),
                "T": t_n,
                "idi_forward": idi_fwd,
                "r_cont": r_cont,
                "df_r": df_r,
                "model": mdl,
                "price": float(price),
                "delta": float(delta),
                "gamma": float(gamma),
                "vega": float(vega),
                "vega_1pct": float(vega * 0.01),
                "theta": float(theta),
                "rho": float(-t_n * price),
                "vanna": 0.0,
                "volga": 0.0,
            }
        if mdl == "black76":
            price, delta, gamma, vega, theta, rho, vanna, volga = _cy_black76(
                idi_fwd, self.strike, r_cont, t_n, vol_val, is_call
            )
            return {
                "du": float(du_n),
                "T": t_n,
                "idi_forward": idi_fwd,
                "r_cont": r_cont,
                "model": mdl,
                "price": float(price),
                "delta": float(delta),
                "gamma": float(gamma),
                "vega": float(vega),
                "vega_1pct": float(vega * 0.01),
                "theta": float(theta),
                "rho": float(rho),
                "vanna": float(vanna),
                "volga": float(volga),
            }
        raise ValueError(f"Modelo inválido para IDIOption: {model}. Use 'black76' ou 'bachelier'.")

    def price(
        self,
        base_date: Union[datetime.date, str],
        idi_spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: float,
        model: str = "black76",
        idi_forward: Optional[float] = None,
    ) -> float:
        return self.risk_metrics(base_date, idi_spot, pre_rate_or_curve, vol, model=model, idi_forward=idi_forward)["price"]

    def implied_volatility(
        self,
        base_date: Union[datetime.date, str],
        market_price: float,
        idi_spot: float,
        pre_rate_or_curve: Union[float, Curve],
        model: str = "black76",
        idi_forward: Optional[float] = None,
    ) -> float:
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        idi_fwd = float(idi_forward) if idi_forward is not None else float(idi_spot) * math.exp(r_cont * t_n)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl == "bachelier":
            df_r = math.exp(-r_cont * t_n)
            return float(_cy_iv_bachelier(float(market_price), idi_fwd, self.strike, df_r, t_n, is_call))
        if mdl == "black76":
            return float(
                _cy_iv_black76(float(market_price), idi_fwd, self.strike, r_cont, t_n, is_call)
            )
        raise ValueError(f"Modelo inválido para IDIOption: {model}. Use 'black76' ou 'bachelier'.")


class DI1Option(_BaseOption):
    """
    Opção sobre Contrato Futuro de DI1 (Black-76 ou Normal de Bachelier adaptado ao FRA de DI, padrão B3):
    - S' = (PU_C / PU_L - 1) / (T_L_dc - T_C_dc)
    - K' = ((1 + K)^(T_L_du - T_C_du) - 1) / (T_L_dc - T_C_dc)
    - delta_annuity = PU_L * (T_L_dc - T_C_dc) / (1 + K' * (T_L_dc - T_C_dc))
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        underlying_maturity_date: Union[datetime.date, str],
        strike_rate: float,
        option_type: str = "CALL",
        calendar_name: str = "B3",
        dc_basis: float = 360.0,
        holidays: Any = None,
    ):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            strike=strike_rate,
            option_type=option_type,
            exercise="EUROPEAN",
            calendar_name=calendar_name,
            holidays=holidays,
        )
        self.underlying_maturity_date = self._normalize_date(underlying_maturity_date)
        self.dc_basis = float(dc_basis)

    def _resolve_di1_params_with_du(
        self,
        base_date: Union[datetime.date, str],
        pu_c: float,
        pu_l: float,
    ) -> Tuple[float, float, float, float, int]:
        if self.underlying_maturity_date <= self.maturity_date:
            raise ValueError("underlying_maturity_date deve ser estritamente posterior a maturity_date.")
        base_dt = self._normalize_date(base_date)
        du_c = max(0, int(self.calendar.bizdays(base_dt, self.maturity_date)))
        du_l = max(du_c + 1, int(self.calendar.bizdays(base_dt, self.underlying_maturity_date)))
        dc_c = max(0, (self.maturity_date - base_dt).days)
        dc_l = max(dc_c + 1, (self.underlying_maturity_date - base_dt).days)

        t_c_dc = dc_c / self.dc_basis
        t_l_dc = dc_l / self.dc_basis
        dt_dc = t_l_dc - t_c_dc
        dt_du = (du_l - du_c) / 252.0

        s_prime = ((float(pu_c) / float(pu_l)) - 1.0) / dt_dc
        k_prime = (math.pow(1.0 + self.strike, dt_du) - 1.0) / dt_dc
        delta_annuity = float(pu_l) * dt_dc / (1.0 + k_prime * dt_dc)
        return t_c_dc, s_prime, k_prime, delta_annuity, du_c

    def _resolve_di1_params(
        self,
        base_date: Union[datetime.date, str],
        pu_c: float,
        pu_l: float,
    ):
        t_c_dc, s_prime, k_prime, delta_annuity, _ = self._resolve_di1_params_with_du(base_date, pu_c, pu_l)
        return t_c_dc, s_prime, k_prime, delta_annuity

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        pu_c: float,
        pu_l: float,
        vol: float,
        model: str = "black76",
    ) -> Dict[str, float]:
        t_c_dc, s_prime, k_prime, delta_annuity = self._resolve_di1_params(base_date, pu_c, pu_l)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl == "bachelier":
            undisc_price, delta, gamma, vega, theta = _cy_bachelier(
                s_prime, k_prime, 1.0, t_c_dc, float(vol), is_call
            )
            vanna = volga = 0.0
        elif mdl == "black76":
            undisc_price, delta, gamma, vega, theta, _, vanna, volga = _cy_black76(
                s_prime, k_prime, 0.0, t_c_dc, float(vol), is_call
            )
        else:
            raise ValueError(f"Modelo inválido para DI1Option: {model}. Use 'black76' ou 'bachelier'.")
        return {
            "T_dc": t_c_dc,
            "S_prime": s_prime,
            "K_prime": k_prime,
            "delta_annuity": delta_annuity,
            "model": mdl,
            "price": float(delta_annuity * undisc_price),
            "delta": float(delta_annuity * delta),
            "gamma": float(delta_annuity * gamma),
            "vega": float(delta_annuity * vega),
            "vega_1pct": float(delta_annuity * vega * 0.01),
            "theta": float(delta_annuity * theta),
            "vanna": float(delta_annuity * vanna),
            "volga": float(delta_annuity * volga),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        pu_c: float,
        pu_l: float,
        vol: float,
        model: str = "black76",
    ) -> float:
        t_c_dc, s_prime, k_prime, delta_annuity = self._resolve_di1_params(base_date, pu_c, pu_l)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl == "bachelier":
            return float(delta_annuity * _cy_bachelier_price(s_prime, k_prime, 1.0, t_c_dc, float(vol), is_call))
        if mdl == "black76":
            return float(delta_annuity * _cy_black76_price(s_prime, k_prime, 0.0, t_c_dc, float(vol), is_call))
        raise ValueError(f"Modelo inválido para DI1Option: {model}. Use 'black76' ou 'bachelier'.")

    def implied_volatility(
        self,
        base_date: Union[datetime.date, str],
        market_price: float,
        pu_c: float,
        pu_l: float,
        model: str = "black76",
    ) -> float:
        t_c_dc, s_prime, k_prime, delta_annuity = self._resolve_di1_params(base_date, pu_c, pu_l)
        if delta_annuity <= 0.0:
            raise ValueError("delta_annuity deve ser positivo para inversão de volatilidade implícita.")
        undisc_target = float(market_price) / delta_annuity
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl == "bachelier":
            return float(_cy_iv_bachelier(undisc_target, s_prime, k_prime, 1.0, t_c_dc, is_call))
        if mdl == "black76":
            return float(
                _cy_iv_black76(undisc_target, s_prime, k_prime, 0.0, t_c_dc, is_call)
            )
        raise ValueError(f"Modelo inválido para DI1Option: {model}. Use 'black76' ou 'bachelier'.")


class CorradoSuOption(_BaseOption):
    """
    Opção europeia precificada pelo modelo de Corrado & Su (1996) com expansão de
    Gram-Charlier para incorporar assimetria (kappa3) e curtose (kappa4).
    """

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        kappa3: float = 0.0,
        kappa4: float = 3.0,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> Dict[str, float]:
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        q_cont = self._resolve_cont_rate(carry_or_div_yield, du_n, dc_n, default_conv="exp_252")
        fwd_est = float(spot) * math.exp((r_cont - q_cont) * t_n)
        vol_val = self._resolve_vol(vol, du_n, fwd_est)
        price, delta, gamma, vega, theta, rho = _cy_corrado_su_greeks(
            float(spot),
            self.strike,
            r_cont,
            q_cont,
            t_n,
            vol_val,
            float(kappa3),
            float(kappa4),
            self.option_type == "CALL",
        )
        return {
            "du": float(du_n),
            "T": t_n,
            "r_cont": r_cont,
            "q_cont": q_cont,
            "vol_eff": vol_val,
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "vega_1pct": float(vega * 0.01),
            "theta": float(theta),
            "theta_du": float(theta / 252.0),
            "rho": float(rho),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        kappa3: float = 0.0,
        kappa4: float = 3.0,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> float:
        return self.risk_metrics(
            base_date,
            spot,
            pre_rate_or_curve,
            vol,
            kappa3=kappa3,
            kappa4=kappa4,
            carry_or_div_yield=carry_or_div_yield,
        )["price"]


def price_options_portfolio(
    positions: List[Dict[str, Any]],
    base_date: Union[datetime.date, str],
    crr_steps: int = 150,
) -> pd.DataFrame:
    """
    Precifica em lote carteiras mistas de opções (`EquityOption`, `FXOption`, `IDIOption`, `DI1Option`,
    `CorradoSuOption`, `BarrierOption` e `AsianOption`) via núcleos Cython (`nogil`), retornando prêmio unitário, MtM e gregas.
    """
    if not positions:
        return pd.DataFrame()

    n = len(positions)
    bsm_idx: List[int] = []
    b76_idx: List[int] = []
    bac_idx: List[int] = []

    tickers = [None] * n
    classes = [None] * n
    opt_types = [None] * n
    exercises = [None] * n
    qty_arr = np.empty(n, dtype=np.float64)

    p_out = np.empty(n, dtype=np.float64)
    d_out = np.empty(n, dtype=np.float64)
    g_out = np.empty(n, dtype=np.float64)
    v_out = np.empty(n, dtype=np.float64)
    t_out = np.empty(n, dtype=np.float64)
    r_out = np.empty(n, dtype=np.float64)

    bsm_ic, bsm_ia, bsm_S, bsm_K, bsm_r, bsm_q, bsm_T, bsm_sg = [], [], [], [], [], [], [], []
    b76_ic, b76_F, b76_K, b76_r, b76_T, b76_sg, b76_sc = [], [], [], [], [], [], []
    bac_ic, bac_F, bac_K, bac_T, bac_sg, bac_sc = [], [], [], [], [], []
    base_dt = pd.to_datetime(base_date).date() if isinstance(base_date, str) else base_date

    for i, pos in enumerate(positions):
        opt = pos["instrument"]
        tickers[i] = opt.ticker
        classes[i] = opt.__class__.__name__
        opt_types[i] = opt.option_type
        exercises[i] = opt.exercise
        qty_arr[i] = float(pos.get("quantity", 1.0)) * float(opt.multiplier)

        if isinstance(opt, FXOption):
            spot_ptax = float(pos["spot_ptax"])
            du_n, _, t_n, r_c, q_c, sig_eff = opt._resolve_fx_params(
                base_dt,
                pos["pre_rate_or_curve"],
                pos["cupom_limpo_or_curve"],
                pos["vol"],
                fixing_vol_adjust=bool(pos.get("fixing_vol_adjust", False)),
                spot_ptax=spot_ptax,
            )
            bsm_idx.append(i)
            bsm_ic.append(1 if opt.option_type == "CALL" else 0)
            bsm_ia.append(0)
            bsm_S.append(spot_ptax)
            bsm_K.append(float(opt.strike))
            bsm_r.append(r_c)
            bsm_q.append(q_c)
            bsm_T.append(t_n)
            bsm_sg.append(sig_eff)
        elif isinstance(opt, IDIOption):
            du_n = opt.du(base_dt)
            dc_n = opt.dc(base_dt)
            t_n = du_n / 252.0
            r_c = opt._resolve_cont_rate(pos["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
            fwd = float(pos["idi_spot"]) * math.exp(r_c * t_n)
            sig = opt._resolve_vol(pos["vol"], du_n, fwd)
            b76_idx.append(i)
            b76_ic.append(1 if opt.option_type == "CALL" else 0)
            b76_F.append(fwd)
            b76_K.append(float(opt.strike))
            b76_r.append(r_c)
            b76_T.append(t_n)
            b76_sg.append(sig)
            b76_sc.append(1.0)
        elif isinstance(opt, DI1Option):
            t_c_dc, s_prime, k_prime, delta_ann, du_n = opt._resolve_di1_params_with_du(base_dt, pos["pu_c"], pos["pu_l"])
            sig = opt._resolve_vol(pos["vol"], du_n, s_prime)
            mdl = str(pos.get("model", "black76")).strip().lower()
            ic_v = 1 if opt.option_type == "CALL" else 0
            if mdl == "bachelier":
                bac_idx.append(i)
                bac_ic.append(ic_v)
                bac_F.append(s_prime)
                bac_K.append(k_prime)
                bac_T.append(t_c_dc)
                bac_sg.append(sig)
                bac_sc.append(delta_ann)
            elif mdl == "black76":
                b76_idx.append(i)
                b76_ic.append(ic_v)
                b76_F.append(s_prime)
                b76_K.append(k_prime)
                b76_r.append(0.0)
                b76_T.append(t_c_dc)
                b76_sg.append(sig)
                b76_sc.append(delta_ann)
            else:
                raise ValueError(f"Modelo inválido para DI1Option: {mdl}. Use 'black76' ou 'bachelier'.")
        elif isinstance(opt, CorradoSuOption):
            rm_cs = opt.risk_metrics(
                base_dt,
                pos["spot"],
                pos["pre_rate_or_curve"],
                pos["vol"],
                kappa3=pos.get("kappa3", 0.0),
                kappa4=pos.get("kappa4", 3.0),
                carry_or_div_yield=pos.get("carry_or_div_yield", 0.0),
            )
            p_out[i] = rm_cs["price"]
            d_out[i] = rm_cs["delta"]
            g_out[i] = rm_cs["gamma"]
            v_out[i] = rm_cs["vega"]
            t_out[i] = rm_cs["theta"]
            r_out[i] = rm_cs["rho"]
        elif isinstance(opt, (BarrierOption, AsianOption)):
            rm_ex = opt.risk_metrics(
                base_dt,
                pos["spot"],
                pos["pre_rate_or_curve"],
                pos["vol"],
                carry_or_div_yield=pos.get("carry_or_div_yield", 0.0),
            )
            p_out[i] = rm_ex["price"]
            d_out[i] = rm_ex["delta"]
            g_out[i] = rm_ex["gamma"]
            v_out[i] = rm_ex["vega"]
            t_out[i] = rm_ex["theta"]
            r_out[i] = rm_ex["rho"]
        elif isinstance(opt, EquityOption):
            has_pos_div = bool(
                pos.get("discrete_dividends")
                or pos.get("prop_dividends")
                or opt.discrete_dividends
                or opt.prop_dividends
            )
            if has_pos_div:
                rm_eq = opt.risk_metrics(
                    base_dt,
                    pos["spot"],
                    pos["pre_rate_or_curve"],
                    pos["vol"],
                    carry_or_div_yield=pos.get("carry_or_div_yield", 0.0),
                    crr_steps=int(pos.get("crr_steps", crr_steps)),
                    discrete_dividends=pos.get("discrete_dividends"),
                    prop_dividends=pos.get("prop_dividends"),
                )
                p_out[i] = rm_eq["price"]
                d_out[i] = rm_eq["delta"]
                g_out[i] = rm_eq["gamma"]
                v_out[i] = rm_eq["vega"]
                t_out[i] = rm_eq["theta"]
                r_out[i] = rm_eq["rho"]
            else:
                du_n = opt.du(base_dt)
                dc_n = opt.dc(base_dt)
                t_n = du_n / 252.0
                r_c = opt._resolve_cont_rate(pos["pre_rate_or_curve"], du_n, dc_n, default_conv="exp_252")
                q_c = opt._resolve_cont_rate(pos.get("carry_or_div_yield", 0.0), du_n, dc_n, default_conv="exp_252")
                S_val = float(pos["spot"])
                fwd_est = S_val * math.exp((r_c - q_c) * t_n)
                sig = opt._resolve_vol(pos["vol"], du_n, fwd_est)
                bsm_idx.append(i)
                bsm_ic.append(1 if opt.option_type == "CALL" else 0)
                bsm_ia.append(1 if opt.exercise == "AMERICAN" else 0)
                bsm_S.append(S_val)
                bsm_K.append(float(opt.strike))
                bsm_r.append(r_c)
                bsm_q.append(q_c)
                bsm_T.append(t_n)
                bsm_sg.append(sig)
        else:
            raise TypeError(f"Instrumento não suportado em price_options_portfolio: {type(opt)}")

    if bsm_idx:
        pb, db, gb, vb, tb, rb = _cy_price_batch(
            np.asarray(bsm_ic, dtype=np.int32),
            np.asarray(bsm_ia, dtype=np.int32),
            np.asarray(bsm_S, dtype=np.float64),
            np.asarray(bsm_K, dtype=np.float64),
            np.asarray(bsm_r, dtype=np.float64),
            np.asarray(bsm_q, dtype=np.float64),
            np.asarray(bsm_T, dtype=np.float64),
            np.asarray(bsm_sg, dtype=np.float64),
            int(crr_steps),
        )
        p_out[bsm_idx] = pb
        d_out[bsm_idx] = db
        g_out[bsm_idx] = gb
        v_out[bsm_idx] = vb
        t_out[bsm_idx] = tb
        r_out[bsm_idx] = rb

    if b76_idx:
        pb, db, gb, vb, tb, rb = _cy_price_b76_batch(
            np.asarray(b76_ic, dtype=np.int32),
            np.asarray(b76_F, dtype=np.float64),
            np.asarray(b76_K, dtype=np.float64),
            np.asarray(b76_r, dtype=np.float64),
            np.asarray(b76_T, dtype=np.float64),
            np.asarray(b76_sg, dtype=np.float64),
            np.asarray(b76_sc, dtype=np.float64),
        )
        p_out[b76_idx] = pb
        d_out[b76_idx] = db
        g_out[b76_idx] = gb
        v_out[b76_idx] = vb
        t_out[b76_idx] = tb
        r_out[b76_idx] = rb

    if bac_idx:
        ones_df = np.ones(len(bac_idx), dtype=np.float64)
        pb, db, gb, vb, tb = _cy_price_bac_batch(
            np.asarray(bac_ic, dtype=np.int32),
            np.asarray(bac_F, dtype=np.float64),
            np.asarray(bac_K, dtype=np.float64),
            ones_df,
            np.asarray(bac_T, dtype=np.float64),
            np.asarray(bac_sg, dtype=np.float64),
            np.asarray(bac_sc, dtype=np.float64),
        )
        p_out[bac_idx] = pb
        d_out[bac_idx] = db
        g_out[bac_idx] = gb
        v_out[bac_idx] = vb
        t_out[bac_idx] = tb
        r_out[bac_idx] = 0.0

    return pd.DataFrame({
        "ticker": tickers,
        "classe": classes,
        "option_type": opt_types,
        "exercise": exercises,
        "quantity": qty_arr,
        "price": p_out,
        "mtm": p_out * qty_arr,
        "delta": d_out,
        "gamma": g_out,
        "vega_1pct": v_out * 0.01,
        "theta_du": t_out / 252.0,
        "rho": r_out,
    })


def price_fx_options_portfolio(positions: List[Dict[str, Any]], base_date: Union[datetime.date, str]) -> pd.DataFrame:
    """Atalho vetorizado em Cython para carteiras de `FXOption`."""
    return price_options_portfolio(positions, base_date)


def price_idi_options_portfolio(positions: List[Dict[str, Any]], base_date: Union[datetime.date, str]) -> pd.DataFrame:
    """Atalho vetorizado em Cython para carteiras de `IDIOption`."""
    return price_options_portfolio(positions, base_date)


def price_di1_options_portfolio(positions: List[Dict[str, Any]], base_date: Union[datetime.date, str]) -> pd.DataFrame:
    """Atalho vetorizado em Cython para carteiras de `DI1Option`."""
    return price_options_portfolio(positions, base_date)


class Swaption(_BaseOption):
    """
    Swaption europeia sobre taxa de swap DI x Pré (modelos Black-76 lognormal ou Normal de Bachelier).
    Suporta convenção periódica (`swap_convention='periodic'`) ou swap zero-cupom composto B3 em base 252
    (`swap_convention='b3_zero'`), além de parâmetros diretos (`forward_swap_rate`, `annuity`) em modo offline.
    """

    def __init__(
        self,
        ticker: str,
        expiry_date: Union[datetime.date, str],
        swap_maturity_date: Optional[Union[datetime.date, str]] = None,
        strike_rate: float = 0.13,
        option_type: str = "PAYER",
        notional: float = 1_000_000.0,
        payment_dates: Optional[List[Union[datetime.date, str]]] = None,
        swap_convention: str = "periodic",
        calendar_name: str = "B3",
        holidays: Any = None,
        day_count: str = "BUS/252",
        rate_compounding: str = "auto",
        payment_freq_months: Optional[int] = None,
    ):
        opt_norm = option_type.strip().upper()
        if opt_norm in ("PAYER", "CALL"):
            mapped = "CALL"
        elif opt_norm in ("RECEIVER", "PUT"):
            mapped = "PUT"
        else:
            raise ValueError(f"option_type inválido para Swaption: {option_type}. Use 'PAYER'/'CALL' ou 'RECEIVER'/'PUT'.")
        conv_norm = swap_convention.strip().lower()
        if conv_norm not in ("periodic", "b3_zero"):
            raise ValueError(f"swap_convention inválido: {swap_convention}. Use 'periodic' ou 'b3_zero'.")
        dc_upper = str(day_count).strip().upper()
        self.day_count = "BUS/252" if dc_upper in ("BUS/252", "DU/252") else _normalize_day_count(dc_upper)
        self.rate_compounding = str(rate_compounding).strip().lower()
        self.payment_freq_months = int(payment_freq_months) if payment_freq_months is not None else None
        super().__init__(
            ticker=ticker,
            maturity_date=expiry_date,
            strike=strike_rate,
            option_type=mapped,
            exercise="EUROPEAN",
            calendar_name=calendar_name,
            holidays=holidays,
        )
        self.swaption_side = "PAYER" if mapped == "CALL" else "RECEIVER"
        self.swap_maturity_date = self._normalize_date(swap_maturity_date) if swap_maturity_date else None
        self.notional = float(notional)
        self.payment_dates = [self._normalize_date(d) for d in payment_dates] if payment_dates else None
        self.swap_convention = conv_norm

    def _resolve_swap_params(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        forward_swap_rate: Optional[float] = None,
        annuity: Optional[float] = None,
    ):
        base_dt = self._normalize_date(base_date)
        du_exp = self.du(base_dt)
        is_bus252 = self.day_count == "BUS/252"
        t_exp = (du_exp / 252.0) if is_bus252 else _year_fraction_bond(base_dt, self.maturity_date, self.day_count, freq=1)

        if forward_swap_rate is not None and annuity is not None:
            return du_exp, t_exp, float(forward_swap_rate), float(annuity)

        if self.payment_dates:
            pay_dates = sorted(d for d in self.payment_dates if d > self.maturity_date)
        elif self.swap_maturity_date is not None:
            if self.payment_freq_months is not None and self.payment_freq_months > 0:
                pay_dates = _generate_schedule_dates(
                    self.maturity_date, self.swap_maturity_date, self.payment_freq_months, cal=self.calendar
                )[1:]
            else:
                pay_dates = [self.swap_maturity_date]
        else:
            raise ValueError("Informe 'swap_maturity_date', 'payment_dates' ou ('forward_swap_rate', 'annuity').")

        if not pay_dates:
            raise ValueError("Não há datas de pagamento do swap posteriores ao vencimento da swaption.")

        if is_bus252 and self.rate_compounding == "auto" and not self._is_non_b3_curve(pre_rate_or_curve):
            r_exp = self._get_rate_for_du(pre_rate_or_curve, max(1, du_exp))
            df_exp = (1.0 + r_exp) ** (-du_exp / 252.0) if du_exp > 0 else 1.0

            if self.swap_convention == "b3_zero":
                du_end = max(du_exp + 1, int(self.calendar.bizdays(base_dt, pay_dates[-1])))
                r_end = self._get_rate_for_du(pre_rate_or_curve, du_end)
                df_end = (1.0 + r_end) ** (-du_end / 252.0)
                tau_swap = max(1e-12, (du_end - du_exp) / 252.0)
                fwd_calc = math.pow(df_exp / max(1e-15, df_end), 1.0 / tau_swap) - 1.0
                fwd_rate = float(forward_swap_rate) if forward_swap_rate is not None else fwd_calc
                ann_calc = df_exp * tau_swap / max(1e-8, 1.0 + fwd_rate)
                ann_eff = float(annuity) if annuity is not None else ann_calc
                return du_exp, t_exp, fwd_rate, ann_eff

            prev_du = du_exp
            ann_val = 0.0
            df_end = df_exp
            for pdt in pay_dates:
                du_i = max(prev_du + 1, int(self.calendar.bizdays(base_dt, pdt)))
                tau_i = (du_i - prev_du) / 252.0
                r_i = self._get_rate_for_du(pre_rate_or_curve, du_i)
                df_i = (1.0 + r_i) ** (-du_i / 252.0)
                ann_val += tau_i * df_i
                df_end = df_i
                prev_du = du_i

            fwd_rate = float(forward_swap_rate) if forward_swap_rate is not None else ((df_exp - df_end) / max(1e-12, ann_val))
            ann_eff = float(annuity) if annuity is not None else ann_val
            return du_exp, t_exp, fwd_rate, ann_eff

        _, df_exp = _resolve_discount_factor(
            pre_rate_or_curve, base_dt, self.maturity_date, self.calendar, self.day_count, self.rate_compounding
        )
        if self.swap_convention == "b3_zero":
            end_dt = pay_dates[-1]
            _, df_end = _resolve_discount_factor(
                pre_rate_or_curve, base_dt, end_dt, self.calendar, self.day_count, self.rate_compounding
            )
            tau_swap = (
                max(1e-12, (int(self.calendar.bizdays(self.maturity_date, end_dt))) / 252.0)
                if is_bus252
                else max(1e-12, _year_fraction_bond(self.maturity_date, end_dt, self.day_count, freq=1))
            )
            fwd_calc = math.pow(df_exp / max(1e-15, df_end), 1.0 / tau_swap) - 1.0
            fwd_rate = float(forward_swap_rate) if forward_swap_rate is not None else fwd_calc
            ann_calc = df_exp * tau_swap / max(1e-8, 1.0 + fwd_rate)
            ann_eff = float(annuity) if annuity is not None else ann_calc
            return du_exp, t_exp, fwd_rate, ann_eff

        prev_dt = self.maturity_date
        ann_val = 0.0
        df_end = df_exp
        for pdt in pay_dates:
            tau_i = (
                max(1e-12, int(self.calendar.bizdays(prev_dt, pdt)) / 252.0)
                if is_bus252
                else max(1e-12, _year_fraction_bond(prev_dt, pdt, self.day_count, freq=1))
            )
            _, df_i = _resolve_discount_factor(
                pre_rate_or_curve, base_dt, pdt, self.calendar, self.day_count, self.rate_compounding
            )
            ann_val += tau_i * df_i
            df_end = df_i
            prev_dt = pdt

        fwd_rate = float(forward_swap_rate) if forward_swap_rate is not None else ((df_exp - df_end) / max(1e-12, ann_val))
        ann_eff = float(annuity) if annuity is not None else ann_val
        return du_exp, t_exp, fwd_rate, ann_eff

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_swap_rate: Optional[float] = None,
        annuity: Optional[float] = None,
    ) -> Dict[str, float]:
        du_exp, t_exp, fwd_rate, ann_eff = self._resolve_swap_params(
            base_date, pre_rate_or_curve, forward_swap_rate=forward_swap_rate, annuity=annuity
        )
        vol_val = self._resolve_vol(vol, du_exp, fwd_rate)
        is_call = self.option_type == "CALL"
        scale = self.notional * ann_eff
        mdl = model.strip().lower()

        if mdl == "bachelier":
            p_u, d_u, g_u, v_u, th_u = _cy_bachelier(fwd_rate, self.strike, 1.0, t_exp, vol_val, is_call)
            return {
                "du": float(du_exp),
                "T": t_exp,
                "forward_swap_rate": fwd_rate,
                "annuity": ann_eff,
                "price": float(scale * p_u),
                "delta": float(scale * d_u),
                "gamma": float(scale * g_u),
                "vega": float(scale * v_u),
                "vega_1bp": float(scale * v_u * 1e-4),
                "theta": float(scale * th_u),
            }
        if mdl == "black76":
            p_u, d_u, g_u, v_u, th_u, _, _, _ = _cy_black76(fwd_rate, self.strike, 0.0, t_exp, vol_val, is_call)
            return {
                "du": float(du_exp),
                "T": t_exp,
                "forward_swap_rate": fwd_rate,
                "annuity": ann_eff,
                "price": float(scale * p_u),
                "delta": float(scale * d_u),
                "gamma": float(scale * g_u),
                "vega": float(scale * v_u),
                "vega_1pct": float(scale * v_u * 0.01),
                "theta": float(scale * th_u),
            }
        raise ValueError(f"Modelo inválido para Swaption: {model}. Use 'black76' ou 'bachelier'.")

    def price(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_swap_rate: Optional[float] = None,
        annuity: Optional[float] = None,
    ) -> float:
        return self.risk_metrics(base_date, pre_rate_or_curve, vol, model, forward_swap_rate, annuity)["price"]

    def implied_volatility(
        self,
        base_date: Union[datetime.date, str],
        market_price: float,
        pre_rate_or_curve: Union[float, Curve],
        model: str = "black76",
        forward_swap_rate: Optional[float] = None,
        annuity: Optional[float] = None,
    ) -> float:
        _, t_exp, fwd_rate, ann_eff = self._resolve_swap_params(
            base_date, pre_rate_or_curve, forward_swap_rate=forward_swap_rate, annuity=annuity
        )
        target_u = float(market_price) / max(1e-12, self.notional * ann_eff)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl == "bachelier":
            return float(_cy_iv_bachelier(target_u, fwd_rate, self.strike, 1.0, t_exp, is_call))
        if mdl == "black76":
            return float(_cy_iv_black76(target_u, fwd_rate, self.strike, 0.0, t_exp, is_call))
        raise ValueError(f"Modelo inválido para Swaption: {model}.")


class CapFloor(_BaseOption):
    """
    Cap ou Floor de taxa de juros (cesta de caplets/floorlets sobre DI1 / FRA),
    precificado pelos modelos Black-76 lognormal ou Normal de Bachelier.
    """

    def __init__(
        self,
        ticker: str,
        fixing_dates: List[Union[datetime.date, str]],
        payment_dates: List[Union[datetime.date, str]],
        strike_rate: float,
        option_type: str = "CAP",
        notional: float = 1_000_000.0,
        calendar_name: str = "B3",
        holidays: Any = None,
        day_count: str = "BUS/252",
        rate_compounding: str = "auto",
    ):
        if len(fixing_dates) != len(payment_dates) or not fixing_dates:
            raise ValueError("fixing_dates e payment_dates devem ser não vazios e de mesmo tamanho.")
        opt_norm = option_type.strip().upper()
        if opt_norm in ("CAP", "CALL"):
            mapped = "CALL"
        elif opt_norm in ("FLOOR", "PUT"):
            mapped = "PUT"
        else:
            raise ValueError(f"option_type inválido para CapFloor: {option_type}. Use 'CAP' ou 'FLOOR'.")
        dc_upper = str(day_count).strip().upper()
        self.day_count = "BUS/252" if dc_upper in ("BUS/252", "DU/252") else _normalize_day_count(dc_upper)
        self.rate_compounding = str(rate_compounding).strip().lower()
        self.fixing_dates = [self._normalize_date(d) for d in fixing_dates]
        self.payment_dates = [self._normalize_date(d) for d in payment_dates]
        super().__init__(
            ticker=ticker,
            maturity_date=max(self.payment_dates),
            strike=strike_rate,
            option_type=mapped,
            exercise="EUROPEAN",
            calendar_name=calendar_name,
            holidays=holidays,
        )
        self.capfloor_type = "CAP" if mapped == "CALL" else "FLOOR"
        self.notional = float(notional)

    def _evaluate_caplets(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_rates: Optional[List[float]] = None,
        build_rows: bool = True,
    ) -> Tuple[float, float, float, int, List[Dict[str, Any]]]:
        base_dt = self._normalize_date(base_date)
        is_call = self.option_type == "CALL"
        mdl = model.strip().lower()
        if mdl not in ("bachelier", "black76"):
            raise ValueError(f"Modelo inválido para CapFloor: {model}. Use 'black76' ou 'bachelier'.")
        is_bus252 = self.day_count == "BUS/252"
        use_legacy_b3 = is_bus252 and self.rate_compounding == "auto" and not self._is_non_b3_curve(pre_rate_or_curve)

        rows: List[Dict[str, Any]] = []
        total_pv = 0.0
        total_delta = 0.0
        total_vega = 0.0
        n_caplets = 0
        is_bachelier = mdl == "bachelier"
        notional = float(self.notional)
        strike = float(self.strike)

        for idx, (f_dt, p_dt) in enumerate(zip(self.fixing_dates, self.payment_dates)):
            if p_dt <= base_dt:
                continue
            du_fix = max(0, int(self.calendar.bizdays(base_dt, f_dt)))
            du_pay = max(du_fix + 1, int(self.calendar.bizdays(base_dt, p_dt)))
            if is_bus252:
                t_fix = du_fix / 252.0
                tau = (du_pay - du_fix) / 252.0
            else:
                t_fix = _year_fraction_bond(base_dt, f_dt, self.day_count, freq=1)
                tau = _year_fraction_bond(f_dt, p_dt, self.day_count, freq=1)

            if use_legacy_b3:
                r_fix = self._get_rate_for_du(pre_rate_or_curve, max(1, du_fix))
                df_fix = (1.0 + r_fix) ** (-du_fix / 252.0) if du_fix > 0 else 1.0
                r_pay = self._get_rate_for_du(pre_rate_or_curve, du_pay)
                df_pay = (1.0 + r_pay) ** (-du_pay / 252.0)
            else:
                _, df_fix = _resolve_discount_factor(
                    pre_rate_or_curve, base_dt, f_dt, self.calendar, self.day_count, self.rate_compounding
                )
                _, df_pay = _resolve_discount_factor(
                    pre_rate_or_curve, base_dt, p_dt, self.calendar, self.day_count, self.rate_compounding
                )

            fwd_i = float(forward_rates[idx]) if forward_rates is not None else (((df_fix / df_pay) - 1.0) / max(1e-12, tau))
            vol_i = self._resolve_vol(vol, max(1, du_fix), fwd_i)

            if is_bachelier:
                p_u, d_u, _, v_u, _ = _cy_bachelier(fwd_i, strike, df_pay, t_fix, vol_i, is_call)
            else:
                p_u, d_u, _, v_u, _, _, _, _ = _cy_black76(fwd_i, strike, 0.0, t_fix, vol_i, is_call)
                p_u *= df_pay
                d_u *= df_pay
                v_u *= df_pay

            scale = notional * tau
            pv_c = float(scale * p_u)
            delta_c = float(scale * d_u)
            vega_c = float(scale * v_u)
            total_pv += pv_c
            total_delta += delta_c
            total_vega += vega_c
            n_caplets += 1
            if build_rows:
                rows.append({
                    "fixing_date": f_dt,
                    "payment_date": p_dt,
                    "du_fix": du_fix,
                    "du_pay": du_pay,
                    "tau": tau,
                    "forward_rate": fwd_i,
                    "df_pay": df_pay,
                    "vol": vol_i,
                    "caplet_pv": pv_c,
                    "delta": delta_c,
                    "vega": vega_c,
                })
        return total_pv, total_delta, total_vega, n_caplets, rows

    def cashflow_table(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_rates: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        _, _, _, _, rows = self._evaluate_caplets(
            base_date, pre_rate_or_curve, vol, model=model, forward_rates=forward_rates, build_rows=True
        )
        return pd.DataFrame(rows)

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_rates: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        tot_pv, tot_delta, tot_vega, n_caplets, _ = self._evaluate_caplets(
            base_date, pre_rate_or_curve, vol, model=model, forward_rates=forward_rates, build_rows=False
        )
        if n_caplets == 0:
            return {"price": 0.0, "delta": 0.0, "vega": 0.0, "caplets": 0}
        return {
            "price": float(tot_pv),
            "delta": float(tot_delta),
            "vega": float(tot_vega),
            "caplets": int(n_caplets),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        model: str = "black76",
        forward_rates: Optional[List[float]] = None,
    ) -> float:
        return float(
            self._evaluate_caplets(
                base_date, pre_rate_or_curve, vol, model=model, forward_rates=forward_rates, build_rows=False
            )[0]
        )


class BarrierOption(_BaseOption):
    """
    Opção europeia com barreira (Reiner & Rubinstein, 1991):
    `down-and-out`, `down-and-in`, `up-and-out` e `up-and-in`.
    Quando `monitoring_steps` é informado (> 0), aplica a correção de continuidade
    de Broadie, Glasserman & Kou (1997) para monitoramento discreto.
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        strike: float,
        barrier: float,
        option_type: str = "CALL",
        barrier_type: str = "down-and-out",
        rebate: float = 0.0,
        monitoring_steps: Optional[int] = None,
        calendar_name: str = "B3",
        holidays: Any = None,
    ):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            strike=strike,
            option_type=option_type,
            exercise="EUROPEAN",
            calendar_name=calendar_name,
            holidays=holidays,
        )
        bt = barrier_type.strip().lower()
        if bt not in ("down-and-out", "down-and-in", "up-and-out", "up-and-in"):
            raise ValueError(f"barrier_type inválido: {barrier_type}")
        self.barrier = float(barrier)
        self.barrier_type = bt
        self.is_up = bt.startswith("up")
        self.is_out = bt.endswith("out")
        self.rebate = float(rebate)
        self.monitoring_steps = int(monitoring_steps) if monitoring_steps is not None else None

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> Dict[str, float]:
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        q_cont = self._resolve_cont_rate(carry_or_div_yield, du_n, dc_n, default_conv="exp_252")
        fwd_est = float(spot) * math.exp((r_cont - q_cont) * t_n)
        vol_val = self._resolve_vol(vol, du_n, fwd_est)

        h_eff = self.barrier
        if self.monitoring_steps is not None and self.monitoring_steps > 0 and t_n > 0.0:
            spot_f = float(spot)
            if (self.is_up and spot_f < self.barrier) or ((not self.is_up) and spot_f > self.barrier):
                beta_bgk = 0.5825971579
                dt_mon = t_n / float(self.monitoring_steps)
                shift = beta_bgk * vol_val * math.sqrt(dt_mon)
                h_eff = self.barrier * math.exp(shift if self.is_up else -shift)

        price, delta, gamma, vega, theta, rho = _cy_barrier_bsm_greeks(
            float(spot),
            self.strike,
            h_eff,
            r_cont,
            q_cont,
            t_n,
            vol_val,
            self.option_type == "CALL",
            self.is_up,
            self.is_out,
            self.rebate,
        )

        return {
            "du": float(du_n),
            "T": t_n,
            "r_cont": r_cont,
            "q_cont": q_cont,
            "barrier_eff": h_eff,
            "vol_eff": vol_val,
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "vega_1pct": float(vega * 0.01),
            "theta": float(theta),
            "theta_du": float(theta / 252.0),
            "rho": float(rho),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> float:
        return self.risk_metrics(base_date, spot, pre_rate_or_curve, vol, carry_or_div_yield)["price"]


class AsianOption(_BaseOption):
    """
    Opção asiática europeia de média recém-iniciada (contínua ou discreta em `n_fixings` datas):
    - `average_type='geometric'`: fórmula fechada de Kemna & Vorst (1990) / média geométrica discreta.
    - `average_type='arithmetic'`: aproximação lognormal de dois momentos de Levy (1992) / Turnbull & Wakeman (1991).
    """

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        strike: float,
        option_type: str = "CALL",
        average_type: str = "arithmetic",
        n_fixings: Optional[int] = None,
        calendar_name: str = "B3",
        holidays: Any = None,
    ):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            strike=strike,
            option_type=option_type,
            exercise="EUROPEAN",
            calendar_name=calendar_name,
            holidays=holidays,
        )
        avg = average_type.strip().lower()
        if avg not in ("arithmetic", "geometric"):
            raise ValueError("average_type deve ser 'arithmetic' ou 'geometric'.")
        self.average_type = avg
        self.n_fixings = int(n_fixings) if n_fixings is not None else None

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> Dict[str, float]:
        du_n = self.du(base_date)
        dc_n = self.dc(base_date)
        t_n = du_n / 252.0
        r_cont = self._resolve_cont_rate(pre_rate_or_curve, du_n, dc_n, default_conv="exp_252")
        q_cont = self._resolve_cont_rate(carry_or_div_yield, du_n, dc_n, default_conv="exp_252")
        fwd_est = float(spot) * math.exp((r_cont - q_cont) * t_n)
        vol_val = self._resolve_vol(vol, du_n, fwd_est)
        n_fix = self.n_fixings if (self.n_fixings is not None and self.n_fixings > 0) else 0
        is_geom = self.average_type == "geometric"
        price, delta, gamma, vega, theta, rho = _cy_asian_greeks(
            float(spot), self.strike, r_cont, q_cont, t_n, vol_val, self.option_type == "CALL", n_fix, is_geom
        )
        return {
            "du": float(du_n),
            "T": t_n,
            "r_cont": r_cont,
            "q_cont": q_cont,
            "vol_eff": vol_val,
            "price": float(price),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": float(vega),
            "vega_1pct": float(vega * 0.01),
            "theta": float(theta),
            "theta_du": float(theta / 252.0),
            "rho": float(rho),
        }

    def price(
        self,
        base_date: Union[datetime.date, str],
        spot: float,
        pre_rate_or_curve: Union[float, Curve],
        vol: Any,
        carry_or_div_yield: Union[float, Curve] = 0.0,
    ) -> float:
        return self.risk_metrics(base_date, spot, pre_rate_or_curve, vol, carry_or_div_yield)["price"]

