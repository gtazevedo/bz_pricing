import datetime
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.calendars import coerce_date as _to_date, get_calendar
from bz_pricing.core.curves import Curve
from bz_pricing.core.derivatives_core import (
    cme_conversion_factor,
    dv01_dap,
    dv01_ddi,
    dv01_di1,
    evaluate_ust_basket_batch,
    fair_dol,
    fair_ind,
    future_daily_settlement,
    ndf_mtm,
    price_di1_batch,
    pu_dap,
    pu_ddi,
    pu_di1,
    rate_from_pu_di1,
    sofr_convexity_adjustment_hw,
    sr1_arithmetic_convexity_adj,
    swap_pre_di_mtm,
)
from bz_pricing.data.cme import CMEClient, whole_months_between
from bz_pricing.data.loaders import B3DataLoader
from bz_pricing.instruments.offshore_bonds import (
    USTreasuryNoteBond,
    _ShiftedCurve,
    _generate_schedule_dates,
    _normalize_day_count,
    _resolve_discount_factor,
    _year_fraction_bond,
)


def _resolve_rate(rate_or_curve: Union[float, Curve], du: int, dc: int = 0) -> float:
    if isinstance(rate_or_curve, Curve):
        return float(rate_or_curve.get_rate(du, dc))
    return float(rate_or_curve)


class _BaseFuture:
    """Classe base para contratos futuros listados na B3."""

    ASSET_CODE = ""
    MULTIPLIER = 1.0

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        calendar_name: str = "B3",
        contract_multiplier: Optional[float] = None,
        holidays: Any = None,
    ):
        self.ticker = ticker.strip().upper()
        self.maturity_date = _to_date(maturity_date)
        self.calendar = get_calendar(calendar_name, holidays=holidays)
        if contract_multiplier is not None:
            self.MULTIPLIER = float(contract_multiplier)

    def _du(self, base_date: Union[datetime.date, str]) -> int:
        return max(0, int(self.calendar.bizdays(_to_date(base_date), self.maturity_date)))

    def _dc(self, base_date: Union[datetime.date, str]) -> int:
        return max(0, int((self.maturity_date - _to_date(base_date)).days))

    @classmethod
    def from_b3(
        cls,
        ticker: str,
        ref_date: Union[datetime.date, str],
        loader: Optional[B3DataLoader] = None,
        calendar_name: str = "B3",
    ) -> Dict:
        """
        Carrega os dados oficiais de fechamento/ajuste do contrato futuro na B3
        (arquivo SPRD / BVBG.187.01) e retorna instância e métricas oficiais.
        """
        dt = _to_date(ref_date)
        ldr = loader or B3DataLoader()
        asst = cls.ASSET_CODE or ticker[:3].upper()
        df = ldr.get_curve_instruments(dt, asst=asst)
        row = df[df["TckrSymb"].astype(str).str.upper() == ticker.strip().upper()]
        if row.empty:
            raise KeyError(f"Contrato '{ticker}' não encontrado no boletim B3 de {dt}.")
        rec = row.iloc[0]
        inst = cls(ticker=ticker, maturity_date=rec["XprtnDt"], calendar_name=calendar_name)
        return {
            "instrument": inst,
            "adjstd_qt": float(rec["AdjstdQt"]) if pd.notna(rec.get("AdjstdQt")) else None,
            "adjstd_qt_tax": (float(rec["AdjstdQtTax"]) / 100.0) if pd.notna(rec.get("AdjstdQtTax")) else None,
            "open_interest": float(rec["OpnIntrst"]) if pd.notna(rec.get("OpnIntrst")) else None,
        }

    def daily_settlement(
        self,
        pu_atual: float,
        pu_anterior: float,
        contracts: float = 1.0,
        direction: int = 1,
    ) -> float:
        """Calcula o ajuste diário B3 em moeda do contrato."""
        return float(
            future_daily_settlement(
                float(pu_atual),
                float(pu_anterior),
                float(self.MULTIPLIER),
                float(contracts),
                float(direction),
            )
        )


class DI1Future(_BaseFuture):
    """Contrato Futuro de Taxa Média de Depósitos Interfinanceiros de Um Dia (DI1 - B3)."""

    ASSET_CODE = "DI1"
    MULTIPLIER = 1.0

    def pu(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], round_2: bool = True) -> float:
        du = self._du(base_date)
        rate = _resolve_rate(rate_or_curve, du)
        return float(pu_di1(rate, du, round_2))

    def implied_rate(self, base_date: Union[datetime.date, str], pu_val: float) -> float:
        du = self._du(base_date)
        return float(rate_from_pu_di1(float(pu_val), du))

    def dv01(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], contracts: float = 1.0) -> float:
        du = self._du(base_date)
        rate = _resolve_rate(rate_or_curve, du)
        return float(dv01_di1(rate, du) * float(contracts))


class DDIFuture(_BaseFuture):
    """Contrato Futuro de Cupom Cambial (DDI - B3, base linear ACT/360 em USD)."""

    ASSET_CODE = "DDI"
    MULTIPLIER = 0.5  # USD 50.000 por contrato (face 100.000 pontos -> USD 0,50 por ponto)

    def pu(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], round_2: bool = True) -> float:
        du = self._du(base_date)
        dc = self._dc(base_date)
        rate = _resolve_rate(rate_or_curve, du, dc)
        return float(pu_ddi(rate, dc, round_2))

    def dv01(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], contracts: float = 1.0) -> float:
        du = self._du(base_date)
        dc = self._dc(base_date)
        rate = _resolve_rate(rate_or_curve, du, dc)
        return float(dv01_ddi(rate, dc) * self.MULTIPLIER * float(contracts))


class DAPFuture(_BaseFuture):
    """Contrato Futuro de Cupom de IPCA (DAP - B3, base exponencial 252 DU)."""

    ASSET_CODE = "DAP"
    MULTIPLIER = 0.00025  # R$ 0,00025 * VNA_IPCA por ponto (ou multiplicador em pontos de VNA)

    def pu(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], round_2: bool = True) -> float:
        du = self._du(base_date)
        rate = _resolve_rate(rate_or_curve, du)
        return float(pu_dap(rate, du, round_2))

    def dv01(self, base_date: Union[datetime.date, str], rate_or_curve: Union[float, Curve], contracts: float = 1.0) -> float:
        du = self._du(base_date)
        rate = _resolve_rate(rate_or_curve, du)
        return float(dv01_dap(rate, du) * float(contracts))

    def daily_settlement(
        self,
        pu_atual: float,
        pu_anterior: float,
        contracts: float = 1.0,
        direction: int = 1,
        vna_ntnb: float = 1.0,
    ) -> float:
        """Ajuste diário do DAP (em R$ quando `vna_ntnb` é informado, ou em pontos de VNA se `vna_ntnb=1.0`)."""
        return float(super().daily_settlement(pu_atual, pu_anterior, contracts=contracts, direction=direction) * float(vna_ntnb))


class DOLFuture(_BaseFuture):
    """Contrato Futuro de Taxa de Câmbio USD/BRL (DOL cheio: USD 50k; WDO mini: USD 10k)."""

    ASSET_CODE = "DOL"

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        calendar_name: str = "B3",
        mini: Optional[bool] = None,
        contract_multiplier: Optional[float] = None,
    ):
        super().__init__(ticker, maturity_date, calendar_name=calendar_name)
        is_mini = (self.ticker.startswith("WDO")) if mini is None else bool(mini)
        self.MULTIPLIER = float(contract_multiplier) if contract_multiplier is not None else (10.0 if is_mini else 50.0)

    def fair_price(
        self,
        base_date: Union[datetime.date, str],
        spot_ptax: float,
        pre_rate_or_curve: Union[float, Curve],
        cupom_rate_or_curve: Union[float, Curve],
    ) -> float:
        du = self._du(base_date)
        dc = self._dc(base_date)
        r_pre = _resolve_rate(pre_rate_or_curve, du, dc)
        r_cup = _resolve_rate(cupom_rate_or_curve, du, dc)
        return float(fair_dol(float(spot_ptax), r_pre, du, r_cup, dc))


class INDFuture(_BaseFuture):
    """Contrato Futuro de Ibovespa (IND cheio: R$ 1,00/ponto; WIN mini: R$ 0,20/ponto)."""

    ASSET_CODE = "IND"

    def __init__(
        self,
        ticker: str,
        maturity_date: Union[datetime.date, str],
        calendar_name: str = "B3",
        mini: Optional[bool] = None,
        contract_multiplier: Optional[float] = None,
    ):
        super().__init__(ticker, maturity_date, calendar_name=calendar_name)
        is_mini = (self.ticker.startswith("WIN")) if mini is None else bool(mini)
        self.MULTIPLIER = float(contract_multiplier) if contract_multiplier is not None else (0.20 if is_mini else 1.00)

    def fair_price(
        self,
        base_date: Union[datetime.date, str],
        spot_ibov: float,
        pre_rate_or_curve: Union[float, Curve],
        div_yield: float = 0.0,
    ) -> float:
        du = self._du(base_date)
        r_pre = _resolve_rate(pre_rate_or_curve, du)
        return float(fair_ind(float(spot_ibov), r_pre, du, float(div_yield)))


class SwapDIxPRE:
    """
    Contrato de Swap DI x Pré (B3).
    `fixed_direction = 1`: ativo na ponta Pré (recebe Pré, paga DI).
    `fixed_direction = -1`: ativo na ponta DI (recebe DI, paga Pré).
    """

    def __init__(
        self,
        notional: float,
        start_date: Union[datetime.date, str],
        maturity_date: Union[datetime.date, str],
        fixed_rate: float,
        fixed_direction: int = 1,
        calendar_name: str = "B3",
        holidays: Any = None,
    ):
        self.notional = float(notional)
        self.start_date = _to_date(start_date)
        self.maturity_date = _to_date(maturity_date)
        self.fixed_rate = float(fixed_rate)
        self.fixed_direction = 1 if fixed_direction >= 0 else -1
        self.calendar = get_calendar(calendar_name, holidays=holidays)

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        di_accrued_factor: float = 1.0,
    ) -> Dict[str, float]:
        base_dt = _to_date(base_date)
        du_rem = max(0, int(self.calendar.bizdays(base_dt, self.maturity_date)))
        du_total = max(0, int(self.calendar.bizdays(self.start_date, self.maturity_date)))
        r_mkt = _resolve_rate(pre_rate_or_curve, du_rem)

        mtm, pv_pre, pv_di, dv01_pre = swap_pre_di_mtm(
            self.notional,
            self.fixed_rate,
            r_mkt,
            du_total,
            float(di_accrued_factor),
            float(self.fixed_direction),
            du_rem,
        )

        return {
            "mtm": float(mtm),
            "pv_pre": float(pv_pre),
            "pv_di": float(pv_di),
            "dv01": float(dv01_pre),
            "du_rem": du_rem,
        }

    def mtm(
        self,
        base_date: Union[datetime.date, str],
        pre_rate_or_curve: Union[float, Curve],
        di_accrued_factor: float = 1.0,
    ) -> float:
        return self.risk_metrics(base_date, pre_rate_or_curve, di_accrued_factor)["mtm"]


class SwapDIxIPCA:
    """Swap DI x IPCA (base 252 DU) com marcação a mercado pelo cupom de IPCA."""

    def __init__(
        self,
        notional: float,
        start_date: Union[datetime.date, str],
        maturity_date: Union[datetime.date, str],
        ipca_coupon_rate: float,
        ipca_direction: int = 1,
        calendar_name: str = "B3",
        holidays: Any = None,
    ):
        self.notional = float(notional)
        self.start_date = _to_date(start_date)
        self.maturity_date = _to_date(maturity_date)
        self.ipca_coupon_rate = float(ipca_coupon_rate)
        self.ipca_direction = 1 if ipca_direction >= 0 else -1
        self.calendar = get_calendar(calendar_name, holidays=holidays)

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        cupom_ipca_rate_or_curve: Union[float, Curve],
        ipca_accrued_factor: float = 1.0,
        di_accrued_factor: float = 1.0,
    ) -> Dict[str, float]:
        base_dt = _to_date(base_date)
        du_rem = max(0, int(self.calendar.bizdays(base_dt, self.maturity_date)))
        du_total = max(0, int(self.calendar.bizdays(self.start_date, self.maturity_date)))
        r_cup = _resolve_rate(cupom_ipca_rate_or_curve, du_rem)

        df_cup = math.pow(1.0 + r_cup, du_rem / 252.0) if du_rem > 0 else 1.0
        fv_ipca = self.notional * float(ipca_accrued_factor) * (math.pow(1.0 + self.ipca_coupon_rate, du_total / 252.0) if du_total > 0 else 1.0)
        pv_ipca = fv_ipca / df_cup
        pv_di = self.notional * float(di_accrued_factor)
        mtm = float(self.ipca_direction) * (pv_ipca - pv_di)

        df_up = math.pow(1.0 + r_cup + 0.0001, du_rem / 252.0) if du_rem > 0 else 1.0
        dv01 = float(self.ipca_direction) * ((fv_ipca / df_up) - pv_ipca)
        return {"mtm": float(mtm), "pv_ipca": float(pv_ipca), "pv_di": float(pv_di), "dv01": float(dv01), "du_rem": du_rem}


class NDFContract:
    """Contrato a Termo de Moeda Sem Entrega Física (NDF USD/BRL)."""

    def __init__(
        self,
        notional_usd: float,
        maturity_date: Union[datetime.date, str],
        strike_brl: float,
        direction: int = 1,
        calendar_name: str = "B3",
        holidays: Any = None,
    ):
        self.notional_usd = float(notional_usd)
        self.maturity_date = _to_date(maturity_date)
        self.strike_brl = float(strike_brl)
        self.direction = 1 if direction >= 0 else -1
        self.calendar = get_calendar(calendar_name, holidays=holidays)

    def mtm(
        self,
        base_date: Union[datetime.date, str],
        spot_ptax: float,
        pre_rate_or_curve: Union[float, Curve],
        cupom_rate_or_curve: Union[float, Curve],
    ) -> float:
        base_dt = _to_date(base_date)
        du = max(0, int(self.calendar.bizdays(base_dt, self.maturity_date)))
        dc = max(0, int((self.maturity_date - base_dt).days))
        r_pre = _resolve_rate(pre_rate_or_curve, du, dc)
        r_cup = _resolve_rate(cupom_rate_or_curve, du, dc)
        return float(
            ndf_mtm(
                self.notional_usd,
                self.strike_brl,
                float(spot_ptax),
                r_pre,
                du,
                r_cup,
                dc,
                float(self.direction),
            )
        )


def price_di1_portfolio(
    positions: List[Dict],
    base_date: Union[datetime.date, str],
    pre_curve: Optional[Union[float, Curve]] = None,
) -> pd.DataFrame:
    """
    Precifica em lote uma carteira de contratos futuros DI1 usando o núcleo Cython
    `price_di1_batch`.
    """
    if not positions:
        return pd.DataFrame(columns=["ticker", "du", "rate", "contracts", "pu", "dv01"])

    from bz_pricing.core.calendars import bizdays_batch

    base_dt = _to_date(base_date)
    n_pos = len(positions)
    tickers: List[str] = [None] * n_pos
    dus = np.empty(n_pos, dtype=np.int32)
    rates = np.empty(n_pos, dtype=np.float64)
    contracts = np.empty(n_pos, dtype=np.float64)
    pre_is_curve = isinstance(pre_curve, Curve)
    curve_groups: Dict[int, Tuple[Curve, List[int]]] = {}
    cal_groups: Dict[int, Tuple[Any, List[datetime.date], List[int]]] = {}

    for idx_p, pos in enumerate(positions):
        inst: DI1Future = pos["instrument"]
        tickers[idx_p] = inst.ticker
        contracts[idx_p] = float(pos.get("contracts", pos.get("quantity", 1.0)))
        cal_id = id(inst.calendar)
        grp_cal = cal_groups.get(cal_id)
        if grp_cal is None:
            cal_groups[cal_id] = (inst.calendar, [inst.maturity_date], [idx_p])
        else:
            grp_cal[1].append(inst.maturity_date)
            grp_cal[2].append(idx_p)

        rc = pos.get("rate", None)
        if rc is None:
            if pre_curve is None:
                raise ValueError(f"Informe 'rate' ou 'pre_curve' para {inst.ticker}.")
            if pre_is_curve:
                cid = id(pre_curve)
                if cid not in curve_groups:
                    curve_groups[cid] = (pre_curve, [])
                curve_groups[cid][1].append(idx_p)
            else:
                rates[idx_p] = float(pre_curve)
        elif isinstance(rc, Curve):
            cid = id(rc)
            if cid not in curve_groups:
                curve_groups[cid] = (rc, [])
            curve_groups[cid][1].append(idx_p)
        else:
            rates[idx_p] = float(rc)

    for cal_obj, mat_list, pos_list in cal_groups.values():
        du_batch = np.maximum(0, bizdays_batch(cal_obj, base_dt, mat_list))
        if len(pos_list) == n_pos:
            dus[:] = du_batch
        else:
            dus[pos_list] = du_batch

    for crv_obj, idxs in curve_groups.values():
        if len(idxs) == n_pos:
            rates[:] = np.asarray(crv_obj.get_rates(dus.astype(np.float64)), dtype=np.float64)
        else:
            idx_arr = np.asarray(idxs, dtype=np.intp)
            rates[idx_arr] = np.asarray(crv_obj.get_rates(dus[idx_arr].astype(np.float64)), dtype=np.float64)

    pus, dv01s = price_di1_batch(rates, dus, contracts)
    return pd.DataFrame({
        "ticker": tickers,
        "du": dus,
        "rate": rates,
        "contracts": contracts,
        "pu": pus,
        "dv01": dv01s,
    })


_OIS_INDEX_DEFAULTS = {
    "SOFR": ("ACT/360", "US"),
    "FEDFUNDS": ("ACT/360", "US"),
    "ESTR": ("ACT/360", "TARGET"),
    "EURIBOR": ("ACT/360", "TARGET"),
    "SONIA": ("ACT/365", "UK"),
    "TONA": ("ACT/365", "ACTUAL"),
}


def _bump_rate_or_curve(rate_or_curve: Union[float, Curve], shift: float, default_basis: float) -> Union[float, Curve]:
    if isinstance(rate_or_curve, Curve):
        return _ShiftedCurve(rate_or_curve, shift, default_basis=default_basis)
    return float(rate_or_curve) + float(shift)


class OISSwap:
    """
    Swap de taxa de juros overnight offshore (Overnight Indexed Swap: SOFR, ESTR, SONIA, TONA, FEDFUNDS).
    A ponta fixa paga taxa periódica simples segundo a convenção do contrato, enquanto a ponta
    flutuante acumula a composição diária overnight projetada pela curva de forwarding.
    `fixed_direction = 1` recebe a ponta fixa e paga a ponta flutuante; `-1` inverte a posição.
    """

    def __init__(
        self,
        notional: float,
        start_date: Union[datetime.date, str],
        maturity_date: Union[datetime.date, str],
        fixed_rate: float,
        fixed_direction: int = 1,
        payment_freq_months: int = 12,
        day_count: Optional[str] = None,
        index_name: str = "SOFR",
        calendar_name: Optional[str] = None,
        holidays: Any = None,
        payment_dates: Optional[List[Union[datetime.date, str]]] = None,
        spread: float = 0.0,
        date_adjustment: str = "modified_following",
        rate_compounding: str = "auto",
    ):
        self.notional = float(notional)
        self.start_date = _to_date(start_date)
        self.maturity_date = _to_date(maturity_date)
        if self.maturity_date <= self.start_date:
            raise ValueError("maturity_date deve ser posterior a start_date.")
        self.fixed_rate = float(fixed_rate)
        self.fixed_direction = 1 if fixed_direction >= 0 else -1
        self.payment_freq_months = int(payment_freq_months) if payment_freq_months is not None else 12
        self.index_name = str(index_name).strip().upper()
        def_dc, def_cal = _OIS_INDEX_DEFAULTS.get(self.index_name, ("ACT/360", "US"))
        self.day_count = _normalize_day_count(day_count) if day_count is not None else def_dc
        cal_use = calendar_name if calendar_name is not None else def_cal
        self.calendar = get_calendar(cal_use, holidays=holidays)
        self.spread = float(spread)
        self.date_adjustment = str(date_adjustment).strip().lower()
        self.rate_compounding = str(rate_compounding).strip().lower()
        if payment_dates is not None:
            pts = sorted({_to_date(d) for d in payment_dates if _to_date(d) > self.start_date})
            self.schedule_dates = [self.start_date] + pts
        else:
            self.schedule_dates = _generate_schedule_dates(
                self.start_date,
                self.maturity_date,
                self.payment_freq_months,
                cal=self.calendar,
                date_adjustment=self.date_adjustment,
            )

    def _evaluate_periods(
        self,
        base_dt: datetime.date,
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
        build_rows: bool = True,
    ) -> Tuple[float, float, float, List[Dict[str, Any]]]:
        fwd_same = forwarding_curve is None or forwarding_curve is discount_curve
        fwd_src = discount_curve if fwd_same else forwarding_curve
        rows: List[Dict[str, Any]] = []
        pv_fix = 0.0
        pv_flt = 0.0
        annuity = 0.0
        prev_d_end: Optional[datetime.date] = None
        prev_df_fwd: float = 1.0

        for idx in range(1, len(self.schedule_dates)):
            d_start = self.schedule_dates[idx - 1]
            d_end = self.schedule_dates[idx]
            if d_end <= base_dt:
                continue
            alpha = _year_fraction_bond(d_start, d_end, self.day_count, freq=1)
            _, df_disc = _resolve_discount_factor(
                discount_curve, base_dt, d_end, self.calendar, self.day_count, self.rate_compounding
            )
            df_fwd_end = df_disc if fwd_same else _resolve_discount_factor(
                fwd_src, base_dt, d_end, self.calendar, self.day_count, self.rate_compounding
            )[1]
            if d_start <= base_dt:
                df_fwd_start = 1.0
                acc_fac = float(accrued_overnight_factor)
            else:
                if prev_d_end == d_start:
                    df_fwd_start = prev_df_fwd
                else:
                    df_fwd_start = _resolve_discount_factor(
                        fwd_src, base_dt, d_start, self.calendar, self.day_count, self.rate_compounding
                    )[1]
                acc_fac = 1.0
            prev_d_end = d_end
            prev_df_fwd = df_fwd_end

            comp_factor = acc_fac * (df_fwd_start / max(1e-15, df_fwd_end))
            cf_fix = self.notional * self.fixed_rate * alpha
            cf_flt = self.notional * ((comp_factor - 1.0) + self.spread * alpha)
            pv_fix_i = cf_fix * df_disc
            pv_flt_i = cf_flt * df_disc
            pv_fix += pv_fix_i
            pv_flt += pv_flt_i
            annuity += alpha * df_disc
            if build_rows:
                rows.append({
                    "period_start": d_start,
                    "payment_date": d_end,
                    "dc_pay": (d_end - base_dt).days,
                    "alpha": alpha,
                    "df_discount": df_disc,
                    "df_forward_start": df_fwd_start,
                    "df_forward_end": df_fwd_end,
                    "forward_rate": (comp_factor - 1.0) / max(1e-12, alpha),
                    "cf_fixed": cf_fix,
                    "cf_floating": cf_flt,
                    "pv_fixed": pv_fix_i,
                    "pv_floating": pv_flt_i,
                })
        return float(pv_fix), float(pv_flt), float(annuity), rows

    def _period_rows(
        self,
        base_dt: datetime.date,
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> List[Dict[str, Any]]:
        return self._evaluate_periods(
            base_dt, discount_curve, forwarding_curve, accrued_overnight_factor, build_rows=True
        )[3]

    def cashflow_table(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            self._period_rows(_to_date(base_date), discount_curve, forwarding_curve, accrued_overnight_factor)
        )

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> Dict[str, float]:
        base_dt = _to_date(base_date)
        pv_fix, pv_flt, annuity, _ = self._evaluate_periods(
            base_dt, discount_curve, forwarding_curve, accrued_overnight_factor, build_rows=False
        )
        if annuity <= 0.0 and pv_fix == 0.0 and pv_flt == 0.0:
            return {"mtm": 0.0, "pv_fixed": 0.0, "pv_floating": 0.0, "annuity": 0.0, "par_rate": 0.0, "dv01": 0.0}

        par_rate = (pv_flt - self.notional * self.spread * annuity) / (self.notional * annuity) if annuity > 0.0 else 0.0
        mtm_val = float(self.fixed_direction) * (pv_fix - pv_flt)

        basis_def = 365.0 if "365" in self.day_count else 360.0
        d_up = _bump_rate_or_curve(discount_curve, 1e-4, basis_def)
        f_up = _bump_rate_or_curve(forwarding_curve, 1e-4, basis_def) if forwarding_curve is not None else None
        pv_fix_up, pv_flt_up, _, _ = self._evaluate_periods(
            base_dt, d_up, f_up, accrued_overnight_factor, build_rows=False
        )
        mtm_up = float(self.fixed_direction) * (pv_fix_up - pv_flt_up)

        return {
            "mtm": float(mtm_val),
            "pv_fixed": float(pv_fix),
            "pv_floating": float(pv_flt),
            "annuity": float(annuity),
            "par_rate": float(par_rate),
            "dv01": float(mtm_up - mtm_val),
        }

    def par_rate(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> float:
        _, pv_flt, annuity, _ = self._evaluate_periods(
            _to_date(base_date), discount_curve, forwarding_curve, accrued_overnight_factor, build_rows=False
        )
        return float((pv_flt - self.notional * self.spread * annuity) / (self.notional * annuity)) if annuity > 0.0 else 0.0

    def mtm(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> float:
        pv_fix, pv_flt, _, _ = self._evaluate_periods(
            _to_date(base_date), discount_curve, forwarding_curve, accrued_overnight_factor, build_rows=False
        )
        return float(self.fixed_direction) * (pv_fix - pv_flt)

    def dv01(
        self,
        base_date: Union[datetime.date, str],
        discount_curve: Union[float, Curve],
        forwarding_curve: Optional[Union[float, Curve]] = None,
        accrued_overnight_factor: float = 1.0,
    ) -> float:
        return self.risk_metrics(base_date, discount_curve, forwarding_curve, accrued_overnight_factor)["dv01"]


class SOFRFuture:
    """
    Contrato futuro CME sobre taxa SOFR:
    - 'SR3' (3 meses composto): multiplicador padrão de USD 2.500 por ponto de índice (USD 25 por bp).
    - 'SR1' (1 mês médio aritmético/contínuo): multiplicador padrão de USD 4.167 por ponto (USD 41,67 por bp).
    """

    def __init__(
        self,
        ticker: str,
        start_date: Union[datetime.date, str],
        end_date: Union[datetime.date, str],
        contract_type: str = "SR3",
        contract_multiplier: Optional[float] = None,
        calendar_name: str = "US",
        holidays: Any = None,
        rate_compounding: str = "auto",
    ):
        self.ticker = ticker.strip().upper()
        self.start_date = _to_date(start_date)
        self.end_date = _to_date(end_date)
        if self.end_date <= self.start_date:
            raise ValueError("end_date deve ser posterior a start_date.")
        ctype = str(contract_type).strip().upper()
        if ctype not in ("SR3", "SR1"):
            raise ValueError("contract_type inválido. Use 'SR3' ou 'SR1'.")
        self.contract_type = ctype
        default_mult = 2500.0 if ctype == "SR3" else 4167.0
        self.MULTIPLIER = float(contract_multiplier) if contract_multiplier is not None else default_mult
        self.calendar = get_calendar(calendar_name, holidays=holidays)
        self.rate_compounding = str(rate_compounding).strip().lower()

    def accrued_factor_from_fixings(
        self,
        base_date: Union[datetime.date, str],
        fixings: Any,
        rate_is_percent: bool = False,
    ) -> float:
        """
        Acumula fixings diários realizados de SOFR entre `start_date` e `base_date`
        para produzir o `accrued_factor` compatível com contratos em curso (`SR3` ou `SR1`).
        """
        base_dt = _to_date(base_date)
        end_cap = min(base_dt, self.end_date)
        if end_cap <= self.start_date:
            return 1.0

        if isinstance(fixings, pd.Series):
            s = fixings.dropna().copy()
            s.index = pd.to_datetime(s.index).date
            pairs = sorted(s.items(), key=lambda x: x[0])
        elif isinstance(fixings, dict):
            pairs = sorted(((_to_date(k), float(v)) for k, v in fixings.items()), key=lambda x: x[0])
        elif isinstance(fixings, pd.DataFrame):
            d_col = next((c for c in ("effectiveDate", "date", "data", "dt") if c in fixings.columns), fixings.columns[0])
            r_col = next((c for c in ("percentRate", "rate", "taxa", "valor", "value") if c in fixings.columns), fixings.columns[-1])
            df_tmp = fixings[[d_col, r_col]].dropna().copy()
            pairs = sorted(
                ((_to_date(d), float(r)) for d, r in zip(df_tmp[d_col], df_tmp[r_col])),
                key=lambda x: x[0],
            )
        else:
            pairs = sorted(((_to_date(d), float(r)) for d, r in fixings), key=lambda x: x[0])

        scale = 0.01 if rate_is_percent else 1.0
        obs = [(d, float(r) * scale) for d, r in pairs if d < end_cap]
        if not obs:
            return 1.0

        # Seleciona fixings dentro da janela [start_date, end_cap) usando o ultimo fixing anterior como carrying se start_date for feriado/fim de semana
        before_or_start = [x for x in obs if x[0] <= self.start_date]
        in_win = [x for x in obs if x[0] > self.start_date]
        seq: List[tuple] = []
        if before_or_start:
            seq.append((self.start_date, before_or_start[-1][1]))
        seq.extend(in_win)
        if not seq:
            return 1.0

        acc_comp = 1.0
        acc_arith = 0.0
        for idx, (d_i, r_i) in enumerate(seq):
            d_next = min(seq[idx + 1][0], end_cap) if idx + 1 < len(seq) else end_cap
            w_days = max(0, (d_next - d_i).days)
            if w_days <= 0:
                continue
            if self.contract_type == "SR1":
                acc_arith += r_i * (float(w_days) / 360.0)
            else:
                acc_comp *= 1.0 + r_i * (float(w_days) / 360.0)

        return float(math.exp(acc_arith)) if self.contract_type == "SR1" else float(acc_comp)

    def convexity_adjustment(
        self,
        base_date: Union[datetime.date, str],
        sigma_n: float,
        mean_reversion: float = 0.0,
        rate_ref: float = 0.0,
        from_futures_rate: bool = False,
    ) -> float:
        """
        Calcula o ajuste de convexidade Hull-White 1-Fator (ou Ho-Lee para `mean_reversion=0`)
        adequado ao tipo do contrato (`SR3` composto in-arrears ou `SR1` média aritmética).
        """
        base_dt = _to_date(base_date)
        t1 = max(0.0, float((self.start_date - base_dt).days) / 365.0)
        t2 = max(t1, float((self.end_date - base_dt).days) / 365.0)
        if t2 <= t1 or float(sigma_n) <= 0.0:
            return 0.0
        if self.contract_type == "SR1":
            return float(sr1_arithmetic_convexity_adj(t1, t2, float(sigma_n), float(mean_reversion)))
        return float(
            sofr_convexity_adjustment_hw(
                t1,
                t2,
                float(sigma_n),
                float(mean_reversion),
                float(rate_ref),
                True,
                bool(from_futures_rate),
            )
        )

    def fair_rate(
        self,
        base_date: Union[datetime.date, str],
        sofr_curve: Union[float, Curve],
        accrued_factor: float = 1.0,
        convexity_adj: float = 0.0,
        sigma_n: Optional[float] = None,
        mean_reversion: float = 0.0,
        vol_surface: Any = None,
    ) -> float:
        base_dt = _to_date(base_date)
        tau = float((self.end_date - self.start_date).days) / 360.0
        if self.end_date <= base_dt:
            return (float(accrued_factor) - 1.0) / max(1e-12, tau)
        _, df_end = _resolve_discount_factor(
            sofr_curve, base_dt, self.end_date, self.calendar, "ACT/360", self.rate_compounding
        )
        if base_dt < self.start_date:
            _, df_start = _resolve_discount_factor(
                sofr_curve, base_dt, self.start_date, self.calendar, "ACT/360", self.rate_compounding
            )
            ratio = df_start / max(1e-15, df_end)
        else:
            ratio = float(accrued_factor) / max(1e-15, df_end)

        if self.contract_type == "SR1":
            base_rate = math.log(max(1e-12, ratio)) / max(1e-12, tau)
        else:
            base_rate = (ratio - 1.0) / max(1e-12, tau)

        ca = float(convexity_adj)
        if ca == 0.0 and (sigma_n is not None or vol_surface is not None):
            t1 = max(0.0, float((self.start_date - base_dt).days) / 365.0)
            if sigma_n is not None:
                sig_val = float(sigma_n)
            else:
                sig_val = float(vol_surface.get_vol(t1, strike=base_rate, forward=base_rate))
            ca = self.convexity_adjustment(
                base_dt,
                sig_val,
                mean_reversion=mean_reversion,
                rate_ref=base_rate,
                from_futures_rate=False,
            )
        return float(base_rate + ca)

    def fair_price(
        self,
        base_date: Union[datetime.date, str],
        sofr_curve: Union[float, Curve],
        accrued_factor: float = 1.0,
        convexity_adj: float = 0.0,
        sigma_n: Optional[float] = None,
        mean_reversion: float = 0.0,
        vol_surface: Any = None,
    ) -> float:
        r = self.fair_rate(
            base_date,
            sofr_curve,
            accrued_factor=accrued_factor,
            convexity_adj=convexity_adj,
            sigma_n=sigma_n,
            mean_reversion=mean_reversion,
            vol_surface=vol_surface,
        )
        return 100.0 * (1.0 - r)

    @staticmethod
    def implied_rate(price: float) -> float:
        return (100.0 - float(price)) / 100.0

    def dv01(self, contracts: float = 1.0) -> float:
        return float(self.MULTIPLIER * 0.01 * float(contracts))

    def daily_settlement(
        self,
        price_atual: float,
        price_anterior: float,
        contracts: float = 1.0,
        direction: int = 1,
    ) -> float:
        sgn = 1.0 if direction >= 0 else -1.0
        return float(sgn * float(contracts) * self.MULTIPLIER * (float(price_atual) - float(price_anterior)))


class CrossCurrencySwap:
    """
    Swap de moedas entre Brasil (DI ou Pré em BUS/252) e moeda estrangeira (USD/EUR em ACT/360 ou ACT/365),
    com troca de principal opcional e cálculo integralmente offline de MtM, DV01 por ponta, delta FX,
    taxa/spread par doméstico e basis spread par na ponta externa.
    """

    def __init__(
        self,
        notional_foreign: float,
        start_date: Union[datetime.date, str],
        maturity_date: Union[datetime.date, str],
        initial_fx_spot: Optional[float] = None,
        notional_brl: Optional[float] = None,
        brl_direction: int = 1,
        brl_leg_type: str = "DI",
        foreign_leg_type: str = "FLOAT",
        brl_rate: float = 0.0,
        foreign_rate: float = 0.0,
        payment_freq_months: int = 6,
        day_count_foreign: str = "ACT/360",
        include_notional_exchange: bool = True,
        calendar_brl: str = "B3",
        calendar_foreign: str = "US",
        holidays_brl: Any = None,
        holidays_foreign: Any = None,
        payment_dates: Optional[List[Union[datetime.date, str]]] = None,
        foreign_rate_compounding: str = "auto",
    ):
        self.notional_foreign = float(notional_foreign)
        self.start_date = _to_date(start_date)
        self.maturity_date = _to_date(maturity_date)
        if self.maturity_date <= self.start_date:
            raise ValueError("maturity_date deve ser posterior a start_date.")
        self.initial_fx_spot = float(initial_fx_spot) if initial_fx_spot is not None else None
        self.notional_brl = float(notional_brl) if notional_brl is not None else None
        self.brl_direction = 1 if brl_direction >= 0 else -1
        b_type = str(brl_leg_type).strip().upper()
        f_type = str(foreign_leg_type).strip().upper()
        if b_type not in ("DI", "PRE"):
            raise ValueError("brl_leg_type deve ser 'DI' ou 'PRE'.")
        if f_type not in ("FLOAT", "FIXED"):
            raise ValueError("foreign_leg_type deve ser 'FLOAT' ou 'FIXED'.")
        self.brl_leg_type = b_type
        self.foreign_leg_type = f_type
        self.brl_rate = float(brl_rate)
        self.foreign_rate = float(foreign_rate)
        self.payment_freq_months = int(payment_freq_months) if payment_freq_months is not None else 6
        self.day_count_foreign = _normalize_day_count(day_count_foreign)
        self.include_notional_exchange = bool(include_notional_exchange)
        self.calendar_brl = get_calendar(calendar_brl, holidays=holidays_brl)
        self.calendar_foreign = get_calendar(calendar_foreign, holidays=holidays_foreign)
        self.foreign_rate_compounding = str(foreign_rate_compounding).strip().lower()
        if payment_dates is not None:
            pts = sorted({_to_date(d) for d in payment_dates if _to_date(d) > self.start_date})
            self.schedule_dates = [self.start_date] + pts
        else:
            self.schedule_dates = _generate_schedule_dates(
                self.start_date,
                self.maturity_date,
                self.payment_freq_months,
                cal=self.calendar_foreign,
                date_adjustment="modified_following",
            )

    def _effective_notional_brl(self, fx_spot: float) -> float:
        if self.notional_brl is not None:
            return self.notional_brl
        ref_fx = self.initial_fx_spot if self.initial_fx_spot is not None else float(fx_spot)
        return self.notional_foreign * ref_fx

    def _evaluate_legs(
        self,
        base_dt: datetime.date,
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
        brl_rate_override: Optional[float] = None,
        foreign_rate_override: Optional[float] = None,
        build_rows: bool = True,
        eval_brl: bool = True,
        eval_foreign: bool = True,
    ) -> Dict[str, Any]:
        n_brl = self._effective_notional_brl(fx_spot)
        n_fx = self.notional_foreign
        b_rate = self.brl_rate if brl_rate_override is None else float(brl_rate_override)
        f_rate = self.foreign_rate if foreign_rate_override is None else float(foreign_rate_override)
        fx_fwd_same = foreign_forward_curve is None or foreign_forward_curve is foreign_discount_curve
        fx_fwd_crv = foreign_discount_curve if fx_fwd_same else foreign_forward_curve

        future_idx = [i for i in range(1, len(self.schedule_dates)) if self.schedule_dates[i] > base_dt]
        if not future_idx:
            return {"pv_brl": 0.0, "pv_foreign": 0.0, "fx_annuity": 0.0, "brl_annuity": 0.0, "n_brl": float(n_brl), "rows": []}

        last_idx = future_idx[-1]
        pv_brl = 0.0
        pv_fx = 0.0
        fx_annuity = 0.0
        brl_annuity = 0.0
        rows: List[Dict[str, Any]] = []
        prev_d_end_brl: Optional[datetime.date] = None
        prev_df_brl: float = 1.0
        prev_d_end_fx: Optional[datetime.date] = None
        prev_df_fx_fwd: float = 1.0

        for idx in future_idx:
            d_start = self.schedule_dates[idx - 1]
            d_end = self.schedule_dates[idx]

            cf_brl_tot = 0.0
            df_brl_end = 1.0
            pv_brl_i = 0.0
            if eval_brl:
                d_end_brl = self.calendar_brl.following(d_end)
                d_start_brl = self.calendar_brl.following(d_start) if d_start > base_dt else d_start

                # Ponta BRL (BUS/252)
                _, df_brl_end = _resolve_discount_factor(
                    pre_curve, base_dt, d_end_brl, self.calendar_brl, "BUS/252", "exponential_252"
                )
                du_p = max(1, int(self.calendar_brl.bizdays(d_start_brl, d_end_brl)))
                if d_start <= base_dt:
                    df_brl_start = 1.0
                    acc_di = float(di_accrued_factor)
                else:
                    if prev_d_end_brl == d_start_brl:
                        df_brl_start = prev_df_brl
                    else:
                        _, df_brl_start = _resolve_discount_factor(
                            pre_curve, base_dt, d_start_brl, self.calendar_brl, "BUS/252", "exponential_252"
                        )
                    acc_di = 1.0
                prev_d_end_brl = d_end_brl
                prev_df_brl = df_brl_end

                tau_brl_p = float(du_p) / 252.0
                if self.brl_leg_type == "PRE":
                    cf_brl_cpn = n_brl * (math.pow(1.0 + b_rate, tau_brl_p) - 1.0)
                else:
                    di_fac_p = acc_di * (df_brl_start / max(1e-15, df_brl_end))
                    spr_fac_p = math.pow(1.0 + b_rate, tau_brl_p)
                    cf_brl_cpn = n_brl * (di_fac_p * spr_fac_p - 1.0)
                cf_brl_princ = n_brl if (self.include_notional_exchange and idx == last_idx) else 0.0
                cf_brl_tot = cf_brl_cpn + cf_brl_princ
                pv_brl_i = cf_brl_tot * df_brl_end
                pv_brl += pv_brl_i
                brl_annuity += tau_brl_p * df_brl_end

            cf_fx_tot = 0.0
            df_fx_disc = 1.0
            pv_fx_i = 0.0
            if eval_foreign:
                # Ponta estrangeira (ACT/360 ou ACT/365)
                alpha_fx = _year_fraction_bond(d_start, d_end, self.day_count_foreign, freq=1)
                _, df_fx_disc = _resolve_discount_factor(
                    foreign_discount_curve, base_dt, d_end, self.calendar_foreign, self.day_count_foreign, self.foreign_rate_compounding
                )
                df_fx_fwd_end = df_fx_disc if fx_fwd_same else _resolve_discount_factor(
                    fx_fwd_crv, base_dt, d_end, self.calendar_foreign, self.day_count_foreign, self.foreign_rate_compounding
                )[1]
                if d_start <= base_dt:
                    df_fx_fwd_start = 1.0
                    acc_fx = float(foreign_accrued_factor)
                else:
                    if prev_d_end_fx == d_start:
                        df_fx_fwd_start = prev_df_fx_fwd
                    else:
                        df_fx_fwd_start = _resolve_discount_factor(
                            fx_fwd_crv, base_dt, d_start, self.calendar_foreign, self.day_count_foreign, self.foreign_rate_compounding
                        )[1]
                    acc_fx = 1.0
                prev_d_end_fx = d_end
                prev_df_fx_fwd = df_fx_fwd_end

                if self.foreign_leg_type == "FIXED":
                    cf_fx_cpn = n_fx * f_rate * alpha_fx
                else:
                    fac_fx_p = acc_fx * (df_fx_fwd_start / max(1e-15, df_fx_fwd_end))
                    cf_fx_cpn = n_fx * ((fac_fx_p - 1.0) + f_rate * alpha_fx)
                cf_fx_princ = n_fx if (self.include_notional_exchange and idx == last_idx) else 0.0
                cf_fx_tot = cf_fx_cpn + cf_fx_princ
                pv_fx_i = cf_fx_tot * df_fx_disc
                pv_fx += pv_fx_i
                fx_annuity += alpha_fx * df_fx_disc

            if build_rows:
                rows.append({
                    "period_start": d_start,
                    "payment_date": d_end,
                    "cf_brl": cf_brl_tot,
                    "df_brl": df_brl_end,
                    "pv_brl": pv_brl_i,
                    "cf_foreign": cf_fx_tot,
                    "df_foreign": df_fx_disc,
                    "pv_foreign": pv_fx_i,
                })

        return {
            "pv_brl": float(pv_brl),
            "pv_foreign": float(pv_fx),
            "fx_annuity": float(fx_annuity),
            "brl_annuity": float(brl_annuity),
            "n_brl": float(n_brl),
            "rows": rows,
        }

    def cashflow_table(
        self,
        base_date: Union[datetime.date, str],
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
    ) -> pd.DataFrame:
        ev = self._evaluate_legs(
            _to_date(base_date),
            float(fx_spot),
            pre_curve,
            foreign_discount_curve,
            foreign_forward_curve,
            di_accrued_factor,
            foreign_accrued_factor,
            build_rows=True,
        )
        return pd.DataFrame(ev["rows"])

    def par_basis_spread(
        self,
        base_date: Union[datetime.date, str],
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
    ) -> float:
        """Retorna a taxa ou spread da ponta externa que iguala os valores presentes das duas pontas."""
        base_dt = _to_date(base_date)
        ev0 = self._evaluate_legs(
            base_dt,
            float(fx_spot),
            pre_curve,
            foreign_discount_curve,
            foreign_forward_curve,
            di_accrued_factor,
            foreign_accrued_factor,
            foreign_rate_override=0.0,
            build_rows=False,
        )
        denom = self.notional_foreign * ev0["fx_annuity"]
        if denom <= 0.0:
            return 0.0
        target_pv_fx = ev0["pv_brl"] / float(fx_spot)
        return float((target_pv_fx - ev0["pv_foreign"]) / denom)

    def par_brl_rate(
        self,
        base_date: Union[datetime.date, str],
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
    ) -> float:
        """Retorna a taxa ou spread doméstico em base BUS/252 que zera o MtM do swap."""
        from scipy.optimize import brentq

        base_dt = _to_date(base_date)
        spot = float(fx_spot)
        ev_fx = self._evaluate_legs(
            base_dt,
            spot,
            pre_curve,
            foreign_discount_curve,
            foreign_forward_curve,
            di_accrued_factor,
            foreign_accrued_factor,
            eval_brl=False,
            build_rows=False,
        )
        target_brl = spot * ev_fx["pv_foreign"]

        future_idx = [i for i in range(1, len(self.schedule_dates)) if self.schedule_dates[i] > base_dt]
        if not future_idx:
            def _err_empty(_r_b: float) -> float:
                return float(-target_brl)
            return float(brentq(_err_empty, -0.50, 1.50, xtol=1e-11))

        n_brl = self._effective_notional_brl(spot)
        last_idx = future_idx[-1]
        m = len(future_idx)
        tau_arr = np.empty(m, dtype=np.float64)
        df_end_arr = np.empty(m, dtype=np.float64)
        di_fac_arr = np.ones(m, dtype=np.float64)
        princ_arr = np.zeros(m, dtype=np.float64)

        prev_d_end_brl: Optional[datetime.date] = None
        prev_df_brl: float = 1.0
        is_pre = self.brl_leg_type == "PRE"

        for k, idx in enumerate(future_idx):
            d_start = self.schedule_dates[idx - 1]
            d_end = self.schedule_dates[idx]
            d_end_brl = self.calendar_brl.following(d_end)
            d_start_brl = self.calendar_brl.following(d_start) if d_start > base_dt else d_start
            _, df_brl_end = _resolve_discount_factor(
                pre_curve, base_dt, d_end_brl, self.calendar_brl, "BUS/252", "exponential_252"
            )
            du_p = max(1, int(self.calendar_brl.bizdays(d_start_brl, d_end_brl)))
            if not is_pre:
                if d_start <= base_dt:
                    df_brl_start = 1.0
                    acc_di = float(di_accrued_factor)
                else:
                    if prev_d_end_brl == d_start_brl:
                        df_brl_start = prev_df_brl
                    else:
                        _, df_brl_start = _resolve_discount_factor(
                            pre_curve, base_dt, d_start_brl, self.calendar_brl, "BUS/252", "exponential_252"
                        )
                    acc_di = 1.0
                prev_d_end_brl = d_end_brl
                prev_df_brl = df_brl_end
                di_fac_arr[k] = acc_di * (df_brl_start / max(1e-15, df_brl_end))
            tau_arr[k] = float(du_p) / 252.0
            df_end_arr[k] = df_brl_end
            if self.include_notional_exchange and idx == last_idx:
                princ_arr[k] = n_brl

        princ_pv = float(np.sum(princ_arr * df_end_arr))
        if is_pre:
            def _err(r_b: float) -> float:
                spr = np.power(1.0 + float(r_b), tau_arr)
                pv_b = float(np.sum((n_brl * (spr - 1.0)) * df_end_arr)) + princ_pv
                return pv_b - target_brl
        else:
            def _err(r_b: float) -> float:
                spr = np.power(1.0 + float(r_b), tau_arr)
                pv_b = float(np.sum((n_brl * (di_fac_arr * spr - 1.0)) * df_end_arr)) + princ_pv
                return pv_b - target_brl

        return float(brentq(_err, -0.50, 1.50, xtol=1e-11))

    def risk_metrics(
        self,
        base_date: Union[datetime.date, str],
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
    ) -> Dict[str, float]:
        base_dt = _to_date(base_date)
        spot = float(fx_spot)
        ev = self._evaluate_legs(
            base_dt, spot, pre_curve, foreign_discount_curve, foreign_forward_curve,
            di_accrued_factor, foreign_accrued_factor, build_rows=False,
        )
        pv_brl = ev["pv_brl"]
        pv_fx = ev["pv_foreign"]
        mtm_brl = float(self.brl_direction) * (pv_brl - spot * pv_fx)
        mtm_fx = mtm_brl / spot
        fx_delta = -float(self.brl_direction) * pv_fx

        # DV01 ponta BRL (+1 bp na curva Pré; ponta externa permanece inalterada)
        pre_up = _bump_rate_or_curve(pre_curve, 1e-4, 252.0)
        ev_b_up = self._evaluate_legs(
            base_dt, spot, pre_up, foreign_discount_curve, foreign_forward_curve,
            di_accrued_factor, foreign_accrued_factor, build_rows=False, eval_foreign=False,
        )
        mtm_b_up = float(self.brl_direction) * (ev_b_up["pv_brl"] - spot * pv_fx)

        # DV01 ponta externa (+1 bp nas curvas externas; ponta BRL permanece inalterada)
        basis_fx = 365.0 if "365" in self.day_count_foreign else 360.0
        f_d_up = _bump_rate_or_curve(foreign_discount_curve, 1e-4, basis_fx)
        f_f_up = _bump_rate_or_curve(foreign_forward_curve, 1e-4, basis_fx) if foreign_forward_curve is not None else None
        ev_f_up = self._evaluate_legs(
            base_dt, spot, pre_curve, f_d_up, f_f_up,
            di_accrued_factor, foreign_accrued_factor, build_rows=False, eval_brl=False,
        )
        mtm_f_up = float(self.brl_direction) * (pv_brl - spot * ev_f_up["pv_foreign"])
        dv01_fx_brl = mtm_f_up - mtm_brl

        denom = self.notional_foreign * ev["fx_annuity"]
        par_basis = float(self.foreign_rate + ((pv_brl / spot) - pv_fx) / denom) if denom > 0.0 else 0.0

        return {
            "mtm_brl": float(mtm_brl),
            "mtm_foreign": float(mtm_fx),
            "pv_brl": float(pv_brl),
            "pv_foreign": float(pv_fx),
            "fx_delta": float(fx_delta),
            "dv01_brl": float(mtm_b_up - mtm_brl),
            "dv01_foreign_brl": float(dv01_fx_brl),
            "dv01_foreign": float(dv01_fx_brl / spot),
            "par_basis_spread": par_basis,
        }

    def mtm(
        self,
        base_date: Union[datetime.date, str],
        fx_spot: float,
        pre_curve: Union[float, Curve],
        foreign_discount_curve: Union[float, Curve],
        foreign_forward_curve: Optional[Union[float, Curve]] = None,
        di_accrued_factor: float = 1.0,
        foreign_accrued_factor: float = 1.0,
    ) -> float:
        spot = float(fx_spot)
        ev = self._evaluate_legs(
            _to_date(base_date), spot, pre_curve, foreign_discount_curve, foreign_forward_curve,
            di_accrued_factor, foreign_accrued_factor, build_rows=False,
        )
        return float(self.brl_direction) * (ev["pv_brl"] - spot * ev["pv_foreign"])


class USTreasuryFuture:
    """
    Contrato Futuro de US Treasury da CME Group (`ZT`, `Z3N`, `ZF`, `ZN`, `TN`, `ZB`, `UB`)
    com cálculo oficial de Fator de Conversão, preço de fatura, basis bruto/líquido,
    carry, taxa de repo implícita e seleção do título Cheapest-to-Deliver (CTD).
    """

    def __init__(
        self,
        ticker: str,
        contract_code: str = "ZN",
        delivery_month: Union[datetime.date, str] = "2026-12-01",
        delivery_date: Optional[Union[datetime.date, str]] = None,
        basket: Any = None,
        contract_size: Optional[float] = None,
        calendar_name: str = "US",
        holidays: Any = None,
    ):
        self.ticker = str(ticker).strip().upper()
        self.contract_code = str(contract_code).strip().upper()
        self.spec = CMEClient.get_contract_spec(self.contract_code)
        self.round_to_quarter = bool(self.spec["round_to_quarter"])
        self.contract_size = float(contract_size) if contract_size is not None else float(self.spec["contract_size"])
        self.calendar = get_calendar(calendar_name, holidays=holidays)

        deliv_m = _to_date(delivery_month).replace(day=1)
        self.delivery_month = deliv_m
        if delivery_date is not None:
            self.delivery_date = _to_date(delivery_date)
        else:
            # Último dia útil do mês de entrega (regra padrão CME para entrega de notas/bonds)
            if deliv_m.month == 12:
                next_m = datetime.date(deliv_m.year + 1, 1, 1)
            else:
                next_m = datetime.date(deliv_m.year, deliv_m.month + 1, 1)
            cur = next_m - datetime.timedelta(days=1)
            while not self.calendar.isbizday(cur):
                cur -= datetime.timedelta(days=1)
            self.delivery_date = cur

        self.basket = basket

    def conversion_factor(
        self,
        bond_or_coupon: Union[USTreasuryNoteBond, float],
        maturity_date: Optional[Union[datetime.date, str]] = None,
    ) -> float:
        """Calcula o Fator de Conversão CME para um título elegível na data de entrega do contrato."""
        if isinstance(bond_or_coupon, USTreasuryNoteBond):
            cpn = float(bond_or_coupon.coupon_rate)
            mat_dt = bond_or_coupon.maturity_date
        else:
            if maturity_date is None:
                raise ValueError("Informe 'maturity_date' quando o primeiro argumento for a taxa de cupom.")
            cpn = float(bond_or_coupon)
            mat_dt = _to_date(maturity_date)
        months = whole_months_between(self.delivery_month, mat_dt)
        return float(cme_conversion_factor(cpn, months, self.round_to_quarter, True))

    def _resolve_basket_items(
        self,
        base_dt: datetime.date,
        delivery_dt: datetime.date,
        repo_rate: Union[float, Dict[str, float]],
        basket: Any = None,
        market_prices: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        src = basket if basket is not None else self.basket
        if src is None:
            raise ValueError("Informe uma cesta de títulos elegíveis em 'basket' na instância ou na chamada do método.")

        if isinstance(src, pd.DataFrame):
            df_b = CMEClient.normalize_basket_dataframe(src, self.contract_code, self.delivery_month)
            raw_items = df_b.to_dict("records")
        elif isinstance(src, (list, tuple)):
            raw_items = list(src)
        else:
            raise TypeError(f"Formato não suportado para basket: {type(src)}")

        mkt_map = {str(k).strip().upper(): float(v) for k, v in market_prices.items()} if market_prices else {}
        items: List[Dict[str, Any]] = []

        for idx, entry in enumerate(raw_items):
            if isinstance(entry, USTreasuryNoteBond):
                bond = entry
                cusip = getattr(entry, "cusip", f"UST_{idx}")
                cf = self.conversion_factor(bond)
                px = None
                ytm_val = None
                repo_i = repo_rate.get(cusip, 0.045) if isinstance(repo_rate, dict) else float(repo_rate)
            elif isinstance(entry, dict):
                if isinstance(entry.get("bond"), USTreasuryNoteBond):
                    bond = entry["bond"]
                else:
                    bond = USTreasuryNoteBond(
                        maturity_date=entry["maturity_date"],
                        coupon_rate=float(entry["coupon_rate"]),
                        issue_date=entry.get("issue_date"),
                        face_value=100.0,
                    )
                cusip = str(entry.get("cusip", entry.get("ticker", f"UST_{bond.coupon_rate*100:.3f}_{bond.maturity_date}"))).strip()
                cf = float(entry["conversion_factor"]) if entry.get("conversion_factor") is not None else self.conversion_factor(bond)
                px = entry.get("clean_price")
                ytm_val = entry.get("ytm")
                if entry.get("repo_rate") is not None and pd.notna(entry.get("repo_rate")):
                    repo_i = float(entry["repo_rate"])
                elif isinstance(repo_rate, dict):
                    repo_i = float(repo_rate.get(cusip, repo_rate.get("default", 0.045)))
                else:
                    repo_i = float(repo_rate)
            else:
                raise TypeError(f"Item de cesta não suportado: {type(entry)}")

            if cusip.upper() in mkt_map:
                px = mkt_map[cusip.upper()]

            scale_100 = 100.0 / float(bond.face_value)
            if px is not None and pd.notna(px):
                clean_100 = float(px) * (scale_100 if float(bond.face_value) != 100.0 and float(px) > 200.0 else 1.0)
                if ytm_val is None or pd.isna(ytm_val):
                    ytm_val = bond.ytm_from_clean_price(base_dt, clean_100 / scale_100)
            elif ytm_val is not None and pd.notna(ytm_val):
                ytm_val = float(ytm_val)
                clean_100 = bond.clean_price(base_dt, ytm_val) * scale_100
            else:
                raise ValueError(f"Informe 'clean_price' (ou 'market_prices') ou 'ytm' para o título {cusip}.")

            ytm_f = float(ytm_val)
            ai_settle = bond.accrued_interest(base_dt) * scale_100
            ai_deliv = bond.accrued_interest(delivery_dt) * scale_100
            mod_dur = bond.modified_duration(base_dt, ytm_f)
            bond_dv01_100 = (clean_100 + ai_settle) * mod_dur * 1e-4

            cpn_amt_100 = 100.0 * (bond.coupon_rate / float(bond.freq))
            interim_fv = 0.0
            for d_cpn in bond.get_coupon_dates(base_dt):
                if base_dt < d_cpn <= delivery_dt:
                    dc_reinv = max(0, (delivery_dt - d_cpn).days)
                    interim_fv += cpn_amt_100 * (1.0 + repo_i * (dc_reinv / 360.0))

            items.append({
                "cusip": cusip,
                "bond": bond,
                "coupon_rate": bond.coupon_rate,
                "maturity_date": bond.maturity_date,
                "conversion_factor": cf,
                "clean_price": clean_100,
                "accrued_settle": ai_settle,
                "dirty_price": clean_100 + ai_settle,
                "accrued_delivery": ai_deliv,
                "interim_coupon_fv": interim_fv,
                "ytm": ytm_f,
                "modified_duration": mod_dur,
                "bond_dv01_per_100": bond_dv01_100,
                "repo_rate": repo_i,
            })

        return items

    def basket_analysis(
        self,
        base_date: Union[datetime.date, str],
        futures_price: float,
        repo_rate: Union[float, Dict[str, float]] = 0.045,
        basket: Any = None,
        market_prices: Optional[Dict[str, float]] = None,
        delivery_date: Optional[Union[datetime.date, str]] = None,
    ) -> pd.DataFrame:
        """
        Analisa toda a cesta de títulos elegíveis em Cython, calculando Fator de Conversão,
        Invoice Price, Gross Basis, Carry, Net Basis, Implied Repo Rate e indicando o CTD.
        """
        base_dt = _to_date(base_date)
        deliv_dt = _to_date(delivery_date) if delivery_date is not None else self.delivery_date
        dc_deliv = float(max(0, (deliv_dt - base_dt).days))
        items = self._resolve_basket_items(base_dt, deliv_dt, repo_rate, basket=basket, market_prices=market_prices)

        cp_arr = np.array([it["clean_price"] for it in items], dtype=np.float64)
        ais_arr = np.array([it["accrued_settle"] for it in items], dtype=np.float64)
        aid_arr = np.array([it["accrued_delivery"] for it in items], dtype=np.float64)
        int_arr = np.array([it["interim_coupon_fv"] for it in items], dtype=np.float64)
        cf_arr = np.array([it["conversion_factor"] for it in items], dtype=np.float64)
        rp_arr = np.array([it["repo_rate"] for it in items], dtype=np.float64)

        inv_arr, gb_arr, car_arr, nb_arr, irr_arr = evaluate_ust_basket_batch(
            float(futures_price), cp_arr, ais_arr, aid_arr, int_arr, cf_arr, rp_arr, dc_deliv
        )

        rows = []
        for idx, it in enumerate(items):
            rows.append({
                "cusip": it["cusip"],
                "coupon_rate": it["coupon_rate"],
                "maturity_date": it["maturity_date"],
                "conversion_factor": it["conversion_factor"],
                "clean_price": it["clean_price"],
                "accrued_settle": it["accrued_settle"],
                "dirty_price": it["dirty_price"],
                "accrued_delivery": it["accrued_delivery"],
                "interim_coupon_fv": it["interim_coupon_fv"],
                "invoice_price": float(inv_arr[idx]),
                "gross_basis": float(gb_arr[idx]),
                "carry": float(car_arr[idx]),
                "net_basis": float(nb_arr[idx]),
                "implied_repo_rate": float(irr_arr[idx]),
                "ytm": it["ytm"],
                "modified_duration": it["modified_duration"],
                "bond_dv01_per_100": it["bond_dv01_per_100"],
                "repo_rate": it["repo_rate"],
                "is_ctd": False,
            })

        df_out = pd.DataFrame(rows)
        df_out = df_out.sort_values(["implied_repo_rate", "net_basis"], ascending=[False, True]).reset_index(drop=True)
        if not df_out.empty:
            df_out.loc[0, "is_ctd"] = True
        return df_out

    def cheapest_to_deliver(
        self,
        base_date: Union[datetime.date, str],
        futures_price: float,
        repo_rate: Union[float, Dict[str, float]] = 0.045,
        basket: Any = None,
        market_prices: Optional[Dict[str, float]] = None,
        delivery_date: Optional[Union[datetime.date, str]] = None,
    ) -> Dict[str, Any]:
        """Retorna o título Cheapest-to-Deliver (CTD) da cesta e o DV01 equivalente do contrato futuro."""
        df_b = self.basket_analysis(
            base_date, futures_price, repo_rate=repo_rate, basket=basket, market_prices=market_prices, delivery_date=delivery_date
        )
        top = df_b.iloc[0].to_dict()
        top["future_dv01"] = (float(top["bond_dv01_per_100"]) / float(top["conversion_factor"])) * (self.contract_size / 100.0)
        return top

    def fair_price(
        self,
        base_date: Union[datetime.date, str],
        repo_rate: Union[float, Dict[str, float]] = 0.045,
        basket: Any = None,
        market_prices: Optional[Dict[str, float]] = None,
        delivery_option_value: float = 0.0,
        delivery_date: Optional[Union[datetime.date, str]] = None,
    ) -> float:
        """
        Calcula o preço futuro justo por não arbitragem sobre a cesta de títulos elegíveis:
        mínimo dos preços futuros teóricos ajustados pelo carry líquido, menos o valor da opção de entrega.
        """
        base_dt = _to_date(base_date)
        deliv_dt = _to_date(delivery_date) if delivery_date is not None else self.delivery_date
        tau_repo = max(0, (deliv_dt - base_dt).days) / 360.0
        items = self._resolve_basket_items(base_dt, deliv_dt, repo_rate, basket=basket, market_prices=market_prices)
        theo_futures = [
            (it["dirty_price"] * (1.0 + it["repo_rate"] * tau_repo) - it["interim_coupon_fv"] - it["accrued_delivery"])
            / it["conversion_factor"]
            for it in items
        ]
        return float(min(theo_futures) - float(delivery_option_value))

    def dv01(
        self,
        base_date: Union[datetime.date, str],
        futures_price: float,
        repo_rate: Union[float, Dict[str, float]] = 0.045,
        basket: Any = None,
        market_prices: Optional[Dict[str, float]] = None,
        contracts: float = 1.0,
        delivery_date: Optional[Union[datetime.date, str]] = None,
    ) -> float:
        """Retorna o DV01 monetário do contrato futuro via DV01 do CTD dividido pelo Fator de Conversão."""
        ctd = self.cheapest_to_deliver(
            base_date, futures_price, repo_rate=repo_rate, basket=basket, market_prices=market_prices, delivery_date=delivery_date
        )
        return float(ctd["future_dv01"]) * float(contracts)

    def daily_settlement(
        self,
        price_atual: float,
        price_anterior: float,
        contracts: float = 1.0,
        direction: int = 1,
    ) -> float:
        sgn = 1.0 if direction >= 0 else -1.0
        return float(sgn * float(contracts) * (self.contract_size / 100.0) * (float(price_atual) - float(price_anterior)))


