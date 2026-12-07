import datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

from bz_pricing.core.calendars import bizdays_batch, bizdays_pairs_batch, get_calendar
from bz_pricing.core.credit_core import (
    cds_bootstrap_hazard_curve as _cy_cds_bootstrap,
    compute_credit_cashflows as _cy_compute_credit_cashflows,
    compute_custom_credit_flows as _cy_compute_custom_credit_flows,
    evaluate_gross_up_pv as _cy_evaluate_gross_up_pv,
    risky_bond_pv as _cy_risky_bond_pv,
    survival_probability_piecewise as _cy_survival_prob,
)
from bz_pricing.core.curves import Curve
from bz_pricing.core.discount import Compounding, coerce_compounding, resolve_day_count_basis
from bz_pricing.core.vna_engine import VNAEngine
from bz_pricing.data.cricra import CRICRAClient
from bz_pricing.data.debentures import DebenturesClient
from bz_pricing.instruments._solver_utils import brentq_warm


class HazardRateCurve:
    """
    Curva de intensidade de default (hazard rate) constante por partes parametrizada pela
    convenção de contagem de dias (`day_count`) do mercado de referência.
    """

    def __init__(
        self,
        tenors_du: List[int],
        hazard_rates: List[float],
        recovery_rate: float = 0.40,
        day_count: Union[str, float, int] = "BUS/252",
    ):
        if len(tenors_du) != len(hazard_rates) or not tenors_du:
            raise ValueError("tenors_du e hazard_rates devem ser não vazios e ter o mesmo comprimento.")
        self.day_count_basis = float(resolve_day_count_basis(day_count))
        pairs = sorted(
            zip([float(d) / self.day_count_basis for d in tenors_du], [max(0.0, float(h)) for h in hazard_rates]),
            key=lambda x: x[0],
        )
        self.t_nodes = np.array([p[0] for p in pairs], dtype=np.float64)
        self.lambda_nodes = np.array([p[1] for p in pairs], dtype=np.float64)
        self.tenors_du = np.array(sorted(int(d) for d in tenors_du), dtype=np.int32)
        self.recovery_rate = float(recovery_rate)

    @classmethod
    def from_credit_spreads(
        cls,
        tenors_du: List[int],
        spreads: List[float],
        recovery_rate: float = 0.40,
        day_count: Union[str, float, int] = "BUS/252",
        compounding: Union[str, int] = "exponential",
    ) -> "HazardRateCurve":
        """Constrói a curva de hazard rate a partir de spreads de crédito anuais e regime de capitalização."""
        lgd = max(1e-6, 1.0 - float(recovery_rate))
        comp_int = coerce_compounding(compounding)
        if comp_int == Compounding.CONTINUOUS:
            lambdas = [max(0.0, float(s)) / lgd for s in spreads]
        else:
            lambdas = [math.log(1.0 + max(0.0, float(s))) / lgd for s in spreads]
        return cls(tenors_du=tenors_du, hazard_rates=lambdas, recovery_rate=recovery_rate, day_count=day_count)

    def hazard_rate_time(self, t_years: float) -> float:
        t = max(0.0, float(t_years))
        idx = int(np.searchsorted(self.t_nodes, t, side="left"))
        idx = min(idx, len(self.lambda_nodes) - 1)
        return float(self.lambda_nodes[idx])

    def survival_prob_time(self, t_years: float) -> float:
        return float(_cy_survival_prob(max(0.0, float(t_years)), self.t_nodes, self.lambda_nodes))

    def default_prob_time(self, t_years: float) -> float:
        return 1.0 - self.survival_prob_time(t_years)

    def hazard_rate(self, du: int) -> float:
        return self.hazard_rate_time(max(0.0, float(du) / self.day_count_basis))

    def survival_prob(self, du: int) -> float:
        return self.survival_prob_time(max(0.0, float(du) / self.day_count_basis))

    def default_prob(self, du: int) -> float:
        return 1.0 - self.survival_prob(du)

    def shifted(self, delta_lambda: float) -> "HazardRateCurve":
        shifted_lam = [max(0.0, float(h) + float(delta_lambda)) for h in self.lambda_nodes]
        return HazardRateCurve(
            self.tenors_du.tolist(),
            shifted_lam,
            recovery_rate=self.recovery_rate,
            day_count=self.day_count_basis,
        )

    @classmethod
    def from_cds_quotes(
        cls,
        base_date: Union[datetime.date, str],
        tenors_or_dates: Sequence[Union[int, float, datetime.date, str]],
        spreads: Sequence[float],
        discount_curve: Union[float, Curve],
        recovery_rate: float = 0.40,
        running_coupon: float = 0.01,
        freq: int = 4,
        calendar_name: str = "WeekendsOnly",
        imm_schedule: bool = True,
        accrued_on_default: bool = True,
        day_count: str = "ACT/365",
        step_in_days: int = 1,
        cash_settle_days: int = 3,
        half_day_bias: bool = True,
        initial_guess: Optional[Union["HazardRateCurve", Sequence[float]]] = None,
    ) -> "HazardRateCurve":
        """Executa bootstrap ISDA de curva de hazard rate constante por partes a partir de cotações par de CDS."""
        from bz_pricing.instruments.cds import (
            _cds_timing_params,
            extract_df_grid_act365,
            generate_imm_cds_schedule,
            resolve_imm_maturity,
        )
        from bz_pricing.instruments.offshore_bonds import _to_date

        if len(tenors_or_dates) != len(spreads) or len(tenors_or_dates) == 0:
            raise ValueError("tenors_or_dates e spreads devem ser não vazios e ter o mesmo comprimento.")

        base_dt = _to_date(base_date)
        cal = get_calendar(calendar_name)
        pillars = []
        for item, sp_v in zip(tenors_or_dates, spreads):
            if isinstance(item, (int, float)):
                mat_dt = resolve_imm_maturity(base_dt, tenor_years=float(item))
            else:
                mat_dt = _to_date(item)
            node_dt = cal.following(mat_dt) if imm_schedule else mat_dt
            pillars.append((node_dt, mat_dt, float(sp_v)))
        pillars.sort(key=lambda x: x[0])

        sched_offsets = [0]
        s_chunks, e_chunks, a_chunks = [], [], []
        pillar_t, t_ps_arr, t_pe_arr, t_st_arr, acc_a_arr, q_sp = [], [], [], [], [], []
        pillar_days = []

        for node_dt, mat_dt, sp_v in pillars:
            periods = generate_imm_cds_schedule(
                base_dt, mat_dt, freq=freq, calendar_name=calendar_name, imm_schedule=imm_schedule
            )
            s_chunks.extend((s - base_dt).days / 365.0 for s, _, _, _ in periods)
            e_chunks.extend((e - base_dt).days / 365.0 for _, e, _, _ in periods)
            a_chunks.extend(a for _, _, _, a in periods)
            sched_offsets.append(len(s_chunks))

            node_days = max(1, (node_dt - base_dt).days)
            pillar_days.append(node_days)
            pillar_t.append(node_days / 365.0)
            t_ps, t_pe, t_st, acc_a = _cds_timing_params(
                base_dt,
                mat_dt,
                periods[0][0] if periods else None,
                cal,
                step_in_days,
                cash_settle_days,
                half_day_bias,
            )
            t_ps_arr.append(t_ps)
            t_pe_arr.append(t_pe)
            t_st_arr.append(t_st)
            acc_a_arr.append(acc_a)
            q_sp.append(sp_v)

        max_dt = max(m_d for _, m_d, _ in pillars) + datetime.timedelta(days=3)
        df_t_grid, df_vals = extract_df_grid_act365(base_dt, max_dt, discount_curve, cal)
        guess_arr = None
        if initial_guess is not None:
            if isinstance(initial_guess, HazardRateCurve):
                p_arr_t = np.asarray(pillar_t, dtype=np.float64)
                guess_arr = np.ascontiguousarray(
                    [float(initial_guess.hazard_rate(int(round(t * initial_guess.day_count_basis)))) for t in p_arr_t],
                    dtype=np.float64,
                )
            else:
                guess_arr = np.ascontiguousarray(initial_guess, dtype=np.float64)
        lam_out = _cy_cds_bootstrap(
            np.asarray(sched_offsets, dtype=np.int32),
            np.asarray(s_chunks, dtype=np.float64),
            np.asarray(e_chunks, dtype=np.float64),
            np.asarray(a_chunks, dtype=np.float64),
            df_t_grid,
            df_vals,
            np.asarray(pillar_t, dtype=np.float64),
            np.asarray(t_ps_arr, dtype=np.float64),
            np.asarray(t_pe_arr, dtype=np.float64),
            np.asarray(t_st_arr, dtype=np.float64),
            np.asarray(acc_a_arr, dtype=np.float64),
            np.asarray(q_sp, dtype=np.float64),
            float(running_coupon),
            float(recovery_rate),
            bool(accrued_on_default),
            bool(half_day_bias),
            guess_arr,
        )
        crv = cls(
            tenors_du=pillar_days,
            hazard_rates=lam_out.tolist(),
            recovery_rate=recovery_rate,
            day_count=day_count,
        )
        crv.pillar_dates = [n_d for n_d, _, _ in pillars]
        crv.pillar_spreads = list(q_sp)
        return crv


class Debenture:
    """
    Instrumento de crédito privado estruturado (Debênture) conforme metodologia ANBIMA e SND.
    Suporta ativos indexados ao IPCA, IGP-M, DI (+ spread ou % do DI) e Prefixados,
    com amortizações ordinárias/extraordinárias e fluxos de caixa periódicos.
    """

    _value_scale: float = 1e6
    _is_cricra: bool = False

    def __init__(self,
                 ticker: str,
                 maturity_date: Union[datetime.date, str] = None,
                 indexador: str = "IPCA",
                 coupon_rate: float = 0.0,
                 issue_date: Union[datetime.date, str] = None,
                 cashflows_df: Optional[pd.DataFrame] = None,
                 nominal_value: float = 1000.0,
                 calendar_name: str = "B3",
                 multiplicador_di: float = 1.0,
                 amortizacao_sobre_vne: bool = False,
                 coupon_day_count: str = "BUS/252",
                 defasagem_di: int = 0,
                 anniversary_day: Optional[int] = None,
                 vna_engine: Optional[VNAEngine] = None,
                 is_pct_di: Optional[bool] = None,
                 custom_cashflows: Any = None,
                 di_daily_rates: Any = None,
                 holidays: Any = None,
                 allow_download: bool = True,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None):
        self.ticker = ticker.strip().upper()
        self.indexador = indexador.strip().upper()
        self.coupon_rate = 0.0 if (coupon_rate is None or (isinstance(coupon_rate, float) and math.isnan(coupon_rate))) else float(coupon_rate)
        self.nominal_value = float(nominal_value)
        self.calendar = get_calendar(calendar_name, holidays=holidays)
        self.multiplicador_di = float(multiplicador_di)
        self.amortizacao_sobre_vne = bool(amortizacao_sobre_vne)
        self.coupon_day_count = coupon_day_count.strip().upper()
        self.defasagem_di = int(defasagem_di)
        self.vna_engine = vna_engine
        self._is_pct_di_override = is_pct_di
        self.custom_cashflows = custom_cashflows
        self.di_daily_rates = di_daily_rates
        self.allow_download = bool(allow_download)
        self.vna_history = vna_history
        self.vna_projections = vna_projections
        self.vna_proj = vna_proj

        if maturity_date:
            self.nominal_maturity_date = self._normalize_date(maturity_date)
            self.maturity_date = self.calendar.following(self.nominal_maturity_date)
        else:
            self.nominal_maturity_date = None
            self.maturity_date = None

        self.issue_date = self._normalize_date(issue_date) if issue_date else None
        if anniversary_day is not None:
            self.anniversary_day = int(anniversary_day)
        elif self.issue_date is not None:
            self.anniversary_day = self.issue_date.day
        elif self.nominal_maturity_date is not None:
            self.anniversary_day = self.nominal_maturity_date.day
        else:
            self.anniversary_day = 15
        if cashflows_df is not None and not cashflows_df.empty:
            df_copy = cashflows_df.copy()
            for c in ["data_evento", "data_pagamento"]:
                if c in df_copy.columns:
                    df_copy[c] = pd.to_datetime(df_copy[c]).dt.date
            self.cashflows_df = df_copy
        else:
            self.cashflows_df = cashflows_df

    @staticmethod
    def _parse_br_float(value, default: float = 0.0) -> float:
        """Converte strings numéricas no padrão brasileiro ou floats para float."""
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value).strip()
        if not s or s.lower() == "nan":
            return default
        if "," in s:
            s = s.replace(".", "").replace(",", ".")
        try:
            val = float(s)
            return default if math.isnan(val) else val
        except ValueError:
            return default

    def _is_di_linked(self) -> bool:
        """Indica se a debênture possui remuneração atrelada ao DI."""
        return "DI" in self.indexador and "IGP" not in self.indexador and "IPCA" not in self.indexador

    def _is_pct_di(self) -> bool:
        """Indica se a debênture é remunerada exclusivamente por percentual do DI."""
        if self._is_pct_di_override is not None:
            return bool(self._is_pct_di_override)
        return self._is_di_linked() and self.coupon_rate <= 0.0 and self.multiplicador_di != 1.0

    def _coupon_year_fraction(self, start_date: datetime.date, end_date: datetime.date) -> float:
        """Calcula a fração de ano contratual para apuração de juros do cupom."""
        if start_date >= end_date:
            return 0.0
        dc = self.coupon_day_count
        if dc in ("BUS/252", "DU/252"):
            return self.calendar.bizdays(start_date, end_date) / 252.0
        if dc in ("ACT/360", "DC/360"):
            return (end_date - start_date).days / 360.0
        if dc in ("ACT/365", "DC/365"):
            return (end_date - start_date).days / 365.0
        if dc == "30/360":
            d1 = min(start_date.day, 30)
            d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
            days_30 = (end_date.year - start_date.year) * 360 + (end_date.month - start_date.month) * 30 + (d2 - d1)
            return days_30 / 360.0
        raise ValueError(f"Convenção de contagem de dias '{self.coupon_day_count}' não suportada.")

    def _fetch_di_factor(self, start_date: datetime.date, end_date: datetime.date,
                         multiplicador: float = 1.0, round_factor_8: bool = False,
                         di_daily_rates: Any = None, allow_download: bool = True) -> float:
        """
        Calcula o fator de DI acumulado no intervalo [start_date, end_date)
        usando `di_daily_rates` (decimal diário, modo offline) ou a série SGS 12 em
        janelas compatíveis com o limite de 10 anos do BCB, respeitando `defasagem_di`.
        """
        if start_date >= end_date:
            return 1.0
        if self.defasagem_di > 0:
            start_date = self.calendar.offset(start_date, -self.defasagem_di)
            end_date = self.calendar.offset(end_date, -self.defasagem_di)

        rates_src = di_daily_rates if di_daily_rates is not None else self.di_daily_rates
        if rates_src is not None:
            if isinstance(rates_src, pd.Series):
                s = rates_src.copy()
                s.index = pd.to_datetime(s.index)
            elif isinstance(rates_src, dict):
                s = pd.Series(list(rates_src.values()), index=pd.to_datetime(list(rates_src.keys())), dtype=float)
            elif isinstance(rates_src, pd.DataFrame):
                d_col = next((c for c in rates_src.columns if str(c).lower() in ("date", "data")), rates_src.columns[0])
                v_col = next((c for c in rates_src.columns if str(c).lower() in ("value", "valor", "rate", "taxa", "cdi")), rates_src.columns[-1])
                s = pd.Series(rates_src[v_col].astype(float).values, index=pd.to_datetime(rates_src[d_col]))
            else:
                raise TypeError(f"Formato não suportado para di_daily_rates: {type(rates_src)}")
            s = s.sort_index()
        else:
            if not allow_download:
                raise ValueError(f"Informe 'di_daily_rates' ou 'fator_di_acumulado' para {self.ticker} em modo offline.")
            from bz_pricing.core.vna_engine import _fetch_sgs_chunked

            s = _fetch_sgs_chunked(12, start_date, end_date) / 100.0
            if s is None or s.empty:
                raise ValueError(f"Série SGS 12 (CDI) indisponível para o período {start_date} a {end_date}.")

        dates = pd.to_datetime(s.index).date
        mask = (dates >= start_date) & (dates < end_date)
        rates = s.loc[mask].dropna()

        fator = 1.0
        for r in rates:
            f_dia = 1.0 + float(r) * multiplicador
            if self._is_cricra and multiplicador != 1.0:
                f_dia = math.trunc(f_dia * 1e16) / 1e16
            fator *= f_dia
        if round_factor_8 or self._is_cricra:
            fator = round(fator, 8)
        return float(fator)

    def _normalize_date(self, d: Union[datetime.date, str]) -> datetime.date:
        from bz_pricing.core.calendars import coerce_date
        return coerce_date(d)

    @classmethod
    def from_cashflows(
        cls,
        ticker: str,
        custom_cashflows: Any,
        indexador: str = "PRE",
        nominal_value: float = 1000.0,
        calendar_name: str = "B3",
        holidays: Any = None,
        allow_download: bool = True,
    ) -> "Debenture":
        """Constrói um ativo de renda fixa diretamente a partir de fluxos de caixa fornecidos pelo usuário."""
        return cls(
            ticker=ticker,
            maturity_date=None,
            indexador=indexador,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            custom_cashflows=custom_cashflows,
            holidays=holidays,
            allow_download=allow_download,
        )

    @classmethod
    def from_schedule(
        cls,
        ticker: str,
        issue_date: Union[datetime.date, str],
        maturity_date: Union[datetime.date, str],
        indexador: str = "IPCA",
        coupon_rate: float = 0.0,
        coupon_freq: str = "semestral",
        amort_type: str = "bullet",
        amort_start_date: Optional[Union[datetime.date, str]] = None,
        custom_amort_schedule: Optional[List[Tuple[Union[datetime.date, str], float]]] = None,
        nominal_value: float = 1000.0,
        calendar_name: str = "B3",
        multiplicador_di: float = 1.0,
        amortizacao_sobre_vne: bool = False,
        coupon_day_count: str = "BUS/252",
        defasagem_di: int = 0,
        anniversary_day: Optional[int] = None,
        vna_engine: Optional[VNAEngine] = None,
        is_pct_di: Optional[bool] = None,
        di_daily_rates: Any = None,
        holidays: Any = None,
        allow_download: bool = True,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
    ) -> "Debenture":
        """Constrói uma debênture gerando a agenda de eventos a partir de parâmetros contratuais ou cronograma de amortização."""
        df_cf = CRICRAClient.build_schedule(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_freq=coupon_freq,
            amort_type=amort_type,
            amort_start_date=amort_start_date,
            custom_amort_schedule=custom_amort_schedule,
            calendar_name=calendar_name,
        )
        return cls(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=df_cf,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            is_pct_di=is_pct_di,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )

    @classmethod
    def from_ticker(cls, ticker: str, client: Optional[DebenturesClient] = None,
                    calendar_name: str = "B3",
                    characteristics: Optional[Dict[str, Any]] = None,
                    cashflows_df: Optional[pd.DataFrame] = None,
                    past_events_df: Optional[pd.DataFrame] = None,
                    holidays: Any = None,
                    allow_download: bool = True) -> "Debenture":
        """
        Constrói uma instância de Debenture a partir dos dados extraídos do SND
        (agenda de eventos futuros, eventos passados liquidados e características cadastrais)
        ou diretamente a partir de dicionário e DataFrames fornecidos offline.
        """
        if characteristics is None or cashflows_df is None:
            if not allow_download:
                raise ValueError(
                    f"Modo offline (allow_download=False): forneça 'characteristics' e 'cashflows_df' para {ticker}."
                )
            if client is None:
                client = DebenturesClient()
            carac = characteristics if characteristics is not None else client.get_characteristics(ticker)
            future_cf = cashflows_df if cashflows_df is not None else client.get_cashflows(ticker)
            past_events = past_events_df if past_events_df is not None else client.get_event_pus(ticker)
        else:
            carac = characteristics
            future_cf = cashflows_df
            past_events = past_events_df if past_events_df is not None else pd.DataFrame()

        # Mescla eventos passados e futuros para compor o ciclo integral do ativo
        combined_rows = []
        if past_events is not None and not past_events.empty:
            for _, r in past_events.iterrows():
                combined_rows.append({
                    "data_evento": r["data"],
                    "data_pagamento": r["data"],
                    "emissor": carac.get("Empresa", ""),
                    "ativo": ticker,
                    "evento": r["tipo_evento"],
                    "tipo": "",
                    "taxa_percentual": 0.0,
                    "liquidado": r.get("liquidacao", "LIQUIDADO")
                })

        if future_cf is not None and not future_cf.empty:
            for _, r in future_cf.iterrows():
                combined_rows.append({
                    "data_evento": r["data_evento"],
                    "data_pagamento": r["data_pagamento"],
                    "emissor": r.get("emissor", carac.get("Empresa", "")),
                    "ativo": ticker,
                    "evento": r["evento"],
                    "tipo": r.get("tipo", ""),
                    "taxa_percentual": r.get("taxa_percentual", 0.0),
                    "liquidado": r.get("liquidado", "")
                })

        if combined_rows:
            all_cf_df = pd.DataFrame(combined_rows)
            for col in ["data_evento", "data_pagamento"]:
                all_cf_df[col] = pd.to_datetime(all_cf_df[col]).dt.date
            all_cf_df = (
                all_cf_df.drop_duplicates(subset=["data_pagamento", "evento"])
                .sort_values(by=["data_pagamento", "data_evento"])
                .reset_index(drop=True)
            )
        else:
            all_cf_df = future_cf

        vcto_str = carac.get("Data de Vencimento") or carac.get("Data de Saida / Novo Vencimento")
        emissao_str = carac.get("Data de Emissao")
        indice = carac.get("indice", "IPCA")

        # Taxa de juros do cupom cadastrado, VNE e multiplicador DI
        taxa_num = cls._parse_br_float(carac.get("Juros Criterio Novo - Taxa"), default=0.0) / 100.0
        vne_num = cls._parse_br_float(carac.get("Valor Nominal na Emissao"), default=1000.0)
        mult_num = cls._parse_br_float(carac.get("Percentual Multiplicador/Rentabilidade"), default=100.0) / 100.0
        if mult_num <= 0.0:
            mult_num = 1.0

        tipo_amort = str(carac.get("Tipo de Amortizacao") or "").lower()
        amort_vne = "emiss" in tipo_amort

        return cls(
            ticker=ticker,
            maturity_date=vcto_str,
            indexador=indice if indice else "IPCA",
            coupon_rate=taxa_num,
            issue_date=emissao_str,
            cashflows_df=all_cf_df,
            nominal_value=vne_num,
            calendar_name=calendar_name,
            multiplicador_di=mult_num,
            amortizacao_sobre_vne=amort_vne,
            holidays=holidays,
            allow_download=allow_download,
        )

    def _get_rate_for_du(self, discount_rate_or_curve: Union[float, Curve], du: int) -> float:
        if isinstance(discount_rate_or_curve, (int, float)):
            return float(discount_rate_or_curve)
        elif hasattr(discount_rate_or_curve, "get_rate"):
            return discount_rate_or_curve.get_rate(float(du))
        raise TypeError("A taxa de desconto deve ser um float ou um objeto compilado de Curve.")

    def _get_rate_array_for_dus(self, discount_rate_or_curve: Union[float, Curve], du_arr: np.ndarray) -> np.ndarray:
        n = len(du_arr)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if isinstance(discount_rate_or_curve, (int, float)):
            return np.full(n, float(discount_rate_or_curve), dtype=np.float64)
        if isinstance(discount_rate_or_curve, Curve):
            return np.ascontiguousarray(discount_rate_or_curve.get_rates(du_arr.astype(np.float64)), dtype=np.float64)
        if hasattr(discount_rate_or_curve, "get_rate"):
            return np.array([float(discount_rate_or_curve.get_rate(float(d))) for d in du_arr], dtype=np.float64)
        raise TypeError("A taxa de desconto deve ser um float ou um objeto compilado de Curve.")

    def _get_compiled_schedule(self) -> Dict[str, Any]:
        """Pré-indexa em cache arrays NumPy da agenda de pagamentos para evitar filtragem Pandas por avaliação."""
        df = self.cashflows_df
        sig = (id(df), len(df))
        cached = getattr(self, "_compiled_schedule_cache", None)
        if cached is not None and cached["sig"] == sig:
            return cached

        pay_raw = df["data_pagamento"].tolist()
        pay_dates = tuple(d.date() if isinstance(d, datetime.datetime) else d for d in pay_raw)
        pay_ords = np.fromiter((d.toordinal() for d in pay_dates), dtype=np.int64, count=len(pay_dates))
        ev_dates_raw = df["data_evento"].tolist()
        ev_dates = tuple(d.date() if isinstance(d, datetime.datetime) else d for d in ev_dates_raw)
        ev_strs = df["evento"].astype(str).str.strip().tolist()
        tipo_strs = tuple(df["tipo"].astype(str).str.strip().tolist())
        perc_arr = pd.to_numeric(df["taxa_percentual"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        ev_codes = np.empty(len(ev_strs), dtype=np.int32)
        ev_labels: List[str] = []
        amort_mask = np.zeros(len(ev_strs), dtype=bool)
        princ_mask = np.zeros(len(ev_strs), dtype=bool)
        for i, ev_s in enumerate(ev_strs):
            ev_low = ev_s.lower()
            if "amort" in ev_low:
                amort_mask[i] = True
            if "amort" in ev_low or "venc" in ev_low or "princ" in ev_low or "resgate" in ev_low:
                princ_mask[i] = True
            if "juros" in ev_low:
                ev_codes[i] = 0
                ev_labels.append("Juros")
            elif "amort" in ev_low or "vencimento" in ev_low:
                ev_codes[i] = 2 if "vencimento" in ev_low else 1
                ev_labels.append(ev_s)
            else:
                ev_codes[i] = -1
                ev_labels.append(ev_s)

        is_sorted = bool(len(pay_ords) <= 1 or np.all(pay_ords[:-1] <= pay_ords[1:]))
        compiled = {
            "sig": sig,
            "pay_dates": pay_dates,
            "pay_ords": pay_ords,
            "ev_dates": ev_dates,
            "ev_codes": ev_codes,
            "ev_labels": tuple(ev_labels),
            "tipo_list": tipo_strs,
            "perc_arr": np.ascontiguousarray(perc_arr, dtype=np.float64),
            "amort_mask": amort_mask,
            "princ_mask": princ_mask,
            "is_sorted": is_sorted,
        }
        self._compiled_schedule_cache = compiled
        return compiled

    def resolve_vna(self, base_date: Union[datetime.date, str],
                    vna: Optional[float] = None,
                    vna_engine: Optional[VNAEngine] = None,
                    truncate_monthly: bool = False,
                    vna_history: Any = None,
                    vna_projections: Any = None,
                    vna_proj: Optional[float] = None,
                    allow_download: Optional[bool] = None) -> float:
        """
        Retorna o VNA na data de referência. Se não for informado explicitamente,
        utiliza o valor nominal para papéis não corrigidos por inflação ou calcula
        via VNAEngine (IPCA/IGP-M) a partir da data de emissão e aniversário.
        """
        if vna is not None:
            return float(vna)
        base_dt = self._normalize_date(base_date)
        if "IPCA" not in self.indexador and "IGP" not in self.indexador:
            saldo = float(self.nominal_value)
            if self.cashflows_df is not None and not self.cashflows_df.empty:
                sched = self._get_compiled_schedule()
                base_ord = base_dt.toordinal()
                mask = (sched["pay_ords"] <= base_ord) & sched["amort_mask"]
                if np.any(mask):
                    perc_past = sched["perc_arr"][mask]
                    v_nom = float(self.nominal_value)
                    scale = self._value_scale
                    sobre_vne = self.amortizacao_sobre_vne
                    for perc in perc_past:
                        if perc > 0.0:
                            base_a = v_nom if sobre_vne else saldo
                            saldo = max(0.0, saldo - math.trunc((base_a * (float(perc) / 100.0)) * scale) / scale)
            return saldo
        dl = self.allow_download if allow_download is None else bool(allow_download)
        hist = vna_history if vna_history is not None else self.vna_history
        projs = vna_projections if vna_projections is not None else self.vna_projections
        proj_val = vna_proj if vna_proj is not None else self.vna_proj

        engine = vna_engine or self.vna_engine
        if engine is not None:
            return float(
                engine.calculate_vna(
                    base_dt,
                    self.calendar,
                    anniversary_day=self.anniversary_day,
                    ipca_proj=proj_val,
                    truncate_monthly=truncate_monthly,
                )
            )
        if self.issue_date is None:
            raise ValueError(
                f"Para calcular o VNA automático de {self.ticker} ({self.indexador}), "
                "informe 'issue_date' ou passe 'vna' / 'vna_engine' explicitamente."
            )
        if hist is not None:
            from bz_pricing.core.vna_engine import _coerce_monthly_series

            engine = VNAEngine(base_vna_date=self.issue_date, base_vna_value=self.nominal_value)
            engine.ipca_history = _coerce_monthly_series(hist)
            if projs is not None:
                engine.ipca_projections = _coerce_monthly_series(projs)
            return float(
                engine.calculate_vna(
                    base_dt,
                    self.calendar,
                    anniversary_day=self.anniversary_day,
                    ipca_proj=proj_val,
                    truncate_monthly=truncate_monthly,
                )
            )
        if not dl:
            raise ValueError(
                f"Modo offline (allow_download=False): informe 'vna', 'vna_engine' ou 'vna_history' para {self.ticker} ({self.indexador})."
            )
        engine = VNAEngine.from_bcb(
            base_vna_date=self.issue_date,
            base_vna_value=self.nominal_value,
            indicator=self.indexador,
            ref_date=base_dt,
        )
        if projs is not None:
            from bz_pricing.core.vna_engine import _coerce_monthly_series

            engine.ipca_projections = _coerce_monthly_series(projs)
        self.vna_engine = engine
        return float(
            engine.calculate_vna(
                base_dt,
                self.calendar,
                anniversary_day=self.anniversary_day,
                ipca_proj=proj_val,
                truncate_monthly=truncate_monthly,
            )
        )

    def calculate_vna(
        self,
        base_date: Union[datetime.date, str],
        vne: Optional[float] = None,
        base_vna_date: Optional[Union[datetime.date, str]] = None,
        proj: Optional[float] = None,
        history: Any = None,
        projections: Any = None,
        vna_engine: Optional[VNAEngine] = None,
        allow_download: Optional[bool] = None,
    ) -> float:
        """
        Calcula o VNA a partir do VNE (`nominal_value` ou `vne`) e data-base (`issue_date` ou `base_vna_date`)
        para qualquer indexador compatível (IPCA, IGP-M, SELIC, CDI/DI ou PRE).
        """
        from bz_pricing.core.vna_engine import calculate_vna_from_vne

        base_dt = self._normalize_date(base_date)
        dl = self.allow_download if allow_download is None else bool(allow_download)
        hist = history if history is not None else self.vna_history
        projs = projections if projections is not None else self.vna_projections
        proj_val = proj if proj is not None else self.vna_proj
        if vna_engine is not None or (hist is None and proj_val is None and dl and ("IPCA" in self.indexador or "IGP" in self.indexador) and vne is None and base_vna_date is None):
            return self.resolve_vna(base_dt, vna_engine=vna_engine, allow_download=dl)

        vne_val = float(vne) if vne is not None else float(self.nominal_value)
        ref_start = self._normalize_date(base_vna_date) if base_vna_date is not None else self.issue_date
        if ref_start is None:
            if self.indexador in ("PRE", "PREFIXADO", "PRÉ", "FIXED"):
                return vne_val
            raise ValueError(f"Informe 'issue_date' ou 'base_vna_date' para calcular VNA a partir do VNE de {self.ticker}.")
        return calculate_vna_from_vne(
            vne=vne_val,
            base_date=ref_start,
            target_date=base_dt,
            indexador=self.indexador,
            anniversary_day=self.anniversary_day,
            proj=proj_val,
            history=hist,
            projections=projs,
            cal=self.calendar,
            allow_download=dl,
        )

    def pu_par(self, base_date: Union[datetime.date, str], vna: Optional[float] = None,
               last_coupon_date: Union[datetime.date, str] = None,
               fator_di_acumulado: Optional[float] = None,
               di_daily_rates: Any = None,
               allow_download: Optional[bool] = None,
               vna_history: Any = None,
               vna_projections: Any = None,
               vna_proj: Optional[float] = None) -> float:
        """
        Calcula o PU Par na data de referência:
        PU Par = VNA * (1 + Juros_Acruados)
        """
        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_date = self._normalize_date(base_date)
        vna = self.resolve_vna(
            base_date,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )

        if not self._is_di_linked() and self.coupon_rate <= 0.0:
            return vna

        # Identifica a data do último pagamento de cupom anterior a base_date sem filtrar DataFrame
        if last_coupon_date is not None:
            last_date = self._normalize_date(last_coupon_date)
        elif self.cashflows_df is not None and not self.cashflows_df.empty:
            sched = self._get_compiled_schedule()
            juros_idx = np.flatnonzero((sched["pay_ords"] <= base_date.toordinal()) & (sched["ev_codes"] == 0))
            if len(juros_idx) > 0:
                last_date = sched["pay_dates"][int(juros_idx[-1])]
            else:
                last_date = self.issue_date if self.issue_date else base_date
        else:
            last_date = base_date

        du_passado = self.calendar.bizdays(last_date, base_date)
        if du_passado <= 0:
            return vna

        if self._is_pct_di():
            f_di = (
                float(fator_di_acumulado)
                if fator_di_acumulado is not None
                else self._fetch_di_factor(
                    last_date,
                    base_date,
                    multiplicador=self.multiplicador_di,
                    round_factor_8=False,
                    di_daily_rates=di_daily_rates,
                    allow_download=dl,
                )
            )
            return math.trunc((vna * f_di) * self._value_scale) / self._value_scale

        if self._is_di_linked():
            f_di = (
                float(fator_di_acumulado)
                if fator_di_acumulado is not None
                else self._fetch_di_factor(
                    last_date,
                    base_date,
                    multiplicador=1.0,
                    round_factor_8=True,
                    di_daily_rates=di_daily_rates,
                    allow_download=dl,
                )
            )
            f_spr = round(math.pow(1.0 + self.coupon_rate, du_passado / 252.0), 9)
            f_juros = round(f_di * f_spr, 9) if self._is_cricra else math.trunc(f_di * f_spr * 1e9) / 1e9
            return math.trunc((vna * f_juros) * self._value_scale) / self._value_scale

        # Juros acruados pró-rata para IPCA, IGP-M e Prefixado
        yf_passado = self._coupon_year_fraction(last_date, base_date)
        f_juros = math.pow(1.0 + self.coupon_rate, yf_passado) - 1.0
        juros_val = math.trunc((vna * f_juros) * self._value_scale) / self._value_scale
        return vna + juros_val

    def _parse_custom_cashflows(self, custom_cashflows: Any) -> List[Tuple[datetime.date, str, float]]:
        rows: List[Tuple[datetime.date, str, float]] = []
        if isinstance(custom_cashflows, pd.DataFrame):
            if custom_cashflows.empty:
                return []
            d_col = next(
                (c for c in custom_cashflows.columns if str(c).lower() in ("data_pagamento", "data_fluxo", "date", "data", "vencimento")),
                custom_cashflows.columns[0],
            )
            v_col = next(
                (c for c in custom_cashflows.columns if str(c).lower() in ("fluxo_nominal", "cashflow", "fluxo", "valor", "amount")),
                custom_cashflows.columns[-1],
            )
            t_col = next((c for c in custom_cashflows.columns if str(c).lower() in ("evento", "tipo", "type")), None)
            for _, r in custom_cashflows.iterrows():
                rows.append((self._normalize_date(r[d_col]), str(r[t_col]) if t_col else "Fluxo", float(r[v_col])))
        elif isinstance(custom_cashflows, (pd.Series, dict)):
            items = custom_cashflows.items()
            for k, v in items:
                rows.append((self._normalize_date(k), "Fluxo", float(v)))
        elif isinstance(custom_cashflows, (list, tuple)):
            for item in custom_cashflows:
                if isinstance(item, dict):
                    dt = self._normalize_date(item.get("data_pagamento", item.get("data_fluxo", item.get("date", item.get("data")))))
                    val = float(item.get("fluxo_nominal", item.get("cashflow", item.get("fluxo", item.get("valor", item.get("amount", 0.0))))))
                    tipo = str(item.get("evento", item.get("tipo", "Fluxo")))
                    rows.append((dt, tipo, val))
                else:
                    dt = self._normalize_date(item[0])
                    val = float(item[1])
                    tipo = str(item[2]) if len(item) > 2 else "Fluxo"
                    rows.append((dt, tipo, val))
        else:
            raise TypeError(f"Formato não suportado para custom_cashflows: {type(custom_cashflows)}")
        return sorted(rows, key=lambda x: x[0])

    @staticmethod
    def _empty_eval_result(vna_val: float, pu_val: float, build_df: bool) -> Dict[str, Any]:
        metrics_empty = (float(vna_val), 0.0, 0.0, 0.0, 0.0, 0.0)
        df_empty = (
            pd.DataFrame(columns=[
                "data_evento", "data_pagamento", "du", "evento", "tipo",
                "taxa_cupom", "fluxo_nominal", "taxa_desconto", "fator_desconto", "valor_presente",
            ])
            if build_df
            else None
        )
        if df_empty is not None:
            df_empty.attrs["cython_metrics"] = metrics_empty
        return {
            "empty": True,
            "vna": float(vna_val),
            "pu": float(pu_val),
            "pv_sum": 0.0,
            "metrics": metrics_empty,
            "df": df_empty,
            "du_arr": np.empty(0, dtype=np.int32),
            "fluxo_arr": np.empty(0, dtype=np.float64),
            "taxa_desc_arr": np.empty(0, dtype=np.float64),
            "df_arr": np.empty(0, dtype=np.float64),
            "pay_ords": np.empty(0, dtype=np.int64),
            "is_juros": np.empty(0, dtype=bool),
            "princ_mask": np.empty(0, dtype=bool),
            "calc_ctx": None,
        }

    def _evaluate_cashflows_core(
        self,
        base_date: Union[datetime.date, str],
        discount_rate_or_curve: Union[float, Curve],
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
        build_df: bool = True,
    ) -> Dict[str, Any]:
        """Executa o motor Cython de fluxos sem exigir construção de DataFrame quando `build_df=False`."""
        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_dt = self._normalize_date(base_date)
        cf = custom_cashflows if custom_cashflows is not None else self.custom_cashflows
        if cf is not None:
            parsed = self._parse_custom_cashflows(cf)
            filtered = [(dt, tipo, fl_nom) for dt, tipo, fl_nom in parsed if dt > base_dt]
            if not filtered:
                vna_fallback = float(vna) if vna is not None else float(self.nominal_value)
                return self._empty_eval_result(vna_fallback, 0.0, build_df)

            d_list = [x[0] for x in filtered]
            tipo_list_c = [x[1] for x in filtered]
            fl_arr = np.array([x[2] for x in filtered], dtype=np.float64)
            du_arr_c = bizdays_batch(self.calendar, base_dt, d_list)
            r_desc_arr_c = self._get_rate_array_for_dus(discount_rate_or_curve, du_arr_c)
            df_arr_c, pv_arr_c, metrics_c = _cy_compute_custom_credit_flows(
                du_arr_c, fl_arr, r_desc_arr_c, float(self._value_scale)
            )
            df_custom = None
            if build_df:
                df_custom = pd.DataFrame({
                    "data_evento": d_list,
                    "data_pagamento": d_list,
                    "du": du_arr_c,
                    "evento": tipo_list_c,
                    "tipo": ["Custom"] * len(filtered),
                    "taxa_cupom": np.zeros(len(filtered), dtype=np.float64),
                    "fluxo_nominal": fl_arr,
                    "taxa_desconto": r_desc_arr_c,
                    "fator_desconto": df_arr_c,
                    "valor_presente": pv_arr_c,
                })
                df_custom.attrs["cython_metrics"] = metrics_c
            pv_sum = float(np.sum(pv_arr_c))
            return {
                "empty": False,
                "vna": float(vna) if vna is not None else float(self.nominal_value),
                "pu": math.trunc(pv_sum * self._value_scale) / self._value_scale,
                "pv_sum": pv_sum,
                "metrics": metrics_c,
                "df": df_custom,
                "du_arr": du_arr_c,
                "fluxo_arr": fl_arr,
                "taxa_desc_arr": r_desc_arr_c,
                "df_arr": df_arr_c,
                "pay_ords": np.fromiter((d.toordinal() for d in d_list), dtype=np.int64, count=len(d_list)),
                "is_juros": np.fromiter(("juros" in s.lower() for s in tipo_list_c), dtype=bool, count=len(tipo_list_c)),
                "princ_mask": np.fromiter(
                    ("amort" in s.lower() or "venc" in s.lower() or "princ" in s.lower() or "resgate" in s.lower() for s in tipo_list_c),
                    dtype=bool,
                    count=len(tipo_list_c),
                ),
                "calc_ctx": (True, du_arr_c, fl_arr),
            }

        vna_val = self.resolve_vna(
            base_dt,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        is_di = self._is_di_linked()
        is_pct_di = self._is_pct_di()

        if is_di and di_curve is None:
            raise ValueError(f"Para debêntures indexadas ao DI ({self.ticker}), informe 'di_curve'.")

        if self.cashflows_df is None or self.cashflows_df.empty:
            raise ValueError(f"Não há agenda de fluxos carregada para a debênture {self.ticker}.")

        sched = self._get_compiled_schedule()
        pay_ords = sched["pay_ords"]
        pay_dates = sched["pay_dates"]
        base_ord = base_dt.toordinal()
        if sched["is_sorted"]:
            pos0 = int(np.searchsorted(pay_ords, base_ord, side="right"))
            fut_idx = np.arange(pos0, len(pay_ords), dtype=np.int64)
        else:
            fut_idx = np.flatnonzero(pay_ords > base_ord)

        if len(fut_idx) == 0:
            return self._empty_eval_result(vna_val, vna_val, build_df)

        if last_coupon_date is not None:
            prev_event_date = self._normalize_date(last_coupon_date)
        elif sched["is_sorted"]:
            prev_event_date = pay_dates[pos0 - 1] if pos0 > 0 else (self.issue_date if self.issue_date else base_dt)
        else:
            past_idx = np.flatnonzero(pay_ords <= base_ord)
            prev_event_date = pay_dates[int(past_idx[-1])] if len(past_idx) > 0 else (self.issue_date if self.issue_date else base_dt)

        fator_acruado_di = 1.0
        if is_di:
            pu_par_atual = (
                float(pu_par_val)
                if pu_par_val is not None
                else self.pu_par(
                    base_dt,
                    vna_val,
                    last_coupon_date=last_coupon_date,
                    fator_di_acumulado=fator_di_acumulado,
                    di_daily_rates=di_daily_rates,
                    allow_download=dl,
                )
            )
            fator_acruado_di = (pu_par_atual / vna_val) if vna_val > 0.0 else 1.0

        ev_codes_all = sched["ev_codes"]
        keep_idx = fut_idx[ev_codes_all[fut_idx] >= 0]
        if len(keep_idx) == 0:
            return self._empty_eval_result(vna_val, vna_val, build_df)

        du_arr = bizdays_batch(self.calendar, base_dt, pay_ords[keep_idx])
        ev_arr = np.ascontiguousarray(ev_codes_all[keep_idx], dtype=np.int32)
        perc_arr = np.ascontiguousarray(sched["perc_arr"][keep_idx], dtype=np.float64)
        yf_arr = np.zeros(len(keep_idx), dtype=np.float64)
        if not is_di:
            cpn_pos = np.flatnonzero(ev_arr == 0)
            if len(cpn_pos) > 0:
                if self.coupon_day_count in ("BUS/252", "DU/252"):
                    end_ords = pay_ords[keep_idx[cpn_pos]]
                    start_ords = np.empty_like(end_ords)
                    start_ords[0] = prev_event_date.toordinal()
                    start_ords[1:] = end_ords[:-1]
                    yf_arr[cpn_pos] = np.maximum(0, bizdays_pairs_batch(self.calendar, start_ords, end_ords)).astype(np.float64) / 252.0
                else:
                    prev_dt = prev_event_date
                    for pos_i in cpn_pos:
                        d_pg = pay_dates[int(keep_idx[pos_i])]
                        yf_arr[pos_i] = self._coupon_year_fraction(prev_dt, d_pg)
                        prev_dt = d_pg

        r_desc_arr = self._get_rate_array_for_dus(discount_rate_or_curve, du_arr)
        r_di_arr = self._get_rate_array_for_dus(di_curve, du_arr) if is_di else np.zeros(len(keep_idx), dtype=np.float64)

        taxa_cupom_arr, fluxo_arr, taxa_desc_arr, df_arr, pv_arr, metrics_tup = _cy_compute_credit_cashflows(
            du_arr,
            yf_arr,
            perc_arr,
            ev_arr,
            r_desc_arr,
            r_di_arr,
            float(vna_val),
            float(fator_acruado_di),
            float(self.coupon_rate),
            float(self.multiplicador_di),
            float(self._value_scale),
            bool(self._is_cricra),
            bool(is_di),
            bool(is_pct_di),
            bool(self.amortizacao_sobre_vne),
        )

        df_out = None
        if build_df:
            ev_dates_all = sched["ev_dates"]
            ev_labels_all = sched["ev_labels"]
            tipo_all = sched["tipo_list"]
            df_out = pd.DataFrame({
                "data_evento": [ev_dates_all[int(i)] for i in keep_idx],
                "data_pagamento": [pay_dates[int(i)] for i in keep_idx],
                "du": du_arr,
                "evento": [ev_labels_all[int(i)] for i in keep_idx],
                "tipo": [tipo_all[int(i)] for i in keep_idx],
                "taxa_cupom": taxa_cupom_arr,
                "fluxo_nominal": fluxo_arr,
                "taxa_desconto": taxa_desc_arr,
                "fator_desconto": df_arr,
                "valor_presente": pv_arr,
            })
            df_out.attrs["cython_metrics"] = metrics_tup

        pv_sum = float(np.sum(pv_arr))
        return {
            "empty": False,
            "vna": float(vna_val),
            "pu": math.trunc(pv_sum * self._value_scale) / self._value_scale,
            "pv_sum": pv_sum,
            "metrics": metrics_tup,
            "df": df_out,
            "du_arr": du_arr,
            "fluxo_arr": fluxo_arr,
            "taxa_desc_arr": taxa_desc_arr,
            "df_arr": df_arr,
            "pay_ords": pay_ords[keep_idx],
            "is_juros": (ev_arr == 0),
            "princ_mask": sched["princ_mask"][keep_idx],
            "calc_ctx": (False, du_arr, yf_arr, perc_arr, ev_arr, r_di_arr, float(vna_val), float(fator_acruado_di), is_di, is_pct_di),
        }

    def cashflow_table(self, base_date: Union[datetime.date, str],
                       discount_rate_or_curve: Union[float, Curve],
                       vna: Optional[float] = None,
                       last_coupon_date: Union[datetime.date, str] = None,
                       di_curve: Optional[Union[float, Curve]] = None,
                       pu_par_val: Optional[float] = None,
                       fator_di_acumulado: Optional[float] = None,
                       custom_cashflows: Any = None,
                       di_daily_rates: Any = None,
                       vna_history: Any = None,
                       vna_projections: Any = None,
                       vna_proj: Optional[float] = None,
                       allow_download: Optional[bool] = None) -> pd.DataFrame:
        """
        Retorna a decomposição analítica fluxo a fluxo dos eventos futuros de juros e amortização,
        com as respectivas taxas, fatores de desconto T-14 e valores presentes.
        Para debêntures indexadas ao DI (DI + Spread ou % do DI), exige o parâmetro 'di_curve'.
        """
        res = self._evaluate_cashflows_core(
            base_date=base_date,
            discount_rate_or_curve=discount_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
            build_df=True,
        )
        return res["df"]

    def present_value(self, base_date: Union[datetime.date, str],
                      discount_rate_or_curve: Union[float, Curve],
                      vna: Optional[float] = None,
                      last_coupon_date: Union[datetime.date, str] = None,
                      return_cashflows: bool = False,
                      di_curve: Optional[Union[float, Curve]] = None,
                      pu_par_val: Optional[float] = None,
                      fator_di_acumulado: Optional[float] = None,
                      custom_cashflows: Any = None,
                      di_daily_rates: Any = None,
                      vna_history: Any = None,
                      vna_projections: Any = None,
                      vna_proj: Optional[float] = None,
                      allow_download: Optional[bool] = None) -> Union[float, Tuple[float, pd.DataFrame]]:
        """
        Calcula o Valor Presente (PU da Operação marcado a mercado) da debênture.
        Se return_cashflows=True, retorna a tupla (pu, df_fluxos).
        """
        res = self._evaluate_cashflows_core(
            base_date=base_date,
            discount_rate_or_curve=discount_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
            build_df=bool(return_cashflows),
        )
        if return_cashflows:
            return res["pu"], res["df"]
        return res["pu"]

    def cotacao(self, base_date: Union[datetime.date, str],
                discount_rate_or_curve: Union[float, Curve],
                vna: Optional[float] = None,
                last_coupon_date: Union[datetime.date, str] = None,
                di_curve: Optional[Union[float, Curve]] = None,
                pu_par_val: Optional[float] = None,
                fator_di_acumulado: Optional[float] = None,
                custom_cashflows: Any = None,
                di_daily_rates: Any = None,
                vna_history: Any = None,
                vna_projections: Any = None,
                vna_proj: Optional[float] = None,
                allow_download: Optional[bool] = None) -> float:
        """
        Calcula a cotação percentual sobre o PU Par (% PU Par):
        Cotação = (PU_Operacao / PU_Par) * 100
        """
        dl = self.allow_download if allow_download is None else bool(allow_download)
        vna_atual = self.resolve_vna(
            base_date,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        pu_par_atual = (
            float(pu_par_val)
            if pu_par_val is not None
            else self.pu_par(
                base_date,
                vna_atual,
                last_coupon_date=last_coupon_date,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                allow_download=dl,
            )
        )
        if pu_par_atual <= 0.0:
            return 100.0
        pu_val = self.present_value(
            base_date,
            discount_rate_or_curve,
            vna_atual,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_atual,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        return math.trunc((pu_val / pu_par_atual) * 1e6) / 1e4

    def _evaluate_metric(
        self,
        metric_idx: int,
        base_date: Union[datetime.date, str],
        discount_rate_or_curve: Union[float, Curve],
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
    ) -> float:
        res = self._evaluate_cashflows_core(
            base_date=base_date,
            discount_rate_or_curve=discount_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
            build_df=False,
        )
        return 0.0 if res["empty"] else float(res["metrics"][metric_idx])

    def duration(self, base_date: Union[datetime.date, str],
                 discount_rate_or_curve: Union[float, Curve],
                 vna: Optional[float] = None,
                 last_coupon_date: Union[datetime.date, str] = None,
                 di_curve: Optional[Union[float, Curve]] = None,
                 pu_par_val: Optional[float] = None,
                 fator_di_acumulado: Optional[float] = None,
                 custom_cashflows: Any = None,
                 di_daily_rates: Any = None,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None,
                 allow_download: Optional[bool] = None) -> float:
        """
        Calcula a Macaulay Duration em dias úteis (DU).
        """
        return self._evaluate_metric(
            1, base_date, discount_rate_or_curve, vna=vna, last_coupon_date=last_coupon_date,
            di_curve=di_curve, pu_par_val=pu_par_val, fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows, di_daily_rates=di_daily_rates, vna_history=vna_history,
            vna_projections=vna_projections, vna_proj=vna_proj, allow_download=allow_download,
        )

    def modified_duration(self, base_date: Union[datetime.date, str],
                          discount_rate_or_curve: Union[float, Curve],
                          vna: Optional[float] = None,
                          last_coupon_date: Union[datetime.date, str] = None,
                          di_curve: Optional[Union[float, Curve]] = None,
                          pu_par_val: Optional[float] = None,
                          fator_di_acumulado: Optional[float] = None,
                          custom_cashflows: Any = None,
                          di_daily_rates: Any = None,
                          vna_history: Any = None,
                          vna_projections: Any = None,
                          vna_proj: Optional[float] = None,
                          allow_download: Optional[bool] = None) -> float:
        """
        Calcula a Duration Modificada em anos (base BUS/252):
        D_mod = (1 / P) * sum( (t_k / (1 + y_k)) * PV_k ), onde t_k = DU_k / 252.
        """
        return self._evaluate_metric(
            3, base_date, discount_rate_or_curve, vna=vna, last_coupon_date=last_coupon_date,
            di_curve=di_curve, pu_par_val=pu_par_val, fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows, di_daily_rates=di_daily_rates, vna_history=vna_history,
            vna_projections=vna_projections, vna_proj=vna_proj, allow_download=allow_download,
        )

    def dv01(self, base_date: Union[datetime.date, str],
             discount_rate_or_curve: Union[float, Curve],
             vna: Optional[float] = None,
             last_coupon_date: Union[datetime.date, str] = None,
             di_curve: Optional[Union[float, Curve]] = None,
             pu_par_val: Optional[float] = None,
             fator_di_acumulado: Optional[float] = None,
             custom_cashflows: Any = None,
             di_daily_rates: Any = None,
             vna_history: Any = None,
             vna_projections: Any = None,
             vna_proj: Optional[float] = None,
             allow_download: Optional[bool] = None) -> float:
        """
        Calcula o DV01 (Dollar Value of 01), variação monetária do PU para 1 ponto base (0,01% a.a.)
        de deslocamento paralelo na taxa de desconto:
        DV01 = PU * D_mod * 0.0001.
        """
        return self._evaluate_metric(
            4, base_date, discount_rate_or_curve, vna=vna, last_coupon_date=last_coupon_date,
            di_curve=di_curve, pu_par_val=pu_par_val, fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows, di_daily_rates=di_daily_rates, vna_history=vna_history,
            vna_projections=vna_projections, vna_proj=vna_proj, allow_download=allow_download,
        )

    def convexity(self, base_date: Union[datetime.date, str],
                  discount_rate_or_curve: Union[float, Curve],
                  vna: Optional[float] = None,
                  last_coupon_date: Union[datetime.date, str] = None,
                  di_curve: Optional[Union[float, Curve]] = None,
                  pu_par_val: Optional[float] = None,
                  fator_di_acumulado: Optional[float] = None,
                  custom_cashflows: Any = None,
                  di_daily_rates: Any = None,
                  vna_history: Any = None,
                  vna_projections: Any = None,
                  vna_proj: Optional[float] = None,
                  allow_download: Optional[bool] = None) -> float:
        """
        Calcula a Convexidade Analítica em anos^2 (base BUS/252):
        C = (1 / P) * sum( (t_k * (t_k + 1) / (1 + y_k)^2) * PV_k ), onde t_k = DU_k / 252.
        """
        return self._evaluate_metric(
            5, base_date, discount_rate_or_curve, vna=vna, last_coupon_date=last_coupon_date,
            di_curve=di_curve, pu_par_val=pu_par_val, fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows, di_daily_rates=di_daily_rates, vna_history=vna_history,
            vna_projections=vna_projections, vna_proj=vna_proj, allow_download=allow_download,
        )

    @staticmethod
    def _ir_regressive_rate(calendar_days: int) -> float:
        """Retorna a alíquota da tabela regressiva de IR conforme prazo em dias corridos."""
        if calendar_days <= 180:
            return 0.225
        if calendar_days <= 360:
            return 0.200
        if calendar_days <= 720:
            return 0.175
        return 0.150

    def _gross_up_from_eval_res(
        self,
        res: Dict[str, Any],
        base_dt: datetime.date,
        discount_rate: float,
        di_curve: Optional[Union[float, Curve]] = None,
        initial_guess: Optional[float] = None,
    ) -> float:
        pu_target = float(res["pu"])
        if res["empty"] or pu_target <= 0.0:
            return float(discount_rate)

        du_i32 = res["du_arr"]
        du_arr = du_i32.astype(np.float64)
        flows_arr = res["fluxo_arr"].copy()
        is_juros = res["is_juros"]
        if np.any(is_juros):
            pay_ords = res["pay_ords"]
            base_ord = base_dt.toordinal()
            for idx_j in np.flatnonzero(is_juros):
                dc = max(1, int(pay_ords[idx_j] - base_ord))
                aliq = self._ir_regressive_rate(dc)
                flows_arr[idx_j] /= 1.0 - aliq

        is_di = self._is_di_linked()
        is_pct_di = self._is_pct_di()

        if is_di and di_curve is not None:
            r_di_arr = self._get_rate_array_for_dus(di_curve, du_i32)
            f_di_arr = np.power(1.0 + r_di_arr, du_arr / 252.0)
            di_daily_arr = np.power(1.0 + r_di_arr, 1.0 / 252.0) - 1.0

            def _pv_diff(rate: float) -> float:
                if is_pct_di:
                    disc = np.power(1.0 + di_daily_arr * float(rate), du_arr)
                else:
                    disc = f_di_arr * np.power(1.0 + float(rate), du_arr / 252.0)
                return float(np.sum(flows_arr / disc) - pu_target)

            low = 1e-4 if is_pct_di else max(-0.90, float(discount_rate) - 0.05)
            high = 5.0 if is_pct_di else (float(discount_rate) + 0.50)
            return brentq_warm(_pv_diff, low, high, initial_guess=initial_guess, half_width=0.05, xtol=1e-10)

        def _pv_diff(rate: float) -> float:
            return float(_cy_evaluate_gross_up_pv(du_i32, flows_arr, float(rate)) - pu_target)

        low = max(-0.90, float(discount_rate) - 0.05)
        high = float(discount_rate) + 0.50
        return brentq_warm(_pv_diff, low, high, initial_guess=initial_guess, half_width=0.02, xtol=1e-10)

    def gross_up_rate(self, base_date: Union[datetime.date, str],
                      discount_rate: float,
                      vna: Optional[float] = None,
                      last_coupon_date: Union[datetime.date, str] = None,
                      di_curve: Optional[Union[float, Curve]] = None,
                      pu_par_val: Optional[float] = None,
                      fator_di_acumulado: Optional[float] = None,
                      di_daily_rates: Any = None,
                      vna_history: Any = None,
                      vna_projections: Any = None,
                      vna_proj: Optional[float] = None,
                      allow_download: Optional[bool] = None,
                      initial_guess: Optional[float] = None) -> float:
        """
        Calcula a taxa nominal com gross-up de IR (Lei 12.431 / ativos incentivados)
        conforme metodologia ANBIMA de Z-Spread: retorna a alíquota regressiva de IR
        sobre cada parcela futura de juros e encontra a taxa que preserva o PU indicativo.
        """
        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_dt = self._normalize_date(base_date)
        vna_atual = self.resolve_vna(
            base_dt,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        res = self._evaluate_cashflows_core(
            base_dt,
            float(discount_rate),
            vna=vna_atual,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
            build_df=False,
        )
        return self._gross_up_from_eval_res(res, base_dt, discount_rate, di_curve=di_curve, initial_guess=initial_guess)

    def z_spread(self, base_date: Union[datetime.date, str],
                 discount_rate: float,
                 risk_free_rate: Optional[float] = None,
                 ettj_pre_rate_or_curve: Optional[Union[float, Curve]] = None,
                 incentivada: bool = False,
                 vna: Optional[float] = None,
                 last_coupon_date: Union[datetime.date, str] = None,
                 di_curve: Optional[Union[float, Curve]] = None,
                 pu_par_val: Optional[float] = None,
                 fator_di_acumulado: Optional[float] = None,
                 di_daily_rates: Any = None,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None,
                 allow_download: Optional[bool] = None) -> float:
        """
        Calcula o Z-Spread conforme metodologia oficial ANBIMA (Agosto/2025):
        - CDI + spread: o Z-spread é a própria taxa indicativa (`discount_rate`).
        - % do DI: ((J * T) + 1) / (J + 1) - 1, usando a taxa `J` da ETTJ prefixada
          na duration de Macaulay do ativo.
        - IPCA / IGP-M / Prefixado: (1 + i_eff) / (1 + P) - 1, onde `P` é a taxa do
          ativo livre de risco de duration mais próxima (NTN-B ou ETTJ) e `i_eff`
          considera o gross-up de IR quando `incentivada=True`.
        """
        dl = self.allow_download if allow_download is None else bool(allow_download)
        if self._is_pct_di():
            if ettj_pre_rate_or_curve is None:
                raise ValueError(
                    "Para calcular o Z-Spread de ativos '% do DI', informe 'ettj_pre_rate_or_curve' "
                    "(taxa ou curva ETTJ prefixada)."
                )
            dur_du = self.duration(
                base_date=base_date,
                discount_rate_or_curve=discount_rate,
                vna=vna,
                last_coupon_date=last_coupon_date,
                di_curve=di_curve,
                pu_par_val=pu_par_val,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                vna_history=vna_history,
                vna_projections=vna_projections,
                vna_proj=vna_proj,
                allow_download=dl,
            )
            j_rate = self._get_rate_for_du(ettj_pre_rate_or_curve, dur_du)
            t_pct = float(discount_rate)
            return float(((j_rate * t_pct) + 1.0) / (j_rate + 1.0) - 1.0)

        if self._is_di_linked():
            return float(discount_rate)

        if risk_free_rate is None:
            raise ValueError(
                "Para calcular o Z-Spread de ativos IPCA/IGP-M/Prefixados, informe 'risk_free_rate' "
                "(taxa da NTN-B ou vértice livre de risco de duration mais próxima)."
            )

        i_eff = (
            self.gross_up_rate(
                base_date=base_date,
                discount_rate=float(discount_rate),
                vna=vna,
                last_coupon_date=last_coupon_date,
                di_curve=di_curve,
                pu_par_val=pu_par_val,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                vna_history=vna_history,
                vna_projections=vna_projections,
                vna_proj=vna_proj,
                allow_download=dl,
            )
            if incentivada
            else float(discount_rate)
        )
        return float((1.0 + i_eff) / (1.0 + float(risk_free_rate)) - 1.0)

    def risk_metrics(self, base_date: Union[datetime.date, str],
                     discount_rate_or_curve: Union[float, Curve],
                     vna: Optional[float] = None,
                     last_coupon_date: Union[datetime.date, str] = None,
                     di_curve: Optional[Union[float, Curve]] = None,
                     pu_par_val: Optional[float] = None,
                     fator_di_acumulado: Optional[float] = None,
                     risk_free_rate: Optional[float] = None,
                     ettj_pre_rate_or_curve: Optional[Union[float, Curve]] = None,
                     incentivada: bool = False,
                     custom_cashflows: Any = None,
                     di_daily_rates: Any = None,
                     vna_history: Any = None,
                     vna_projections: Any = None,
                     vna_proj: Optional[float] = None,
                     allow_download: Optional[bool] = None) -> Dict[str, float]:
        """
        Consolida as métricas de precificação e sensibilidade da debênture na data de referência.
        """
        dl = self.allow_download if allow_download is None else bool(allow_download)
        vna_atual = self.resolve_vna(
            base_date,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        pu_par_atual = (
            float(pu_par_val)
            if pu_par_val is not None
            else self.pu_par(
                base_date,
                vna_atual,
                last_coupon_date=last_coupon_date,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                allow_download=dl,
            )
        )
        res = self._evaluate_cashflows_core(
            base_date,
            discount_rate_or_curve,
            vna=vna_atual,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_atual,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
            build_df=False,
        )
        pu_val = res["pu"]
        cot_val = math.trunc((pu_val / pu_par_atual) * 1e6) / 1e4 if pu_par_atual > 0.0 else 100.0

        if res["empty"] or res["pv_sum"] <= 0.0:
            return {
                "pu_par": pu_par_atual,
                "pu": pu_val,
                "cotacao": cot_val,
                "duration_du": 0.0,
                "duration_anos": 0.0,
                "modified_duration": 0.0,
                "dv01": 0.0,
                "convexity": 0.0
            }

        _, dur_du, dur_anos, d_mod, dv01_val, conv_val = res["metrics"]
        dur_du = float(dur_du)
        dur_anos = float(dur_anos)
        d_mod = float(d_mod)
        dv01_val = float(dv01_val)
        conv_val = float(conv_val)

        out: Dict[str, float] = {
            "pu_par": pu_par_atual,
            "pu": pu_val,
            "cotacao": cot_val,
            "duration_du": dur_du,
            "duration_anos": dur_anos,
            "modified_duration": d_mod,
            "dv01": dv01_val,
            "convexity": conv_val,
        }

        if not isinstance(discount_rate_or_curve, Curve):
            r_scalar = float(discount_rate_or_curve)
            if self._is_di_linked() and not self._is_pct_di():
                out["z_spread"] = r_scalar
            elif self._is_pct_di() and ettj_pre_rate_or_curve is not None:
                j_rate = self._get_rate_for_du(ettj_pre_rate_or_curve, dur_du)
                out["z_spread"] = float(((j_rate * r_scalar) + 1.0) / (j_rate + 1.0) - 1.0)
            elif not self._is_di_linked() and risk_free_rate is not None:
                i_eff = (
                    self._gross_up_from_eval_res(
                        res,
                        self._normalize_date(base_date),
                        r_scalar,
                        di_curve=di_curve,
                    )
                    if incentivada
                    else r_scalar
                )
                if incentivada:
                    out["taxa_gross_up"] = i_eff
                out["z_spread"] = float((1.0 + i_eff) / (1.0 + float(risk_free_rate)) - 1.0)

        return out

    def ytm(self, base_date: Union[datetime.date, str],
            target_pu: float,
            vna: Optional[float] = None,
            last_coupon_date: Union[datetime.date, str] = None,
            di_curve: Optional[Union[float, Curve]] = None,
            pu_par_val: Optional[float] = None,
            fator_di_acumulado: Optional[float] = None,
            xtol: float = 1e-10,
            di_daily_rates: Any = None,
            vna_history: Any = None,
            vna_projections: Any = None,
            vna_proj: Optional[float] = None,
            allow_download: Optional[bool] = None,
            initial_guess: Optional[float] = None) -> float:
        """
        Calcula o Yield to Maturity (ou Yield to Call em Letras Financeiras subordinadas)
        implícito a partir de um PU de mercado (`target_pu`), na convenção de cotação do
        indexador do ativo (taxa nominal PRÉ, taxa real IPCA/IGP-M, spread sobre DI ou
        multiplicador percentual do DI).
        """
        pu_obj = float(target_pu)
        if pu_obj <= 0.0:
            raise ValueError("'target_pu' deve ser estritamente positivo.")

        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_dt = self._normalize_date(base_date)
        vna_atual = self.resolve_vna(
            base_dt,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        pu_par_atual = pu_par_val
        if pu_par_atual is None and self._is_di_linked():
            pu_par_atual = self.pu_par(
                base_dt,
                vna_atual,
                last_coupon_date=last_coupon_date,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                allow_download=dl,
            )

        eval_res = self._evaluate_cashflows_core(
            base_dt,
            0.0,
            vna=vna_atual,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_atual,
            fator_di_acumulado=fator_di_acumulado,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
            build_df=False,
        )
        ctx = eval_res["calc_ctx"]
        value_scale = float(self._value_scale)

        if ctx is None:
            def _obj(rate: float) -> float:
                return float(-pu_obj)
        elif ctx[0]:
            _, du_arr_c, fl_arr_c = ctx
            r_buf = np.empty(len(du_arr_c), dtype=np.float64)

            def _obj(rate: float) -> float:
                r_buf.fill(float(rate))
                _, pv_arr_c, _ = _cy_compute_custom_credit_flows(du_arr_c, fl_arr_c, r_buf, value_scale)
                pu_val = math.trunc(float(np.sum(pv_arr_c)) * value_scale) / value_scale
                return float(pu_val - pu_obj)
        else:
            _, du_arr_s, yf_arr_s, perc_arr_s, ev_arr_s, r_di_arr_s, vna_s, fac_s, is_di_s, is_pct_s = ctx
            r_buf = np.empty(len(du_arr_s), dtype=np.float64)
            coupon_r = float(self.coupon_rate)
            mult_di = float(self.multiplicador_di)
            is_cricra = bool(self._is_cricra)
            amort_vne = bool(self.amortizacao_sobre_vne)

            def _obj(rate: float) -> float:
                r_buf.fill(float(rate))
                _, _, _, _, pv_arr_s, _ = _cy_compute_credit_cashflows(
                    du_arr_s, yf_arr_s, perc_arr_s, ev_arr_s, r_buf, r_di_arr_s,
                    vna_s, fac_s, coupon_r, mult_di, value_scale,
                    is_cricra, is_di_s, is_pct_s, amort_vne,
                )
                pu_val = math.trunc(float(np.sum(pv_arr_s)) * value_scale) / value_scale
                return float(pu_val - pu_obj)

        low = 1e-4 if self._is_pct_di() else -0.90
        high = 5.0 if self._is_pct_di() else 2.0
        return brentq_warm(
            _obj, low, high, initial_guess=initial_guess, half_width=(0.05 if self._is_pct_di() else 0.02),
            xtol=xtol, expand_high=True, max_high=100.0,
            error_msg=f"Não foi possível isolar a raiz de YTM para {self.ticker} com target_pu={pu_obj}.",
        )

    def tir(self, base_date: Union[datetime.date, str],
            target_pu: float,
            vna: Optional[float] = None,
            last_coupon_date: Union[datetime.date, str] = None,
            di_curve: Optional[Union[float, Curve]] = None,
            pu_par_val: Optional[float] = None,
            fator_di_acumulado: Optional[float] = None,
            xtol: float = 1e-10,
            di_daily_rates: Any = None,
            vna_history: Any = None,
            vna_projections: Any = None,
            vna_proj: Optional[float] = None,
            allow_download: Optional[bool] = None,
            initial_guess: Optional[float] = None) -> float:
        """
        Calcula a Taxa Interna de Retorno (TIR) efetiva anual em base 252 dias úteis
        sobre os fluxos futuros projetados do ativo para o PU informado (`target_pu`).
        Em títulos indexados ao DI, retorna a taxa total implícita (DI + spread).
        """
        pu_obj = float(target_pu)
        if pu_obj <= 0.0:
            raise ValueError("'target_pu' deve ser estritamente positivo.")

        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_dt = self._normalize_date(base_date)
        vna_atual = self.resolve_vna(
            base_dt,
            vna=vna,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
        )
        pu_par_atual = pu_par_val
        if pu_par_atual is None and self._is_di_linked():
            pu_par_atual = self.pu_par(
                base_dt,
                vna_atual,
                last_coupon_date=last_coupon_date,
                fator_di_acumulado=fator_di_acumulado,
                di_daily_rates=di_daily_rates,
                allow_download=dl,
            )

        res = self._evaluate_cashflows_core(
            base_dt,
            0.0,
            vna=vna_atual,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_atual,
            fator_di_acumulado=fator_di_acumulado,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
            build_df=False,
        )
        if res["empty"]:
            raise ValueError(f"Não há fluxos futuros após {base_dt} para o cálculo de TIR de {self.ticker}.")

        du_i32 = res["du_arr"]
        flows_arr = res["fluxo_arr"]

        def _obj(rate: float) -> float:
            return float(_cy_evaluate_gross_up_pv(du_i32, flows_arr, float(rate)) - pu_obj)

        return brentq_warm(
            _obj, -0.90, 5.0, initial_guess=initial_guess, half_width=0.02, xtol=xtol, expand_high=True, max_high=100.0,
            error_msg=f"Não foi possível isolar a raiz de TIR para {self.ticker} com target_pu={pu_obj}.",
        )

    def _prepare_risky_cashflows(
        self,
        base_date: Union[datetime.date, str],
        risk_free_rate_or_curve: Union[float, Curve],
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]:
        dl = self.allow_download if allow_download is None else bool(allow_download)
        base_dt = self._normalize_date(base_date)
        res = self._evaluate_cashflows_core(
            base_dt,
            risk_free_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=dl,
            build_df=False,
        )
        if res["empty"]:
            return None

        principal_ref = float(res["vna"])
        du_series = res["du_arr"]
        fl_series = res["fluxo_arr"]
        fd_series = res["df_arr"]
        princ_mask = res["princ_mask"]

        grouped_cf: Dict[int, float] = {}
        grouped_df: Dict[int, float] = {}
        grouped_princ: Dict[int, float] = {}
        for idx_i in range(len(du_series)):
            d_k = int(du_series[idx_i])
            fl_i = float(fl_series[idx_i])
            grouped_cf[d_k] = grouped_cf.get(d_k, 0.0) + fl_i
            if d_k not in grouped_df:
                grouped_df[d_k] = 1.0 / max(1e-12, float(fd_series[idx_i]))
            if princ_mask[idx_i]:
                grouped_princ[d_k] = grouped_princ.get(d_k, 0.0) + fl_i

        sorted_dus = np.array(sorted(grouped_cf.keys()), dtype=np.int32)
        cf_arr = np.fromiter((grouped_cf[int(d_k)] for d_k in sorted_dus), dtype=np.float64, count=len(sorted_dus))
        df_arr = np.fromiter((grouped_df[int(d_k)] for d_k in sorted_dus), dtype=np.float64, count=len(sorted_dus))

        outstanding_arr = np.empty(len(sorted_dus), dtype=np.float64)
        saldo_rem = principal_ref
        for idx_f, d_k in enumerate(sorted_dus):
            outstanding_arr[idx_f] = max(0.0, saldo_rem)
            saldo_rem = max(0.0, saldo_rem - grouped_princ.get(int(d_k), 0.0))

        return sorted_dus, cf_arr, df_arr, principal_ref, outstanding_arr

    def risky_present_value(
        self,
        base_date: Union[datetime.date, str],
        risk_free_rate_or_curve: Union[float, Curve],
        hazard_curve: Optional[HazardRateCurve] = None,
        hazard_rate: Optional[float] = None,
        recovery_rate: float = 0.40,
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
    ) -> Dict[str, float]:
        """
        Calcula o Valor Presente ajustado ao risco de crédito (Duffie-Singleton / Jarrow-Turnbull),
        retornando `pv_risky`, `pv_risk_free`, `cva`, `expected_loss_pct` e `survival_at_maturity`.
        """
        prep = self._prepare_risky_cashflows(
            base_date=base_date,
            risk_free_rate_or_curve=risk_free_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
        )
        if prep is None:
            return {"pv_risky": 0.0, "pv_risk_free": 0.0, "cva": 0.0, "expected_loss_pct": 0.0, "survival_at_maturity": 1.0}

        sorted_dus, cf_arr, df_arr, principal_ref, outstanding_arr = prep
        if hazard_curve is None:
            lam = 0.0 if hazard_rate is None else max(0.0, float(hazard_rate))
            q_arr = np.exp(-lam * (np.maximum(0.0, sorted_dus.astype(np.float64)) / 252.0))
        else:
            recovery_rate = hazard_curve.recovery_rate
            q_arr = np.fromiter(
                (hazard_curve.survival_prob(int(d_k)) for d_k in sorted_dus),
                dtype=np.float64,
                count=len(sorted_dus),
            )

        pv_r, pv_rf, cva = _cy_risky_bond_pv(
            cf_arr, df_arr, q_arr, float(recovery_rate), principal_ref, outstanding_arr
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
        market_pu: float,
        risk_free_rate_or_curve: Union[float, Curve],
        recovery_rate: float = 0.40,
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        xtol: float = 1e-8,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
        initial_guess: Optional[float] = None,
    ) -> float:
        """Inverte a intensidade constante de default (hazard rate anualizado) implícita no PU de mercado."""
        target = float(market_pu)
        prep = self._prepare_risky_cashflows(
            base_date=base_date,
            risk_free_rate_or_curve=risk_free_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
        )
        if prep is None:
            return 0.0 if abs(-target) <= 1e-10 else float("nan")

        sorted_dus, cf_arr, df_arr, principal_ref, outstanding_arr = prep
        t_years = np.maximum(0.0, sorted_dus.astype(np.float64)) / 252.0
        rec = float(recovery_rate)

        def _obj(lam: float) -> float:
            q_arr = np.exp(-max(0.0, float(lam)) * t_years)
            pv_r, _, _ = _cy_risky_bond_pv(cf_arr, df_arr, q_arr, rec, principal_ref, outstanding_arr)
            return float(pv_r - target)

        f0 = _obj(0.0)
        if abs(f0) <= 1e-10:
            return 0.0
        if f0 < -1e-10:
            return float("nan")
        return brentq_warm(_obj, 0.0, 2.0, initial_guess=initial_guess, half_width=0.02, xtol=xtol, expand_high=True, max_high=20.0)

    def credit_dv01(
        self,
        base_date: Union[datetime.date, str],
        risk_free_rate_or_curve: Union[float, Curve],
        hazard_curve: Optional[HazardRateCurve] = None,
        hazard_rate: float = 0.01,
        recovery_rate: float = 0.40,
        vna: Optional[float] = None,
        last_coupon_date: Union[datetime.date, str] = None,
        di_curve: Optional[Union[float, Curve]] = None,
        pu_par_val: Optional[float] = None,
        fator_di_acumulado: Optional[float] = None,
        custom_cashflows: Any = None,
        di_daily_rates: Any = None,
        vna_history: Any = None,
        vna_projections: Any = None,
        vna_proj: Optional[float] = None,
        allow_download: Optional[bool] = None,
    ) -> float:
        """Sensibilidade do PV com risco a um choque paralelo de +1 bp (0,0001) na curva de hazard rate."""
        prep = self._prepare_risky_cashflows(
            base_date=base_date,
            risk_free_rate_or_curve=risk_free_rate_or_curve,
            vna=vna,
            last_coupon_date=last_coupon_date,
            di_curve=di_curve,
            pu_par_val=pu_par_val,
            fator_di_acumulado=fator_di_acumulado,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
            allow_download=allow_download,
        )
        if prep is None:
            return 0.0

        sorted_dus, cf_arr, df_arr, principal_ref, outstanding_arr = prep
        if hazard_curve is None:
            t_years = np.maximum(0.0, sorted_dus.astype(np.float64)) / 252.0
            rec = float(recovery_rate)
            q0 = np.exp(-max(0.0, float(hazard_rate)) * t_years)
            q1 = np.exp(-max(0.0, float(hazard_rate + 1e-4)) * t_years)
        else:
            rec = float(hazard_curve.recovery_rate)
            hz1 = hazard_curve.shifted(1e-4)
            q0 = np.fromiter((hazard_curve.survival_prob(int(d_k)) for d_k in sorted_dus), dtype=np.float64, count=len(sorted_dus))
            q1 = np.fromiter((hz1.survival_prob(int(d_k)) for d_k in sorted_dus), dtype=np.float64, count=len(sorted_dus))

        p0, _, _ = _cy_risky_bond_pv(cf_arr, df_arr, q0, rec, principal_ref, outstanding_arr)
        p1, _, _ = _cy_risky_bond_pv(cf_arr, df_arr, q1, rec, principal_ref, outstanding_arr)
        return float(abs(p0 - p1))


class CertificadoRecebiveis(Debenture):
    """
    Classe base para Certificados de Recebíveis (CRI e CRA) conforme metodologia ANBIMA.
    Suporta convenções de contagem de dias contratuais no cupom (BUS/252, ACT/360,
    ACT/365, 30/360), defasagem de DI no cálculo do PU Par, amortizações sobre VNE
    ou saldo remanescente e desconto a mercado em base 252 dias úteis.
    """

    DEFAULT_LASTRO = ""
    _value_scale: float = 1e8
    _is_cricra: bool = True

    def __init__(self,
                 ticker: str,
                 maturity_date: Union[datetime.date, str] = None,
                 indexador: str = "IPCA",
                 coupon_rate: float = 0.0,
                 issue_date: Union[datetime.date, str] = None,
                 cashflows_df: Optional[pd.DataFrame] = None,
                 nominal_value: float = 1000.0,
                 calendar_name: str = "B3",
                 multiplicador_di: float = 1.0,
                 amortizacao_sobre_vne: bool = False,
                 coupon_day_count: str = "BUS/252",
                 defasagem_di: int = 0,
                 securitizadora: str = "",
                 lastro: str = "",
                 serie: str = "",
                 emissao: str = "",
                 anniversary_day: Optional[int] = None,
                 vna_engine: Optional[VNAEngine] = None,
                 is_pct_di: Optional[bool] = None,
                 custom_cashflows: Any = None,
                 di_daily_rates: Any = None,
                 holidays: Any = None,
                 allow_download: bool = True,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None):
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=cashflows_df,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            is_pct_di=is_pct_di,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )
        self.securitizadora = securitizadora.strip()
        self.lastro = (lastro or self.DEFAULT_LASTRO).strip()
        self.serie = str(serie).strip()
        self.emissao = str(emissao).strip()

    @classmethod
    def from_schedule(cls,
                      ticker: str,
                      issue_date: Union[datetime.date, str],
                      maturity_date: Union[datetime.date, str],
                      indexador: str = "IPCA",
                      coupon_rate: float = 0.0,
                      coupon_freq: str = "mensal",
                      amort_type: str = "bullet",
                      amort_start_date: Optional[Union[datetime.date, str]] = None,
                      custom_amort_schedule: Optional[List[Tuple[Union[datetime.date, str], float]]] = None,
                      nominal_value: float = 1000.0,
                      calendar_name: str = "B3",
                      multiplicador_di: float = 1.0,
                      amortizacao_sobre_vne: bool = False,
                      coupon_day_count: str = "BUS/252",
                      defasagem_di: int = 0,
                      securitizadora: str = "",
                      lastro: str = "",
                      serie: str = "",
                      emissao: str = "",
                      anniversary_day: Optional[int] = None,
                      vna_engine: Optional[VNAEngine] = None,
                      di_daily_rates: Any = None,
                      holidays: Any = None,
                      allow_download: bool = True,
                      vna_history: Any = None,
                      vna_projections: Any = None,
                      vna_proj: Optional[float] = None):
        """
        Constrói um Certificado de Recebíveis (CRI ou CRA) gerando automaticamente
        a agenda de eventos financeiros a partir dos parâmetros do termo de securitização.
        """
        df_cf = CRICRAClient.build_schedule(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_freq=coupon_freq,
            amort_type=amort_type,
            amort_start_date=amort_start_date,
            custom_amort_schedule=custom_amort_schedule,
            calendar_name=calendar_name
        )
        return cls(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=df_cf,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            securitizadora=securitizadora,
            lastro=lastro,
            serie=serie,
            emissao=emissao,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )

    @classmethod
    def from_ticker(cls, ticker: str, client: Optional[CRICRAClient] = None,
                    calendar_name: str = "B3",
                    characteristics: Optional[Dict[str, Any]] = None,
                    cashflows_df: Optional[pd.DataFrame] = None,
                    holidays: Any = None,
                    allow_download: bool = True) -> "CertificadoRecebiveis":
        """
        Constrói automaticamente um CRI ou CRA a partir do portal ANBIMA Data
        ou diretamente a partir de dicionário cadastral e DataFrame de eventos offline.
        """
        if characteristics is None or cashflows_df is None:
            if not allow_download:
                raise ValueError(
                    f"Modo offline (allow_download=False): forneça 'characteristics' e 'cashflows_df' para {ticker}."
                )
            cli = client or CRICRAClient()
            carac = characteristics if characteristics is not None else cli.get_asset_characteristics(ticker)
            df_cf = cashflows_df if cashflows_df is not None else cli.get_asset_cashflows(ticker)
        else:
            carac = characteristics
            df_cf = cashflows_df

        idx_obj = carac.get("indexador") or {}
        indice = idx_obj.get("nome", "IPCA") if isinstance(idx_obj, dict) else str(idx_obj)
        remun = str(carac.get("remuneracao") or "").upper()
        taxa_emissao = cls._parse_br_float(carac.get("taxa_emissao"), default=0.0)

        is_pct_di_remun = ("% DI" in remun or "% DO DI" in remun) and "+" not in remun
        if is_pct_di_remun:
            mult_di = taxa_emissao / 100.0 if taxa_emissao > 0.0 else 1.0
            coupon_rate = 0.0
        else:
            mult_di = 1.0
            coupon_rate = taxa_emissao / 100.0

        vne_num = cls._parse_br_float(carac.get("vne"), default=1000.0)
        expressao = str(carac.get("expressao_papel") or "252").upper()
        if "360" in expressao:
            day_count = "ACT/360"
        elif "365" in expressao:
            day_count = "ACT/365"
        else:
            day_count = "BUS/252"

        emissao_obj = carac.get("emissao") or {}
        emissor_obj = emissao_obj.get("emissor") if isinstance(emissao_obj, dict) else {}
        securitizadora = emissor_obj.get("nome", "") if isinstance(emissor_obj, dict) else ""

        target_cls = cls
        if cls is CertificadoRecebiveis:
            tipo_ativo = str(carac.get("tipo") or "").upper()
            if tipo_ativo == "CRI":
                target_cls = CRI
            elif tipo_ativo == "CRA":
                target_cls = CRA

        return target_cls(
            ticker=ticker,
            maturity_date=carac.get("data_vencimento"),
            indexador=indice,
            coupon_rate=coupon_rate,
            issue_date=carac.get("data_inicio_rentabilidade"),
            cashflows_df=df_cf,
            nominal_value=vne_num,
            calendar_name=calendar_name,
            multiplicador_di=mult_di,
            coupon_day_count=day_count,
            securitizadora=securitizadora,
            serie=str(carac.get("numero_serie") or ""),
            is_pct_di=is_pct_di_remun,
            holidays=holidays,
            allow_download=allow_download,
        )


class CRI(CertificadoRecebiveis):
    """
    Certificado de Recebíveis Imobiliários (CRI) conforme metodologia ANBIMA.
    """

    DEFAULT_LASTRO = "Imobiliário"


class CRA(CertificadoRecebiveis):
    """
    Certificado de Recebíveis do Agronegócio (CRA) conforme metodologia ANBIMA.
    """

    DEFAULT_LASTRO = "Agronegócio"


class CotaFIDC(CertificadoRecebiveis):
    """
    Cota de Fundo de Investimento em Direitos Creditórios (FIDC) conforme
    metodologia ANBIMA (T-8 para cota atualizada, amortizações, fluxos e cota
    de mercado; T-16/A-8 para DI; A-9 para fator de juros/spread; T-2 para duration).
    """

    def __init__(self,
                 ticker: str,
                 maturity_date: Union[datetime.date, str] = None,
                 indexador: str = "DI",
                 coupon_rate: float = 0.0,
                 issue_date: Union[datetime.date, str] = None,
                 cashflows_df: Optional[pd.DataFrame] = None,
                 nominal_value: float = 1000.0,
                 cota_emissao: Optional[float] = None,
                 calendar_name: str = "B3",
                 multiplicador_di: float = 1.0,
                 amortizacao_sobre_vne: bool = False,
                 coupon_day_count: str = "BUS/252",
                 defasagem_di: int = 0,
                 classe_cota: str = "SÊNIOR",
                 cnpj_fundo: str = "",
                 administrador: str = "",
                 custodiante: str = "",
                 anniversary_day: Optional[int] = None,
                 vna_engine: Optional[VNAEngine] = None,
                 is_pct_di: Optional[bool] = None,
                 custom_cashflows: Any = None,
                 di_daily_rates: Any = None,
                 holidays: Any = None,
                 allow_download: bool = True,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None):
        vne = float(cota_emissao) if cota_emissao is not None else float(nominal_value)
        super().__init__(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=cashflows_df,
            nominal_value=vne,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            is_pct_di=is_pct_di,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )
        self.classe_cota = classe_cota.strip().upper()
        self.cnpj_fundo = cnpj_fundo.strip()
        self.administrador = administrador.strip()
        self.custodiante = custodiante.strip()

    @classmethod
    def from_schedule(cls,
                      ticker: str,
                      issue_date: Union[datetime.date, str],
                      maturity_date: Union[datetime.date, str],
                      indexador: str = "DI",
                      coupon_rate: float = 0.0,
                      coupon_freq: str = "mensal",
                      amort_type: str = "bullet",
                      amort_start_date: Optional[Union[datetime.date, str]] = None,
                      custom_amort_schedule: Optional[List[Tuple[Union[datetime.date, str], float]]] = None,
                      nominal_value: float = 1000.0,
                      cota_emissao: Optional[float] = None,
                      calendar_name: str = "B3",
                      multiplicador_di: float = 1.0,
                      amortizacao_sobre_vne: bool = False,
                      coupon_day_count: str = "BUS/252",
                      defasagem_di: int = 0,
                      classe_cota: str = "SÊNIOR",
                      cnpj_fundo: str = "",
                      administrador: str = "",
                      custodiante: str = "",
                      anniversary_day: Optional[int] = None,
                      vna_engine: Optional[VNAEngine] = None,
                      di_daily_rates: Any = None,
                      holidays: Any = None,
                      allow_download: bool = True,
                      vna_history: Any = None,
                      vna_projections: Any = None,
                      vna_proj: Optional[float] = None):
        """Constrói uma CotaFIDC gerando automaticamente a agenda de eventos financeiros."""
        df_cf = CRICRAClient.build_schedule(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_freq=coupon_freq,
            amort_type=amort_type,
            amort_start_date=amort_start_date,
            custom_amort_schedule=custom_amort_schedule,
            calendar_name=calendar_name,
        )
        return cls(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=df_cf,
            nominal_value=nominal_value,
            cota_emissao=cota_emissao,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            classe_cota=classe_cota,
            cnpj_fundo=cnpj_fundo,
            administrador=administrador,
            custodiante=custodiante,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )


FIDC = CotaFIDC


class LetraFinanceira(CertificadoRecebiveis):
    """
    Letra Financeira (LF Sênior, Subordinada ou Complementar) conforme
    metodologia ANBIMA.

    Para LF Sênior, considera o vencimento final (yield to maturity).
    Para LF Subordinada ou Complementar com `call_date` informada, adota
    a data de possível recompra pelo emissor (yield to call) no fluxo.
    """

    def __init__(self,
                 ticker: str,
                 maturity_date: Union[datetime.date, str] = None,
                 indexador: str = "DI",
                 coupon_rate: float = 0.0,
                 issue_date: Union[datetime.date, str] = None,
                 cashflows_df: Optional[pd.DataFrame] = None,
                 nominal_value: float = 1000.0,
                 calendar_name: str = "B3",
                 multiplicador_di: float = 1.0,
                 amortizacao_sobre_vne: bool = False,
                 coupon_day_count: str = "BUS/252",
                 defasagem_di: int = 0,
                 classe: str = "SENIOR",
                 emissor: str = "",
                 call_date: Optional[Union[datetime.date, str]] = None,
                 anniversary_day: Optional[int] = None,
                 vna_engine: Optional[VNAEngine] = None,
                 is_pct_di: Optional[bool] = None,
                 custom_cashflows: Any = None,
                 di_daily_rates: Any = None,
                 holidays: Any = None,
                 allow_download: bool = True,
                 vna_history: Any = None,
                 vna_projections: Any = None,
                 vna_proj: Optional[float] = None):
        self.classe = classe.strip().upper()
        self.emissor = emissor.strip()
        self.call_date = self._normalize_date(call_date) if call_date is not None else None
        effective_maturity = (
            self.call_date
            if (self.call_date is not None and self.classe in ("SUBORDINADA", "COMPLEMENTAR"))
            else maturity_date
        )
        super().__init__(
            ticker=ticker,
            maturity_date=effective_maturity,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=cashflows_df,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            amortizacao_sobre_vne=amortizacao_sobre_vne,
            coupon_day_count=coupon_day_count,
            defasagem_di=defasagem_di,
            anniversary_day=anniversary_day,
            vna_engine=vna_engine,
            is_pct_di=is_pct_di,
            custom_cashflows=custom_cashflows,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )

    @classmethod
    def from_bullet(cls,
                    ticker: str,
                    issue_date: Union[datetime.date, str],
                    maturity_date: Union[datetime.date, str],
                    indexador: str = "DI",
                    coupon_rate: float = 0.0,
                    nominal_value: float = 1000.0,
                    calendar_name: str = "B3",
                    multiplicador_di: float = 1.0,
                    classe: str = "SENIOR",
                    emissor: str = "",
                    call_date: Optional[Union[datetime.date, str]] = None,
                    is_pct_di: Optional[bool] = None,
                    di_daily_rates: Any = None,
                    holidays: Any = None,
                    allow_download: bool = True,
                    vna_history: Any = None,
                    vna_projections: Any = None,
                    vna_proj: Optional[float] = None) -> "LetraFinanceira":
        """Constrói uma Letra Financeira bullet (sem cupons intermediários)."""
        cls_norm = classe.strip().upper()
        horizon = call_date if (call_date is not None and cls_norm in ("SUBORDINADA", "COMPLEMENTAR")) else maturity_date
        horizon_dt = horizon if isinstance(horizon, datetime.date) else pd.to_datetime(horizon, dayfirst="/" in str(horizon)).date()
        cal = get_calendar(calendar_name, holidays=holidays)
        pg_dt = cal.adjust_next(horizon_dt)
        df_cf = pd.DataFrame([
            {"data_evento": horizon_dt, "data_pagamento": pg_dt, "evento": "Juros", "tipo": "Juros", "taxa_percentual": 0.0},
            {"data_evento": horizon_dt, "data_pagamento": pg_dt, "evento": "Vencimento", "tipo": "Vencimento", "taxa_percentual": 100.0},
        ])
        return cls(
            ticker=ticker,
            maturity_date=maturity_date,
            indexador=indexador,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            cashflows_df=df_cf,
            nominal_value=nominal_value,
            calendar_name=calendar_name,
            multiplicador_di=multiplicador_di,
            classe=classe,
            emissor=emissor,
            call_date=call_date,
            is_pct_di=is_pct_di,
            di_daily_rates=di_daily_rates,
            holidays=holidays,
            allow_download=allow_download,
            vna_history=vna_history,
            vna_projections=vna_projections,
            vna_proj=vna_proj,
        )

    @staticmethod
    def indicative_spread_from_anbima(
        emissor: str,
        prazo_meses: float,
        tipo_taxa: str = "Indicativa",
        client=None,
    ) -> float:
        """
        Consulta a matriz aberta de Letras Financeiras no ANBIMA Data e interpola
        linearmente o spread indicativo (em decimal a.a.) para o emissor e prazo informados.
        """
        from bz_pricing.data.anbima_data import ANBIMADataClient

        cli = client or ANBIMADataClient()
        payload = cli.get_letras_financeiras()
        content = payload.get("content", []) if isinstance(payload, dict) else []
        if not content:
            raise ValueError("Matriz de Letras Financeiras vazia no ANBIMA Data.")

        emissor_up = emissor.strip().upper()
        tipo_up = tipo_taxa.strip().upper()
        vertices: List[Tuple[float, float]] = []

        for block in content:
            for item in block.get("emissores", []):
                if str(item.get("emissor", "")).strip().upper() == emissor_up and str(item.get("tipo_taxa", "")).strip().upper() == tipo_up:
                    for v in item.get("vertices", []):
                        taxa_val = Debenture._parse_br_float(v.get("taxa"), default=float("nan"))
                        if not math.isnan(taxa_val):
                            vertices.append((float(v["mes"]), taxa_val / 100.0))

        if not vertices:
            raise KeyError(f"Emissor '{emissor}' ({tipo_taxa}) não encontrado na matriz ANBIMA de Letras Financeiras.")

        vertices.sort(key=lambda x: x[0])
        if prazo_meses <= vertices[0][0]:
            return vertices[0][1]
        if prazo_meses >= vertices[-1][0]:
            return vertices[-1][1]

        for (m0, r0), (m1, r1) in zip(vertices[:-1], vertices[1:]):
            if m0 <= prazo_meses <= m1:
                if m1 == m0:
                    return r0
                w = (prazo_meses - m0) / (m1 - m0)
                return r0 + w * (r1 - r0)
        return vertices[-1][1]


def price_credit_portfolio(
    positions: List[Dict],
    base_date: Union[datetime.date, str],
    di_curve: Optional[Union[float, Curve]] = None,
) -> pd.DataFrame:
    """
    Precifica em lote uma carteira de ativos de crédito privado (Debêntures, CRI,
    CRA, FIDC e Letras Financeiras) utilizando o núcleo Cython, retornando um
    DataFrame consolidado com PU, valor financeiro, duration, DV01, convexidade
    e Z-Spread por ativo.

    Cada item de `positions` é um dicionário com:
    - `instrument`: instância de Debenture / CRI / CRA / CotaFIDC / LetraFinanceira
    - `discount_rate`: taxa indicativa ou curva de desconto
    - `quantity` (opcional, padrão 1.0): quantidade de títulos na carteira
    - `vna`, `pu_par_val`, `fator_di_acumulado`, `di_curve`, `risk_free_rate`,
      `ettj_pre_rate_or_curve`, `incentivada` (todos opcionais).
    """
    rows = []
    for pos in positions:
        inst: Debenture = pos["instrument"]
        qty = float(pos.get("quantity", 1.0))
        vna_pos = pos.get("vna")
        if vna_pos is None and (pos.get("vne") is not None or pos.get("proj") is not None or pos.get("vna_engine") is not None):
            vna_pos = inst.calculate_vna(
                base_date=base_date,
                vne=pos.get("vne"),
                base_vna_date=pos.get("base_vna_date"),
                proj=pos.get("proj"),
                history=pos.get("history"),
                projections=pos.get("projections"),
                vna_engine=pos.get("vna_engine"),
                allow_download=bool(pos.get("allow_download", True)),
            )
        metrics = inst.risk_metrics(
            base_date=base_date,
            discount_rate_or_curve=pos["discount_rate"],
            vna=vna_pos,
            last_coupon_date=pos.get("last_coupon_date"),
            di_curve=pos.get("di_curve", di_curve),
            pu_par_val=pos.get("pu_par_val"),
            fator_di_acumulado=pos.get("fator_di_acumulado"),
            risk_free_rate=pos.get("risk_free_rate"),
            ettj_pre_rate_or_curve=pos.get("ettj_pre_rate_or_curve"),
            incentivada=bool(pos.get("incentivada", False)),
            custom_cashflows=pos.get("custom_cashflows"),
            di_daily_rates=pos.get("di_daily_rates"),
            vna_history=pos.get("vna_history"),
            vna_projections=pos.get("vna_projections"),
            vna_proj=pos.get("vna_proj"),
            allow_download=pos.get("allow_download"),
        )
        rows.append({
            "ticker": inst.ticker,
            "classe": inst.__class__.__name__,
            "indexador": inst.indexador,
            "quantity": qty,
            "pu_par": metrics["pu_par"],
            "pu": metrics["pu"],
            "valor_financeiro": math.trunc((metrics["pu"] * qty) * 100.0) / 100.0,
            "cotacao": metrics["cotacao"],
            "duration_du": metrics["duration_du"],
            "modified_duration": metrics["modified_duration"],
            "dv01": metrics["dv01"],
            "dv01_financeiro": metrics["dv01"] * qty,
            "convexity": metrics["convexity"],
            "z_spread": metrics.get("z_spread"),
        })
    return pd.DataFrame(rows)
