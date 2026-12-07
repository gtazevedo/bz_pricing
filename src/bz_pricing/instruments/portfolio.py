import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.cache import cache_context, is_cache_enabled
from bz_pricing.core.curves import Curve
from bz_pricing.core.discount import Compounding, coerce_compounding, resolve_day_count_basis
from bz_pricing.instruments._compiled_fixed_income import (
    CompiledFixedIncomePortfolio,
    _dedup_rows_by_signature,
    _factor_unique_mapping,
    _group_key_indices,
    _run_fi_raw_shocks_molecule,
    _run_fi_reinterp_molecule,
    _run_fi_scenarios_molecule,
)
from bz_pricing.instruments._compiled_portfolio import (
    CompiledPortfolio,
    _run_compiled_chunk_molecule,
    _run_fallback_molecule,
    _run_raw_shocks_molecule,
)
from bz_pricing.instruments._portfolio_adapters import (
    BUILTIN_CASHFLOW_ADAPTERS,
    CashflowSpec,
    call_user_method,
    coerce_cashflow_spec,
    extract_curve_rates,
    rate_source,
)
from bz_pricing.instruments._portfolio_compilers import (
    compile_callable_bonds_soa,
    compile_capfloors_soa,
    compile_cds_soa,
    compile_di1_soa,
    compile_sofr_soa,
    compile_swaptions_soa,
    compile_vanilla_options_soa,
    compute_tabular_times,
)
from bz_pricing.instruments.callable_bonds import CallableBond
from bz_pricing.instruments.cds import CDS
from bz_pricing.instruments.credit import Debenture
from bz_pricing.instruments.derivatives import DI1Future, SOFRFuture, USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import OffshoreBond, _to_date
from bz_pricing.instruments.options import (
    CapFloor,
    DI1Option,
    EquityOption,
    FXOption,
    IDIOption,
    Swaption,
)
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet, compute_var_metrics
from bz_pricing.instruments.tpf import LFT, LTN, NTNB, NTNBPrincipal, NTNC, NTNF


def _resolve_tabular_rates(
    work_df: pd.DataFrame,
    times_all: np.ndarray,
    offsets: np.ndarray,
    curve_keys: List[str],
    curves: Optional[Union[Curve, float, Dict[str, Union[float, Curve]]]],
) -> np.ndarray:
    rate_col = next((c for c in ("discount_rate", "rate", "ytm") if c in work_df.columns), None)
    rates_all = np.zeros(len(times_all), dtype=np.float64)
    filled = np.zeros(len(times_all), dtype=bool)
    if rate_col is not None:
        r_num = pd.to_numeric(work_df[rate_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_r = np.isfinite(r_num)
        rates_all[valid_r] = r_num[valid_r]
        filled = valid_r

    if not np.any(~filled) or curves is None:
        return rates_all

    missing = ~filled
    if isinstance(curves, (Curve, int, float)):
        rates_all[missing] = extract_curve_rates(times_all[missing], curves)
    elif isinstance(curves, dict):
        row_keys = np.repeat(np.asarray(curve_keys, dtype=object), np.diff(offsets))
        for ck in np.unique(row_keys[missing]):
            c_obj = curves.get(ck)
            if c_obj is None:
                raise KeyError(f"Curva '{ck}' ausente no dicionário `curves`.")
            sub_mask = missing & (row_keys == ck)
            rates_all[sub_mask] = extract_curve_rates(times_all[sub_mask], c_obj)
    else:
        raise TypeError(f"Tipo inválido para `curves`: {type(curves)}")
    return rates_all


class PortfolioPricer:
    """
    Compilador e avaliador em lote de carteiras heterogêneas em `bz_pricing`, usando buffers
    CSR/SoA contíguos em Cython (`nogil`) para renda fixa, futuros e derivativos de taxa,
    com registro aberto de adaptadores, carga tabular direta e suporte a instrumentos do usuário.
    """

    _cashflow_adapters: Dict[type, Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = dict(
        BUILTIN_CASHFLOW_ADAPTERS
    )
    _batch_pricers: Dict[type, Callable[[List[Dict[str, Any]], datetime.date], pd.DataFrame]] = {}

    @staticmethod
    def _lookup_mro(registry: Dict[type, Any], cls_type: type) -> Optional[Any]:
        for base in cls_type.__mro__:
            if base in registry:
                return registry[base]
        return None

    @classmethod
    def register_cashflow_adapter(
        cls,
        instrument_cls: type,
        adapter: Optional[Callable[[Any, Dict[str, Any], datetime.date], Union[CashflowSpec, Dict[str, Any]]]] = None,
    ):
        """Registra adaptador de fluxos (`CashflowSpec` ou dict) para compilação direta no kernel CSR."""
        def _reg(fn: Callable[..., Any]):
            cls._cashflow_adapters[instrument_cls] = fn
            return fn

        return _reg if adapter is None else _reg(adapter)

    @classmethod
    def unregister_cashflow_adapter(cls, instrument_cls: type) -> None:
        cls._cashflow_adapters.pop(instrument_cls, None)

    @classmethod
    def register_pricer(
        cls,
        instrument_cls: type,
        pricer: Optional[Callable[[List[Dict[str, Any]], datetime.date], pd.DataFrame]] = None,
    ):
        """Registra avaliador vetorial em lote `(positions, base_date) -> DataFrame` por classe."""
        def _reg(fn: Callable[..., pd.DataFrame]):
            cls._batch_pricers[instrument_cls] = fn
            return fn

        return _reg if pricer is None else _reg(pricer)

    @classmethod
    def unregister_pricer(cls, instrument_cls: type) -> None:
        cls._batch_pricers.pop(instrument_cls, None)

    @classmethod
    def _to_cashflow_spec(cls, inst: Any, pos: Dict[str, Any], base_dt: datetime.date) -> CashflowSpec:
        if inst is None:
            return coerce_cashflow_spec(pos, pos)
        adapter = cls._lookup_mro(cls._cashflow_adapters, type(inst))
        if adapter is not None:
            return coerce_cashflow_spec(adapter(inst, pos, base_dt), pos)
        if hasattr(inst, "to_csr_spec"):
            return coerce_cashflow_spec(call_user_method(inst.to_csr_spec, base_dt, pos), pos)
        if hasattr(inst, "to_cashflows"):
            return coerce_cashflow_spec(call_user_method(inst.to_cashflows, base_dt, pos), pos)
        raise TypeError(
            f"Instrumento '{type(inst).__name__}' não possui adaptador de fluxos. "
            "Implemente 'to_cashflows(base_date)' / 'to_csr_spec(base_date, pos)' ou registre via PortfolioPricer.register_cashflow_adapter."
        )

    @classmethod
    def _supports_csr(cls, inst: Any, pos: Dict[str, Any]) -> bool:
        if inst is None:
            return "times" in pos and "cashflows" in pos
        if cls._lookup_mro(cls._cashflow_adapters, type(inst)) is not None:
            return True
        return hasattr(inst, "to_csr_spec") or hasattr(inst, "to_cashflows")

    @classmethod
    def _spec_memo_key(cls, inst: Any, pos: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
        if inst is None:
            return None
        cls_t = type(inst)
        if cls._lookup_mro(cls._cashflow_adapters, cls_t) is not BUILTIN_CASHFLOW_ADAPTERS.get(cls_t):
            return None
        r_src = rate_source(pos)
        r_key = ("curve", id(r_src)) if isinstance(r_src, Curve) else ("scalar", float(r_src))
        if cls_t in (LTN, NTNF, NTNB, NTNBPrincipal, NTNC, LFT):
            vna_v = pos.get("vna")
            return (
                cls_t,
                getattr(inst, "maturity_date", None),
                getattr(inst, "face_value", None),
                getattr(inst, "coupon_rate", None),
                id(getattr(inst, "calendar", None)),
                None if vna_v is None else float(vna_v),
                bool(pos.get("allow_download", True)),
                r_key,
            )
        if cls_t is OffshoreBond or cls_t.__name__ == "USTreasuryNoteBond":
            return (cls_t, id(inst), r_key)
        return None

    @classmethod
    def compile_fixed_income(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        use_cache: Optional[bool] = None,
    ) -> CompiledFixedIncomePortfolio:
        """Compila posições de renda fixa em `CompiledFixedIncomePortfolio` com arrays CSR contíguos."""
        base_dt = _to_date(base_date)
        offsets: List[int] = [0]
        times_chunks, cf_chunks, rate_chunks = [], [], []
        bases, comps, freqs, df_trs, fl_trs, fl_is_trs, pv_trs = [], [], [], [], [], [], []
        post_scales, fin_trs, qtys, tickers, classes, curve_keys, credit_keys, is_credit = [], [], [], [], [], [], [], []
        memo_on = is_cache_enabled(use_cache)
        local_spec_memo: Dict[Tuple[Any, ...], CashflowSpec] = {}

        with cache_context(enabled=use_cache):
            for idx, pos in enumerate(positions):
                inst = pos.get("instrument")
                m_key = cls._spec_memo_key(inst, pos) if memo_on else None
                spec = local_spec_memo.get(m_key) if m_key is not None else None
                if spec is None:
                    spec = cls._to_cashflow_spec(inst, pos, base_dt)
                    if m_key is not None:
                        local_spec_memo[m_key] = spec
                times_chunks.append(spec.times)
                cf_chunks.append(spec.cashflows)
                rate_chunks.append(spec.rates)
                offsets.append(offsets[-1] + len(spec.times))
                bases.append(spec.day_count_basis)
                comps.append(spec.compounding)
                freqs.append(spec.freq)
                df_trs.append(spec.df_trunc)
                fl_trs.append(spec.flow_trunc)
                fl_is_trs.append(spec.flow_is_trunc)
                pv_trs.append(spec.pv_trunc)
                post_scales.append(spec.post_scale)
                fin_trs.append(spec.final_trunc)
                qtys.append(float(pos.get("quantity", 1.0)))
                tk = str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{idx}")))
                tickers.append(tk)
                classes.append(str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow")))
                curve_keys.append(str(pos.get("curve_key", "default")))
                has_cred = bool(
                    isinstance(inst, (Debenture, OffshoreBond))
                    or pos.get("credit_key") is not None
                    or pos.get("has_credit_spread", False)
                )
                is_credit.append(1 if has_cred else 0)
                credit_keys.append(pos.get("credit_key", pos.get("issuer", tk if has_cred else None)))

        return CompiledFixedIncomePortfolio(
            offsets=np.asarray(offsets, dtype=np.int32),
            times=np.concatenate(times_chunks) if times_chunks else np.empty(0, dtype=np.float64),
            cashflows=np.concatenate(cf_chunks) if cf_chunks else np.empty(0, dtype=np.float64),
            rates=np.concatenate(rate_chunks) if rate_chunks else np.empty(0, dtype=np.float64),
            day_count_bases=np.asarray(bases, dtype=np.float64),
            compoundings=np.asarray(comps, dtype=np.int32),
            freqs=np.asarray(freqs, dtype=np.int32),
            df_truncs=np.asarray(df_trs, dtype=np.int32),
            flow_truncs=np.asarray(fl_trs, dtype=np.int32),
            flow_is_truncs=np.asarray(fl_is_trs, dtype=np.int32),
            pv_truncs=np.asarray(pv_trs, dtype=np.int32),
            quantities=np.asarray(qtys, dtype=np.float64),
            tickers=tickers,
            classes=classes,
            post_scales=np.asarray(post_scales, dtype=np.float64),
            final_truncs=np.asarray(fin_trs, dtype=np.int32),
            curve_keys=curve_keys,
            credit_keys=credit_keys,
            is_credit=np.asarray(is_credit, dtype=np.int32),
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        base_date: Union[datetime.date, str],
        curves: Optional[Union[Curve, float, Dict[str, Union[float, Curve]]]] = None,
        calendar_name: str = "B3",
    ) -> CompiledFixedIncomePortfolio:
        """
        Compila uma carteira tabular de renda fixa (títulos bullet ou agendas com múltiplas linhas
        por ativo) diretamente em buffers CSR/SoA sem instanciar objetos Python de títulos.
        """
        if df is None or df.empty:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            return CompiledFixedIncomePortfolio(
                np.zeros(1, dtype=np.int32), empty_f, empty_f, empty_f, empty_f,
                empty_i, empty_i, empty_i, empty_i, empty_i, empty_i, empty_f, [], [], [],
            )

        base_dt = _to_date(base_date)
        work_df = df.reset_index(drop=True)
        id_col = next((c for c in ("asset_id", "ticker", "id") if c in work_df.columns), None)
        cf_col = next((c for c in ("cashflow", "fluxo", "fluxo_nominal", "amount") if c in work_df.columns), None)
        dc_col = work_df["day_count"] if "day_count" in work_df.columns else None

        if cf_col is not None and id_col is not None:
            codes, uniques = pd.factorize(work_df[id_col], sort=False)
            if not np.all(codes[:-1] <= codes[1:]):
                order = np.argsort(codes, kind="mergesort")
                work_df = work_df.iloc[order].reset_index(drop=True)
                codes = codes[order]
                dc_col = work_df["day_count"] if "day_count" in work_df.columns else None
            times_all = compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            cfs_all = pd.to_numeric(work_df[cf_col], errors="raise").to_numpy(dtype=np.float64)
            starts = np.flatnonzero(np.concatenate(([True], codes[1:] != codes[:-1])))
            offsets = np.append(starts, len(work_df)).astype(np.int32)
            head_df = work_df.iloc[starts].reset_index(drop=True)
            tickers = [str(u) for u in uniques]
        else:
            times_all = compute_tabular_times(work_df, base_dt, calendar_name, dc_col)
            face_col = next((c for c in ("face_value", "nominal", "valor_nominal") if c in work_df.columns), None)
            src_col = cf_col if cf_col is not None else face_col
            cfs_all = pd.to_numeric(work_df[src_col], errors="raise").to_numpy(dtype=np.float64) if src_col else np.full(len(work_df), 1000.0, dtype=np.float64)
            offsets = np.arange(0, len(work_df) + 1, dtype=np.int32)
            head_df = work_df
            tickers = head_df[id_col].astype(str).tolist() if id_col else [f"ROW_{i}" for i in range(len(head_df))]

        n_bonds = len(head_df)
        classes = head_df["classe"].astype(str).tolist() if "classe" in head_df.columns else ["TabularBond"] * n_bonds
        qtys = pd.to_numeric(head_df["quantity"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64) if "quantity" in head_df.columns else np.ones(n_bonds, dtype=np.float64)
        curve_keys = head_df["curve_key"].astype(str).tolist() if "curve_key" in head_df.columns else ["default"] * n_bonds

        def_basis = 360.0 if calendar_name.upper() in ("ACTUAL", "US") else 252.0
        bases = np.array([resolve_day_count_basis(v) for v in head_df["day_count"]], dtype=np.float64) if "day_count" in head_df.columns else np.full(n_bonds, def_basis, dtype=np.float64)
        comps = np.array([int(coerce_compounding(v)) for v in head_df["compounding"]], dtype=np.int32) if "compounding" in head_df.columns else np.full(n_bonds, int(Compounding.EXPONENTIAL_B3), dtype=np.int32)
        freqs = pd.to_numeric(head_df["freq"], errors="coerce").fillna(1).to_numpy(dtype=np.int32) if "freq" in head_df.columns else np.ones(n_bonds, dtype=np.int32)

        is_b3 = (np.abs(bases - 252.0) < 1e-9) & (comps == int(Compounding.EXPONENTIAL_B3))
        tr_mask = head_df["truncate"].astype(bool).to_numpy() if "truncate" in head_df.columns else is_b3
        df_trs = np.where(tr_mask, 14, -1).astype(np.int32)
        fl_trs = np.full(n_bonds, -1, dtype=np.int32) if cf_col is None else np.where(tr_mask, 8, -1).astype(np.int32)
        pv_trs = np.where(tr_mask, 6, -1).astype(np.int32)

        rates_all = _resolve_tabular_rates(work_df, times_all, offsets, curve_keys, curves)
        return CompiledFixedIncomePortfolio(
            offsets=offsets,
            times=times_all,
            cashflows=cfs_all,
            rates=rates_all,
            day_count_bases=bases,
            compoundings=comps,
            freqs=freqs,
            df_truncs=df_trs,
            flow_truncs=fl_trs,
            flow_is_truncs=np.ones(n_bonds, dtype=np.int32),
            pv_truncs=pv_trs,
            quantities=qtys,
            tickers=tickers,
            classes=classes,
            curve_keys=curve_keys,
        )

    @classmethod
    def compile(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        crr_steps: int = 200,
        use_cache: Optional[bool] = None,
    ) -> CompiledPortfolio:
        """
        Compila uma carteira multi-asset heterogênea em um `CompiledPortfolio` com buffers
        CSR/SoA contíguos, despachando adaptadores nativos, registradores e tipos do usuário.
        """
        base_dt = _to_date(base_date)
        with cache_context(enabled=use_cache):
            fi_positions, fi_indices = [], []
            di1_items, sofr_items, swaption_items, capfloor_items, cds_items, callable_items = [], [], [], [], [], []
            bsm_items, b76_items, exotic_items, ust_fut_items, duck_items = [], [], [], [], []
            batch_groups: Dict[Callable[..., pd.DataFrame], List[Tuple[int, Dict[str, Any]]]] = {}
            tickers_all, classes_all, qtys_all = [], [], []

            for ix, pos in enumerate(positions):
                inst = pos.get("instrument")
                qty_raw = (
                    float(pos.get("quantity", 1.0)) * float(inst.multiplier)
                    if hasattr(inst, "multiplier") and hasattr(inst, "option_type")
                    else float(pos.get("contracts", pos.get("quantity", 1.0)))
                )
                tickers_all.append(str(pos.get("ticker", getattr(inst, "ticker", f"ASSET_{ix}" if inst is None else inst.__class__.__name__))))
                classes_all.append(str(pos.get("classe", inst.__class__.__name__ if inst is not None else "Cashflow")))
                qtys_all.append(qty_raw)

                if callable(pos.get("pricer")):
                    duck_items.append((ix, pos))
                    continue

                if inst is not None:
                    batch_fn = cls._lookup_mro(cls._batch_pricers, type(inst))
                    if batch_fn is not None:
                        batch_groups.setdefault(batch_fn, []).append((ix, pos))
                        continue

                if isinstance(inst, CallableBond):
                    callable_items.append((ix, pos))
                elif cls._supports_csr(inst, pos):
                    fi_indices.append(ix)
                    fi_positions.append(pos)
                elif isinstance(inst, CDS):
                    cds_items.append((ix, pos))
                elif isinstance(inst, DI1Future):
                    di1_items.append((ix, pos))
                elif isinstance(inst, SOFRFuture):
                    sofr_items.append((ix, pos))
                elif isinstance(inst, USTreasuryFuture):
                    ust_fut_items.append((ix, pos))
                elif isinstance(inst, Swaption):
                    swaption_items.append((ix, pos))
                elif isinstance(inst, CapFloor):
                    capfloor_items.append((ix, pos))
                elif isinstance(inst, FXOption):
                    bsm_items.append((ix, pos))
                elif isinstance(inst, EquityOption):
                    has_divs = bool(inst.discrete_dividends or inst.prop_dividends or pos.get("discrete_dividends") or pos.get("prop_dividends"))
                    (exotic_items if has_divs else bsm_items).append((ix, pos))
                elif isinstance(inst, (IDIOption, DI1Option)):
                    b76_items.append((ix, pos))
                elif hasattr(inst, "option_type"):
                    exotic_items.append((ix, pos))
                else:
                    duck_items.append((ix, pos))

            bsm_soa, b76_soa = compile_vanilla_options_soa(bsm_items, b76_items, base_dt, crr_steps=crr_steps)
            return CompiledPortfolio(
                base_date=base_dt,
                n_positions=len(positions),
                tickers=tickers_all,
                classes=classes_all,
                quantities=np.asarray(qtys_all, dtype=np.float64),
                fixed_income=cls.compile_fixed_income(fi_positions, base_dt, use_cache=use_cache) if fi_positions else None,
                fi_indices=np.asarray(fi_indices, dtype=np.int32) if fi_indices else None,
                di1_soa=compile_di1_soa(di1_items, base_dt) if di1_items else None,
                sofr_soa=compile_sofr_soa(sofr_items, base_dt) if sofr_items else None,
                swaption_soa=compile_swaptions_soa(swaption_items, base_dt) if swaption_items else None,
                capfloor_soa=compile_capfloors_soa(capfloor_items, base_dt) if capfloor_items else None,
                bsm_soa=bsm_soa,
                b76_soa=b76_soa,
                cds_soa=compile_cds_soa(cds_items, base_dt) if cds_items else None,
                callable_soa=compile_callable_bonds_soa(callable_items, base_dt) if callable_items else None,
                options_items=exotic_items,
                ust_futures_items=ust_fut_items,
                custom_batches=list(batch_groups.items()),
                duck_items=duck_items,
            )

    @classmethod
    def price_mixed(
        cls,
        positions: Sequence[Dict[str, Any]],
        base_date: Union[datetime.date, str],
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """
        Compila e precifica uma carteira multi-asset (renda fixa onshore/offshore, crédito privado,
        CDS/CDX, futuros DI1/SOFR/UST, opções, swaptions, caps/floors e ativos customizados) via Cython (`nogil`).
        """
        return cls.compile(positions, base_date).price(rate_shift=rate_shift, shock=shock)
