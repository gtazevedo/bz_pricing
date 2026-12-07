"""
bz-pricing
Biblioteca (Cython/Python) para precificação Onshore (B3/ANBIMA) e Offshore.
"""

from importlib import import_module
import logging
from typing import TYPE_CHECKING, Dict, Tuple

__version__ = "0.1.0"

logging.getLogger("bz_pricing").addHandler(logging.NullHandler())

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Dados e calendário / curvas
    "B3Scraper": ("bz_pricing.data.scrapers", "B3Scraper"),
    "B3DataLoader": ("bz_pricing.data.loaders", "B3DataLoader"),
    "CMEClient": ("bz_pricing.data.cme", "CMEClient"),
    "B3CurveBuilder": ("bz_pricing.curves.builder", "B3CurveBuilder"),
    "DataUnavailableError": ("bz_pricing.curves.exceptions", "DataUnavailableError"),
    "CurveManager": ("bz_pricing.curves.manager", "CurveManager"),
    "CacheConfig": ("bz_pricing.core.cache", "CacheConfig"),
    "set_cache_config": ("bz_pricing.core.cache", "set_cache_config"),
    "get_cache_config": ("bz_pricing.core.cache", "get_cache_config"),
    "get_cache_stats": ("bz_pricing.core.cache", "get_cache_stats"),
    "clear_caches": ("bz_pricing.core.cache", "clear_caches"),
    "cache_context": ("bz_pricing.core.cache", "cache_context"),
    "bootstrap_ois_curve": ("bz_pricing.curves.offshore", "bootstrap_ois_curve"),
    "bootstrap_treasury_curve": ("bz_pricing.curves.offshore", "bootstrap_treasury_curve"),
    "SimpleCurve": ("bz_pricing.core.curves", "SimpleCurve"),
    "FlatCurve": ("bz_pricing.core.curves", "FlatCurve"),
    "NelsonSiegelCurve": ("bz_pricing.core.curves", "NelsonSiegelCurve"),
    "SvenssonCurve": ("bz_pricing.core.curves", "SvenssonCurve"),
    "MonotoneConvexInterpolator": ("bz_pricing.core.interpolators", "MonotoneConvexInterpolator"),
    "LogLinearDiscountInterpolator": ("bz_pricing.core.interpolators", "LogLinearDiscountInterpolator"),
    "LogCubicDiscountInterpolator": ("bz_pricing.core.interpolators", "LogCubicDiscountInterpolator"),
    # Renda fixa onshore e crédito
    "TituloPublico": ("bz_pricing.instruments.tpf", "TituloPublico"),
    "LTN": ("bz_pricing.instruments.tpf", "LTN"),
    "NTNF": ("bz_pricing.instruments.tpf", "NTNF"),
    "LFT": ("bz_pricing.instruments.tpf", "LFT"),
    "NTNB": ("bz_pricing.instruments.tpf", "NTNB"),
    "NTNBPrincipal": ("bz_pricing.instruments.tpf", "NTNBPrincipal"),
    "NTNC": ("bz_pricing.instruments.tpf", "NTNC"),
    "HazardRateCurve": ("bz_pricing.instruments.credit", "HazardRateCurve"),
    "Debenture": ("bz_pricing.instruments.credit", "Debenture"),
    "CRI": ("bz_pricing.instruments.credit", "CRI"),
    "CRA": ("bz_pricing.instruments.credit", "CRA"),
    "FIDC": ("bz_pricing.instruments.credit", "FIDC"),
    "LetraFinanceira": ("bz_pricing.instruments.credit", "LetraFinanceira"),
    # Renda fixa e crédito offshore
    "USTreasuryBill": ("bz_pricing.instruments.offshore_bonds", "USTreasuryBill"),
    "USTreasuryNoteBond": ("bz_pricing.instruments.offshore_bonds", "USTreasuryNoteBond"),
    "TIPS": ("bz_pricing.instruments.offshore_bonds", "TIPS"),
    "OffshoreBond": ("bz_pricing.instruments.offshore_bonds", "OffshoreBond"),
    "CallableBond": ("bz_pricing.instruments.callable_bonds", "CallableBond"),
    "PutableBond": ("bz_pricing.instruments.callable_bonds", "PutableBond"),
    "CallablePutableBond": ("bz_pricing.instruments.callable_bonds", "CallablePutableBond"),
    "CDS": ("bz_pricing.instruments.cds", "CDS"),
    "CDX": ("bz_pricing.instruments.cds", "CDX"),
    # Derivativos lineares e futuros
    "DI1Future": ("bz_pricing.instruments.derivatives", "DI1Future"),
    "DDIFuture": ("bz_pricing.instruments.derivatives", "DDIFuture"),
    "DAPFuture": ("bz_pricing.instruments.derivatives", "DAPFuture"),
    "DOLFuture": ("bz_pricing.instruments.derivatives", "DOLFuture"),
    "INDFuture": ("bz_pricing.instruments.derivatives", "INDFuture"),
    "SwapDIxPRE": ("bz_pricing.instruments.derivatives", "SwapDIxPRE"),
    "SwapDIxIPCA": ("bz_pricing.instruments.derivatives", "SwapDIxIPCA"),
    "NDFContract": ("bz_pricing.instruments.derivatives", "NDFContract"),
    "OISSwap": ("bz_pricing.instruments.derivatives", "OISSwap"),
    "SOFRFuture": ("bz_pricing.instruments.derivatives", "SOFRFuture"),
    "USTreasuryFuture": ("bz_pricing.instruments.derivatives", "USTreasuryFuture"),
    "CrossCurrencySwap": ("bz_pricing.instruments.derivatives", "CrossCurrencySwap"),
    # Opções e superfícies de volatilidade
    "EquityOption": ("bz_pricing.instruments.options", "EquityOption"),
    "FXOption": ("bz_pricing.instruments.options", "FXOption"),
    "IDIOption": ("bz_pricing.instruments.options", "IDIOption"),
    "DI1Option": ("bz_pricing.instruments.options", "DI1Option"),
    "CorradoSuOption": ("bz_pricing.instruments.options", "CorradoSuOption"),
    "Swaption": ("bz_pricing.instruments.options", "Swaption"),
    "CapFloor": ("bz_pricing.instruments.options", "CapFloor"),
    "BarrierOption": ("bz_pricing.instruments.options", "BarrierOption"),
    "AsianOption": ("bz_pricing.instruments.options", "AsianOption"),
    "SVISlice": ("bz_pricing.volatility.surface", "SVISlice"),
    "SABRSlice": ("bz_pricing.volatility.surface", "SABRSlice"),
    "VolatilitySurface": ("bz_pricing.volatility.surface", "VolatilitySurface"),
    "ExpQuadraticWing": ("bz_pricing.volatility.chimera", "ExpQuadraticWing"),
    "ChimeraSlice": ("bz_pricing.volatility.chimera", "ChimeraSlice"),
    "ChimeraSurface": ("bz_pricing.volatility.chimera", "ChimeraSurface"),
    "ShiftedSABRSlice": ("bz_pricing.volatility.sofr_surface", "ShiftedSABRSlice"),
    "SOFRCapletVolSurface": ("bz_pricing.volatility.sofr_surface", "SOFRCapletVolSurface"),
    "SOFRSwaptionVolCube": ("bz_pricing.volatility.sofr_surface", "SOFRSwaptionVolCube"),
    "BloombergMixtureSurface": ("bz_pricing.volatility.bloomberg_surface", "BloombergMixtureSurface"),
    "LognormalMixtureSlice": ("bz_pricing.volatility.bloomberg_surface", "LognormalMixtureSlice"),
    "DividendCurveBBG": ("bz_pricing.volatility.bloomberg_surface", "DividendCurveBBG"),
    "KalmanDividendFilter": ("bz_pricing.volatility.bloomberg_surface", "KalmanDividendFilter"),
    # Portfólio, estresse e VaR
    "CashflowSpec": ("bz_pricing.instruments.portfolio", "CashflowSpec"),
    "CompiledFixedIncomePortfolio": ("bz_pricing.instruments.portfolio", "CompiledFixedIncomePortfolio"),
    "CompiledPortfolio": ("bz_pricing.instruments.portfolio", "CompiledPortfolio"),
    "PortfolioPricer": ("bz_pricing.instruments.portfolio", "PortfolioPricer"),
    "MarketShock": ("bz_pricing.instruments.scenarios", "MarketShock"),
    "ScenarioSet": ("bz_pricing.instruments.scenarios", "ScenarioSet"),
    "compute_var_metrics": ("bz_pricing.instruments.scenarios", "compute_var_metrics"),
    "denoise_covariance": ("bz_pricing.instruments.scenarios", "denoise_covariance"),
    "find_max_eval": ("bz_pricing.instruments.scenarios", "find_max_eval"),
    # Motor VNA
    "VNAEngine": ("bz_pricing.core.vna_engine", "VNAEngine"),
    "calculate_vna_from_vne": ("bz_pricing.core.vna_engine", "calculate_vna_from_vne"),
    "calculate_ntnb_vna": ("bz_pricing.core.vna_engine", "calculate_ntnb_vna"),
    "calculate_lft_vna": ("bz_pricing.core.vna_engine", "calculate_lft_vna"),
    "calculate_ntnc_vna": ("bz_pricing.core.vna_engine", "calculate_ntnc_vna"),
    # Execução paralela e particionamento (AFML Cap. 20)
    "lin_parts": ("bz_pricing.core.parallel", "lin_parts"),
    "nested_parts": ("bz_pricing.core.parallel", "nested_parts"),
    "mp_pandas_obj": ("bz_pricing.core.parallel", "mp_pandas_obj"),
    "process_jobs": ("bz_pricing.core.parallel", "process_jobs"),
    "process_jobs_redux": ("bz_pricing.core.parallel", "process_jobs_redux"),
    "spawn_seed_sequences": ("bz_pricing.core.parallel", "spawn_seed_sequences"),
}

if TYPE_CHECKING:
    from bz_pricing.core.cache import (
        CacheConfig,
        cache_context,
        clear_caches,
        get_cache_config,
        get_cache_stats,
        set_cache_config,
    )
    from bz_pricing.core.curves import FlatCurve, NelsonSiegelCurve, SimpleCurve, SvenssonCurve
    from bz_pricing.core.interpolators import (
        LogCubicDiscountInterpolator,
        LogLinearDiscountInterpolator,
        MonotoneConvexInterpolator,
    )
    from bz_pricing.core.parallel import (
        lin_parts,
        mp_pandas_obj,
        nested_parts,
        process_jobs,
        process_jobs_redux,
        spawn_seed_sequences,
    )
    from bz_pricing.core.vna_engine import (
        VNAEngine,
        calculate_lft_vna,
        calculate_ntnb_vna,
        calculate_ntnc_vna,
        calculate_vna_from_vne,
    )
    from bz_pricing.curves.builder import B3CurveBuilder
    from bz_pricing.curves.exceptions import DataUnavailableError
    from bz_pricing.curves.manager import CurveManager
    from bz_pricing.curves.offshore import bootstrap_ois_curve, bootstrap_treasury_curve
    from bz_pricing.data.cme import CMEClient
    from bz_pricing.data.loaders import B3DataLoader
    from bz_pricing.data.scrapers import B3Scraper
    from bz_pricing.instruments.callable_bonds import CallableBond, CallablePutableBond, PutableBond
    from bz_pricing.instruments.cds import CDS, CDX
    from bz_pricing.instruments.credit import CRA, CRI, Debenture, FIDC, HazardRateCurve, LetraFinanceira
    from bz_pricing.instruments.derivatives import (
        CrossCurrencySwap,
        DAPFuture,
        DDIFuture,
        DI1Future,
        DOLFuture,
        INDFuture,
        NDFContract,
        OISSwap,
        SOFRFuture,
        SwapDIxIPCA,
        SwapDIxPRE,
        USTreasuryFuture,
    )
    from bz_pricing.instruments.offshore_bonds import TIPS, OffshoreBond, USTreasuryBill, USTreasuryNoteBond
    from bz_pricing.instruments.options import (
        AsianOption,
        BarrierOption,
        CapFloor,
        CorradoSuOption,
        DI1Option,
        EquityOption,
        FXOption,
        IDIOption,
        Swaption,
    )
    from bz_pricing.instruments.portfolio import (
        CashflowSpec,
        CompiledFixedIncomePortfolio,
        CompiledPortfolio,
        PortfolioPricer,
    )
    from bz_pricing.instruments.scenarios import (
        MarketShock,
        ScenarioSet,
        compute_var_metrics,
        denoise_covariance,
        find_max_eval,
    )
    from bz_pricing.volatility.bloomberg_surface import (
        BloombergMixtureSurface,
        DividendCurveBBG,
        KalmanDividendFilter,
        LognormalMixtureSlice,
    )
    from bz_pricing.volatility.chimera import ChimeraSlice, ChimeraSurface, ExpQuadraticWing
    from bz_pricing.volatility.sofr_surface import SOFRCapletVolSurface, SOFRSwaptionVolCube, ShiftedSABRSlice
    from bz_pricing.volatility.surface import SABRSlice, SVISlice, VolatilitySurface


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_path, attr = _EXPORTS[name]
        val = getattr(import_module(mod_path), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = list(_EXPORTS.keys())
