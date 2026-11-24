"""
bz-pricing
Biblioteca (Cython/Python) para precificação Onshore (B3/ANBIMA) e Offshore.
"""

__version__ = "0.0.1"

# Exportando as principais ferramentas do pacote
from bz_pricing.data.scrapers import B3Scraper
from bz_pricing.data.loaders import B3DataLoader
from bz_pricing.data.cme import CMEClient
from bz_pricing.curves.builder import B3CurveBuilder
from bz_pricing.curves.exceptions import DataUnavailableError
from bz_pricing.curves.manager import CurveManager
from bz_pricing.curves.offshore import bootstrap_ois_curve, bootstrap_treasury_curve
from bz_pricing.core.curves import SimpleCurve, FlatCurve, NelsonSiegelCurve, SvenssonCurve
from bz_pricing.core.interpolators import (
    MonotoneConvexInterpolator,
    LogLinearDiscountInterpolator,
    LogCubicDiscountInterpolator,
)
from bz_pricing.instruments.tpf import LTN, NTNF, LFT, NTNB, NTNBPrincipal, NTNC
from bz_pricing.instruments.offshore_bonds import (
    OffshoreBond,
    TIPS,
    USTreasuryBill,
    USTreasuryNoteBond,
)
from bz_pricing.instruments.derivatives import (
    OISSwap,
    SOFRFuture,
    USTreasuryFuture,
    CrossCurrencySwap,
)
from bz_pricing.instruments.portfolio import (
    CashflowSpec,
    CompiledFixedIncomePortfolio,
    CompiledPortfolio,
    PortfolioPricer,
)
from bz_pricing.volatility.sofr_surface import (
    SOFRCapletVolSurface,
    SOFRSwaptionVolCube,
    ShiftedSABRSlice,
)
from bz_pricing.core.vna_engine import (
    VNAEngine,
    calculate_vna_from_vne,
    calculate_ntnb_vna,
    calculate_lft_vna,
    calculate_ntnc_vna,
)

__all__ = [
    "B3Scraper",
    "B3DataLoader",
    "CMEClient",
    "B3CurveBuilder",
    "CurveManager",
    "DataUnavailableError",
    "bootstrap_ois_curve",
    "bootstrap_treasury_curve",
    "SimpleCurve",
    "FlatCurve",
    "NelsonSiegelCurve",
    "SvenssonCurve",
    "MonotoneConvexInterpolator",
    "LogLinearDiscountInterpolator",
    "LogCubicDiscountInterpolator",
    "LTN",
    "NTNF",
    "LFT",
    "NTNB",
    "NTNBPrincipal",
    "NTNC",
    "USTreasuryBill",
    "USTreasuryNoteBond",
    "TIPS",
    "OffshoreBond",
    "OISSwap",
    "SOFRFuture",
    "USTreasuryFuture",
    "CrossCurrencySwap",
    "CashflowSpec",
    "CompiledFixedIncomePortfolio",
    "CompiledPortfolio",
    "PortfolioPricer",
    "ShiftedSABRSlice",
    "SOFRCapletVolSurface",
    "SOFRSwaptionVolCube",
    "VNAEngine",
    "calculate_vna_from_vne",
    "calculate_ntnb_vna",
    "calculate_lft_vna",
    "calculate_ntnc_vna",
]
