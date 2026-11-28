import datetime
import math
import time

import numpy as np
import pandas as pd
import pytest

from bz_pricing import (
    CDS,
    CDX,
    LTN,
    NTNF,
    FlatCurve,
    MarketShock,
    PortfolioPricer,
    ScenarioSet,
    SimpleCurve,
    SOFRFuture,
    TIPS,
    USTreasuryNoteBond,
    bootstrap_ois_curve,
    bootstrap_treasury_curve,
)
from bz_pricing.core.calendars import get_calendar
from bz_pricing.core.curves import BloombergConvenienceYieldCurve
from bz_pricing.core.interpolators import LogLinearDiscountInterpolator
from bz_pricing.core.options_core import black76_price_greeks, bsm_price_greeks
from bz_pricing.instruments.credit import Debenture, HazardRateCurve
from bz_pricing.instruments.derivatives import DI1Future
from bz_pricing.instruments.offshore_bonds import OffshoreBond
from bz_pricing.instruments.options import CapFloor, EquityOption, FXOption, Swaption
from bz_pricing.volatility import (
    BloombergMixtureSurface,
    DividendCurveBBG,
    KalmanDividendFilter,
    LognormalMixtureSlice,
    deamericanize_and_infer_forward_bbg,
    filter_option_quotes_bbg,
    filter_surface_quotes_bbg,
)
from bz_pricing.volatility.surface import SVISlice, VolatilitySurface


def _quantlib_isda_reference(ql, base_dt: datetime.date, mat_dt: datetime.date, coupon: float, hazard: float, r_rate: float, recovery: float, notional: float, buy_prot: bool = True):
    ql_today = ql.Date(base_dt.day, base_dt.month, base_dt.year)
    ql.Settings.instance().evaluationDate = ql_today
    ql_mat = ql.Date(mat_dt.day, mat_dt.month, mat_dt.year)
    cal = ql.WeekendsOnly()
    dc_fee = ql.Actual360()
    dc_curve = ql.Actual365Fixed()
    disc_ts = ql.YieldTermStructureHandle(ql.FlatForward(ql_today, r_rate, dc_curve))
    prev_imm = CDS(
        "TMP", mat_dt, running_coupon=coupon
    ).schedule(base_dt).iloc[0]["start_date"]
    ql_start = ql.Date(prev_imm.day, prev_imm.month, prev_imm.year)
    sched = ql.MakeSchedule(
        ql_start, ql_mat, ql.Period(ql.Quarterly), ql.Quarterly,
        cal, ql.Following, ql.Unadjusted, ql.DateGeneration.CDS2015,
    )
    hz_ts = ql.DefaultProbabilityTermStructureHandle(
        ql.FlatHazardRate(ql_today, ql.QuoteHandle(ql.SimpleQuote(hazard)), dc_curve)
    )
    side = ql.Protection.Buyer if buy_prot else ql.Protection.Seller
    ql_cds = ql.CreditDefaultSwap(
        side, notional, 0.0, coupon, sched, ql.Following, dc_fee,
        True, True, ql_today + 1, ql.Date(), ql.FaceValueClaim(), ql.Actual360(True),
    )
    eng = ql.IsdaCdsEngine(
        hz_ts, recovery, disc_ts, True,
        ql.IsdaCdsEngine.Taylor, ql.IsdaCdsEngine.HalfDayBias, ql.IsdaCdsEngine.Piecewise,
    )
    ql_cds.setPricingEngine(eng)
    return {
        "clean_npv": float(ql_cds.NPV()),
        "default_leg": float(ql_cds.defaultLegNPV()),
        "coupon_leg_dirty": float(abs(ql_cds.couponLegNPV())),
        "accrued": float(ql_cds.accrualRebateNPV()),
        "fair_spread": float(ql_cds.fairSpread()),
    }


def test_cds_golden_quantlib_isda_and_bootstrap():
    ql = pytest.importorskip("QuantLib")
    base_dt = datetime.date(2024, 6, 15)
    # 1. Contratos padrão IMM 5Y IG (100 bps) e HY (500 bps) contra QuantLib IsdaCdsEngine
    for coupon, hazard, label in [(0.01, 0.02, "IG_5Y"), (0.05, 0.125, "HY_5Y")]:
        cds = CDS.from_tenor(label, base_dt, tenor_years=5.0, running_coupon=coupon, notional=10_000_000.0)
        hz = HazardRateCurve([365], [hazard], recovery_rate=0.40, day_count="ACT/365")
        rm = cds.risk_metrics(base_dt, 0.045, hz)
        ref = _quantlib_isda_reference(ql, base_dt, cds.maturity_date, coupon, hazard, 0.045, 0.40, 10_000_000.0)

        assert abs(rm["protection_leg_pv"] - ref["default_leg"]) / ref["default_leg"] < 1e-4
        assert abs(rm["accrued_premium"] - ref["accrued"]) / max(1.0, ref["accrued"]) < 1e-6
        assert abs(rm["clean_npv"] - ref["clean_npv"]) / 10_000_000.0 < 1e-4
        assert abs(rm["par_spread"] - ref["fair_spread"]) / ref["fair_spread"] < 5e-4  # < 0.05% relativo (< 0.3 bp em HY)

        # Seller deve possuir exatamente sinal oposto no MtM e no CS01
        cds_sell = CDS.from_tenor(label + "_SELL", base_dt, tenor_years=5.0, running_coupon=coupon, notional=10_000_000.0, side="SELL_PROTECTION")
        rm_sell = cds_sell.risk_metrics(base_dt, 0.045, hz)
        assert abs(rm_sell["clean_npv"] + rm["clean_npv"]) < 1e-8
        assert abs(rm_sell["cs01"] + rm["cs01"]) < 1e-8

        # CS01 contra diferença finita de +1 bp no QuantLib ISDA
        fair_base = ref["fair_spread"]
        cds_par = CDS.from_tenor(label, base_dt, tenor_years=5.0, running_coupon=coupon, notional=10_000_000.0)
        cs01_bz = cds_par.cs01(base_dt, 0.045, fair_base)
        upf_up = cds_par.upfront_from_spread(base_dt, 0.045, fair_base + 1e-4)
        upf_dn = cds_par.upfront_from_spread(base_dt, 0.045, fair_base)
        assert abs(cs01_bz - (upf_up["clean_npv"] - upf_dn["clean_npv"])) < 1e-6
        assert cs01_bz > 0.0

        # Conversão bidirecional upfront <-> spread
        sp_back = cds.spread_from_upfront(base_dt, 0.045, rm["upfront_pct"], clean=True)
        assert abs(sp_back - rm["par_spread"]) < 1e-8

    # 2. Bootstrap ISDA piecewise-flat contra QuantLib PiecewiseFlatHazardRate + reprecificação exata dos pilares
    tenors = [1.0, 3.0, 5.0, 7.0, 10.0]
    quotes = [0.0080, 0.0110, 0.0150, 0.0175, 0.0195]
    hz_boot = HazardRateCurve.from_cds_quotes(
        base_dt, tenors, quotes, discount_curve=0.045, recovery_rate=0.40, running_coupon=0.01
    )

    ql_today = ql.Date(base_dt.day, base_dt.month, base_dt.year)
    ql.Settings.instance().evaluationDate = ql_today
    cal_ql = ql.WeekendsOnly()
    disc_ql = ql.YieldTermStructureHandle(ql.FlatForward(ql_today, 0.045, ql.Actual365Fixed()))
    helpers = [
        ql.SpreadCdsHelper(
            sp, ql.Period(int(yr), ql.Years), 0, cal_ql, ql.Quarterly, ql.Following,
            ql.DateGeneration.CDS2015, ql.Actual360(), 0.40, disc_ql,
            True, True, ql.Date(), ql.Actual360(True), True, ql.CreditDefaultSwap.ISDA,
        )
        for yr, sp in zip(tenors, quotes)
    ]
    ql_hz = ql.PiecewiseFlatHazardRate(ql_today, helpers, ql.Actual365Fixed())
    ql_nodes_h = [h for _, h in ql_hz.nodes()[1:]]
    for lam_bz, lam_ql in zip(hz_boot.lambda_nodes, ql_nodes_h):
        assert abs(lam_bz - lam_ql) / max(1e-6, lam_ql) < 5e-3

    # Cada pilar reprecificado com a curva bootstrapped deve apresentar clean MtM ~ 0 e par spread idêntico à cotação
    cds_5y = CDS.from_tenor("IG5", base_dt, tenor_years=5.0, running_coupon=0.01)
    for yr, q_sp in zip(tenors, quotes):
        p_cds = CDS.from_tenor(f"P_{int(yr)}Y", base_dt, tenor_years=yr, running_coupon=0.01)
        assert abs(p_cds.par_spread(base_dt, 0.045, hz_boot) - q_sp) < 1e-8

    # 3. Bucketed CS01 deve somar aproximadamente ao CS01 paralelo
    df_bcs01 = cds_5y.bucketed_cs01(base_dt, 0.045, tenors, quotes)
    sum_bucket = float(df_bcs01["cs01"].sum())
    par_cs01 = cds_5y.cs01(base_dt, 0.045, hz_boot)
    assert abs(sum_bucket - par_cs01) / abs(par_cs01) < 1e-2

    # 4. Grade de choques de spread e JTD
    df_sh = cds_5y.shock_spread(base_dt, 0.045, hz_boot, [-50.0, 0.0, 100.0, 300.0])
    assert df_sh.loc[0, "pnl"] < 0.0
    assert abs(df_sh.loc[1, "pnl"]) < 1e-8
    assert df_sh.loc[3, "pnl"] > df_sh.loc[2, "pnl"] > 0.0
    rm_5y = cds_5y.risk_metrics(base_dt, 0.045, hz_boot)
    assert abs(rm_5y["jtd"] - (10_000_000.0 * 0.60 - rm_5y["clean_npv"])) < 1e-6


def test_cdx_index_factor_defaults_and_intrinsic_basis():
    base_dt = datetime.date(2025, 3, 25)
    cdx = CDX.from_tenor(
        "CDX.NA.IG.S44",
        base_dt,
        tenor_years=5.0,
        running_coupon=0.01,
        notional=20_000_000.0,
        series=44,
        n_constituents=50,
    )
    assert abs(cdx.index_factor - 1.0) < 1e-12
    pv_full = cdx.price(base_dt, 0.04, 0.0080)

    # Um evento de crédito reduz index_factor para 49/50 e liquida (1 - rec_auction) * notional / 50
    settle_cash, cdx_v2 = cdx.apply_default(count=1, auction_recovery=0.35)
    assert cdx_v2.version == 2
    assert abs(cdx_v2.index_factor - (49.0 / 50.0)) < 1e-12
    assert abs(settle_cash - (20_000_000.0 / 50.0) * 0.65) < 1e-8
    pv_after = cdx_v2.price(base_dt, 0.04, 0.0080)
    assert abs(pv_after - pv_full * (49.0 / 50.0)) < 1e-6

    # Avaliação intrínseca e index basis
    uniform_spreads = np.full(50, 0.0080)
    basis_zero = cdx.index_basis(base_dt, 0.04, index_spread=0.0080, constituent_spreads=uniform_spreads)
    assert abs(basis_zero["basis_bps"]) < 1e-6
    assert abs(basis_zero["basis_pv"]) < 1e-4

    skew_spreads = np.linspace(0.0050, 0.0130, 50)
    basis_wide = cdx.index_basis(base_dt, 0.04, index_spread=0.0095, constituent_spreads=skew_spreads)
    assert abs(basis_wide["basis_bps"] - (95.0 - basis_wide["intrinsic_spread"] * 1e4)) < 1e-6


def test_portfolio_multifactor_shock_parity_and_var_full_repricing():
    base_dt = datetime.date(2026, 3, 18)
    cal_b3 = get_calendar("B3")
    crv_pre = SimpleCurve(
        np.array([21.0, 252.0, 504.0, 1260.0], dtype=np.float64),
        np.array([0.130, 0.128, 0.124, 0.120], dtype=np.float64),
        LogLinearDiscountInterpolator(),
    )
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")

    ltn = LTN("2028-01-03")
    ntnf = NTNF("2029-01-02")
    deb = Debenture.from_schedule(
        "DEBT1", issue_date="2025-01-15", maturity_date="2028-01-17",
        indexador="IPCA", coupon_rate=0.065, vna_proj=0.04, allow_download=False,
    )
    bond_off = OffshoreBond("2030-05-15", coupon_rate=0.055, freq=2, day_count="30/360")
    di1 = DI1Future("DI1F28", "2028-01-03")
    sofr = SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15")
    eq_eu = EquityOption("PETR4_CE", "2026-09-18", 40.0, "CALL", exercise="EUROPEAN")
    eq_am = EquityOption("VALE3_PA", "2026-09-18", 62.0, "PUT", exercise="AMERICAN")
    fx_opt = FXOption("USD_C", "2026-09-18", 5.20, "CALL")
    swp = Swaption("SWP_29", "2027-03-18", swap_maturity_date="2029-03-18", strike_rate=0.125, option_type="PAYER", notional=1_000_000.0)
    cap = CapFloor("CAP_28", ["2026-06-18", "2027-06-18"], ["2027-06-18", "2028-06-18"], strike_rate=0.125, option_type="CAP", notional=1_000_000.0)
    cds_b = CDS.from_tenor("BRAZ_5Y", base_dt, tenor_years=5.0, running_coupon=0.01, notional=5_000_000.0, side="BUY_PROTECTION")
    cdx_s = CDX.from_tenor("CDX_HY", base_dt, tenor_years=5.0, running_coupon=0.05, notional=3_000_000.0, side="SELL_PROTECTION", series=43, n_constituents=100, defaulted_count=2)

    positions = [
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": crv_pre, "quantity": 50.0, "curve_key": "PRE"},
        {"ticker": "NTNF_29", "instrument": ntnf, "discount_rate": crv_pre, "quantity": 30.0, "curve_key": "PRE"},
        {"ticker": "DEB_IPCA", "instrument": deb, "discount_rate": 0.075, "vna": 1080.0, "quantity": 40.0, "curve_key": "IPCA", "credit_key": "EMISSOR_A"},
        {"ticker": "CORP_US", "instrument": bond_off, "discount_rate": 0.060, "quantity": 200.0, "curve_key": "USD", "credit_key": "EMISSOR_B"},
        {"ticker": "DI1F28", "instrument": di1, "rate_or_curve": crv_pre, "contracts": -10.0, "curve_key": "PRE"},
        {"ticker": "SR3Z27", "instrument": sofr, "sofr_curve": crv_usd, "contracts": 4.0, "sigma_n": 0.0085, "curve_key": "USD"},
        {"ticker": "PETR4_CE", "instrument": eq_eu, "spot": 42.0, "pre_rate_or_curve": crv_pre, "vol": 0.32, "quantity": 1000.0, "curve_key": "PRE", "spot_key": "PETR4", "vol_key": "PETR4"},
        {"ticker": "VALE3_PA", "instrument": eq_am, "spot": 60.0, "pre_rate_or_curve": crv_pre, "vol": 0.28, "quantity": 500.0, "curve_key": "PRE", "spot_key": "VALE3", "vol_key": "VALE3"},
        {"ticker": "USD_C", "instrument": fx_opt, "spot_ptax": 5.10, "pre_rate_or_curve": crv_pre, "cupom_limpo_or_curve": 0.04, "vol": 0.14, "quantity": 50_000.0, "curve_key": "PRE", "spot_key": "USDBRL", "vol_key": "USDBRL"},
        {"ticker": "SWP_29", "instrument": swp, "pre_rate_or_curve": crv_pre, "vol": 0.012, "model": "bachelier", "quantity": 1.0, "curve_key": "PRE", "vol_key": "SWP_VOL"},
        {"ticker": "CAP_28", "instrument": cap, "pre_rate_or_curve": crv_pre, "vol": 0.011, "model": "bachelier", "quantity": 1.0, "curve_key": "PRE", "vol_key": "CAP_VOL"},
        {"ticker": "BRAZ_5Y", "instrument": cds_b, "discount_curve": crv_usd, "spread": 0.0165, "quantity": 1.0, "curve_key": "USD", "credit_key": "BRAZ"},
        {"ticker": "CDX_HY", "instrument": cdx_s, "discount_curve": crv_usd, "spread": 0.0380, "quantity": 1.0, "curve_key": "USD", "credit_key": "HY_IDX"},
    ]

    compiled = PortfolioPricer.compile(positions, base_dt, crr_steps=200)
    df_base = compiled.price()
    assert list(df_base.columns) == ["ticker", "classe", "quantity", "pu", "pv_total", "dv01_total"]
    assert abs(df_base.loc[11, "pv_total"] - cds_b.price(base_dt, crv_usd, 0.0165)) < 1e-6
    assert abs(df_base.loc[12, "pv_total"] - cdx_s.price(base_dt, crv_usd, 0.0380)) < 1e-6

    # Choque multi-fator simultâneo vs reprecificação escalar manual de cada ativo
    shock = MarketShock(
        name="STRESS_TEST",
        rate_shift=0.0050,
        curve_shifts={"PRE": 0.0100, "USD": 0.0050, "IPCA": 0.0075},
        spread_shift=0.0020,
        spread_shifts={"BRAZ": 0.0040, "EMISSOR_A": 0.0030},
        equity_shock=-0.12,
        fx_shock=0.08,
        spot_shocks={"VALE3": -0.05},
        vol_shift=0.02,
        vol_shifts={"PETR4": 0.04, "SWP_VOL": -0.018},
        recovery_shift=-0.05,
    )
    df_sh = compiled.price_with_shock(shock)
    crv_pre_sh = SimpleCurve(
        np.array([21.0, 252.0, 504.0, 1260.0], dtype=np.float64),
        np.array([0.140, 0.138, 0.134, 0.130], dtype=np.float64),
        LogLinearDiscountInterpolator(),
    )
    crv_usd_sh = FlatCurve(0.050, day_count="ACT/365", compounding="continuous")

    assert abs(df_sh.loc[0, "shocked_pu"] - ltn.present_value(base_dt, crv_pre_sh)) < 1e-6
    assert abs(df_sh.loc[1, "shocked_pu"] - ntnf.present_value(base_dt, crv_pre_sh)) < 1e-6
    assert abs(df_sh.loc[2, "shocked_pu"] - deb.present_value(base_dt, 0.075 + 0.0075 + 0.0020 + 0.0030, vna=1080.0)) < 1e-5
    assert abs(df_sh.loc[3, "shocked_pu"] - bond_off.dirty_price(base_dt, 0.060 + 0.0050 + 0.0020)) < 1e-6
    assert abs(df_sh.loc[6, "shocked_pu"] - eq_eu.price(base_dt, 42.0 * 0.88, crv_pre_sh, vol=0.38)) < 1e-4
    assert abs(df_sh.loc[7, "shocked_pu"] - eq_am.price(base_dt, 60.0 * 0.95, crv_pre_sh, vol=0.30, crr_steps=200)) < 1e-4
    assert abs(df_sh.loc[8, "shocked_pu"] - fx_opt.price(base_dt, 5.10 * 1.08, crv_pre_sh, 0.04, vol=0.16)) < 1e-4
    assert abs(df_sh.loc[11, "shocked_pu"] - cds_b.price(base_dt, crv_usd, 0.0165, spread_shock=0.0060, rate_shock=0.0050, recovery_shock=-0.05)) < 1e-5
    assert abs(df_sh.loc[12, "shocked_pu"] - cdx_s.price(base_dt, crv_usd, 0.0380, spread_shock=0.0020, rate_shock=0.0050, recovery_shock=-0.05)) < 1e-5

    # VaR Full Repricing com 1.000 cenários Monte Carlo correlacionados + benchmark
    factor_cols = [
        "rate_shift:PRE", "rate_shift:USD", "rate_shift:IPCA",
        "spread_shift", "equity_shock", "fx_shock", "vol_shift",
    ]
    vols_f = np.array([0.0040, 0.0020, 0.0030, 0.0015, 0.025, 0.018, 0.015], dtype=np.float64)
    cov = np.outer(vols_f, vols_f) * 0.35 + np.diag(vols_f ** 2) * 0.65
    scen_mc = ScenarioSet.from_parametric_mc(factor_cols, cov, n_scenarios=1000, seed=123)

    t0 = time.perf_counter()
    var_res = compiled.var_full_repricing(scen_mc, confidence_levels=(0.95, 0.99))
    elapsed_var = time.perf_counter() - t0

    assert var_res["var"][0.95] <= var_res["var"][0.99] + 1e-9
    assert var_res["var"][0.99] <= var_res["cvar"][0.99] + 1e-9
    assert elapsed_var < 2.0, f"VaR 1000 cenários demorou {elapsed_var:.4f}s"

    # Decomposição exata de Component CVaR somando ao CVaR da carteira
    for alpha in (0.95, 0.99):
        comp_df = var_res["component_cvar"][alpha]
        assert abs(float(comp_df["cvar_contribution"].sum()) - var_res["cvar"][alpha]) < 1e-7

    # Homogeneidade de grau 1 ao dobrar as quantidades
    positions_2x = [dict(p, quantity=p["quantity"] * 2.0) if "quantity" in p else dict(p, contracts=p["contracts"] * 2.0) for p in positions]
    var_2x = PortfolioPricer.compile(positions_2x, base_dt, crr_steps=200).var_full_repricing(scen_mc, confidence_levels=(0.95, 0.99))
    assert abs(var_2x["var"][0.99] - 2.0 * var_res["var"][0.99]) < 1e-5
    assert abs(var_2x["cvar"][0.99] - 2.0 * var_res["cvar"][0.99]) < 1e-5

    # Cenários históricos EWMA (decay_lambda) e validação de portfólio sem risco direcional (VaR ~ 0)
    hist_df = pd.DataFrame({
        "rate_shift:USD": [0.001, -0.001, 0.002, -0.002],
        "spread_shift": [0.0005, -0.0005, 0.001, -0.001],
    })
    scen_hist = ScenarioSet.from_historical_returns(hist_df, decay_lambda=0.94)
    hedged_port = PortfolioPricer.compile([
        {"ticker": "C1", "instrument": cds_b, "discount_curve": crv_usd, "spread": 0.015, "quantity": 1.0, "curve_key": "USD"},
        {"ticker": "C2", "instrument": cds_b, "discount_curve": crv_usd, "spread": 0.015, "quantity": -1.0, "curve_key": "USD"},
    ], base_dt)
    var_hedged = hedged_port.var_full_repricing(scen_hist, confidence_levels=(0.95,))
    assert abs(var_hedged["var"][0.95]) < 1e-9

    # Choque não-paralelo (twist) de curva na renda fixa
    fi_only = PortfolioPricer.compile_fixed_income([
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": crv_pre, "quantity": 10.0, "curve_key": "PRE"},
        {"ticker": "NTNF_29", "instrument": ntnf, "discount_rate": crv_pre, "quantity": 10.0, "curve_key": "PRE"},
    ], base_dt)
    df_twist = fi_only.price_with_shock(
        MarketShock(curve_shifts={"PRE": ([252.0, 756.0], [-0.005, 0.010])})
    )
    assert float(df_twist["pv_total"].sum()) != float(fi_only.price()["pv_total"].sum())


def test_bloomberg_paper_audit_fixes():
    # 1. filter_option_quotes_bbg: bid/ask puro sem coluna mid + colunas Strike/Type + 3-sigma bilateral
    df_ba = pd.DataFrame([
        {"Strike": 90.0, "Type": "call", "bid": 13.99, "ask": 14.01, "exch": "CBOE", "volume": 500},
        {"Strike": 95.0, "Type": "call", "bid": 10.99, "ask": 11.01, "exch": "CBOE", "volume": 500},
        {"Strike": 100.0, "Type": "call", "bid": 12.99, "ask": 13.01, "exch": "CBOE", "volume": 500},  # quebra monotonicidade
        {"Strike": 105.0, "Type": "call", "bid": 4.99, "ask": 5.01, "exch": "CBOE", "volume": 500},
        {"Strike": 95.0, "Type": "call", "bid": 10.80, "ask": 10.90, "exch": "ARCA", "volume": 10},
    ])
    flt = filter_option_quotes_bbg(df_ba, spot=100.0, maturity_years=0.5, exchange_col="exch", liquidity_col="volume")
    assert set(flt["exch"].unique()) == {"CBOE"}
    assert 100.0 not in flt["Strike"].values

    # 2. KalmanDividendFilter com passo de 5 minutos atinge piso 0.03 e acelera para 0.5 em violação bid/ask
    kf = KalmanDividendFilter(alpha_over_sigma=1.0, dt_minutes=5.0)
    kf.update(2.50, d_bid=2.40, d_ask=2.60)
    gains = []
    for _ in range(50):
        res = kf.update(2.51, d_bid=2.40, d_ask=2.60)
        gains.append(res["gain"])
    assert abs(gains[-1] - 0.03) < 1e-12
    viol = kf.update(2.80, d_bid=2.65, d_ask=2.95)
    assert viol["violation"] is True and abs(viol["gain"] - 0.5) < 1e-12

    # apply_ex_dividend com capitalização e descarte com elapsed_days == 7.0
    kf.apply_ex_dividend(1.0, r_cont=0.05, maturity_years=1.0)
    assert kf.state < 2.80 - math.exp(0.05) + 0.25
    reset_res = kf.update(2.20, elapsed_days=7.0)
    assert abs(reset_res["gain"] - 1.0) < 1e-12

    # 3. Extrapolação de dividendos para janela [0.5, 1.2] sem par com separação >= 1 ano usa y_end sem viés sazonal
    y_ext = DividendCurveBBG.extrapolate_long_forward_yield([0.5, 1.2], [99.0, 97.5], spot=100.0, r_cont=0.05, t_eval=2.5)
    y_12 = math.log((100.0 * math.exp(0.05 * 1.2)) / 97.5) / 1.2
    assert abs(y_ext - y_12) < 1e-12

    # 4. Corte de 10 anos em fit_seasonality para histórico sem previsão
    dc = DividendCurveBBG(is_index=False)
    hist_dts = [f"{yr}-06-15" for yr in range(2005, 2025)]
    hist_amts = [1.0 if yr < 2015 else 2.0 for yr in range(2005, 2025)]
    wts = dc.fit_seasonality(historical_dates=hist_dts, historical_amounts=hist_amts, max_history_years=10.0)
    assert abs(wts[5] - 1.0) < 1e-12

    # 5. Deslocamento paralelo exato em _short_term_extrap_slice mesmo quando Q > 0 e k < 0.9 * F
    p_def = np.array([0.45 * 0.95, 0.55 * 0.95])
    xi_def = LognormalMixtureSlice._reconstruct_xis(p_def, np.array([math.log(1.12)]))
    sl_1 = LognormalMixtureSlice(p_def, xi_def, np.array([0.35 * math.sqrt(0.25), 0.20 * math.sqrt(0.25)]), forward=100.0, T=0.25)
    sl_2 = LognormalMixtureSlice(p_def, xi_def, np.array([0.42 * math.sqrt(0.50), 0.24 * math.sqrt(0.50)]), forward=101.0, T=0.50)
    surf_no_anc = BloombergMixtureSurface({63: sl_1, 126: sl_2})
    surf_anc = BloombergMixtureSurface({63: sl_1, 126: sl_2}, short_atm_anchor={15: 0.30})
    atm_diff = surf_anc.get_vol(15, 100.0, forward=100.0) - surf_no_anc.get_vol(15, 100.0, forward=100.0)
    wing_diff = surf_anc.get_vol(15, 80.0, forward=100.0) - surf_no_anc.get_vol(15, 80.0, forward=100.0)
    assert abs(atm_diff - wing_diff) < 1e-2  # deslocamento paralelo preservado mesmo com Q > 0 na asa esquerda

    # 6. Estágio 3 de longo prazo zera default para convergir suavemente ao limite lognormal se alvo for muito baixo
    surf_low = BloombergMixtureSurface({63: sl_1, 126: sl_2}, heston_params=(0.04, 0.04, 1.0), reference_atm_points={0.5: 0.22, 5.0: 0.08})
    v_low = surf_low.get_vol(1260, 101.0, forward=101.0)
    assert math.isfinite(v_low) and 0.05 < v_low < 0.20

    # 7. De-americanização europeia com chute inicial distante (> 2 strikes) e seleção de âncora ATM mais próxima
    ks_eu = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0], dtype=np.float64)
    fwd_eu, r_eu, t_eu = 102.0, 0.06, 0.5
    c_eu = np.array([black76_price_greeks(fwd_eu, k, r_eu, t_eu, 0.24, True)[0] for k in ks_eu])
    p_eu = np.array([black76_price_greeks(fwd_eu, k, r_eu, t_eu, 0.24, False)[0] for k in ks_eu])
    res_far = deamericanize_and_infer_forward_bbg(
        ks_eu, c_eu, p_eu, spot=100.0, r_cont=r_eu, T=t_eu, exercise="EUROPEAN", initial_forward=80.0
    )
    assert abs(res_far["forward"] - fwd_eu) < 1e-6

    ref_surf = VolatilitySurface.from_svi_slices({
        63: SVISlice(0.02, 0.04, -0.30, 0.0, 0.12, 0.25),
        189: SVISlice(0.03, 0.04, -0.30, 0.0, 0.14, 0.75),
        252: SVISlice(0.035, 0.04, -0.30, 0.0, 0.15, 1.0),
    })
    ks_a1 = np.array([85.0, 92.0, 100.0, 108.0, 115.0], dtype=np.float64)
    ks_mid_no_atm = np.array([70.0, 78.0, 122.0, 130.0], dtype=np.float64)
    # Âncora distante (du=63) com +0.01 vs âncora próxima (du=252) com +0.06 -> du=189 deve herdar +0.06
    p_63 = [black76_price_greeks(100.0, k, 0.05, 0.25, ref_surf.get_vol(63, strike=k, forward=100.0) + 0.01, k >= 100.0)[0] for k in ks_a1]
    p_189 = [black76_price_greeks(102.0, k, 0.05, 0.75, ref_surf.get_vol(189, strike=k, forward=102.0) + 0.06, k >= 102.0)[0] for k in ks_mid_no_atm]
    p_252 = [black76_price_greeks(103.0, k, 0.05, 1.0, ref_surf.get_vol(252, strike=k, forward=103.0) + 0.06, k >= 103.0)[0] for k in ks_a1]
    surf_nearest = BloombergMixtureSurface.fit(
        {
            63: {"strikes": ks_a1, "market_prices": p_63, "option_types": ["PUT", "PUT", "CALL", "CALL", "CALL"], "forward": 100.0, "r_cont": 0.05},
            189: {"strikes": ks_mid_no_atm, "market_prices": p_189, "option_types": ["PUT", "PUT", "CALL", "CALL"], "forward": 102.0, "r_cont": 0.05},
            252: {"strikes": ks_a1, "market_prices": p_252, "option_types": ["PUT", "PUT", "PUT", "CALL", "CALL"], "forward": 103.0, "r_cont": 0.05},
        },
        reference_surface=ref_surf,
    )
    v_189_atm = surf_nearest.get_vol(189, 102.0, forward=102.0)
    v_ref_189 = ref_surf.get_vol(189, strike=102.0, forward=102.0)
    assert abs((v_189_atm - v_ref_189) - 0.06) < 0.015


def test_ust_treasury_yield_convention_and_icma_bootstrap():
    # 1. Convencao 31 CFR Part 356 ('treasury') vs 'street' em TIPS / Treasury Notes mid-coupon
    dated_dt = datetime.date(2026, 7, 15)
    iss_dt = datetime.date(2026, 9, 30)
    mat_dt = datetime.date(2036, 7, 15)
    tips_tsy = TIPS(mat_dt, coupon_rate=0.02375, issue_cpi=333.96974, issue_date=dated_dt, yield_convention="treasury")
    tips_st = TIPS(mat_dt, coupon_rate=0.02375, issue_cpi=333.96974, issue_date=dated_dt, yield_convention="street")

    m_tsy = tips_tsy.risk_metrics(iss_dt, 0.02653, index_ratio=0.99985)
    m_st = tips_st.risk_metrics(iss_dt, 0.02653, index_ratio=0.99985)
    assert abs(m_tsy["real_clean_price"] - 97.612785) < 1e-5
    assert abs(m_tsy["adjusted_clean_price"] - 97.598143) < 1e-5
    assert m_tsy["real_clean_price"] < m_st["real_clean_price"]

    # Round-trip de YTM e consistencia analitica de DV01/Convexidade na convencao treasury
    ytm_rt = tips_tsy.real_ytm_from_clean_price(iss_dt, m_tsy["real_clean_price"])
    assert abs(ytm_rt - 0.02653) < 1e-11
    assert abs(tips_tsy.present_value(iss_dt, 0.02653) - m_tsy["real_dirty_price"]) < 1e-10

    eps = 1e-5
    p_up = tips_tsy.dirty_price(iss_dt, 0.02653 + eps)
    p_dn = tips_tsy.dirty_price(iss_dt, 0.02653 - eps)
    fd_mod_dur = -(p_up - p_dn) / (2.0 * eps * m_tsy["real_dirty_price"])
    fd_conv = (p_up - 2.0 * m_tsy["real_dirty_price"] + p_dn) / ((eps ** 2) * m_tsy["real_dirty_price"])
    assert abs(m_tsy["real_modified_duration"] - fd_mod_dur) < 1e-6
    assert abs(m_tsy["real_convexity"] - fd_conv) < 1e-4

    # 2. bootstrap_treasury_curve com datas calendario reais reprimenta par ICMA sem residuo de ano bissexto
    ref_dt = datetime.date(2026, 11, 24)
    pillars_dt = [
        ref_dt + datetime.timedelta(days=30),
        ref_dt + datetime.timedelta(days=91),
        ref_dt + datetime.timedelta(days=182),
        datetime.date(2027, 11, 24),
        datetime.date(2028, 11, 24),
        datetime.date(2031, 11, 24),
        datetime.date(2036, 11, 24),
        datetime.date(2056, 11, 24),
    ]
    pars = [0.0421, 0.0436, 0.0446, 0.0459, 0.0463, 0.0469, 0.0491, 0.0530]
    crv_icma = bootstrap_treasury_curve(pillars_dt, pars, coupon_freq=2, day_count_basis=365.0, method="monotone_convex", base_date=ref_dt)
    for m_dt, y_p in zip(pillars_dt[4:], pars[4:]):
        bnd_p = USTreasuryNoteBond(m_dt, coupon_rate=y_p, issue_date=ref_dt, face_value=100.0)
        assert abs(bnd_p.present_value(ref_dt, crv_icma) - 100.0) < 1e-8


def test_sofr_front_stub_fixings_and_portfolio_twist_propagation():
    # 1. Acumulacao de fixings SOFR em contrato em curso (SR3 e SR1) + bootstrap_ois_curve
    base_dt = datetime.date(2026, 11, 23)
    fut_sr3 = SOFRFuture("SR3U26", "2026-09-16", "2026-12-16", contract_type="SR3")
    fixings = {datetime.date(2026, 9, 16) + datetime.timedelta(days=k): 3.90 for k in range(69)}
    acc_sr3 = fut_sr3.accrued_factor_from_fixings(base_dt, fixings, rate_is_percent=True)
    expected_acc = (1.0 + 0.0390 / 360.0) ** 68
    assert abs(acc_sr3 - expected_acc) < 1e-11

    fut_sr1 = SOFRFuture("SR1X26", "2026-11-01", "2026-11-30", contract_type="SR1")
    acc_sr1 = fut_sr1.accrued_factor_from_fixings(base_dt, fixings, rate_is_percent=True)
    assert abs(acc_sr1 - math.exp(0.0390 * (22.0 / 360.0))) < 1e-12

    mkt_px_u26 = 96.0625
    mkt_px_z26 = 95.7150
    ois_crv = bootstrap_ois_curve(
        pillars_dc=[1.0],
        par_rates=[0.0390],
        convention="ACT/360",
        futures_pillars=[
            (float((fut_sr3.start_date - base_dt).days), float((fut_sr3.end_date - base_dt).days), mkt_px_u26, acc_sr3),
            (float((datetime.date(2026, 12, 16) - base_dt).days), float((datetime.date(2027, 3, 17) - base_dt).days), mkt_px_z26, 1.0),
        ],
        convexity_sigma=0.0085,
        convexity_mean_reversion=0.03,
    )
    fair_u26 = fut_sr3.fair_price(base_dt, ois_crv, accrued_factor=acc_sr3, sigma_n=0.0085, mean_reversion=0.03)
    assert abs(fair_u26 - mkt_px_u26) < 1e-9

    # 2. Propagacao de twist nao paralelo em PortfolioPricer para DI1, SOFR, Opcoes, Swaption, CapFloor e CDS
    cal = get_calendar("B3")
    crv_pre = FlatCurve(0.140)
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")
    mat_di = "2028-01-03"
    du_di = float(cal.bizdays(base_dt, datetime.date(2028, 1, 3)))
    di1 = DI1Future("DI1F28", mat_di)
    ltn = LTN(mat_di)
    eq = EquityOption("BOVA_C", "2027-06-18", 160.0, "CALL")
    swp = Swaption("SWP_29", "2027-11-23", swap_maturity_date="2029-11-23", strike_rate=0.140, option_type="PAYER", notional=1_000_000.0)
    cap = CapFloor("CAP_28", ["2027-03-01", "2027-09-01"], ["2027-09-01", "2028-03-01"], strike_rate=0.140, option_type="CAP", notional=1_000_000.0)
    cds = CDS.from_tenor("BR_5Y", base_dt, 5.0, running_coupon=0.01, notional=1_000_000.0)

    port = PortfolioPricer.compile([
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": crv_pre, "quantity": 1.0, "curve_key": "PRE"},
        {"ticker": "DI1F28", "instrument": di1, "rate_or_curve": crv_pre, "contracts": 1.0, "curve_key": "PRE"},
        {"ticker": "BOVA_C", "instrument": eq, "spot": 160.0, "pre_rate_or_curve": crv_pre, "vol": 0.25, "quantity": 100.0, "curve_key": "PRE"},
        {"ticker": "SWP_29", "instrument": swp, "pre_rate_or_curve": crv_pre, "vol": 0.18, "model": "black76", "quantity": 1.0, "curve_key": "PRE"},
        {"ticker": "CAP_28", "instrument": cap, "pre_rate_or_curve": crv_pre, "vol": 0.18, "model": "black76", "quantity": 1.0, "curve_key": "PRE"},
        {"ticker": "BR_5Y", "instrument": cds, "discount_curve": crv_usd, "spread": 0.0228, "quantity": 1.0, "curve_key": "USD"},
    ], base_dt)

    twist = MarketShock(curve_shifts={
        "PRE": ([252.0, 504.0, 1260.0], [-0.0050, 0.0050, 0.0150]),
        "USD": ([365.0, 1825.0], [-0.0020, 0.0080]),
    })
    df_tw = port.price_with_shock(twist)
    assert abs(float(df_tw.loc[1, "pnl"])) > 100.0
    # DI1 (1 contrato = 100 LTNs no PU*100) deve acompanhar exatamente 100x o P&L unitario da LTN no mesmo vencimento
    assert abs(float(df_tw.loc[1, "pnl"]) - 100.0 * float(df_tw.loc[0, "pnl"])) < 1e-2
    for row_idx in (2, 3, 4, 5):
        assert abs(float(df_tw.loc[row_idx, "pnl"])) > 1e-6
