import datetime
import math
import time

import numpy as np
import pytest

from bz_pricing.core.curves import (
    BloombergConvenienceYieldCurve,
    ComplexCurve,
    FlatCurve,
    InflationCurve,
    NelsonSiegelCurve,
    SimpleCurve,
    SpreadCurve,
    SvenssonCurve,
)
from bz_pricing.core.interpolators import (
    Exponential252Interpolator,
    FlatForward252Interpolator,
    FlatForward252LinearInterpolator,
    FlatForward252LogInterpolator,
    Interpolation360Interpolator,
    Linear360Interpolator,
    LogCubicDiscountInterpolator,
    LogLinearDiscountInterpolator,
    MonotoneConvexInterpolator,
    PriceInterpolator,
)
from bz_pricing.data.cme import CMEClient
from bz_pricing.instruments.callable_bonds import CallableBond, PutableBond
from bz_pricing.instruments.cds import CDS, CDX
from bz_pricing.instruments.credit import Debenture
from bz_pricing.instruments.derivatives import DI1Future, OISSwap, SOFRFuture, USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import OffshoreBond, TIPS, USTreasuryBill, USTreasuryNoteBond
from bz_pricing.instruments.options import CapFloor, EquityOption, FXOption, Swaption
from bz_pricing.instruments.portfolio import PortfolioPricer
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet
from bz_pricing.instruments.tpf import LFT, LTN, NTNB, NTNF
from bz_pricing.volatility.bloomberg_surface import (
    BloombergMixtureSurface,
    DividendCurveBBG,
    LognormalMixtureSlice,
)
from bz_pricing.volatility.sofr_surface import ShiftedSABRSlice, SOFRCapletVolSurface, SOFRSwaptionVolCube
from bz_pricing.volatility.surface import SABRSlice, SVISlice, VolatilitySurface


def test_golden_interpolators_batch_nogil_parity_and_values():
    t_nodes = np.array([21.0, 63.0, 126.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.1325, 0.1310, 0.1290, 0.1260, 0.1225, 0.1185], dtype=np.float64)
    dc_nodes = np.round(t_nodes * 365.0 / 252.0)

    q_sorted = np.linspace(1.0, 1500.0, 500, dtype=np.float64)
    q_unsorted = q_sorted.copy()
    rng = np.random.default_rng(2026)
    rng.shuffle(q_unsorted)

    curves_to_check = [
        ("FlatForward252", SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(1, 1)), False),
        ("FlatForward252Log", SimpleCurve(t_nodes, y_nodes, FlatForward252LogInterpolator(0, 0)), False),
        ("Exponential252", SimpleCurve(t_nodes, y_nodes, Exponential252Interpolator(0, 1)), False),
        ("Price", SimpleCurve(t_nodes, 100.0 + y_nodes * 10.0, PriceInterpolator(1, 1)), False),
        ("Linear360", SimpleCurve(t_nodes, y_nodes, Linear360Interpolator(0, 0), t_sec_nodes=dc_nodes), True),
        ("FlatForward252Linear", SimpleCurve(t_nodes, y_nodes, FlatForward252LinearInterpolator(0, 0), t_sec_nodes=dc_nodes), True),
        ("Interpolation360", SimpleCurve(t_nodes, y_nodes, Interpolation360Interpolator(0, 0), t_sec_nodes=dc_nodes), True),
        ("LogLinear", SimpleCurve(t_nodes, y_nodes, LogLinearDiscountInterpolator(0, 1, 365.0, "continuous")), False),
        ("LogCubic", SimpleCurve(t_nodes, y_nodes, LogCubicDiscountInterpolator(0, 1, 365.0, "continuous")), False),
        ("MonotoneConvex", SimpleCurve(t_nodes, y_nodes, MonotoneConvexInterpolator(0, 1, 365.0, "continuous")), False),
    ]

    for name, crv, needs_sec in curves_to_check:
        q_sec = np.round(q_sorted * 365.0 / 252.0) if needs_sec else None
        q_sec_u = np.round(q_unsorted * 365.0 / 252.0) if needs_sec else None

        batch_s = crv.get_rates(q_sorted, q_sec)
        scalar_s = np.array(
            [crv.get_rate(float(t), float(q_sec[i]) if q_sec is not None else 0.0) for i, t in enumerate(q_sorted)],
            dtype=np.float64,
        )
        assert np.allclose(batch_s, scalar_s, atol=1e-13, rtol=1e-13), f"Divergência sorted em {name}"

        batch_u = crv.get_rates(q_unsorted, q_sec_u)
        scalar_u = np.array(
            [crv.get_rate(float(t), float(q_sec_u[i]) if q_sec_u is not None else 0.0) for i, t in enumerate(q_unsorted)],
            dtype=np.float64,
        )
        assert np.allclose(batch_u, scalar_u, atol=1e-13, rtol=1e-13), f"Divergência unsorted em {name}"

        dfs_b = crv.discount_factors(q_sorted, q_sec)
        dfs_s = np.array(
            [crv.discount_factor(float(t), float(q_sec[i]) if q_sec is not None else 0.0) for i, t in enumerate(q_sorted)],
            dtype=np.float64,
        )
        assert np.allclose(dfs_b, dfs_s, atol=1e-13, rtol=1e-13), f"Divergência discount_factors em {name}"

    ns = NelsonSiegelCurve(0.115, 0.02, -0.01, 1.5)
    sv = SvenssonCurve(0.115, 0.02, -0.01, 0.008, 1.5, 4.0)
    inf = InflationCurve(SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator()), FlatCurve(0.06, day_count="BUS/252", compounding="exponential"))
    spr = SpreadCurve(SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator()), FlatCurve(0.10, day_count="BUS/252", compounding="exponential"))
    cpx = ComplexCurve(
        t_nodes, y_nodes,
        [FlatForward252Interpolator() for _ in range(len(t_nodes) - 1)],
    )
    for crv in (ns, sv, inf, spr, cpx):
        rb = crv.get_rates(q_sorted)
        rs = np.array([crv.get_rate(float(t)) for t in q_sorted], dtype=np.float64)
        assert np.allclose(rb, rs, atol=1e-13, rtol=1e-13)
        db = crv.discount_factors(q_sorted)
        ds = np.array([crv.discount_factor(float(t)) for t in q_sorted], dtype=np.float64)
        assert np.allclose(db, ds, atol=1e-13, rtol=1e-13)

    # Golden anchor check
    ff_crv = curves_to_check[0][1]
    assert abs(ff_crv.get_rate(189.0) - 0.12699911321273682) < 1e-11
    assert abs(curves_to_check[8][1].get_rate(189.0) - 0.1273334207148188) < 1e-9


def test_golden_instruments_deterministic_regression():
    base_dt = datetime.date(2026, 3, 18)
    crv_pre = FlatCurve(0.13, day_count="BUS/252", compounding="exponential")
    crv_real = FlatCurve(0.06, day_count="BUS/252", compounding="exponential")
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")

    ltn_pu = LTN("2028-01-03").present_value(base_dt, crv_pre)
    ntnf_pu = NTNF("2029-01-02").present_value(base_dt, crv_pre)
    ntnb_cot = NTNB("2030-08-15").cotacao(base_dt, crv_real)
    lft_pu = LFT("2029-03-01").present_value(base_dt, FlatCurve(0.001, day_count="BUS/252", compounding="exponential"), vna=16500.0)
    deb = Debenture.from_schedule(
        "GOLDEN_DEB", issue_date="2025-01-15", maturity_date="2028-01-17",
        indexador="IPCA", coupon_rate=0.065, vna_proj=0.04, allow_download=False,
    )
    deb_pu = deb.present_value(base_dt, 0.075, vna=1080.0)

    ust_tbill = USTreasuryBill("2026-09-17").price_per_100(base_dt, discount_rate=0.045)
    ust_note = USTreasuryNoteBond("2031-05-15", coupon_rate=0.0425).dirty_price(base_dt, ytm=0.044)
    tips_px = TIPS("2031-01-15", coupon_rate=0.0175, issue_cpi=260.0).adjusted_dirty_price(base_dt, 0.019, ref_cpi=291.2)
    off_corp = OffshoreBond("2030-05-15", coupon_rate=0.055).present_value(base_dt, 0.06)

    cb = CallableBond(
        maturity_date="2031-06-15", coupon_rate=0.06, issue_date="2026-06-15",
        call_schedule=[("2028-06-15", 100.0), ("2029-06-15", 100.0)],
        day_count="ACT/365", calendar_name="WeekendsOnly",
    )
    cb_px = cb.clean_price(base_dt, 0.05, mean_reversion=0.03, sigma=0.012, grid_steps=80)
    pb = PutableBond(
        maturity_date="2031-06-15", coupon_rate=0.05, issue_date="2026-06-15",
        put_schedule=[("2028-06-15", 100.0), ("2029-06-15", 100.0)],
        day_count="ACT/365", calendar_name="WeekendsOnly",
    )
    pb_px = pb.clean_price(base_dt, 0.055, mean_reversion=0.03, sigma=0.012, grid_steps=80)

    di1_pu = DI1Future("DI1F28", "2028-01-03").pu(base_dt, crv_pre)
    sr3_px = SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15").fair_price(base_dt, crv_usd, sigma_n=0.0085)
    ois_pv = OISSwap(1_000_000.0, "2026-03-20", "2029-03-20", fixed_rate=0.042, fixed_direction=-1).mtm(base_dt, crv_usd)
    cds_pv = CDS.from_tenor("GOLDEN_CDS", base_dt, tenor_years=5.0, running_coupon=0.01, notional=1_000_000.0).price(
        base_dt, crv_usd, 0.0165
    )
    cdx_pv = CDX.from_tenor("GOLDEN_CDX", base_dt, tenor_years=5.0, running_coupon=0.05, notional=1_000_000.0, side="SELL_PROTECTION").price(
        base_dt, crv_usd, 0.0400
    )
    eq_px = EquityOption("PETR4_CE", "2026-09-18", 40.0, "CALL").price(base_dt, 42.0, crv_pre, 0.30)
    fx_px = FXOption("USD_C", "2026-09-18", 5.20, "CALL").price(base_dt, 5.10, crv_pre, 0.04, 0.14)
    swp_px = Swaption("SWP", "2027-03-18", "2029-03-18", 0.045, "PAYER", notional=1_000_000.0).price(base_dt, crv_usd, vol=0.010, model="bachelier")
    cap_px = CapFloor("CAP", ["2026-06-18", "2026-09-18"], ["2026-09-18", "2026-12-18"], 0.045, "CAP", notional=1_000_000.0).price(base_dt, crv_usd, vol=0.009, model="bachelier")

    ust_bnd = USTreasuryNoteBond("2034-05-15", coupon_rate=0.045)
    ust_fut = USTreasuryFuture("ZNM6", "ZN", "2026-06-01", delivery_date="2026-06-30", basket=[{"bond": ust_bnd, "clean_price": 100.25}])
    ctd_row = ust_fut.basket_analysis(base_dt, futures_price=112.0, repo_rate=0.045).iloc[0]

    expected = {
        "ltn_pu": (ltn_pu, 804.317825),
        "ntnf_pu": (ntnf_pu, 957.469829),
        "ntnb_cot": (ntnb_cot, 100.7146),
        "lft_pu": (lft_pu, 16451.8365),
        "deb_pu": (deb_pu, 1073.881516),
        "ust_tbill": (ust_tbill, 97.7125),
        "ust_note": (ust_note, 100.753264),
        "tips_px": (tips_px, 111.563016),
        "off_corp": (off_corp, 100.054145),
        "di1_pu": (di1_pu, 80431.78),
        "sr3_px": (sr3_px, 95.522198),
    }
    for label, (val, ref) in expected.items():
        assert math.isclose(val, ref, rel_tol=1e-4, abs_tol=1e-3), f"{label}: obtido={val}, esperado={ref}"

    assert 96.0 < cb_px < 103.5 and cb_px < CallableBond(
        maturity_date="2031-06-15", coupon_rate=0.06, issue_date="2026-06-15",
        call_schedule=[], day_count="ACT/365", calendar_name="WeekendsOnly",
    ).clean_price(base_dt, 0.05, mean_reversion=0.03, sigma=0.012, grid_steps=80)
    assert pb_px > 96.0
    assert ois_pv > 0.0 and cds_pv > 0.0 and cdx_pv > 0.0
    assert eq_px > 2.0 and fx_px > 0.05 and swp_px > 0.0 and cap_px > 0.0
    assert np.isfinite(float(ctd_row["net_basis"]))


def test_esh_dividend_yield_kalman_and_bloomberg_fit():
    spec_es = CMEClient.get_contract_spec("ES")
    spec_esh = CMEClient.get_contract_spec("ESH")
    assert spec_es["multiplier"] == 50.0 and spec_esh["tick_size"] == 0.25

    # Extended trading hours spot using ESH futures move
    eth_spot = DividendCurveBBG.extended_trading_hours_spot(
        spot_ref=5800.0, fut_ets=5842.0, r_ets=0.045, fut_ref=5824.0, r_ref=0.045, maturity_years=0.25
    )
    assert math.isclose(eth_spot, 5800.0 * (5842.0 / 5824.0), rel_tol=1e-10)

    # ESH futures strip -> BloombergConvenienceYieldCurve & cumulative dividend yield
    s0 = 5800.0
    r_usd = 0.045
    q_true = 0.0155
    pre_crv = FlatCurve(r_usd, day_count="ACT/365", compounding="continuous")
    t_days = np.array([90.0, 180.0, 270.0, 365.0, 548.0, 730.0], dtype=np.float64)
    fut_px = s0 * np.exp((r_usd - q_true) * (t_days / 365.0))
    cy_crv = BloombergConvenienceYieldCurve(
        spot_price=s0, pre_curve=pre_crv, t_nodes=t_days, fwd_nodes=fut_px,
        is_index=True, day_count_basis=365.0, compounding="continuous",
    )
    cum_365 = cy_crv.cumulative_dividend_yield(365.0)
    cum_arr = cy_crv.cumulative_dividend_yields(t_days)
    assert math.isclose(cum_365, q_true * 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert np.allclose(cum_arr, q_true * (t_days / 365.0), atol=1e-6)

    # Intraday noisy ESH forward quotes -> Kalman comparison against unsmoothed implied yield
    rng = np.random.default_rng(77)
    tau_esh = 0.5
    true_y = np.full(80, q_true, dtype=np.float64)
    true_y[40:] = 0.0190
    noisy_y = true_y + rng.normal(0.0, 0.0028, size=80)
    noisy_y[40:] += 0.0002
    fwds_intraday = s0 * np.exp((r_usd - noisy_y) * tau_esh)
    d_bid = np.full(80, q_true - 0.0020)
    d_ask = np.full(80, q_true + 0.0020)

    cmp_res = DividendCurveBBG.compare_kalman_dividend_yield(
        implied_forwards=fwds_intraday,
        spot=s0,
        r_cont=r_usd,
        maturity_years=tau_esh,
        d_bid=d_bid,
        d_ask=d_ask,
        alpha_over_sigma=2.0,
        min_gain=0.05,
        violation_gain=0.5,
        dt_minutes=5.0,
        is_index=True,
    )
    assert cmp_res["noise_reduction_ratio"] < 0.70
    assert cmp_res["std_kalman"] < cmp_res["std_raw"]
    assert math.isclose(float(cmp_res["last_kalman_cum_yield"]), float(cmp_res["last_kalman_yield"]) * tau_esh, rel_tol=1e-12)
    assert np.any(cmp_res["violations"][40:])

    # Fit BloombergMixtureSurface on synthetic ESH option chain and audit arbitrage + anchoring
    slices_data = {}
    ref_vols = {}
    for du_k, f_k in ((63, float(fut_px[0])), (126, float(fut_px[1]))):
        t_k = du_k / 252.0
        true_sl = LognormalMixtureSlice(
            weights=[0.30, 0.45, 0.25],
            xis=[0.85, 1.00, 1.18],
            sigmas_total=[0.26 * math.sqrt(t_k), 0.16 * math.sqrt(t_k), 0.12 * math.sqrt(t_k)],
            forward=f_k, T=t_k,
        )
        ks_d = np.linspace(0.80 * f_k, 1.15 * f_k, 11)
        is_c = ks_d >= f_k
        px_d = true_sl.option_prices_vec(ks_d, is_calls=is_c, r_cont=0.0)
        ref_vols[du_k] = true_sl.implied_vol(ks_d, r_cont=0.0)
        slices_data[du_k] = {
            "forward": f_k,
            "strikes": ks_d,
            "market_prices": px_d,
            "option_types": ["CALL" if c else "PUT" for c in is_c],
            "r_cont": 0.0,
        }

    esh_surf = BloombergMixtureSurface.fit(slices_data, preset="index_n5")
    for du_k, info in slices_data.items():
        pred_iv = np.array([esh_surf.get_vol(du_k, float(k)) for k in info["strikes"]])
        rmse = float(np.sqrt(np.mean((pred_iv - ref_vols[du_k]) ** 2)))
        assert rmse < 0.008, f"Fit ESH RMSE alto em DU={du_k}: {rmse}"
    arb_res = esh_surf.check_no_arbitrage()
    assert arb_res["passed"]
    anc_res = esh_surf.check_anchoring()
    assert anc_res["passed"]


def test_vol_surface_arbitrage_wing_adjustment_and_anchoring():
    # 1. Pathological SVI slice violating Roger Lee slope (> 2) with exact ATM anchor
    bad_svi = SVISlice(a=0.02, b=1.6, rho=-0.65, m=0.05, sigma=0.05, T=0.5, vol_type="lognormal", atm_vol=0.22)
    a_anchor = (0.22 * 0.22) * 0.5 - 1.6 * (0.65 * 0.05 + math.sqrt(0.05**2 + 0.05**2))
    bad_svi.a = a_anchor
    assert bad_svi.b * (1.0 + abs(bad_svi.rho)) > 2.0

    surf_svi = VolatilitySurface.from_svi_slices({126: bad_svi}, slice_forwards={126: 100.0})
    rep = surf_svi.repair_arbitrage(forward_by_du=100.0, r_cont_by_du=0.05)
    assert rep["wings"]["passed"]
    assert rep["after"]["passed"]
    anc = surf_svi.check_anchoring(tol=1e-10)
    assert anc["passed"]

    # 2. SABR wing adjustment and anchoring check
    sabr_sl = SABRSlice.fit(
        100.0, [85.0, 95.0, 100.0, 105.0, 115.0], [0.28, 0.24, 0.22, 0.21, 0.225],
        T=1.0, beta=0.5, anchor_atm=True, atm_vol=0.22,
    )
    surf_sabr = VolatilitySurface.from_sabr_slices({252: sabr_sl}, slice_forwards={252: 100.0})
    rep_sabr = surf_sabr.repair_arbitrage(forward_by_du=100.0, r_cont_by_du=0.04)
    assert rep_sabr["wings"]["passed"]
    assert surf_sabr.check_anchoring(tol=1e-8)["passed"]

    # 3. Shifted-SABR SOFR caplet + swaption wing adjustment & anchoring check
    sh_sl = ShiftedSABRSlice.fit(
        0.042, np.array([0.032, 0.037, 0.042, 0.047, 0.052]),
        np.array([0.0110, 0.0096, 0.0088, 0.0092, 0.0102]),
        T=1.0, beta=0.0, shift=0.0, vol_type="normal", anchor_atm=True, atm_vol=0.0088,
    )
    cap_surf = SOFRCapletVolSurface({1.0: sh_sl})
    assert cap_surf.adjust_wings()["passed"]
    assert cap_surf.check_anchoring(tol=1e-8)["passed"]

    cube = SOFRSwaptionVolCube({(1.0, 2.0): sh_sl})
    assert cube.adjust_wings()["passed"]
    assert cube.check_anchoring(tol=1e-8)["passed"]


def test_nogil_curve_batch_speedup_and_full_repricing_reinterp_parity():
    t_nodes = np.array([21.0, 63.0, 126.0, 252.0, 504.0, 756.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.132, 0.130, 0.128, 0.125, 0.121, 0.119, 0.117], dtype=np.float64)
    crv = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 1))

    q_big = np.linspace(1.0, 1260.0, 50_000, dtype=np.float64)
    t0 = time.perf_counter()
    res_batch = crv.get_rates(q_big)
    dt_batch = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_loop = np.array([crv.get_rate(float(x)) for x in q_big], dtype=np.float64)
    dt_loop = time.perf_counter() - t1

    assert np.allclose(res_batch, res_loop, atol=1e-12, rtol=1e-12)
    assert dt_batch < dt_loop * 0.25

    # Full repricing via curve re-interpolation: Cython nogil vs naive SimpleCurve loop
    base_dt = datetime.date(2026, 3, 18)
    positions = [
        {"ticker": "LTN_A", "instrument": LTN("2028-01-03"), "discount_rate": crv, "quantity": 100.0, "curve_key": "PRE"},
        {"ticker": "NTNF_B", "instrument": NTNF("2029-01-02"), "discount_rate": crv, "quantity": 40.0, "curve_key": "PRE"},
        {"ticker": "DEB_C", "instrument": Debenture.from_schedule(
            "DEB_C", "2025-01-15", "2028-01-17", indexador="IPCA", coupon_rate=0.065, vna_proj=0.04, allow_download=False
        ), "discount_rate": crv, "vna": 1050.0, "quantity": 25.0, "curve_key": "PRE"},
    ]
    fi = PortfolioPricer.compile_fixed_income(positions, base_dt)

    kr1 = fi.key_rate_dv01(crv, curve_key="PRE", n_jobs=1)
    kr2 = fi.key_rate_dv01(crv, curve_key="PRE", n_jobs=2)
    assert np.allclose(kr1["krdv01"], kr2["krdv01"], atol=1e-9, rtol=1e-9)

    rng = np.random.default_rng(99)
    y_scens = y_nodes[None, :] + rng.normal(0.0, 0.005, size=(12, len(t_nodes)))
    res_fast = fi.stress_curve_scenarios(crv, y_scens, curve_key="PRE", n_jobs=2)
    naive_tot = np.array(
        [
            float(np.sum(fi.reprice_with_curve({"PRE": SimpleCurve(t_nodes, y_s, crv.interpolator)}, return_df=False)[1]))
            for y_s in y_scens
        ],
        dtype=np.float64,
    )
    assert np.allclose(res_fast["total_pv_by_scenario"], naive_tot, atol=1e-8, rtol=1e-9)

    # Zero-tile 2D CompiledPortfolio parity against _eval_arrays
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")
    mixed_pos = positions + [
        {"ticker": "DI1", "instrument": DI1Future("DI1F28", "2028-01-03"), "rate_or_curve": crv, "contracts": -5.0, "curve_key": "PRE"},
        {"ticker": "SR3", "instrument": SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15"), "sofr_curve": crv_usd, "contracts": 3.0, "curve_key": "USD"},
        {"ticker": "OPT_EU", "instrument": EquityOption("PETR4_CE", "2026-09-18", 40.0, "CALL"), "spot": 42.0, "pre_rate_or_curve": crv, "vol": 0.30, "quantity": 500.0, "curve_key": "PRE", "spot_key": "PETR4", "vol_key": "PETR4"},
        {"ticker": "SWP", "instrument": Swaption("SWP_29", "2027-03-18", "2029-03-18", 0.045, "PAYER", notional=1_000_000.0), "pre_rate_or_curve": crv_usd, "vol": 0.010, "model": "bachelier", "quantity": 1.0, "curve_key": "USD", "vol_key": "SWP"},
        {"ticker": "CAP", "instrument": CapFloor("CAP_27", ["2026-06-18", "2026-09-18"], ["2026-09-18", "2026-12-18"], 0.045, "CAP", notional=1_000_000.0), "pre_rate_or_curve": crv_usd, "vol": 0.009, "model": "bachelier", "quantity": 1.0, "curve_key": "USD", "vol_key": "CAP"},
    ]
    comp = PortfolioPricer.compile(mixed_pos, base_dt)
    scen = ScenarioSet(
        names=["S0", "S1", "S2"],
        rate_shift=np.array([0.0, 0.004, -0.003]),
        equity_shock=np.array([0.0, -0.08, 0.06]),
        vol_shift=np.array([0.0, 0.02, -0.01]),
    )
    stress_m = comp.stress_scenarios(scen, n_jobs=2)
    for i_s in range(3):
        sh = MarketShock(rate_shift=float(scen.rate_shift[i_s]), equity_shock=float(scen.equity_shock[i_s]), vol_shift=float(scen.vol_shift[i_s]))
        _, pv_single, _ = comp._eval_arrays(shock=sh)
        assert np.allclose(stress_m["pv_matrix"][i_s], pv_single, atol=1e-7, rtol=1e-9)
