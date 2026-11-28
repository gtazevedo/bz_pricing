import datetime
import time

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from bz_pricing import (
    CashflowSpec,
    CompiledFixedIncomePortfolio,
    CompiledPortfolio,
    FlatCurve,
    LTN,
    NTNB,
    NTNF,
    OffshoreBond,
    PortfolioPricer,
    SOFRCapletVolSurface,
    SOFRFuture,
    SOFRSwaptionVolCube,
    ShiftedSABRSlice,
    USTreasuryBill,
    USTreasuryNoteBond,
    bootstrap_ois_curve,
)
from bz_pricing.core.bonds import GenericCashflowBond
from bz_pricing.core.options_core import (
    bachelier_price_greeks,
    price_bachelier_batch,
    sabr_shifted_implied_vol,
    sofr_caplet_effective_time,
)
from bz_pricing.data.debentures import DebenturesClient
from bz_pricing.instruments.credit import Debenture, price_credit_portfolio
from bz_pricing.instruments.derivatives import DI1Future
from bz_pricing.instruments.options import CapFloor, EquityOption, Swaption


def test_shifted_sabr_slice_and_bachelier_batch():
    # Normal Shifted-SABR com forward zero (beta=0) e Lognormal deslocado com taxa negativa
    spreads = np.array([-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015], dtype=np.float64)
    vols_norm = np.array([0.0112, 0.0105, 0.0099, 0.0095, 0.0098, 0.0104, 0.0111], dtype=np.float64)
    sl_zero = ShiftedSABRSlice.fit(
        F=0.0,
        K_arr=spreads,
        vols=vols_norm,
        T=2.0,
        beta=0.0,
        shift=0.0,
        vol_type="normal",
        anchor_atm=True,
    )
    assert abs(float(sl_zero.implied_vol(0.0)) - 0.0095) < 1e-7
    assert np.all(np.abs(sl_zero.implied_vol(spreads) - vols_norm) < 2e-4)

    # Taxa forward levemente negativa suportada via deslocamento shift=0.03
    f_neg = -0.004
    k_neg = f_neg + spreads
    vols_ln = np.array([0.36, 0.33, 0.31, 0.30, 0.31, 0.325, 0.35], dtype=np.float64)
    sl_shift = ShiftedSABRSlice.fit(
        F=f_neg,
        K_arr=k_neg,
        vols=vols_ln,
        T=1.5,
        beta=0.5,
        shift=0.03,
        vol_type="lognormal",
        anchor_atm=True,
    )
    assert abs(float(sl_shift.implied_vol(f_neg)) - 0.30) < 1e-6
    assert abs(
        float(sl_shift.implied_vol(k_neg[1]))
        - sabr_shifted_implied_vol(f_neg, k_neg[1], 1.5, sl_shift.alpha, 0.5, sl_shift.rho, sl_shift.nu, 0.03, False)
    ) < 1e-12

    # Tempo efetivo in-arrears: T1 + delta / 3 sob Ho-Lee (a=0) e estritamente menor com HW a>0
    t_eff_0 = sofr_caplet_effective_time(1.0, 1.25, 0.0)
    t_eff_a = sofr_caplet_effective_time(1.0, 1.25, 0.05)
    assert abs(t_eff_0 - (1.0 + 0.25 / 3.0)) < 1e-12
    assert 0.0 < t_eff_a < t_eff_0

    # Batch Bachelier vs escalar
    is_c = np.array([1, 0, 1, 0], dtype=np.int32)
    f_arr = np.array([0.045, 0.045, 0.020, 0.050], dtype=np.float64)
    k_arr = np.array([0.045, 0.040, 0.030, 0.055], dtype=np.float64)
    df_arr = np.array([0.92, 0.92, 0.96, 0.88], dtype=np.float64)
    t_arr = np.array([1.5, 1.5, 0.75, 2.5], dtype=np.float64)
    v_arr = np.array([0.0095, 0.0102, 0.0085, 0.0110], dtype=np.float64)
    sc_arr = np.array([1e6, 2e6, 0.5e6, 1e6], dtype=np.float64)
    bp, bd, bg, bv, bt = price_bachelier_batch(is_c, f_arr, k_arr, df_arr, t_arr, v_arr, sc_arr)
    for i in range(len(f_arr)):
        p, d, g, v, th = bachelier_price_greeks(f_arr[i], k_arr[i], df_arr[i], t_arr[i], v_arr[i], bool(is_c[i]))
        assert abs(bp[i] - p * sc_arr[i]) < 1e-9
        assert abs(bd[i] - d * sc_arr[i]) < 1e-9
        assert abs(bg[i] - g * sc_arr[i]) < 1e-9
        assert abs(bv[i] - v * sc_arr[i]) < 1e-9
        assert abs(bt[i] - th * sc_arr[i]) < 1e-9


def test_sofr_caplet_vol_surface_stripping_and_no_arbitrage():
    ois_crv = bootstrap_ois_curve(
        [90, 360, 720, 1080, 1800],
        [0.043, 0.044, 0.045, 0.0455, 0.046],
        convention="ACT/360",
        compounding="continuous",
    )
    cap_mats = [1.0, 2.0, 3.0, 5.0]
    spreads = np.array([-0.015, -0.0075, 0.0, 0.0075, 0.015], dtype=np.float64)
    delta = 0.25
    basis = 360.0

    # Constrói volatilidades sintéticas de caplets livres de arbitragem e gera matriz de flat vols de Caps
    flat_matrix = np.zeros((len(cap_mats), len(spreads)), dtype=np.float64)
    for m_idx, mat_t in enumerate(cap_mats):
        t_cur = 0.0
        cpls = []
        while t_cur + delta <= mat_t + 1e-9:
            t_next = t_cur + delta
            df1 = 1.0 if t_cur <= 0.0 else ois_crv.discount_factor(t_cur * basis)
            df2 = ois_crv.discount_factor(t_next * basis)
            fwd = (df1 / df2 - 1.0) / delta
            t_eff = sofr_caplet_effective_time(t_cur, t_next, 0.03)
            cpls.append((t_next, df2, fwd, t_eff))
            t_cur = t_next

        for s_idx, sp in enumerate(spreads):
            target_pv = 0.0
            for t_next, df2, fwd, t_eff in cpls:
                sig_cpl = 0.0080 + 0.0003 * t_next + 4.0 * (sp ** 2)
                target_pv += df2 * delta * bachelier_price_greeks(fwd, fwd + sp, 1.0, t_eff, sig_cpl, True)[0]

            flat_sig = brentq(
                lambda sig: sum(
                    df2 * delta * bachelier_price_greeks(fwd, fwd + sp, 1.0, t_eff, sig, True)[0]
                    for _, df2, fwd, t_eff in cpls
                ) - target_pv,
                1e-5,
                0.20,
                xtol=1e-12,
            )
            flat_matrix[m_idx, s_idx] = flat_sig

    surf = SOFRCapletVolSurface.from_cap_quotes(
        cap_maturities_years=cap_mats,
        strike_spreads=spreads,
        flat_normal_vols_matrix=flat_matrix,
        discount_curve=ois_crv,
        accrual_period_years=delta,
        day_count_basis=basis,
        mean_reversion=0.03,
        include_first_period=True,
    )

    assert len(surf.expiries) == 4
    v_mid = surf.get_vol(2.5, strike_spread=0.0)
    assert surf.get_vol(2.0, strike_spread=0.0) <= v_mid <= surf.get_vol(3.0, strike_spread=0.0)

    # Verifica reconstrução do PV do Cap com a superfície calibrada por bucket
    for m_idx, mat_t in enumerate(cap_mats):
        for s_idx, sp in enumerate(spreads):
            t_cur = 0.0
            pv_flat = 0.0
            pv_stripped = 0.0
            sig_flat = float(flat_matrix[m_idx, s_idx])
            while t_cur + delta <= mat_t + 1e-9:
                t_next = t_cur + delta
                df1 = 1.0 if t_cur <= 0.0 else ois_crv.discount_factor(t_cur * basis)
                df2 = ois_crv.discount_factor(t_next * basis)
                fwd = (df1 / df2 - 1.0) / delta
                t_eff = sofr_caplet_effective_time(t_cur, t_next, 0.03)
                # Identifica o bucket correspondente ao caplet
                bucket_e = min(e for e in surf.expiries if e >= t_next - 1e-9)
                sig_bucket = float(surf.slices[bucket_e].implied_vol_spread(sp))
                pv_flat += df2 * delta * bachelier_price_greeks(fwd, fwd + sp, 1.0, t_eff, sig_flat, True)[0]
                pv_stripped += df2 * delta * bachelier_price_greeks(fwd, fwd + sp, 1.0, t_eff, sig_bucket, True)[0]
                t_cur = t_next
            tol = 1e-9 if abs(sp) < 1e-12 else 5e-5
            assert abs(pv_stripped - pv_flat) < tol

    arb = surf.check_no_arbitrage()
    assert arb["passed"] is True

    # Colapso acentuado de flat vol gera valor incremental negativo e deve falhar
    bad_matrix = flat_matrix.copy()
    bad_matrix[2, :] = 0.0020
    with pytest.raises(ValueError, match="Arbitragem de calendário"):
        SOFRCapletVolSurface.from_cap_quotes(
            cap_maturities_years=cap_mats,
            strike_spreads=spreads,
            flat_normal_vols_matrix=bad_matrix,
            discount_curve=ois_crv,
            accrual_period_years=delta,
            day_count_basis=basis,
            mean_reversion=0.03,
            include_first_period=True,
        )


def test_sofr_swaption_vol_cube():
    expiries = [1.0, 2.0, 5.0]
    tenors = [2.0, 5.0, 10.0]
    spreads = np.array([-0.015, -0.005, 0.0, 0.005, 0.015], dtype=np.float64)

    cube_vols = np.zeros((len(expiries), len(tenors), len(spreads)), dtype=np.float64)
    fwd_swaps = np.zeros((len(expiries), len(tenors)), dtype=np.float64)
    for i, e in enumerate(expiries):
        for j, tn in enumerate(tenors):
            fwd_swaps[i, j] = 0.042 + 0.0005 * tn
            base_v = 0.0090 + 0.0003 * e - 0.0001 * tn
            cube_vols[i, j, :] = base_v + 6.0 * (spreads ** 2) - 0.02 * spreads

    cube = SOFRSwaptionVolCube.fit_from_quotes(
        expiries=expiries,
        tenors=tenors,
        strike_spreads=spreads,
        normal_vols_cube=cube_vols,
        forward_swap_rates=fwd_swaps,
        beta=0.0,
        shift=0.0,
    )

    assert abs(cube.get_vol(2.0, 5.0, strike_spread=0.0) - cube_vols[1, 1, 2]) < 1e-7
    v_interp = cube.get_vol(1.5, 3.5, strike_spread=0.0025)
    assert 0.005 < v_interp < 0.020

    res = cube.price_swaption(
        expiry_years=2.0,
        tenor_years=5.0,
        forward_swap_rate=0.044,
        strike=0.049,
        annuity=4.35,
        is_payer=True,
        notional=10_000_000.0,
    )
    sig_node = cube.get_vol(2.0, 5.0, strike=0.049, forward=0.044)
    p_ref = bachelier_price_greeks(0.044, 0.049, 1.0, 2.0, sig_node, True)[0] * 4.35 * 10_000_000.0
    assert abs(res["price"] - p_ref) < 1e-6
    assert cube.check_no_arbitrage()["passed"] is True


def test_portfolio_pricer_csr_accuracy_stress_and_speed():
    base_dt = datetime.date(2026, 3, 18)
    ltn = LTN("2028-01-01")
    ntnf = NTNF("2029-01-01")
    ntnb = NTNB("2030-08-15", coupon_rate=0.06)
    ust_note = USTreasuryNoteBond("2033-11-15", coupon_rate=0.035, face_value=100.0)
    ust_bill = USTreasuryBill("2026-12-17", face_value=100.0)
    gen_360 = GenericCashflowBond(
        np.array([90.0, 180.0, 360.0], dtype=np.float64),
        np.array([25.0, 25.0, 1025.0], dtype=np.float64),
        day_count="ACT/360",
        compounding="simple",
    )

    vna_nb = 4300.0
    positions = [
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": 0.125, "quantity": 100.0},
        {"ticker": "NTNF_29", "instrument": ntnf, "discount_rate": 0.130, "quantity": 50.0},
        {"ticker": "NTNB_30", "instrument": ntnb, "discount_rate": 0.065, "vna": vna_nb, "quantity": 20.0},
        {"ticker": "UST_33", "instrument": ust_note, "discount_rate": 0.042, "quantity": 200.0},
        {"ticker": "TBILL_26", "instrument": ust_bill, "discount_rate": 0.045, "quantity": 500.0},
        {"ticker": "GEN_360", "instrument": gen_360, "discount_rate": 0.050, "quantity": 10.0},
    ]

    compiled: CompiledFixedIncomePortfolio = PortfolioPricer.compile_fixed_income(positions, base_dt)
    df_p = compiled.price()
    assert len(df_p) == 6

    crv_ltn = FlatCurve(0.125)
    crv_ntnf = FlatCurve(0.130)
    crv_ntnb = FlatCurve(0.065)
    assert abs(df_p.loc[0, "pu"] - ltn.present_value(base_dt, crv_ltn)) < 1e-6
    assert abs(df_p.loc[1, "pu"] - ntnf.present_value(base_dt, crv_ntnf)) < 1e-6
    assert abs(df_p.loc[2, "pu"] - ntnb.present_value(base_dt, crv_ntnb, vna=vna_nb)) < 1e-6
    assert abs(df_p.loc[3, "pu"] - ust_note.dirty_price(base_dt, 0.042)) < 1e-6
    assert abs(df_p.loc[4, "pu"] - 100.0 / (1.0 + 0.045 * (ust_bill.dc(base_dt) / 360.0))) < 1e-9
    assert abs(df_p.loc[5, "pu"] - gen_360.present_value(FlatCurve(0.050))) < 1e-8

    # Stress paralelo em Cython
    stress = compiled.stress_parallel([-0.01, 0.0, 0.01])
    assert stress["pnl_by_scenario"][0] > 0.0
    assert abs(stress["pnl_by_scenario"][1]) < 1e-8
    assert stress["pnl_by_scenario"][2] < 0.0

    # Carteira mista com futuros e opções
    mixed = [
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": 0.125, "quantity": 10.0},
        {"instrument": DI1Future("DI1F28", "2028-01-03"), "rate_or_curve": 0.125, "contracts": 5.0},
        {"instrument": SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15"), "sofr_curve": 0.042, "contracts": 2.0, "sigma_n": 0.009},
        {"instrument": EquityOption("PETR4_C", "2026-09-18", 38.0, "CALL"), "spot": 40.0, "pre_rate_or_curve": 0.12, "vol": 0.30, "quantity": 100.0},
    ]
    df_mix = PortfolioPricer.price_mixed(mixed, base_dt)
    assert len(df_mix) == 4
    assert np.all(np.isfinite(df_mix["pv_total"]))

    # Benchmark de escala: 10.000 títulos de renda fixa (~10 fluxos cada) < 0.25s por avaliação
    rng = np.random.default_rng(42)
    n_assets = 10_000
    n_flows_each = 10
    offsets = np.arange(0, (n_assets + 1) * n_flows_each, n_flows_each, dtype=np.int32)
    base_times = np.linspace(21.0, 1260.0, n_flows_each, dtype=np.float64)
    times = np.tile(base_times, n_assets)
    cfs = np.tile(np.array([48.0] * 9 + [1048.0], dtype=np.float64), n_assets)
    rates = np.repeat(rng.uniform(0.09, 0.14, size=n_assets), n_flows_each)
    big_port = CompiledFixedIncomePortfolio(
        offsets=offsets,
        times=times,
        cashflows=cfs,
        rates=rates,
        day_count_bases=np.full(n_assets, 252.0, dtype=np.float64),
        compoundings=np.full(n_assets, 1, dtype=np.int32),
        freqs=np.ones(n_assets, dtype=np.int32),
        df_truncs=np.full(n_assets, 14, dtype=np.int32),
        flow_truncs=np.full(n_assets, 8, dtype=np.int32),
        flow_is_truncs=np.ones(n_assets, dtype=np.int32),
        pv_truncs=np.full(n_assets, 6, dtype=np.int32),
        quantities=np.ones(n_assets, dtype=np.float64),
        tickers=[f"BOND_{i}" for i in range(n_assets)],
        classes=["SyntheticBond"] * n_assets,
    )
    t0 = time.perf_counter()
    pu_big, _, _, _, _, dv01_big, _ = big_port.price_arrays(0.0)
    elapsed = time.perf_counter() - t0
    assert len(pu_big) == n_assets
    assert np.all(dv01_big > 0.0)
    assert elapsed < 0.25, f"Avaliação CSR de 10k títulos demorou {elapsed:.4f}s"


@pytest.mark.market_data(
    "dados/debentures/carac_VALEA0.csv",
    "dados/debentures/agenda_VALEA0.csv",
)
def test_credit_portfolio_no_dataframe_fast_path():
    client = DebenturesClient(data_dir="dados/debentures")
    deb = Debenture.from_ticker("VALEA0", client=client)
    base_dt = datetime.date(2026, 10, 30)
    vna_oficial = 1096.791130
    taxa_ind = 0.076229

    rm = deb.risk_metrics(base_dt, taxa_ind, vna=vna_oficial)
    assert abs(rm["pu"] - 1022.352694) < 1e-6

    positions = [{"instrument": deb, "discount_rate": taxa_ind, "vna": vna_oficial, "quantity": 10.0}] * 200
    t0 = time.perf_counter()
    df_cred = price_credit_portfolio(positions, base_dt)
    elapsed = time.perf_counter() - t0
    assert len(df_cred) == 200
    assert abs(float(df_cred.loc[0, "pu"]) - rm["pu"]) < 1e-10
    assert elapsed < 2.0


@pytest.mark.market_data(
    "dados/debentures/carac_VALEA0.csv",
    "dados/debentures/agenda_VALEA0.csv",
)
def test_portfolio_pricer_all_twelve_instruments_and_stress():
    base_dt = datetime.date(2026, 10, 30)
    client = DebenturesClient(data_dir="dados/debentures")
    deb = Debenture.from_ticker("VALEA0", client=client)

    gen = GenericCashflowBond(
        np.array([90.0, 180.0, 360.0], dtype=np.float64),
        np.array([25.0, 25.0, 1025.0], dtype=np.float64),
        day_count="ACT/360",
        compounding="simple",
    )
    ltn = LTN("2028-01-01")
    ntnf = NTNF("2029-01-01")
    ntnb = NTNB("2030-08-15", coupon_rate=0.06)
    ust = USTreasuryNoteBond("2033-11-15", coupon_rate=0.035, face_value=100.0)
    offshore = OffshoreBond("2031-06-15", coupon_rate=0.055, face_value=100.0, day_count="30/360")
    di1 = DI1Future("DI1F28", "2028-01-03")
    sofr = SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15")
    eq_opt = EquityOption("PETR4_C", "2027-06-18", 38.0, "CALL")
    swp_norm = Swaption(
        "SWP_N",
        "2027-10-30",
        swap_maturity_date="2032-10-30",
        strike_rate=0.045,
        option_type="PAYER",
        notional=1_000_000.0,
        calendar_name="US",
        day_count="ACT/360",
    )
    swp_b76 = Swaption(
        "SWP_B",
        "2027-10-30",
        swap_maturity_date="2030-10-30",
        strike_rate=0.115,
        option_type="RECEIVER",
        notional=1_000_000.0,
    )
    cap_b76 = CapFloor(
        "CAP_DI",
        ["2027-01-04", "2027-04-01", "2027-07-01"],
        ["2027-04-01", "2027-07-01", "2027-10-01"],
        strike_rate=0.115,
        option_type="CAP",
        notional=1_000_000.0,
    )
    floor_norm = CapFloor(
        "FLR_SOFR",
        ["2027-01-04", "2027-04-01", "2027-07-01"],
        ["2027-04-01", "2027-07-01", "2027-10-01"],
        strike_rate=0.040,
        option_type="FLOOR",
        notional=1_000_000.0,
        calendar_name="US",
        day_count="ACT/360",
    )

    vna_nb = 4300.0
    vna_deb = 1096.791130
    positions = [
        {"ticker": "GEN_360", "instrument": gen, "discount_rate": 0.050, "quantity": 10.0},
        {"ticker": "LTN_28", "instrument": ltn, "discount_rate": 0.125, "quantity": 100.0},
        {"ticker": "NTNF_29", "instrument": ntnf, "discount_rate": 0.130, "quantity": 50.0},
        {"ticker": "NTNB_30", "instrument": ntnb, "discount_rate": 0.065, "vna": vna_nb, "quantity": 20.0},
        {"ticker": "UST_33", "instrument": ust, "discount_rate": 0.042, "quantity": 200.0},
        {"ticker": "EURO_31", "instrument": offshore, "discount_rate": 0.058, "quantity": 150.0},
        {"ticker": "VALEA0", "instrument": deb, "discount_rate": 0.076229, "vna": vna_deb, "quantity": 10.0},
        {"instrument": di1, "rate_or_curve": 0.125, "contracts": 5.0},
        {"instrument": sofr, "sofr_curve": 0.042, "contracts": 2.0, "sigma_n": 0.009},
        {"instrument": eq_opt, "spot": 40.0, "pre_rate_or_curve": 0.12, "vol": 0.30, "quantity": 100.0},
        {"instrument": swp_norm, "pre_rate_or_curve": 0.045, "vol": 0.0095, "model": "bachelier", "quantity": 1.0},
        {"instrument": swp_b76, "pre_rate_or_curve": 0.120, "vol": 0.20, "model": "black76", "quantity": 1.0},
        {"instrument": cap_b76, "pre_rate_or_curve": 0.120, "vol": 0.22, "model": "black76", "quantity": 1.0},
        {"instrument": floor_norm, "pre_rate_or_curve": 0.043, "vol": 0.0090, "model": "bachelier", "quantity": 1.0},
    ]

    compiled: CompiledPortfolio = PortfolioPricer.compile(positions, base_dt)
    df = compiled.price()
    assert len(df) == 14
    assert list(df["ticker"]) == [
        "GEN_360", "LTN_28", "NTNF_29", "NTNB_30", "UST_33", "EURO_31", "VALEA0",
        "DI1F28", "SR3Z27", "PETR4_C", "SWP_N", "SWP_B", "CAP_DI", "FLR_SOFR",
    ]
    assert np.all(np.isfinite(df["pv_total"]))

    expected_pu = [
        gen.present_value(FlatCurve(0.050)),
        ltn.present_value(base_dt, FlatCurve(0.125)),
        ntnf.present_value(base_dt, FlatCurve(0.130)),
        ntnb.present_value(base_dt, FlatCurve(0.065), vna=vna_nb),
        ust.dirty_price(base_dt, 0.042),
        offshore.dirty_price(base_dt, 0.058),
        deb.present_value(base_dt, 0.076229, vna=vna_deb),
        di1.pu(base_dt, 0.125),
        sofr.fair_price(base_dt, 0.042, sigma_n=0.009),
        eq_opt.price(base_dt, 40.0, 0.12, 0.30),
        swp_norm.price(base_dt, 0.045, 0.0095, model="bachelier"),
        swp_b76.price(base_dt, 0.120, 0.20, model="black76"),
        cap_b76.price(base_dt, 0.120, 0.22, model="black76"),
        floor_norm.price(base_dt, 0.043, 0.0090, model="bachelier"),
    ]
    for i, exp_v in enumerate(expected_pu):
        assert abs(float(df.loc[i, "pu"]) - float(exp_v)) < 1e-6, f"Divergência na posição {i} ({df.loc[i, 'ticker']})"

    # Stress paralelo em toda a carteira multi-asset compilada e consistência direcional por instrumento
    stress = compiled.stress_parallel([-0.005, 0.0, 0.005])
    assert abs(float(stress["pnl_by_scenario"][1])) < 1e-8
    assert np.all(np.isfinite(stress["total_pv_by_scenario"]))

    fi_stress = compiled.fixed_income.stress_parallel([-0.005, 0.0, 0.005])
    assert float(fi_stress["pnl_by_scenario"][0]) > 0.0
    assert float(fi_stress["pnl_by_scenario"][2]) < 0.0

    df_down = compiled.price(rate_shift=-0.005)
    df_up = compiled.price(rate_shift=0.005)
    # Payer swaption & Cap sobem com alta de juros; Receiver swaption & Floor caem com alta de juros
    assert float(df_up.loc[10, "pu"]) > float(df.loc[10, "pu"]) > float(df_down.loc[10, "pu"])
    assert float(df_up.loc[12, "pu"]) > float(df.loc[12, "pu"]) > float(df_down.loc[12, "pu"])
    assert float(df_down.loc[11, "pu"]) > float(df.loc[11, "pu"]) > float(df_up.loc[11, "pu"])
    assert float(df_down.loc[13, "pu"]) > float(df.loc[13, "pu"]) > float(df_up.loc[13, "pu"])


def test_portfolio_pricer_extensibility_adapters_and_duck_typing():
    base_dt = datetime.date(2026, 3, 18)

    # 1. Instrumento de renda fixa do usuário via método `to_cashflows` (sem registro prévio)
    class UserZeroNote:
        def __init__(self, ticker: str, dc: float, face: float = 1000.0):
            self.ticker = ticker
            self.dc = float(dc)
            self.face = float(face)

        def to_cashflows(self, base_date, pos):
            return {
                "times": [self.dc],
                "cashflows": [self.face],
                "day_count": "ACT/360",
                "compounding": "simple",
                "discount_rate": pos["discount_rate"],
            }

    # 2. Instrumento registrado via decorador `@PortfolioPricer.register_cashflow_adapter` + subclasse via MRO
    class RegisteredBulletBond:
        def __init__(self, ticker: str, du: int, face: float = 1000.0):
            self.ticker = ticker
            self.du = int(du)
            self.face = float(face)

    class RegisteredBulletSubBond(RegisteredBulletBond):
        pass

    @PortfolioPricer.register_cashflow_adapter(RegisteredBulletBond)
    def _adapt_registered(inst: RegisteredBulletBond, pos, base_date):
        return CashflowSpec(
            times=np.array([float(inst.du)], dtype=np.float64),
            cashflows=np.array([inst.face], dtype=np.float64),
            rates=np.array([float(pos["discount_rate"])], dtype=np.float64),
        )

    # 3. Derivativo customizado registrado via `register_pricer` (batch)
    class CustomBatchSpreadDeriv:
        def __init__(self, ticker: str, notional: float):
            self.ticker = ticker
            self.notional = float(notional)

    @PortfolioPricer.register_pricer(CustomBatchSpreadDeriv)
    def _price_custom_batch(positions, base_date, rate_shift=0.0):
        rows = []
        for p in positions:
            inst: CustomBatchSpreadDeriv = p["instrument"]
            qty = float(p.get("quantity", 1.0))
            pu = inst.notional * (float(p["rate"]) + float(rate_shift) - float(p["strike"]))
            rows.append({
                "ticker": inst.ticker,
                "classe": inst.__class__.__name__,
                "quantity": qty,
                "pu": pu,
                "pv_total": pu * qty,
                "dv01_total": inst.notional * 1e-4 * qty,
            })
        return pd.DataFrame(rows)

    # 4. Instrumento duck-typed sem registro (`present_value` + `dv01`) e pricer ad-hoc na posição
    class DuckOnlyContract:
        def __init__(self, ticker: str, pv: float, dv01_val: float):
            self.ticker = ticker
            self._pv = float(pv)
            self._dv01 = float(dv01_val)

        def present_value(self, base_date, discount_rate):
            return self._pv * (1.0 - float(discount_rate))

        def dv01(self, base_date, discount_rate):
            return self._dv01

    try:
        u_note = UserZeroNote("USER_360", dc=180.0, face=1000.0)
        reg_sub = RegisteredBulletSubBond("REG_SUB", du=252, face=1000.0)
        batch_d = CustomBatchSpreadDeriv("CUST_DERIV", notional=100_000.0)
        duck_d = DuckOnlyContract("DUCK_1", pv=500.0, dv01_val=2.5)
        ltn = LTN("2027-03-18")

        positions = [
            {"instrument": u_note, "discount_rate": 0.06, "quantity": 2.0},
            {"instrument": reg_sub, "discount_rate": 0.12, "quantity": 3.0},
            {"instrument": batch_d, "rate": 0.05, "strike": 0.04, "quantity": 4.0},
            {"instrument": duck_d, "discount_rate": 0.10, "quantity": 5.0},
            {"instrument": ltn, "ticker": "ADHOC", "quantity": 1.0, "pricer": lambda inst, p, dt: 888.88},
        ]

        compiled = PortfolioPricer.compile(positions, base_dt)
        # UserZeroNote e RegisteredBulletSubBond devem ter sido compilados no bloco CSR Cython
        assert compiled.fixed_income is not None
        assert compiled.fixed_income.n_instruments == 2

        df = compiled.price()
        assert list(df["ticker"]) == ["USER_360", "REG_SUB", "CUST_DERIV", "DUCK_1", "ADHOC"]
        assert abs(float(df.loc[0, "pu"]) - (1000.0 / (1.0 + 0.06 * 0.5))) < 1e-8
        assert abs(float(df.loc[1, "pu"]) - (1000.0 / 1.12)) < 1e-6
        assert abs(float(df.loc[2, "pu"]) - 1000.0) < 1e-8
        assert abs(float(df.loc[3, "pu"]) - 450.0) < 1e-8
        assert abs(float(df.loc[3, "dv01_total"]) - 12.5) < 1e-8
        assert abs(float(df.loc[4, "pu"]) - 888.88) < 1e-8

        df_sh = compiled.price(rate_shift=0.01)
        assert abs(float(df_sh.loc[2, "pu"]) - 2000.0) < 1e-8
    finally:
        PortfolioPricer.unregister_cashflow_adapter(RegisteredBulletBond)
        PortfolioPricer.unregister_pricer(CustomBatchSpreadDeriv)


def test_curve_vectorized_get_rates_and_discount_factors():
    from bz_pricing import MonotoneConvexInterpolator, NelsonSiegelCurve, SimpleCurve
    from bz_pricing.core.interpolators import FlatForward252Interpolator

    t_nodes = np.array([21.0, 126.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.115, 0.118, 0.122, 0.126, 0.130], dtype=np.float64)
    q = np.array([0.0, 10.0, 21.0, 63.0, 252.0, 400.0, 1000.0, 1800.0], dtype=np.float64)

    curves = [
        FlatCurve(0.1234, round_decimals=6, round_mode="trunc"),
        SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(), round_decimals=6, round_mode="round"),
        SimpleCurve(t_nodes, y_nodes, MonotoneConvexInterpolator()),
        NelsonSiegelCurve(0.12, -0.02, 0.015, 0.65, day_count_basis=252.0, compounding="exponential"),
    ]
    for crv in curves:
        r_vec = crv.get_rates(q)
        df_vec = crv.discount_factors(q)
        r_scal = np.array([crv.get_rate(float(t)) for t in q], dtype=np.float64)
        df_scal = np.array([crv.discount_factor(float(t)) for t in q], dtype=np.float64)
        assert np.all(np.abs(r_vec - r_scal) < 1e-14)
        assert np.all(np.abs(df_vec - df_scal) < 1e-14)


def test_bizdays_batch_parity_with_scalar():
    from bz_pricing.core.calendars import bizdays_batch, bizdays_pairs_batch, get_calendar

    pairs_dates = [
        datetime.date(2026, 3, 18),  # Quarta
        datetime.date(2026, 3, 21),  # Sábado
        datetime.date(2026, 3, 22),  # Domingo
        datetime.date(2026, 3, 23),  # Segunda
        datetime.date(2026, 4, 2),   # Quinta antes da Sexta-Feira Santa
        datetime.date(2026, 4, 3),   # Sexta-Feira Santa
        datetime.date(2026, 4, 6),   # Segunda pós-feriado
        datetime.date(2026, 12, 25), # Natal
        datetime.date(2028, 1, 3),
        datetime.date(2026, 1, 2),   # Data anterior à base (du negativo)
    ]
    base_candidates = [datetime.date(2026, 3, 18), datetime.date(2026, 3, 21), datetime.date(2026, 4, 3)]
    end_pairs = [pairs_dates[(i + 3) % len(pairs_dates)] for i in range(len(pairs_dates))]
    for cal_name in ("B3", "US", "ACTUAL"):
        cal = get_calendar(cal_name)
        for base_dt in base_candidates:
            got = bizdays_batch(cal, base_dt, pairs_dates)
            exp = np.array([int(cal.bizdays(base_dt, d)) for d in pairs_dates], dtype=np.int32)
            assert np.array_equal(got, exp), f"Falha em {cal_name} para base={base_dt}"

        got_pairs = bizdays_pairs_batch(cal, pairs_dates, end_pairs)
        exp_pairs = np.array([int(cal.bizdays(s, e)) for s, e in zip(pairs_dates, end_pairs)], dtype=np.int32)
        assert np.array_equal(got_pairs, exp_pairs), f"Falha bizdays_pairs_batch em {cal_name}"


def test_reprice_with_curve_and_key_rate_dv01():
    from bz_pricing import SimpleCurve
    from bz_pricing.core.interpolators import FlatForward252Interpolator

    base_dt = datetime.date(2026, 3, 18)
    t_nodes = np.array([21.0, 126.0, 252.0, 504.0, 1008.0], dtype=np.float64)
    y_base = np.array([0.110, 0.115, 0.120, 0.125, 0.128], dtype=np.float64)
    y_new = np.array([0.112, 0.119, 0.124, 0.129, 0.133], dtype=np.float64)
    crv_base = SimpleCurve(t_nodes, y_base, FlatForward252Interpolator())
    crv_new = SimpleCurve(t_nodes, y_new, FlatForward252Interpolator())

    ltn = LTN("2027-07-01")
    ntnf = NTNF("2029-01-01")
    gen = GenericCashflowBond(
        np.array([126.0, 252.0, 504.0], dtype=np.float64),
        np.array([50.0, 50.0, 1050.0], dtype=np.float64),
    )
    positions = [
        {"ticker": "LTN", "instrument": ltn, "discount_rate": crv_base, "quantity": 100.0, "curve_key": "PRE"},
        {"ticker": "NTNF", "instrument": ntnf, "discount_rate": crv_base, "quantity": 50.0, "curve_key": "PRE"},
        {"ticker": "GEN", "instrument": gen, "discount_rate": crv_base, "quantity": 25.0, "curve_key": "PRE"},
    ]
    comp = PortfolioPricer.compile_fixed_income(positions, base_dt)
    df_new = comp.reprice_with_curve({"PRE": crv_new})
    assert abs(float(df_new.loc[0, "pu"]) - ltn.present_value(base_dt, crv_new)) < 1e-6
    assert abs(float(df_new.loc[1, "pu"]) - ntnf.present_value(base_dt, crv_new)) < 1e-6
    assert abs(float(df_new.loc[2, "pu"]) - gen.present_value(crv_new)) < 1e-8

    df_kr = comp.key_rate_dv01(crv_base, curve_key="PRE")
    df_base = comp.price()
    total_krdv01 = float(df_kr["krdv01"].sum())
    total_dv01 = float(df_base["dv01_total"].sum())
    assert abs(total_krdv01 - total_dv01) / total_dv01 < 0.01


def test_compiled_portfolio_soa_options_and_fast_stress():
    from bz_pricing.instruments.options import FXOption, IDIOption

    base_dt = datetime.date(2026, 3, 18)
    eq_call = EquityOption("PETR4_C", "2026-09-18", 38.0, "CALL")
    eq_put = EquityOption("VALE3_P", "2026-09-18", 60.0, "PUT", exercise="AMERICAN")
    fx_call = FXOption("USDBRL_C", "2026-09-18", 5.20, "CALL")
    idi_call = IDIOption("IDI_C", "2026-09-18", 250_000.0, "CALL")
    ltn = LTN("2027-07-01")

    positions = [
        {"instrument": ltn, "discount_rate": 0.125, "quantity": 100.0},
        {"instrument": eq_call, "spot": 40.0, "pre_rate_or_curve": 0.12, "vol": 0.30, "quantity": 10.0},
        {"instrument": eq_put, "spot": 58.0, "pre_rate_or_curve": 0.12, "vol": 0.28, "quantity": 5.0},
        {"instrument": fx_call, "spot_ptax": 5.15, "pre_rate_or_curve": 0.12, "cupom_limpo_or_curve": 0.04, "vol": 0.15, "quantity": 20.0},
        {"instrument": idi_call, "idi_spot": 240_000.0, "pre_rate_or_curve": 0.12, "vol": 0.18, "quantity": 2.0},
    ]
    comp = PortfolioPricer.compile(positions, base_dt)
    assert comp.bsm_soa is not None and len(comp.bsm_soa["indices"]) == 3
    assert comp.b76_soa is not None and len(comp.b76_soa["indices"]) == 1
    assert not comp.options_items

    pu_arr, pv_arr, dv_arr = comp.price_arrays()
    df_p = comp.price()
    assert np.allclose(pu_arr, df_p["pu"].to_numpy())
    assert np.allclose(pv_arr, df_p["pv_total"].to_numpy())
    assert abs(float(pu_arr[1]) - eq_call.price(base_dt, 40.0, 0.12, 0.30)) < 1e-8
    assert abs(float(pu_arr[2]) - eq_put.price(base_dt, 58.0, 0.12, 0.28)) < 1e-8
    assert abs(float(pu_arr[3]) - fx_call.price(base_dt, 5.15, 0.12, 0.04, 0.15)) < 1e-8
    assert abs(float(pu_arr[4]) - idi_call.price(base_dt, 240_000.0, 0.12, 0.18)) < 1e-8

    stress = comp.stress_parallel([-0.01, 0.0, 0.01])
    assert stress["pv_matrix"].shape == (3, 5)
    assert abs(float(stress["pnl_by_scenario"][1])) < 1e-9


def test_portfolio_pricer_from_dataframe_and_benchmarks():
    from bz_pricing import SimpleCurve
    from bz_pricing.core.interpolators import FlatForward252Interpolator

    base_dt = datetime.date(2026, 3, 18)
    crv = SimpleCurve(
        np.array([21.0, 252.0, 504.0], dtype=np.float64),
        np.array([0.115, 0.122, 0.126], dtype=np.float64),
        FlatForward252Interpolator(),
    )

    # Modo bullet tabular com 10.000 títulos
    n_rows = 10_000
    mats = np.resize(np.array(["2027-01-04", "2027-07-01", "2028-01-03", "2028-07-03"], dtype=object), n_rows)
    df_bullet = pd.DataFrame({
        "ticker": [f"LTN_{i}" for i in range(n_rows)],
        "maturity_date": mats,
        "face_value": 1000.0,
        "quantity": 10.0,
        "curve_key": "PRE",
    })
    t0 = time.perf_counter()
    comp_tab = PortfolioPricer.from_dataframe(df_bullet, base_dt, curves={"PRE": crv}, calendar_name="B3")
    pu_tab, _, _, _, _, _, _ = comp_tab.price_arrays(0.0)
    elapsed_tab = time.perf_counter() - t0
    assert elapsed_tab < 0.5, f"from_dataframe + price 10k demorou {elapsed_tab:.4f}s"

    # Valida paridade exata com objetos LTN individuais
    for idx_chk, mat_str in enumerate(["2027-01-04", "2027-07-01", "2028-01-03", "2028-07-03"]):
        ref_pu = LTN(mat_str).present_value(base_dt, crv)
        assert abs(float(pu_tab[idx_chk]) - ref_pu) < 1e-6

    # Modo multi-fluxo tabular
    df_multi = pd.DataFrame({
        "ticker": ["DEB_1", "DEB_1", "DEB_2"],
        "maturity_date": ["2026-09-18", "2027-03-18", "2027-03-18"],
        "cashflow": [50.0, 1050.0, 1000.0],
        "quantity": [2.0, 2.0, 5.0],
    })
    comp_m = PortfolioPricer.from_dataframe(df_multi, base_dt, curves=crv, calendar_name="B3")
    assert comp_m.n_instruments == 2
    assert len(comp_m.times) == 3
    df_res_m = comp_m.price()
    assert abs(float(df_res_m.loc[1, "pu"]) - LTN("2027-03-18").present_value(base_dt, crv)) < 1e-6
