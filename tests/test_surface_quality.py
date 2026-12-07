import math
import time
import numpy as np
import pytest

from bz_pricing.core.curves import FlatCurve, NelsonSiegelCurve, SimpleCurve, SvenssonCurve
from bz_pricing.core.interpolators import MonotoneConvexInterpolator
from bz_pricing.curves.offshore import bootstrap_ois_curve, bootstrap_treasury_curve
from bz_pricing.instruments.callable_bonds import CallableBond
from bz_pricing.instruments.cds import CDS
from bz_pricing.instruments.credit import Debenture, HazardRateCurve
from bz_pricing.instruments.offshore_bonds import OffshoreBond, USTreasuryNoteBond
from bz_pricing.volatility.bloomberg_surface import BloombergMixtureSurface, LognormalMixtureSlice
from bz_pricing.volatility.chimera import ChimeraSlice, ChimeraSurface, ExpQuadraticWing
from bz_pricing.volatility.sofr_surface import SOFRCapletVolSurface, SOFRSwaptionVolCube, ShiftedSABRSlice
from bz_pricing.volatility.surface import SABRSlice, SVISlice, VolatilitySurface, validate_slice_out_of_sample


def _build_svi_surface():
    k_grid = np.linspace(-0.25, 0.25, 11)
    vols_short = 0.22 + 0.10 * (k_grid ** 2) - 0.04 * k_grid
    vols_long = 0.235 + 0.08 * (k_grid ** 2) - 0.03 * k_grid
    s1 = SVISlice.fit(k_grid, vols_short, T=0.5)
    s2 = SVISlice.fit(k_grid, vols_long, T=1.0)
    return VolatilitySurface.from_svi_slices({126: s1, 252: s2}, slice_forwards={126: 100.0, 252: 104.0})


def test_breeden_litzenberger_density_properties_across_models():
    fwd = 100.0
    r_c = 0.08
    ks = np.linspace(45.0, 175.0, 161)

    svi_s = SVISlice(-0.02 + 0.025, 0.04, -0.30, 0.02, 0.25, T=0.5)
    sabr_s = SABRSlice(0.22, 0.85, -0.25, 0.40, fwd, T=0.5)
    lnm_lin = LognormalMixtureSlice([0.35, 0.45, 0.20], [0.85, 1.0, 1.2625], [0.24, 0.16, 0.14], forward=fwd, T=0.5, wing_mode="linear_var")
    lnm_none = LognormalMixtureSlice([0.35, 0.45, 0.20], [0.85, 1.0, 1.2625], [0.24, 0.16, 0.14], forward=fwd, T=0.5, wing_mode="none")
    lnm_c2 = LognormalMixtureSlice([0.35, 0.45, 0.20], [0.85, 1.0, 1.2625], [0.24, 0.16, 0.14], forward=fwd, T=0.5, wing_mode="exp_quadratic")
    chim_s = ChimeraSlice(svi_s, forward=fwd, T=0.5, k_left=-0.20, k_right=0.20, wing_left="exp_quadratic", wing_right="exp_quadratic")

    for name, sl in (
        ("svi", svi_s),
        ("sabr", sabr_s),
        ("lnm_lin", lnm_lin),
        ("lnm_none", lnm_none),
        ("lnm_c2", lnm_c2),
        ("chimera", chim_s),
    ):
        surf = ChimeraSurface({126: sl}, slice_forwards={126: fwd})
        blz = surf.breeden_litzenberger_density(126, forward=fwd, r_cont=r_c, strikes=ks)
        dens = np.asarray(blz["density"], dtype=np.float64)
        k_mid = np.asarray(blz["strikes"], dtype=np.float64)
        assert float(np.min(dens)) >= -1e-6, f"Densidade negativa em {name}: {np.min(dens)}"
        integral = float(blz["integral"])
        mean_k = float(np.trapezoid(k_mid * dens, k_mid)) if hasattr(np, "trapezoid") else float(np.trapz(k_mid * dens, k_mid))
        assert 0.96 <= integral <= 1.02, f"Integral fora da faixa em {name}: {integral}"
        assert 97.5 <= mean_k <= 102.5, f"Média B-L distante do forward em {name}: {mean_k}"

    # Shifted-SABR lognormal e normal no SOFR
    sh_ln = ShiftedSABRSlice(0.025, 0.5, -0.10, 0.35, 0.045, 1.0, shift=0.03, vol_type="lognormal")
    ks_rate = np.linspace(0.005, 0.10, 121)
    vols_r = np.asarray(sh_ln.implied_vol(ks_rate), dtype=np.float64)
    assert np.all(np.isfinite(vols_r)) and np.all(vols_r > 0.0)


def test_butterfly_calendar_no_arbitrage_and_repair_across_seams():
    # Cria violação proposital de calendário entre DU=126 e DU=252
    k_grid = np.linspace(-0.20, 0.20, 11)
    s_short = SVISlice.fit(k_grid, np.full_like(k_grid, 0.32), T=0.5)
    s_long = SVISlice.fit(k_grid, np.full_like(k_grid, 0.16), T=1.0)
    surf = VolatilitySurface.from_svi_slices({126: s_short, 252: s_long}, slice_forwards={126: 100.0, 252: 104.0})

    chk_before = surf.check_no_arbitrage(forward_by_du={126: 100.0, 252: 104.0}, r_cont_by_du=0.05)
    assert not chk_before["passed"]
    assert chk_before["calendar_violations"] > 0

    rep = surf.repair_arbitrage(forward_by_du={126: 100.0, 252: 104.0}, r_cont_by_du=0.05, enforce_calendar=True)
    assert rep["after"]["calendar_violations"] == 0

    # Verifica estabilidade na emenda de caudas C^2 e maturidade interpolada (DU=189)
    svi_clean = _build_svi_surface()
    chim_surf = ChimeraSurface(
        {
            126: ChimeraSlice(svi_clean._slices[126], forward=100.0, T=0.5, k_left=-0.18, k_right=0.18),
            252: ChimeraSlice(svi_clean._slices[252], forward=104.0, T=1.0, k_left=-0.18, k_right=0.18),
        },
        slice_forwards={126: 100.0, 252: 104.0},
    )
    arb_chim = chim_surf.check_no_arbitrage(forward_by_du={126: 100.0, 252: 104.0}, r_cont_by_du=0.04)
    assert arb_chim["butterfly_violations"] == 0
    assert arb_chim["calendar_violations"] == 0
    interp_vols = chim_surf.get_vols(189, [75.0, 85.0, 102.0, 120.0, 145.0], forward=102.0)
    assert np.all(np.isfinite(interp_vols)) and np.all(interp_vols > 0.0)


def test_wing_asymptotics_c2_continuity_and_pure_lnm():
    svi_body = SVISlice(0.02, 0.04, -0.35, 0.0, 0.15, T=1.0)
    k0_r = 0.25
    eps = 1e-4
    w_grid = svi_body.total_variance(np.array([k0_r - 2 * eps, k0_r - eps, k0_r, k0_r + eps, k0_r + 2 * eps]))
    w0 = float(w_grid[2])
    s0 = float((w_grid[0] - 8 * w_grid[1] + 8 * w_grid[3] - w_grid[4]) / (12 * eps))
    c0 = float((-w_grid[0] + 16 * w_grid[1] - 30 * w_grid[2] + 16 * w_grid[3] - w_grid[4]) / (12 * eps * eps))

    wing_r = ExpQuadraticWing(k_anchor=k0_r, w0=w0, s0=s0, c0=c0, T=1.0, side="right")
    w_right, wp_right, wpp_right = wing_r.derivatives(np.array([k0_r]))
    assert math.isclose(float(w_right[0]), w0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(wp_right[0]), s0, rel_tol=0.0, abs_tol=1e-11)
    assert math.isclose(float(wpp_right[0]), c0, rel_tol=0.0, abs_tol=1e-10)

    # Limite de Roger Lee assintótico: |dw/dk| <= 2 em asas extremas
    far_ks = np.array([3.0, 3.01])
    far_w = wing_r.total_variance(far_ks)
    asymp_slope = float((far_w[1] - far_w[0]) / 0.01)
    assert 0.0 <= asymp_slope < 2.0

    # LNM pura ("none") equivale exatamente a use_wing_extrap=False
    sl_pure = LognormalMixtureSlice(
        [0.4, 0.35, 0.25], [0.90, 1.00, 1.12], [0.28, 0.18, 0.14], forward=100.0, T=0.5, wing_mode="none"
    )
    ks_probe = np.array([65.0, 80.0, 100.0, 125.0, 155.0])
    assert np.allclose(
        sl_pure.implied_vol(ks_probe),
        sl_pure.implied_vol(ks_probe, use_wing_extrap=False),
        atol=1e-12,
    )

    # Detecção honesta de excesso de inclinação em BloombergMixtureSurface.adjust_wings
    sl_steep = LognormalMixtureSlice([0.45, 0.35, 0.20], [0.80, 1.00, 1.25], [0.35, 0.20, 0.18], forward=100.0, T=0.5)
    bbg = BloombergMixtureSurface({126: sl_steep})
    rep_strict = bbg.adjust_wings(max_slope=0.005)
    # Se qualquer asa ultrapassou 0.005, passed deve refletir honestamente False e repaired True
    if any(max(s["raw_slope_left"], s["raw_slope_right"]) > 0.005 + 1e-9 for s in rep_strict["slices"]):
        assert rep_strict["passed"] is False
        assert any(s["repaired"] for s in rep_strict["slices"])
        assert all(s["slope_left"] <= 0.005 + 1e-9 and s["slope_right"] <= 0.005 + 1e-9 for s in rep_strict["slices"])


def test_dupire_local_vol_positivity_and_sofr_otm_nonzero_beta():
    surf = _build_svi_surface()
    lv = surf.dupire_local_vol_grid(
        forward_by_du={126: 100.0, 189: 102.0, 252: 104.0},
        r_cont_by_du=0.08,
        dus=[126, 189, 252],
        strikes=[85.0, 95.0, 100.0, 108.0, 120.0],
    )
    lv_mat = np.asarray(lv["local_vol"], dtype=np.float64)
    assert np.all(np.isfinite(lv_mat))
    assert np.all(lv_mat > 0.0)

    # Shifted-SABR com beta > 0 (beta=0.5) em strikes OTM
    fwd = 0.042
    shift = 0.02
    ks = fwd + np.array([-0.015, -0.008, -0.003, 0.0, 0.003, 0.008, 0.015])
    true_sl = ShiftedSABRSlice(0.038, 0.5, -0.18, 0.35, fwd, 1.5, shift=shift, vol_type="normal")
    mkt_vols = np.asarray(true_sl.implied_vol(ks), dtype=np.float64)
    fitted = ShiftedSABRSlice.fit(fwd, ks, mkt_vols, 1.5, beta=0.5, shift=shift, vol_type="normal")
    pred_vols = np.asarray(fitted.implied_vol(ks), dtype=np.float64)
    assert np.max(np.abs(pred_vols - mkt_vols)) < 1e-4

    # SOFR caplet stripping e swaption cube
    dc_crv = FlatCurve(0.043, day_count="ACT/365", compounding="continuous")
    cap_mats = [0.5, 1.0, 2.0]
    cap_spreads = [-0.015, -0.008, 0.0, 0.008, 0.015]
    flat_vols_mat = np.array([
        [0.0102, 0.0094, 0.0090, 0.0092, 0.0097],
        [0.0105, 0.0097, 0.0093, 0.0095, 0.0100],
        [0.0108, 0.0100, 0.0096, 0.0098, 0.0103],
    ], dtype=np.float64)
    stripped = SOFRCapletVolSurface.from_cap_quotes(
        cap_mats, cap_spreads, flat_vols_mat, dc_crv, beta=0.0, shift=0.02
    )
    assert np.all(np.isfinite([stripped.get_vol(1.0, strike_spread=sp) for sp in cap_spreads]))
    assert stripped.check_no_arbitrage()["passed"]


def test_exact_atm_and_multipoint_anchors():
    fwd = 100.0
    ks = np.linspace(80.0, 120.0, 9)
    k_logs = np.log(ks / fwd)
    base_vols = 0.22 + 0.12 * (k_logs ** 2) - 0.04 * k_logs
    atm_target = 0.235

    svi_a = SVISlice.fit(k_logs, base_vols, T=0.5, anchor_atm=True, atm_vol=atm_target)
    assert math.isclose(svi_a.implied_vol(0.0), atm_target, abs_tol=1e-10)

    sabr_a = SABRSlice.fit(fwd, ks, base_vols, T=0.5, beta=0.8, anchor_atm=True, atm_vol=atm_target)
    assert abs(sabr_a.implied_vol(fwd) - atm_target) < 1e-4

    sh_a = ShiftedSABRSlice.fit(0.04, 0.04 + np.linspace(-0.015, 0.015, 7), np.full(7, 0.0095), 1.0, anchor_atm=True, atm_vol=0.0098)
    assert abs(sh_a.implied_vol(0.04) - 0.0098) < 1e-5

    # Chimera com múltiplas âncoras exatas (ATM + asas)
    anc = [(88.0, 0.255), (100.0, atm_target), (114.0, 0.215)]
    chim_a = ChimeraSlice.fit(ks, base_vols, forward=fwd, T=0.5, body_model="svi", anchors=anc, anchor_in_log_moneyness=False)
    for ak, av in anc:
        assert abs(float(chim_a.implied_vol(ak)) - av) < 1e-10

    # Round-trip serialização ChimeraSlice e ChimeraSurface
    surf_a = ChimeraSurface({126: chim_a}, slice_forwards={126: fwd})
    surf_rt = ChimeraSurface.from_dict(surf_a.to_dict())
    assert np.allclose(surf_rt.get_vols(126, ks), surf_a.get_vols(126, ks), atol=1e-12)

    # validate_slice_out_of_sample suportando model='chimera' e 'bloomberg_mixture' com ancoragem
    is_c = ks >= fwd
    pxs = np.array([
        0.0  # calculado abaixo via SVI para consistência Black-76
        for _ in ks
    ], dtype=np.float64)
    from bz_pricing.core.options_core import black76_price_greeks as _b76

    pxs = np.array([_b76(fwd, float(k), 0.05, 0.5, float(v), bool(c))[0] for k, v, c in zip(ks, base_vols, is_c)])
    tps = ["CALL" if c else "PUT" for c in is_c]
    val_chim = validate_slice_out_of_sample(ks, pxs, tps, fwd, 0.05, 126, model="chimera", otm_only=False, anchor_atm=True)
    assert val_chim["rmse_vol_bps"] < 25.0
    assert abs(float(val_chim["slice"].implied_vol(fwd)) - 0.22) < 1e-10


def test_warm_start_parity_and_speedup():
    # 1. Vol fitters
    k_logs = np.linspace(-0.22, 0.22, 11)
    vols_d0 = 0.21 + 0.09 * (k_logs ** 2) - 0.03 * k_logs
    vols_d1 = vols_d0 + 0.002

    svi_cold = SVISlice.fit(k_logs, vols_d0, T=0.5)
    svi_cold_1 = SVISlice.fit(k_logs, vols_d1, T=0.5)
    svi_warm_1 = SVISlice.fit(k_logs, vols_d1, T=0.5, init_params=svi_cold)
    assert np.max(np.abs(np.asarray(svi_cold_1.implied_vol(k_logs)) - np.asarray(svi_warm_1.implied_vol(k_logs)))) < 1e-4

    # LNM warm start reduz nfev significativamente vs cold start
    fwd = 100.0
    ks = np.linspace(80.0, 120.0, 9)
    true_sl = LognormalMixtureSlice([0.35, 0.45, 0.20], [0.88, 1.00, 1.14], [0.22, 0.15, 0.11], forward=fwd, T=0.5)
    is_c = ks >= fwd
    pxs_0 = true_sl.option_prices_vec(ks, is_c, r_cont=0.05)
    lnm_d0 = LognormalMixtureSlice.fit(ks, pxs_0, ["CALL" if c else "PUT" for c in is_c], fwd, 0.05, 0.5, n_components=3, allow_default=False)

    pxs_1 = pxs_0 * 1.005
    lnm_cold = LognormalMixtureSlice.fit(ks, pxs_1, ["CALL" if c else "PUT" for c in is_c], fwd, 0.05, 0.5, n_components=3, allow_default=False)
    lnm_warm = LognormalMixtureSlice.fit(ks, pxs_1, ["CALL" if c else "PUT" for c in is_c], fwd, 0.05, 0.5, n_components=3, allow_default=False, init_params=lnm_d0)
    assert lnm_warm.fit_diagnostics["nfev"] <= lnm_cold.fit_diagnostics["nfev"]
    assert abs(lnm_warm.implied_vol(fwd) - lnm_cold.implied_vol(fwd)) < 1e-3

    # SOFR Swaption cube warm start
    sp_arr = np.linspace(-0.012, 0.012, 7)
    exps_c = [1.0, 2.0]
    tens_c = [2.0, 5.0]
    fwd_mat = np.full((2, 2), 0.042, dtype=np.float64)
    vols_cube = np.zeros((2, 2, len(sp_arr)), dtype=np.float64)
    for i, ex in enumerate(exps_c):
        s_ref = ShiftedSABRSlice(0.0085, 0.0, 0.08, 0.30, 0.042, ex, shift=0.02, vol_type="normal")
        v_row = np.asarray(s_ref.implied_vol(0.042 + sp_arr), dtype=np.float64)
        for j in range(len(tens_c)):
            vols_cube[i, j, :] = v_row
    cube_d0 = SOFRSwaptionVolCube.fit_from_quotes(exps_c, tens_c, sp_arr, vols_cube, fwd_mat, beta=0.0, shift=0.02, backend="sequential")
    cube_d1 = SOFRSwaptionVolCube.fit_from_quotes(exps_c, tens_c, sp_arr, vols_cube, fwd_mat, beta=0.0, shift=0.02, backend="sequential", warm_start=cube_d0)
    assert abs(cube_d1.get_vol(1.5, 3.0, strike_spread=0.005) - cube_d0.get_vol(1.5, 3.0, strike_spread=0.005)) < 1e-8

    # 2. Curves & bootstrap warm start
    t_ns = np.array([21.0, 63.0, 126.0, 252.0, 504.0, 1260.0])
    y_ns = np.array([0.11, 0.112, 0.115, 0.120, 0.124, 0.127])
    ns0 = NelsonSiegelCurve.fit(t_ns, y_ns)
    ns1 = NelsonSiegelCurve.fit(t_ns, y_ns + 0.001, initial_guess=ns0)
    assert np.max(np.abs(ns1.get_rates(t_ns) - (y_ns + 0.001))) < 2e-3

    sv0 = SvenssonCurve.fit(t_ns, y_ns)
    sv1 = SvenssonCurve.fit(t_ns, y_ns + 0.001, initial_guess=sv0)
    assert np.max(np.abs(sv1.get_rates(t_ns) - (y_ns + 0.001))) < 2e-3

    ois_p = [30, 90, 180, 360, 720, 1800]
    ois_r = [0.043, 0.044, 0.045, 0.046, 0.047, 0.048]
    c_ois_0 = bootstrap_ois_curve(ois_p, ois_r)
    c_ois_1 = bootstrap_ois_curve(ois_p, [r + 0.0005 for r in ois_r], initial_guess=c_ois_0)
    c_ois_cold = bootstrap_ois_curve(ois_p, [r + 0.0005 for r in ois_r])
    assert np.allclose(c_ois_1.get_rates(np.array(ois_p, dtype=float)), c_ois_cold.get_rates(np.array(ois_p, dtype=float)), atol=1e-12)

    ust_p = [180, 365, 730, 1825, 3650]
    ust_r = [0.042, 0.043, 0.044, 0.045, 0.046]
    c_ust_0 = bootstrap_treasury_curve(ust_p, ust_r)
    c_ust_1 = bootstrap_treasury_curve(ust_p, [r + 0.0005 for r in ust_r], initial_guess=c_ust_0)
    c_ust_cold = bootstrap_treasury_curve(ust_p, [r + 0.0005 for r in ust_r])
    assert np.allclose(c_ust_1.get_rates(np.array(ust_p, dtype=float)), c_ust_cold.get_rates(np.array(ust_p, dtype=float)), atol=1e-12)

    # 3. Instruments warm-start parity
    hz0 = HazardRateCurve.from_cds_quotes("2025-01-02", [1, 3, 5], [0.012, 0.016, 0.020], c_ois_0)
    hz_cold = HazardRateCurve.from_cds_quotes("2025-01-02", [1, 3, 5], [0.013, 0.017, 0.021], c_ois_0)
    hz_warm = HazardRateCurve.from_cds_quotes("2025-01-02", [1, 3, 5], [0.013, 0.017, 0.021], c_ois_0, initial_guess=hz0)
    assert np.allclose(hz_warm.lambda_nodes, hz_cold.lambda_nodes, atol=1e-11)

    ust = USTreasuryNoteBond("2030-05-15", coupon_rate=0.04, issue_date="2020-05-15")
    y_cold = ust.ytm_from_clean_price("2025-05-15", 98.5)
    y_warm = ust.ytm_from_clean_price("2025-05-15", 98.5, initial_guess=y_cold + 0.001)
    assert math.isclose(y_warm, y_cold, abs_tol=1e-11)

    offb = OffshoreBond("2030-05-15", coupon_rate=0.055, issue_date="2020-05-15")
    z_cold = offb.z_spread("2025-05-15", 99.0, c_ois_0)
    z_warm = offb.z_spread("2025-05-15", 99.0, c_ois_0, initial_guess=z_cold + 0.002)
    assert math.isclose(z_warm, z_cold, abs_tol=1e-10)

    cb = CallableBond("2030-05-15", coupon_rate=0.05, call_schedule=[("2027-05-15", 100.0)], issue_date="2020-05-15")
    oas_cold = cb.oas("2025-05-15", 99.5, 0.045, grid_steps=60)
    oas_warm = cb.oas("2025-05-15", 99.5, 0.045, grid_steps=60, initial_guess=oas_cold + 0.001)
    assert math.isclose(oas_warm, oas_cold, abs_tol=1e-9)

    cds = CDS("BRAZIL_5Y", "2030-06-20", running_coupon=0.01)
    sp_cold = cds.spread_from_upfront("2025-01-02", 0.04, 0.03)
    sp_warm = cds.spread_from_upfront("2025-01-02", 0.04, 0.03, initial_guess=sp_cold + 0.001)
    assert math.isclose(sp_warm, sp_cold, abs_tol=1e-10)

    deb = Debenture.from_schedule(
        ticker="TEST11",
        issue_date="2023-01-02",
        maturity_date="2028-01-03",
        indexador="PRE",
        coupon_rate=0.12,
        allow_download=False,
    )
    pu_d = deb.present_value("2025-01-02", 0.125)
    d_y_c = deb.ytm("2025-01-02", pu_d)
    d_y_w = deb.ytm("2025-01-02", pu_d, initial_guess=0.122)
    assert math.isclose(d_y_w, d_y_c, abs_tol=1e-9)
    deb_hz_c = deb.implied_hazard_rate("2025-01-02", pu_d * 0.96, 0.125)
    deb_hz_w = deb.implied_hazard_rate("2025-01-02", pu_d * 0.96, 0.125, initial_guess=deb_hz_c + 0.002)
    assert math.isclose(deb_hz_w, deb_hz_c, abs_tol=1e-8)
