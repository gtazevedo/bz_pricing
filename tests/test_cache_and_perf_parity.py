import datetime
import numpy as np
import pytest

import bz_pricing as bz
from bz_pricing.core.cache import (
    BoundedMemoryCache,
    cache_context,
    clear_caches,
    curve_fingerprint,
    get_cache_config,
    get_cache_stats,
    set_cache_config,
)
from bz_pricing.core.curves import FlatCurve, NelsonSiegelCurve, SimpleCurve, SpreadCurve, SvenssonCurve
from bz_pricing.core.derivatives_core import price_di1_scenarios_batch, price_sofr_futures_scenarios_batch
from bz_pricing.core.interpolators import (
    Exponential252Interpolator,
    FlatForward252Interpolator,
    FlatForward252LogInterpolator,
    Linear360Interpolator,
    LogCubicDiscountInterpolator,
    LogLinearDiscountInterpolator,
    MonotoneConvexInterpolator,
    PriceInterpolator,
)
from bz_pricing.core.options_core import (
    price_bachelier_scenarios_batch,
    price_black76_scenarios_batch,
    price_capfloor_scenarios_batch,
    price_options_scenarios_batch,
)
from bz_pricing.core.portfolio_core import (
    price_cashflow_matrix_scenarios_csr,
    reinterpolate_and_price_curve_scenarios_csr,
)
from bz_pricing.instruments import (
    CDS,
    DI1Future,
    EquityOption,
    FXOption,
    LTN,
    NTNF,
    OffshoreBond,
    PortfolioPricer,
    SOFRFuture,
    Swaption,
)
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet


def test_bounded_memory_cache_limits_eviction_and_config_flags():
    clear_caches()
    with cache_context(enabled=True, max_bytes=16_384, max_entries=64):
        cache = BoundedMemoryCache(max_bytes=16_384, max_entries=4)
        a_small = np.ones(100, dtype=np.float64)  # 800 B <= 16384//4
        assert cache.put("k1", a_small, a_small.nbytes)
        assert cache.put("k2", a_small, a_small.nbytes)
        assert cache.put("k3", a_small, a_small.nbytes)
        assert cache.put("k4", a_small, a_small.nbytes)
        assert cache.get("k1") is not None  # k1 agora é mais recente
        assert cache.put("k5", a_small, a_small.nbytes)  # evicta k2
        assert cache.get("k2") is None
        assert cache.stats()["evictions"] == 1

        # Entrada maior que 1/4 do teto é recusada para não expulsar itens úteis
        huge = np.ones(1000, dtype=np.float64)  # 8000 B > 4096
        assert not cache.put("huge", huge, huge.nbytes)
        assert cache.get("huge") is None

        t_nodes = np.array([21.0, 63.0, 126.0, 252.0, 504.0], dtype=np.float64)
        y_nodes = np.array([0.13, 0.128, 0.125, 0.122, 0.119], dtype=np.float64)
        crv_a = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(1, 1))
        crv_b = SimpleCurve(t_nodes, y_nodes + 0.01, FlatForward252Interpolator(1, 1))
        assert curve_fingerprint(crv_a) != curve_fingerprint(crv_b)

        base_dt = datetime.date(2026, 3, 18)
        pos = [
            {
                "ticker": f"L_{i}",
                "instrument": LTN(["2027-01-04", "2028-01-03", "2029-01-02"][i % 3]),
                "discount_rate": crv_a,
                "quantity": 100.0 + i,
            }
            for i in range(60)
        ]
        cfip_cached = PortfolioPricer.compile_fixed_income(pos, base_dt, use_cache=True)
        cfip_nocache = PortfolioPricer.compile_fixed_income(pos, base_dt, use_cache=False)
        np.testing.assert_allclose(cfip_cached.rates, cfip_nocache.rates, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(cfip_cached.price_arrays()[1], cfip_nocache.price_arrays()[1], atol=0.0, rtol=0.0)

        p_a = cfip_cached.reprice_with_curve(crv_b, return_df=False, use_cache=True)[1]
        p_b = cfip_nocache.reprice_with_curve(crv_b, return_df=False, use_cache=False)[1]
        np.testing.assert_allclose(p_a, p_b, atol=0.0, rtol=0.0)
        st = get_cache_stats()
        assert st["current_bytes"] <= get_cache_config().max_bytes

    clear_caches()
    assert get_cache_stats()["entries"] == 0
    assert isinstance(bz.get_cache_config(), bz.CacheConfig)


def test_interpolators_branchless_and_linear360_sorted_unsorted_parity():
    t_nodes = np.array([21.0, 63.0, 126.0, 126.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.1325, 0.1310, 0.1285, 0.1285, 0.1260, 0.1230, 0.1190], dtype=np.float64)
    dc_nodes = np.round(t_nodes * 365.0 / 252.0)

    q_sorted = np.linspace(0.0, 1600.0, 400, dtype=np.float64)
    q_unsorted = q_sorted.copy()
    rng = np.random.default_rng(77)
    rng.shuffle(q_unsorted)
    q_sec_s = np.round(q_sorted * 365.0 / 252.0)
    q_sec_u = np.round(q_unsorted * 365.0 / 252.0)

    specs = [
        (SimpleCurve(t_nodes, y_nodes, Exponential252Interpolator(0, 1)), False),
        (SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(1, 1)), False),
        (SimpleCurve(t_nodes, y_nodes, FlatForward252LogInterpolator(0, 0)), False),
        (SimpleCurve(t_nodes, 100.0 + y_nodes * 10.0, PriceInterpolator(1, 1)), False),
        (SimpleCurve(t_nodes, y_nodes, Linear360Interpolator(0, 0), t_sec_nodes=dc_nodes), True),
        (SimpleCurve(t_nodes, y_nodes, Linear360Interpolator(2, 2), t_sec_nodes=dc_nodes), True),
        (SimpleCurve(t_nodes, y_nodes, LogLinearDiscountInterpolator(0, 1, 365.0, "continuous")), False),
        (SimpleCurve(t_nodes, y_nodes, LogLinearDiscountInterpolator(0, 0, 252.0, "exponential")), False),
        (SimpleCurve(t_nodes, y_nodes, LogCubicDiscountInterpolator(0, 1, 365.0, "continuous")), False),
        (SimpleCurve(t_nodes, y_nodes, MonotoneConvexInterpolator(0, 1, 365.0, "continuous")), False),
        (SimpleCurve(t_nodes, y_nodes, MonotoneConvexInterpolator(0, 0, 252.0, "exponential")), False),
    ]

    for crv, needs_sec in specs:
        for q_arr, q_sec in ((q_sorted, q_sec_s if needs_sec else None), (q_unsorted, q_sec_u if needs_sec else None)):
            batch_v = crv.get_rates(q_arr, q_sec)
            scalar_v = np.array(
                [crv.get_rate(float(q_arr[i]), float(q_sec[i]) if q_sec is not None else 0.0) for i in range(len(q_arr))],
                dtype=np.float64,
            )
            np.testing.assert_allclose(batch_v, scalar_v, atol=1e-13, rtol=1e-13)


def test_compact_group_shifts_direct_col_scatter_and_template_dedup_parity():
    rng = np.random.default_rng(999)
    n_b = 120
    offsets = np.zeros(n_b + 1, dtype=np.int32)
    t_l, cf_l, r_l = [], [], []
    bases = np.empty(n_b, dtype=np.float64)
    comps = np.empty(n_b, dtype=np.int32)
    freqs = np.empty(n_b, dtype=np.int32)
    df_trs = np.empty(n_b, dtype=np.int32)
    fl_trs = np.empty(n_b, dtype=np.int32)
    fl_is_trs = np.empty(n_b, dtype=np.int32)
    pv_trs = np.empty(n_b, dtype=np.int32)
    qtys = rng.uniform(5.0, 80.0, size=n_b)
    gids = (np.arange(n_b) % 4).astype(np.int32)

    for k in range(n_b):
        m_k = 1 + (k % 5)
        t_l.append(np.sort(rng.integers(30, 1500, size=m_k)).astype(np.float64))
        cf_l.append(rng.uniform(20.0, 500.0, size=m_k))
        r_l.append(rng.uniform(0.05, 0.15, size=m_k))
        offsets[k + 1] = offsets[k] + m_k
        bases[k] = [252.0, 360.0, 365.0][k % 3]
        comps[k] = [0, 1, 2, 3][k % 4]
        freqs[k] = 1 + (k % 2)
        df_trs[k] = [-1, 9, 14][k % 3]
        fl_trs[k] = [-1, 6, 8][(k // 3) % 3]
        fl_is_trs[k] = k % 2
        pv_trs[k] = -1 if k % 2 == 0 else 6

    times_arr = np.concatenate(t_l)
    cf_arr = np.concatenate(cf_l)
    rate_arr = np.concatenate(r_l)
    n_scen = 50
    grp_sh = rng.normal(0.0, 0.015, size=(n_scen, 4))
    full_sh = np.ascontiguousarray(grp_sh[:, gids], dtype=np.float64)

    ref_mat, ref_tot = price_cashflow_matrix_scenarios_csr(
        offsets, times_arr, cf_arr, rate_arr, bases, comps, freqs,
        df_trs, fl_trs, fl_is_trs, pv_trs, qtys, full_sh, None, None, None, None,
    )

    n_cols = 200
    col_perm = rng.choice(n_cols, size=n_b, replace=False).astype(np.int32)
    dst_mat = np.zeros((n_scen, n_cols), dtype=np.float64)
    dst_tot = np.empty(n_scen, dtype=np.float64)
    price_cashflow_matrix_scenarios_csr(
        offsets, times_arr, cf_arr, rate_arr, bases, comps, freqs,
        df_trs, fl_trs, fl_is_trs, pv_trs, qtys, grp_sh,
        None, None, None, gids, None, None, None, None, None,
        None, None, dst_mat, dst_tot, True, col_perm,
    )
    np.testing.assert_allclose(dst_mat[:, col_perm], ref_mat, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(dst_tot, ref_tot, atol=0.0, rtol=0.0)

    # Validar kernels compactos/col_indices para DI1, SOFR, BSM, Black76 e Bachelier
    r_col = np.array([0, 1, 0, 0], dtype=np.int32)
    sp_col = np.array([0, 0, 1, 0], dtype=np.int32)
    v_col = np.array([0, 1, 2, 0], dtype=np.int32)
    uniq_i = np.array([0, 1, 2], dtype=np.int32)
    i2u = np.array([0, 1, 2, 0], dtype=np.int32)
    cols_dst = np.array([5, 1, 3, 2], dtype=np.int32)
    grp_r = rng.normal(0.0, 0.008, size=(30, 2))
    grp_sp = np.maximum(0.5, 1.0 + rng.normal(0.0, 0.05, size=(30, 2)))
    grp_v = np.maximum(0.02, rng.normal(0.25, 0.03, size=(30, 3)))

    is_call = np.array([1, 0, 1, 1], dtype=np.int32)
    is_am = np.array([0, 0, 1, 0], dtype=np.int32)
    S_a = np.array([40.0, 5.2, 42.0, 40.0], dtype=np.float64)
    K_a = np.array([40.0, 5.1, 41.0, 40.0], dtype=np.float64)
    r_a = np.array([0.12, 0.12, 0.12, 0.12], dtype=np.float64)
    q_a = np.array([0.02, 0.04, 0.02, 0.02], dtype=np.float64)
    T_a = np.array([0.5, 0.5, 0.75, 0.5], dtype=np.float64)
    qty_a = np.array([10.0, 100.0, 5.0, 25.0], dtype=np.float64)
    sig_3 = grp_v[:, v_col].copy()

    bsm_ref = price_options_scenarios_batch(
        is_call, is_am, S_a, K_a, r_a, q_a, T_a, qty_a,
        grp_sp[:, sp_col], grp_r[:, r_col], sig_3, 50,
    )
    bsm_dst = np.zeros((30, 8), dtype=np.float64)
    price_options_scenarios_batch(
        is_call, is_am, S_a, K_a, r_a, q_a, T_a, qty_a,
        grp_sp, grp_r, grp_v, 50, r_col, sp_col, v_col, uniq_i, i2u, cols_dst, bsm_dst,
    )
    np.testing.assert_allclose(bsm_dst[:, cols_dst], bsm_ref, atol=0.0, rtol=0.0)

    b76_ref = price_black76_scenarios_batch(
        is_call, S_a, S_a, np.array([1, 0, 1, 1], dtype=np.int32), K_a, r_a, T_a,
        np.array([1.0, 2.0, 1.0, 1.0]), qty_a, grp_sp[:, sp_col], grp_r[:, r_col], sig_3, 0,
    )
    b76_dst = np.zeros((30, 8), dtype=np.float64)
    price_black76_scenarios_batch(
        is_call, S_a, S_a, np.array([1, 0, 1, 1], dtype=np.int32), K_a, r_a, T_a,
        np.array([1.0, 2.0, 1.0, 1.0]), qty_a, grp_sp, grp_r, grp_v, 0,
        r_col, sp_col, v_col, None, None, cols_dst, b76_dst,
    )
    np.testing.assert_allclose(b76_dst[:, cols_dst], b76_ref, atol=0.0, rtol=0.0)

    bach_ref = price_bachelier_scenarios_batch(
        is_call, np.full(4, 0.12), np.array([0.12, 0.13, 0.11, 0.12]), np.full(4, 0.85),
        T_a, np.full(4, 1000.0), qty_a, grp_r[:, r_col], sig_3,
    )
    bach_dst = np.zeros((30, 8), dtype=np.float64)
    price_bachelier_scenarios_batch(
        is_call, np.full(4, 0.12), np.array([0.12, 0.13, 0.11, 0.12]), np.full(4, 0.85),
        T_a, np.full(4, 1000.0), qty_a, grp_r, grp_v, r_col, v_col, uniq_i, i2u, cols_dst, bach_dst,
    )
    np.testing.assert_allclose(bach_dst[:, cols_dst], bach_ref, atol=0.0, rtol=0.0)

    dus = np.array([252, 504, 756, 252], dtype=np.int32)
    di1_ref = price_di1_scenarios_batch(r_a, dus, qty_a, grp_r[:, r_col])
    di1_dst = np.zeros((30, 8), dtype=np.float64)
    price_di1_scenarios_batch(r_a, dus, qty_a, grp_r, r_col, uniq_i, i2u, cols_dst, di1_dst)
    np.testing.assert_allclose(di1_dst[:, cols_dst], di1_ref, atol=0.0, rtol=0.0)

    t1 = np.array([1.0, 1.25, 0.0, 1.0])
    t2 = t1 + 0.25
    df_s = np.exp(-0.045 * t1)
    df_e = np.exp(-0.045 * t2)
    sofr_ref = price_sofr_futures_scenarios_batch(
        t1, t2, df_s, df_e, np.array([1.0, 1.0, 1.005, 1.0]), np.full(4, 0.008),
        np.array([0, 0, 1, 0], dtype=np.int32), np.full(4, 2500.0), qty_a, np.full(4, 0.25),
        grp_r[:, r_col], 0.0,
    )
    sofr_dst = np.zeros((30, 8), dtype=np.float64)
    price_sofr_futures_scenarios_batch(
        t1, t2, df_s, df_e, np.array([1.0, 1.0, 1.005, 1.0]), np.full(4, 0.008),
        np.array([0, 0, 1, 0], dtype=np.int32), np.full(4, 2500.0), qty_a, np.full(4, 0.25),
        grp_r, 0.0, r_col, uniq_i, i2u, cols_dst, sofr_dst,
    )
    np.testing.assert_allclose(sofr_dst[:, cols_dst], sofr_ref, atol=0.0, rtol=0.0)


def test_scenarios_from_shocks_single_pass_and_multiasset_distinct_parity():
    rng = np.random.default_rng(2026)
    base_dt = datetime.date(2026, 3, 18)
    crv_pre = SimpleCurve(
        np.array([21.0, 252.0, 504.0, 1260.0], dtype=np.float64),
        np.array([0.132, 0.128, 0.124, 0.120], dtype=np.float64),
        FlatForward252Interpolator(1, 1),
    )
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")

    dict_shocks = [
        {
            "name": f"S_{i}",
            "rate_shift": float(rng.normal(0.0, 0.002)),
            "curve_shifts": {"PRE": float(rng.normal(0.0, 0.01)), "USD": float(rng.normal(0.0, 0.004))},
            "spot_shocks": {"PETR4": float(rng.normal(0.0, 0.05))},
            "vol_shifts": {"PETR4": float(rng.normal(0.0, 0.02))},
            "spread_shifts": {"CORP": float(rng.normal(0.0, 0.003))},
        }
        for i in range(40)
    ]
    obj_shocks = [MarketShock.from_dict(d) for d in dict_shocks]
    s_d = ScenarioSet.from_shocks(dict_shocks)
    s_o = ScenarioSet.from_shocks(obj_shocks)
    assert s_d.names == s_o.names
    np.testing.assert_allclose(s_d.rate_shift, s_o.rate_shift, atol=0.0, rtol=0.0)
    for k in s_d.curve_shifts:
        np.testing.assert_allclose(s_d.curve_shifts[k], s_o.curve_shifts[k], atol=0.0, rtol=0.0)

    # Carteira MultiAsset 100% heterogênea sem contratos duplicados
    pos = []
    for i in range(40):
        mat_fi = (base_dt + datetime.timedelta(days=120 + i * 30)).isoformat()
        pos.append({"ticker": f"LTN_{i}", "instrument": LTN(mat_fi), "discount_rate": crv_pre, "quantity": 10.0 + i, "curve_key": "PRE"})
        pos.append({"ticker": f"DI1_{i}", "instrument": DI1Future(f"DI1_{i}", mat_fi), "rate_or_curve": crv_pre, "contracts": -2.0 - (i % 3), "curve_key": "PRE"})
        pos.append({"ticker": f"EQ_{i}", "instrument": EquityOption(f"EQ_{i}", "2026-09-18", 35.0 + i * 0.25, "CALL"), "spot": 42.0, "pre_rate_or_curve": crv_pre, "vol": 0.28 + i * 0.002, "quantity": 100.0, "curve_key": "PRE", "spot_key": "PETR4", "vol_key": "PETR4"})
        pos.append({"ticker": f"CORP_{i}", "instrument": OffshoreBond("2030-05-15", coupon_rate=0.04 + i * 0.0005), "discount_rate": 0.06, "quantity": 50.0, "curve_key": "USD", "credit_key": "CORP"})

    cp = PortfolioPricer.compile(pos, base_dt, crr_steps=100)
    res_1 = cp.stress_scenarios(s_d, n_jobs=1, use_cache=True)
    res_4 = cp.stress_scenarios(s_d, n_jobs=4, use_cache=False)
    np.testing.assert_allclose(res_1["pv_matrix"], res_4["pv_matrix"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_1["total_pv_by_scenario"], res_4["total_pv_by_scenario"], atol=1e-11, rtol=1e-12)

    # Verifica CDS com grade DF x Hazard intercalada
    cds = CDS.from_tenor("BRAZ_5Y", base_dt, tenor_years=5.0, running_coupon=0.01, notional=2_000_000.0, side="BUY_PROTECTION")
    crv_cds = SimpleCurve(np.array([90.0, 365.0, 1095.0, 1825.0]), np.array([0.04, 0.043, 0.046, 0.048]), LogLinearDiscountInterpolator())
    p_cds = cds.price(base_dt, crv_cds, 0.015)
    assert np.isfinite(p_cds)


def test_cds_isda_compact_dedup_multipillar_and_overlap_parity():
    from bz_pricing.core.credit_core import cds_legs_isda, price_cds_batch, price_cds_scenarios_batch
    from bz_pricing.instruments.credit import HazardRateCurve

    disc_t = np.array([0.25, 1.0, 3.0, 5.0], dtype=np.float64)
    disc_df = np.exp(-np.array([0.04, 0.043, 0.045, 0.047]) * disc_t)
    hz_t = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    hz_l = np.array([0.014, 0.020, 0.026], dtype=np.float64)

    # Cronograma sobreposto força o caminho de fallback não fundido
    ov_s = np.array([0.0, 0.20, 0.45, 0.70], dtype=np.float64)
    ov_e = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    ov_a = np.full(4, 0.253)
    res_ov = cds_legs_isda(ov_s, ov_e, ov_a, disc_t, disc_df, hz_t, hz_l, 0.0, 1.0, 0.01, 1e6, 0.01, 0.4, 0.02, 0.001, True, True)
    assert all(np.isfinite(v) for v in res_ov)

    base_dt = datetime.date(2024, 6, 15)
    crv_usd = SimpleCurve(disc_t * 365.0, np.array([0.04, 0.043, 0.045, 0.047]), LogLinearDiscountInterpolator())
    hz_mp = HazardRateCurve([365, 1095, 1825], hz_l, recovery_rate=0.40, day_count="ACT/365")

    # Carteira mista com duplicatas (buy/sell) e curva multi-pilar
    pos = [
        {"ticker": "C0", "instrument": CDS.from_tenor("C0", base_dt, tenor_years=5.0, running_coupon=0.01, side="BUY_PROTECTION"), "discount_curve": crv_usd, "spread": 0.016, "quantity": 2.0, "curve_key": "USD", "credit_key": "CDX"},
        {"ticker": "C1", "instrument": CDS.from_tenor("C1", base_dt, tenor_years=5.0, running_coupon=0.01, side="SELL_PROTECTION"), "discount_curve": crv_usd, "spread": 0.016, "quantity": 3.0, "curve_key": "USD", "credit_key": "CDX"},
        {"ticker": "C2", "instrument": CDS.from_tenor("C2", base_dt, tenor_years=5.0, running_coupon=0.01, side="BUY_PROTECTION"), "discount_curve": crv_usd, "hazard_curve": hz_mp, "quantity": 1.5, "curve_key": "USD", "credit_key": "ISS"},
    ]
    cp = PortfolioPricer.compile(pos, base_dt)
    rng = np.random.default_rng(11)
    m = 30
    scen = ScenarioSet(
        names=[f"S_{s}" for s in range(m)],
        rate_shift=rng.normal(0.0, 0.003, m),
        spread_shift=rng.normal(0.0, 0.002, m),
        spread_shifts={"ISS": rng.normal(0.0, 0.004, m)},
        recovery_shift=rng.normal(0.0, 0.04, m),
    )
    res_1 = cp.stress_scenarios(scen, n_jobs=1)
    res_4 = cp.stress_scenarios(scen, n_jobs=4)
    np.testing.assert_allclose(res_1["pv_matrix"], res_4["pv_matrix"], atol=1e-12, rtol=1e-12)
    # C0 e C1 possuem mesmo spread e nominal unitário: razão de PV deve ser -3/2 exatamente
    np.testing.assert_allclose(res_1["pv_matrix"][:, 1], -1.5 * res_1["pv_matrix"][:, 0], atol=1e-11, rtol=1e-12)

    # Verifica convergência exata do deslocamento paralelo no par spread multi-pilar
    cs = cp.cds_soa
    base_res = price_cds_batch(
        cs["notional_eff"][2:3], cs["running_coupon"][2:3], cs["recovery_rate"][2:3], cs["side_sign"][2:3],
        cs["t_prot_start"][2:3], cs["t_prot_end"][2:3], cs["t_settle"][2:3], cs["acc_alpha"][2:3], cs["base_par_spread"][2:3],
        cs["accrued_on_default"][2:3], cs["half_day_bias"][2:3],
        np.array([0, cs["sched_offsets"][3] - cs["sched_offsets"][2]], dtype=np.int32),
        cs["sched_t_start"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        cs["sched_t_end"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        cs["sched_alpha"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        np.array([0, cs["df_offsets"][3] - cs["df_offsets"][2]], dtype=np.int32),
        cs["df_t_grid"][cs["df_offsets"][2]:cs["df_offsets"][3]],
        cs["df_vals"][cs["df_offsets"][2]:cs["df_offsets"][3]],
        np.array([0, cs["hz_offsets"][3] - cs["hz_offsets"][2]], dtype=np.int32),
        cs["hz_t_nodes"][cs["hz_offsets"][2]:cs["hz_offsets"][3]],
        cs["hz_lambdas"][cs["hz_offsets"][2]:cs["hz_offsets"][3]],
        np.array([0.0]), np.array([0.0]), np.array([0.0]), False,
    )
    sh_res = price_cds_batch(
        cs["notional_eff"][2:3], cs["running_coupon"][2:3], cs["recovery_rate"][2:3], cs["side_sign"][2:3],
        cs["t_prot_start"][2:3], cs["t_prot_end"][2:3], cs["t_settle"][2:3], cs["acc_alpha"][2:3], cs["base_par_spread"][2:3],
        cs["accrued_on_default"][2:3], cs["half_day_bias"][2:3],
        np.array([0, cs["sched_offsets"][3] - cs["sched_offsets"][2]], dtype=np.int32),
        cs["sched_t_start"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        cs["sched_t_end"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        cs["sched_alpha"][cs["sched_offsets"][2]:cs["sched_offsets"][3]],
        np.array([0, cs["df_offsets"][3] - cs["df_offsets"][2]], dtype=np.int32),
        cs["df_t_grid"][cs["df_offsets"][2]:cs["df_offsets"][3]],
        cs["df_vals"][cs["df_offsets"][2]:cs["df_offsets"][3]],
        np.array([0, cs["hz_offsets"][3] - cs["hz_offsets"][2]], dtype=np.int32),
        cs["hz_t_nodes"][cs["hz_offsets"][2]:cs["hz_offsets"][3]],
        cs["hz_lambdas"][cs["hz_offsets"][2]:cs["hz_offsets"][3]],
        np.array([0.0]), np.array([0.0045]), np.array([0.0]), False,
    )
    assert abs((sh_res[5][0] - base_res[5][0]) - 0.0045) < 1e-11

    # Chamada direta sem índices compactos vs com índices compactos + buffer externo
    r_f = np.repeat(scen.rate_shift[:, None], 3, axis=1)
    sp_f = np.column_stack([scen.spread_shift, scen.spread_shift, scen.spread_shift + scen.spread_shifts["ISS"]])
    rec_f = np.repeat(scen.recovery_shift[:, None], 3, axis=1)
    ref_m, ref_t = price_cds_scenarios_batch(
        cs["notional_eff"], cs["qty"], cs["running_coupon"], cs["recovery_rate"], cs["side_sign"],
        cs["t_prot_start"], cs["t_prot_end"], cs["t_settle"], cs["acc_alpha"], cs["base_par_spread"],
        cs["accrued_on_default"], cs["half_day_bias"],
        cs["sched_offsets"], cs["sched_t_start"], cs["sched_t_end"], cs["sched_alpha"],
        cs["df_offsets"], cs["df_t_grid"], cs["df_vals"],
        cs["hz_offsets"], cs["hz_t_nodes"], cs["hz_lambdas"],
        r_f, sp_f, rec_f,
    )
    np.testing.assert_allclose(res_1["pv_matrix"], ref_m, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_1["total_pv_by_scenario"], ref_t, atol=1e-11, rtol=1e-12)


def test_crr_american_stack_heap_and_scenario_price_only_parity():
    from bz_pricing.core.options_core import (
        crr_american_discrete_div_price_greeks,
        crr_american_price,
        crr_american_price_greeks,
    )

    for steps in (100, 512, 550):
        for is_call in (True, False):
            px = crr_american_price(100.0, 102.0, 0.09, 0.03, 0.85, 0.31, is_call, steps)
            gr = crr_american_price_greeks(100.0, 102.0, 0.09, 0.03, 0.85, 0.31, is_call, steps)
            assert abs(px - gr[0]) < 1e-13
            assert all(np.isfinite(x) for x in gr)

    # Limiar 512 -> 513 (pilha vs heap) com dividendos discretos
    g_512 = crr_american_discrete_div_price_greeks(
        100.0, 98.0, 0.08, 0.01, 1.0, 0.30, False, 512,
        np.array([0.25, 0.75]), np.array([1.1, 1.1]), np.array([0.5]), np.array([0.02]),
    )
    g_520 = crr_american_discrete_div_price_greeks(
        100.0, 98.0, 0.08, 0.01, 1.0, 0.30, False, 520,
        np.array([0.25, 0.75]), np.array([1.1, 1.1]), np.array([0.5]), np.array([0.02]),
    )
    assert abs(g_512[0] - g_520[0]) < 0.01

    is_call = np.array([0, 1, 0, 1], dtype=np.int32)
    is_am = np.ones(4, dtype=np.int32)
    S_a = np.full(4, 50.0)
    K_a = np.array([52.0, 48.0, 52.0, 48.0])
    r_a = np.full(4, 0.11)
    q_a = np.full(4, 0.02)
    T_a = np.full(4, 0.6)
    qty_a = np.array([10.0, 20.0, 30.0, 40.0])
    rng = np.random.default_rng(321)
    sp_m = rng.uniform(0.85, 1.15, size=(12, 4))
    r_sh = rng.normal(0.0, 0.01, size=(12, 4))
    vol_m = rng.uniform(0.20, 0.40, size=(12, 4))
    pv_mat = price_options_scenarios_batch(is_call, is_am, S_a, K_a, r_a, q_a, T_a, qty_a, sp_m, r_sh, vol_m, 150)
    for s in range(12):
        for j in range(4):
            ref = crr_american_price(S_a[j] * sp_m[s, j], K_a[j], r_a[j] + r_sh[s, j], q_a[j], T_a[j], vol_m[s, j], bool(is_call[j]), 150) * qty_a[j]
            assert abs(pv_mat[s, j] - ref) < 1e-12


def test_hw1f_precomputed_tree_vol_grouping_and_callable_dedup_parity():
    from bz_pricing import CallableBond, PutableBond
    from bz_pricing.core.short_rate_core import hw1f_bond_price, hw1f_bond_scenarios_batch

    base_dt = datetime.date(2026, 6, 15)
    cb_a = CallableBond(
        maturity_date="2031-06-15", coupon_rate=0.06, issue_date="2026-06-15",
        call_schedule=[("2028-06-15", 100.0), ("2029-06-15", 100.0)],
        day_count="ACT/365", calendar_name="WeekendsOnly",
    )
    cb_b = CallableBond(
        maturity_date="2031-06-15", coupon_rate=0.06, issue_date="2026-06-15",
        call_schedule=[("2028-06-15", 100.0), ("2029-06-15", 100.0)],
        day_count="ACT/365", calendar_name="WeekendsOnly",
    )
    pb_a = PutableBond(
        maturity_date="2031-06-15", coupon_rate=0.045, issue_date="2026-06-15",
        put_schedule=[("2028-06-15", 99.5)],
        day_count="ACT/365", calendar_name="WeekendsOnly",
    )
    pos = [
        {"ticker": "CB0", "instrument": cb_a, "discount_curve": 0.05, "quantity": 5.0, "sigma": 0.012, "mean_reversion": 0.03, "oas": 0.002, "grid_steps": 80, "curve_key": "USD", "credit_key": "CORP", "vol_key": "V"},
        {"ticker": "CB1", "instrument": cb_b, "discount_curve": 0.05, "quantity": 10.0, "sigma": 0.012, "mean_reversion": 0.03, "oas": 0.002, "grid_steps": 80, "curve_key": "USD", "credit_key": "CORP", "vol_key": "V"},
        {"ticker": "PB0", "instrument": pb_a, "discount_curve": 0.05, "quantity": 7.0, "sigma": 0.012, "mean_reversion": 0.03, "oas": 0.001, "grid_steps": 80, "curve_key": "USD", "credit_key": "CORP", "vol_key": "V"},
    ]
    cp = PortfolioPricer.compile(pos, base_dt)
    rng = np.random.default_rng(707)
    m = 36
    v_lvls = np.array([0.0, 0.002, -0.002, 0.003], dtype=np.float64)
    scen = ScenarioSet(
        names=[f"S_{i}" for i in range(m)],
        rate_shift=rng.normal(0.0, 0.004, m),
        spread_shifts={"CORP": rng.normal(0.0, 0.002, m)},
        vol_shift=v_lvls[np.arange(m) % 4],
    )
    res_1 = cp.stress_scenarios(scen, n_jobs=1)
    res_4 = cp.stress_scenarios(scen, n_jobs=4)
    np.testing.assert_allclose(res_1["pv_matrix"], res_4["pv_matrix"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_1["pv_matrix"][:, 1], 2.0 * res_1["pv_matrix"][:, 0], atol=1e-12, rtol=1e-12)

    # Verifica agrupamento de vol_shifts + buffer externo contra avaliação individual cenário a cenário
    it0 = cp.callable_soa["items"][0]
    r_v = scen.rate_shift
    sp_v = scen.spread_shifts["CORP"]
    v_v = scen.vol_shift
    buf_out = np.empty((m, 3), dtype=np.float64)
    hw1f_bond_scenarios_batch(
        it0["t_grid"], it0["dfs_grid"], it0["cf_grid"],
        it0["call_active"], it0["call_dirty"], it0["put_active"], it0["put_dirty"],
        it0["mean_reversion"], it0["sigma"], it0["oas"],
        r_v, sp_v, v_v, 5.0, buf_out, 0,
    )
    np.testing.assert_allclose(buf_out[:, 0], res_1["pv_matrix"][:, 0], atol=1e-12, rtol=1e-12)
    for s in range(0, m, 5):
        ref_d, _ = hw1f_bond_price(
            it0["t_grid"], it0["dfs_grid"], it0["cf_grid"],
            it0["call_active"], it0["call_dirty"], it0["put_active"], it0["put_dirty"],
            it0["mean_reversion"], max(1e-8, it0["sigma"] + v_v[s]), it0["oas"] + r_v[s] + sp_v[s],
        )
        assert abs(buf_out[s, 0] - ref_d * 5.0) < 1e-11


def test_capfloor_direct_csr_reduction_and_dedup_parity():
    from bz_pricing import CapFloor
    from bz_pricing.core.options_core import price_capfloor_scenarios_batch

    base_dt = datetime.date(2026, 3, 18)
    crv_pre = SimpleCurve(
        np.array([21.0, 252.0, 504.0, 1008.0], dtype=np.float64),
        np.array([0.132, 0.128, 0.124, 0.120], dtype=np.float64),
        FlatForward252Interpolator(1, 1),
    )
    fix_dts = [base_dt + datetime.timedelta(days=90 * k) for k in range(1, 7)]
    pay_dts = [d + datetime.timedelta(days=90) for d in fix_dts]

    # Inclui duplicatas estruturais com quantidades distintas em Bachelier e Black-76
    pos = []
    for i, (mdl, qty, v_sh) in enumerate([
        ("black76", 2.0, 0.25),
        ("black76", 5.0, 0.25),
        ("bachelier", 3.0, 0.015),
        ("bachelier", -4.0, 0.015),
    ]):
        opt = CapFloor(f"CF_{i}", fix_dts, pay_dts, strike_rate=0.12, option_type="CALL" if i % 2 == 0 else "PUT")
        pos.append({
            "ticker": f"CF_{i}", "instrument": opt, "model": mdl,
            "pre_rate_or_curve": crv_pre, "vol": v_sh, "quantity": qty,
            "curve_key": "PRE", "vol_key": f"V_{mdl}",
        })
    # Força duas idênticas em black76 (mesmo strike e tipo CALL)
    opt_dup = CapFloor("CF_DUP", fix_dts, pay_dts, strike_rate=0.12, option_type="CALL")
    pos.append({
        "ticker": "CF_DUP", "instrument": opt_dup, "model": "black76",
        "pre_rate_or_curve": crv_pre, "vol": 0.25, "quantity": 7.0,
        "curve_key": "PRE", "vol_key": "V_black76",
    })
    cp = PortfolioPricer.compile(pos, base_dt)

    rng = np.random.default_rng(515)
    m = 30
    scen = ScenarioSet(
        names=[f"S_{i}" for i in range(m)],
        rate_shift=rng.normal(0.0, 0.008, m),
        vol_shift=rng.normal(0.0, 0.002, m),
        vol_rel_shift=rng.normal(0.0, 0.05, m),
        vol_shifts={"V_black76": rng.normal(0.0, 0.01, m), "V_bachelier": rng.normal(0.0, 0.001, m)},
    )
    res_1 = cp.stress_scenarios(scen, n_jobs=1)
    res_4 = cp.stress_scenarios(scen, n_jobs=4)
    np.testing.assert_allclose(res_1["pv_matrix"], res_4["pv_matrix"], atol=1e-12, rtol=1e-12)
    # CF_0 (qty 2.0) e CF_DUP (qty 7.0) compartilham o mesmo template CALL black76
    np.testing.assert_allclose(res_1["pv_matrix"][:, 4], 3.5 * res_1["pv_matrix"][:, 0], atol=1e-11, rtol=1e-12)

    # Verifica price_capfloor_scenarios_batch diretamente contra expansão per-caplet + reduceat
    for is_bach, mk, vk in ((True, "bachelier", "V_bachelier"), (False, "black76", "V_black76")):
        blk = cp.capfloor_soa[mk]
        v_add = (scen.vol_shift + scen.vol_shifts[vk])[:, None] * np.ones((1, len(blk["indices"])))
        r_m = scen.rate_shift[:, None] * np.ones((1, len(blk["indices"])))
        direct = price_capfloor_scenarios_batch(
            blk["offsets"], blk["is_call"], blk["F"], blk["K"], blk["df_pay"],
            blk["t_fix"], blk["scale"], blk["vol"], blk["qty"],
            r_m, v_add, scen.vol_rel_shift, is_bach,
        )
        np.testing.assert_allclose(res_1["pv_matrix"][:, blk["indices"]], direct, atol=1e-11, rtol=1e-12)


def test_secondary_fi_parallel_curve_base_and_credit_cashflows_parity():
    from bz_pricing.core.credit_core import compute_credit_cashflows
    from bz_pricing.core.portfolio_core import price_cashflow_portfolio_csr, price_cashflow_scenarios_csr

    base_dt = datetime.date(2026, 3, 18)
    t_nodes = np.array([21.0, 126.0, 252.0, 504.0, 1008.0], dtype=np.float64)
    y_nodes = np.array([0.132, 0.128, 0.125, 0.122, 0.119], dtype=np.float64)
    crv_ff = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(1, 1))
    crv_mc = SimpleCurve(t_nodes, y_nodes, MonotoneConvexInterpolator())

    pos = [
        {"ticker": f"L_{i}", "instrument": LTN(["2027-01-04", "2028-01-03", "2029-01-02"][i % 3]), "discount_rate": crv_ff, "quantity": 15.0 + (i % 5)}
        for i in range(60)
    ] + [
        {"ticker": f"F_{i}", "instrument": NTNF(["2027-07-01", "2029-01-02"][i % 2], coupon_rate=0.10), "discount_rate": crv_ff, "quantity": 8.0 + (i % 3)}
        for i in range(60)
    ]
    cfip = PortfolioPricer.compile_fixed_income(pos, base_dt)

    shifts = np.linspace(-0.015, 0.015, 25, dtype=np.float64)
    r_par1 = cfip.stress_parallel(shifts, n_jobs=1, use_cache=True)
    r_par4 = cfip.stress_parallel(shifts, n_jobs=4, use_cache=False)
    np.testing.assert_allclose(r_par1["pv_matrix"], r_par4["pv_matrix"], atol=1e-12, rtol=1e-12)
    assert abs(r_par1["base_pv"] - float(np.sum(cfip.price_arrays(0.0)[1]))) < 1e-10

    # Valida delegação direta de price_cashflow_scenarios_csr contra price_cashflow_portfolio_csr
    direct_m, direct_t = price_cashflow_scenarios_csr(
        cfip.offsets, cfip.times, cfip.cashflows, cfip.rates,
        cfip.day_count_bases, cfip.compoundings, cfip.freqs,
        cfip.df_truncs, cfip.flow_truncs, cfip.flow_is_truncs, cfip.pv_truncs,
        cfip.quantities, shifts, cfip.post_scales, cfip.final_truncs,
    )
    np.testing.assert_allclose(r_par1["pv_matrix"], direct_m, atol=0.0, rtol=0.0)
    for s_i, sh in enumerate(shifts[::6]):
        ref_pv = price_cashflow_portfolio_csr(
            cfip.offsets, cfip.times, cfip.cashflows, cfip.rates,
            cfip.day_count_bases, cfip.compoundings, cfip.freqs,
            cfip.df_truncs, cfip.flow_truncs, cfip.flow_is_truncs, cfip.pv_truncs,
            cfip.quantities, float(sh), cfip.post_scales, cfip.final_truncs,
        )[1]
        np.testing.assert_allclose(direct_m[s_i * 6], ref_pv, atol=1e-11, rtol=1e-12)

    # Valida base_pv em stress_curve_scenarios consistente com reprice_with_curve
    y_sc = y_nodes[None, :] + np.array([[0.0], [0.005], [-0.005]], dtype=np.float64)
    for crv in (crv_ff, crv_mc):
        res_c = cfip.stress_curve_scenarios(crv, y_sc, n_jobs=1, use_cache=True)
        np.testing.assert_allclose(res_c["pnl_matrix"][0], 0.0, atol=1e-12)
        ref_b = cfip.reprice_with_curve(crv, return_df=False)[1]
        np.testing.assert_allclose(res_c["pv_matrix"][0], ref_b, atol=1e-11, rtol=1e-12)

    # Verifica compute_credit_cashflows (DI+ e IPCA/PRE)
    du_d = np.array([21, 147, 273, 399], dtype=np.int32)
    yf_p = np.array([21, 126, 126, 126], dtype=np.float64) / 252.0
    perc = np.array([0.0, 0.0, 0.0, 100.0], dtype=np.float64)
    ev_c = np.array([0, 0, 0, 2], dtype=np.int32)
    _, fl_di, _, df_di, pv_di, met_di = compute_credit_cashflows(
        du_d, yf_p, perc, ev_c, np.full(4, 0.02), np.full(4, 0.125),
        1000.0, 1.01, 0.02, 1.0, 1e8, False, True, False, False,
    )
    assert met_di[0] > 0.0
    np.testing.assert_allclose(pv_di, fl_di / df_di, atol=1e-12, rtol=1e-12)


def test_compiled_portfolio_base_pv_only_cache_and_american_parallel_parity():
    from bz_pricing import CallableBond, CapFloor, PutableBond

    base_dt = datetime.date(2026, 3, 18)
    crv_usd = FlatCurve(0.045, day_count="ACT/365", compounding="continuous")
    pos = [
        {"ticker": "LTN", "instrument": LTN("2027-07-01"), "discount_rate": 0.125, "quantity": 100.0},
        {"ticker": "NTNF", "instrument": NTNF("2029-01-02", coupon_rate=0.10), "discount_rate": 0.130, "quantity": 50.0},
        {"ticker": "DI1", "instrument": DI1Future("DI1F28", "2028-01-03"), "rate_or_curve": 0.125, "contracts": 5.0},
        {"ticker": "SOFR", "instrument": SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15"), "sofr_curve": 0.042, "contracts": 2.0, "sigma_n": 0.009},
        {"ticker": "EQ_E", "instrument": EquityOption("PETR4_C", "2026-09-18", 38.0, "CALL"), "spot": 40.0, "pre_rate_or_curve": 0.12, "vol": 0.30, "quantity": 25.0, "spot_key": "EQ", "vol_key": "EQ"},
        {"ticker": "EQ_A", "instrument": EquityOption("VALE3_P", "2026-12-18", 58.0, "PUT", exercise="AMERICAN"), "spot": 55.0, "pre_rate_or_curve": 0.12, "carry_or_div_yield": 0.02, "vol": 0.32, "quantity": 15.0, "spot_key": "EQ2", "vol_key": "EQ2"},
        {"ticker": "FX", "instrument": FXOption("USDBRL_C", "2026-09-18", 5.20, "CALL"), "spot_ptax": 5.15, "pre_rate_or_curve": 0.12, "cupom_limpo_or_curve": 0.04, "vol": 0.15, "quantity": 20.0},
        {"ticker": "SWP_N", "instrument": Swaption("SWP_N", "2027-10-30", swap_maturity_date="2032-10-30", strike_rate=0.045, option_type="PAYER", notional=1_000_000.0, calendar_name="US", day_count="ACT/360"), "model": "bachelier", "pre_rate_or_curve": 0.044, "vol": 0.0085, "quantity": 1.0},
        {"ticker": "SWP_B", "instrument": Swaption("SWP_B", "2027-10-30", swap_maturity_date="2030-10-30", strike_rate=0.115, option_type="RECEIVER", notional=1_000_000.0), "model": "black76", "pre_rate_or_curve": 0.120, "vol": 0.22, "quantity": 1.0},
        {"ticker": "CAP_B", "instrument": CapFloor("CAP_B", ["2027-01-04", "2027-04-01"], ["2027-04-01", "2027-07-01"], strike_rate=0.115, option_type="CAP"), "model": "black76", "pre_rate_or_curve": 0.122, "vol": 0.24, "quantity": 1.0},
        {"ticker": "FLR_N", "instrument": CapFloor("FLR_N", ["2027-01-04", "2027-04-01"], ["2027-04-01", "2027-07-01"], strike_rate=0.042, option_type="FLOOR", calendar_name="US", day_count="ACT/360"), "model": "bachelier", "pre_rate_or_curve": 0.041, "vol": 0.009, "quantity": 1.0},
        {"ticker": "CDS0", "instrument": CDS.from_tenor("CDS0", base_dt, tenor_years=5.0, running_coupon=0.01, notional=1_000_000.0), "discount_curve": crv_usd, "spread": 0.015, "quantity": 1.0},
        {"ticker": "CB0", "instrument": CallableBond(maturity_date="2031-06-15", coupon_rate=0.06, issue_date="2026-03-18", call_schedule=[("2028-06-15", 100.0)], day_count="ACT/365", calendar_name="WeekendsOnly"), "discount_curve": 0.05, "quantity": 5.0, "sigma": 0.012, "grid_steps": 60},
        {"ticker": "PB0", "instrument": PutableBond(maturity_date="2031-06-15", coupon_rate=0.045, issue_date="2026-03-18", put_schedule=[("2028-06-15", 99.5)], day_count="ACT/365", calendar_name="WeekendsOnly"), "discount_curve": 0.05, "quantity": 4.0, "sigma": 0.012, "grid_steps": 60},
    ]
    cp = PortfolioPricer.compile(pos, base_dt, crr_steps=120)
    clear_caches()
    with cache_context(enabled=True):
        pv_nocache = cp._base_pv_vec(use_cache=False)
        np.testing.assert_allclose(pv_nocache, cp._eval_arrays(0.0)[1], atol=1e-11, rtol=1e-12)
        pv_cached_1 = cp._base_pv_vec(use_cache=True)
        assert cp._base_pv_cache is not None
        pv_cached_2 = cp._base_pv_vec(use_cache=True)
        assert pv_cached_2 is pv_cached_1
        np.testing.assert_allclose(pv_cached_2, pv_nocache, atol=0.0, rtol=0.0)
        clear_caches()
        pv_after_clear = cp._base_pv_vec(use_cache=True)
        assert pv_after_clear is not pv_cached_1
        np.testing.assert_allclose(pv_after_clear, pv_nocache, atol=0.0, rtol=0.0)

    # Verifica despacho paralelo para opções americanas CRR em bsm_soa
    am_pos = [
        {"ticker": f"AM_{i}", "instrument": EquityOption(f"AM_{i}", "2026-12-18", 35.0 + i * 0.5, "PUT", exercise="AMERICAN"), "spot": 40.0, "pre_rate_or_curve": 0.12, "vol": 0.30, "quantity": 10.0, "spot_key": f"S_{i % 3}", "vol_key": f"S_{i % 3}"}
        for i in range(10)
    ]
    cp_am = PortfolioPricer.compile(am_pos, base_dt, crr_steps=120)
    rng = np.random.default_rng(888)
    m = 30
    scen = ScenarioSet(
        names=[f"S_{k}" for k in range(m)],
        rate_shift=rng.normal(0.0, 0.01, m),
        spot_shocks={f"S_{k}": rng.normal(0.0, 0.04, m) for k in range(3)},
    )
    r1 = cp_am.stress_scenarios(scen, n_jobs=1, use_cache=False)
    r4 = cp_am.stress_scenarios(scen, n_jobs=4, use_cache=False)
    np.testing.assert_allclose(r1["pv_matrix"], r4["pv_matrix"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(r1["base_pv"], r4["base_pv"], atol=1e-12, rtol=1e-12)


def test_batch_utils_validation_and_non_contiguous_views():
    """Garante validações de buffers/_batch_utils e paridade com fatias não contíguas `[::2]`."""
    n_scen = 3
    n_inst = 2

    # --- 1) DI1: validação de buffers e paridade com views estrideadas ---
    di_rates = np.array([0.11, 0.11], dtype=np.float64)
    di_dus = np.array([252, 252], dtype=np.int32)
    di_qty_contig = np.array([10.0, 25.0], dtype=np.float64)
    di_qty_strided = np.array([10.0, 999.0, 25.0, 999.0], dtype=np.float64)[::2]
    assert not di_qty_strided.flags.c_contiguous
    di_shifts = np.array([[0.001, 0.002], [-0.002, 0.001], [0.0, -0.003]], dtype=np.float64)
    r_idx_contig = np.array([0, 0], dtype=np.int32)
    r_idx_strided = np.array([0, 99, 0, 99], dtype=np.int32)[::2]
    u_idx_contig = np.array([0], dtype=np.int32)
    u_idx_strided = np.array([0, 99], dtype=np.int32)[::2]
    i2u_contig = np.array([0, 0], dtype=np.int32)
    i2u_strided = np.array([0, 99, 0, 99], dtype=np.int32)[::2]
    col_contig = np.array([1, 3], dtype=np.int32)
    col_strided = np.array([1, 99, 3, 99], dtype=np.int32)[::2]

    with pytest.raises(ValueError):
        price_di1_scenarios_batch(
            di_rates, di_dus, di_qty_contig, di_shifts,
            out_mat_buf=np.empty((n_scen - 1, n_inst), dtype=np.float64),
        )
    with pytest.raises(ValueError):
        price_di1_scenarios_batch(
            di_rates, di_dus, di_qty_contig, di_shifts,
            out_mat_buf=np.empty((n_scen, n_inst - 1), dtype=np.float64),
        )
    with pytest.raises(ValueError):
        price_di1_scenarios_batch(
            di_rates, di_dus, di_qty_contig, di_shifts,
            col_indices=np.array([0], dtype=np.int32),
            out_mat_buf=np.empty((n_scen, 4), dtype=np.float64),
        )
    with pytest.raises(IndexError):
        price_di1_scenarios_batch(
            di_rates, di_dus, di_qty_contig, di_shifts,
            col_indices=np.array([-1, 0], dtype=np.int32),
            out_mat_buf=np.empty((n_scen, 4), dtype=np.float64),
        )
    with pytest.raises(IndexError):
        price_di1_scenarios_batch(
            di_rates, di_dus, di_qty_contig, di_shifts,
            col_indices=np.array([0, 4], dtype=np.int32),
            out_mat_buf=np.empty((n_scen, 4), dtype=np.float64),
        )

    buf_di_ref = np.zeros((n_scen, 4), dtype=np.float64)
    buf_di_str = np.zeros((n_scen, 4), dtype=np.float64)
    price_di1_scenarios_batch(
        di_rates, di_dus, di_qty_contig, di_shifts,
        r_col_idx=r_idx_contig, uniq_inst_indices=u_idx_contig, inst_to_uniq=i2u_contig,
        col_indices=col_contig, out_mat_buf=buf_di_ref,
    )
    price_di1_scenarios_batch(
        di_rates, di_dus, di_qty_strided, di_shifts,
        r_col_idx=r_idx_strided, uniq_inst_indices=u_idx_strided, inst_to_uniq=i2u_strided,
        col_indices=col_strided, out_mat_buf=buf_di_str,
    )
    np.testing.assert_allclose(buf_di_str, buf_di_ref, rtol=0.0, atol=1e-12)

    # --- 2) Opções BSM: validação de buffers e views estrideadas ---
    is_call = np.array([1, 1], dtype=np.int32)
    is_am = np.array([0, 0], dtype=np.int32)
    opt_S = np.array([100.0, 100.0], dtype=np.float64)
    opt_K = np.array([105.0, 105.0], dtype=np.float64)
    opt_r = np.array([0.10, 0.10], dtype=np.float64)
    opt_q = np.array([0.02, 0.02], dtype=np.float64)
    opt_T = np.array([0.5, 0.5], dtype=np.float64)
    opt_qty_contig = np.array([5.0, 12.0], dtype=np.float64)
    opt_qty_strided = np.array([5.0, 999.0, 12.0, 999.0], dtype=np.float64)[::2]
    sp_mat = np.array([[1.0, 1.0], [1.05, 0.95], [0.92, 1.08]], dtype=np.float64)
    r_mat = np.array([[0.0, 0.01], [-0.01, 0.0], [0.02, -0.01]], dtype=np.float64)
    v_mat = np.array([[0.25, 0.25], [0.30, 0.28], [0.22, 0.31]], dtype=np.float64)

    with pytest.raises(IndexError):
        price_options_scenarios_batch(
            is_call, is_am, opt_S, opt_K, opt_r, opt_q, opt_T, opt_qty_contig,
            sp_mat, r_mat, v_mat,
            col_indices=np.array([0, 4], dtype=np.int32),
            out_mat_buf=np.empty((n_scen, 4), dtype=np.float64),
        )

    buf_opt_ref = np.zeros((n_scen, 4), dtype=np.float64)
    buf_opt_str = np.zeros((n_scen, 4), dtype=np.float64)
    price_options_scenarios_batch(
        is_call, is_am, opt_S, opt_K, opt_r, opt_q, opt_T, opt_qty_contig,
        sp_mat, r_mat, v_mat,
        r_col_idx=r_idx_contig, sp_col_idx=r_idx_contig, v_col_idx=r_idx_contig,
        uniq_inst_indices=u_idx_contig, inst_to_uniq=i2u_contig,
        col_indices=col_contig, out_mat_buf=buf_opt_ref,
    )
    price_options_scenarios_batch(
        is_call, is_am, opt_S, opt_K, opt_r, opt_q, opt_T, opt_qty_strided,
        sp_mat, r_mat, v_mat,
        r_col_idx=r_idx_strided, sp_col_idx=r_idx_strided, v_col_idx=r_idx_strided,
        uniq_inst_indices=u_idx_strided, inst_to_uniq=i2u_strided,
        col_indices=col_strided, out_mat_buf=buf_opt_str,
    )
    np.testing.assert_allclose(buf_opt_str, buf_opt_ref, rtol=0.0, atol=1e-12)

    # --- 3) Cap/Floor CSR: validação de buffers e views estrideadas ---
    cf_offsets = np.array([0, 2, 4], dtype=np.int32)
    cf_is_call = np.array([1, 1], dtype=np.int32)
    cf_F = np.array([0.11, 0.12, 0.11, 0.12], dtype=np.float64)
    cf_K = np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    cf_df = np.array([0.95, 0.90, 0.95, 0.90], dtype=np.float64)
    cf_tfix = np.array([0.5, 1.0, 0.5, 1.0], dtype=np.float64)
    cf_scale = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    cf_bvol = np.array([0.20, 0.22, 0.20, 0.22], dtype=np.float64)
    cf_vadd = np.array([[0.01, -0.01], [0.02, 0.0], [-0.01, 0.01]], dtype=np.float64)
    cf_vrel = np.array([0.0, 0.1, -0.05], dtype=np.float64)

    with pytest.raises(ValueError):
        price_capfloor_scenarios_batch(
            cf_offsets, cf_is_call, cf_F, cf_K, cf_df, cf_tfix, cf_scale, cf_bvol, opt_qty_contig,
            r_mat, cf_vadd, cf_vrel,
            out_mat_buf=np.empty((n_scen - 1, n_inst), dtype=np.float64),
        )

    buf_cf_ref = np.zeros((n_scen, 4), dtype=np.float64)
    buf_cf_str = np.zeros((n_scen, 4), dtype=np.float64)
    price_capfloor_scenarios_batch(
        cf_offsets, cf_is_call, cf_F, cf_K, cf_df, cf_tfix, cf_scale, cf_bvol, opt_qty_contig,
        r_mat, cf_vadd, cf_vrel,
        r_col_idx=r_idx_contig, v_col_idx=r_idx_contig,
        uniq_inst_indices=u_idx_contig, inst_to_uniq=i2u_contig,
        col_indices=col_contig, out_mat_buf=buf_cf_ref,
    )
    price_capfloor_scenarios_batch(
        cf_offsets, cf_is_call, cf_F, cf_K, cf_df, cf_tfix, cf_scale, cf_bvol, opt_qty_strided,
        r_mat, cf_vadd, cf_vrel,
        r_col_idx=r_idx_strided, v_col_idx=r_idx_strided,
        uniq_inst_indices=u_idx_strided, inst_to_uniq=i2u_strided,
        col_indices=col_strided, out_mat_buf=buf_cf_str,
    )
    np.testing.assert_allclose(buf_cf_str, buf_cf_ref, rtol=0.0, atol=1e-12)

    # --- 4) CSR Renda Fixa: validação de out_tot_buf, col_indices e soma por linha ---
    b_off = np.array([0, 1, 2], dtype=np.int32)
    b_t = np.array([252.0, 252.0], dtype=np.float64)
    b_cf = np.array([1000.0, 1000.0], dtype=np.float64)
    b_r = np.array([0.11, 0.11], dtype=np.float64)
    b_base = np.array([252.0, 252.0], dtype=np.float64)
    b_comp = np.array([1, 1], dtype=np.int32)
    b_freq = np.array([1, 1], dtype=np.int32)
    b_dftr = np.array([-1, -1], dtype=np.int32)
    b_fltr = np.array([-1, -1], dtype=np.int32)
    b_flis = np.array([0, 0], dtype=np.int32)
    b_pvtr = np.array([-1, -1], dtype=np.int32)
    b_sh = np.array([[0.0, 0.0], [0.01, 0.01], [-0.01, -0.01]], dtype=np.float64)

    with pytest.raises(ValueError):
        price_cashflow_matrix_scenarios_csr(
            b_off, b_t, b_cf, b_r, b_base, b_comp, b_freq, b_dftr, b_fltr, b_flis, b_pvtr,
            opt_qty_contig, b_sh,
            out_mat_buf=np.empty((n_scen, 4), dtype=np.float64),
            out_tot_buf=np.empty(n_scen - 1, dtype=np.float64),
        )

    buf_fi_ref = np.zeros((n_scen, 4), dtype=np.float64)
    tot_fi_ref = np.zeros(n_scen, dtype=np.float64)
    buf_fi_str = np.zeros((n_scen, 4), dtype=np.float64)
    tot_fi_str = np.zeros(n_scen, dtype=np.float64)

    price_cashflow_matrix_scenarios_csr(
        b_off, b_t, b_cf, b_r, b_base, b_comp, b_freq, b_dftr, b_fltr, b_flis, b_pvtr,
        opt_qty_contig, b_sh,
        uniq_bond_indices=u_idx_contig, bond_to_uniq=i2u_contig,
        out_mat_buf=buf_fi_ref, out_tot_buf=tot_fi_ref, col_indices=col_contig,
    )
    price_cashflow_matrix_scenarios_csr(
        b_off, b_t, b_cf, b_r, b_base, b_comp, b_freq, b_dftr, b_fltr, b_flis, b_pvtr,
        opt_qty_strided, b_sh,
        uniq_bond_indices=u_idx_strided, bond_to_uniq=i2u_strided,
        out_mat_buf=buf_fi_str, out_tot_buf=tot_fi_str, col_indices=col_strided,
    )
    np.testing.assert_allclose(buf_fi_str, buf_fi_ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(tot_fi_str, tot_fi_ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(tot_fi_str, buf_fi_str.sum(axis=1), rtol=0.0, atol=1e-12)


def test_calendar_o1_fast_paths_and_coerce_date_parity():
    import bizdays
    from bz_pricing.core.calendars import coerce_date, get_calendar

    cal = get_calendar("B3")
    ref = bizdays.Calendar(
        holidays=cal.holidays,
        weekdays=list(cal.weekdays),
        name="B3_REF",
        startdate=cal.startdate,
        enddate=cal.enddate,
    )

    probes = [
        datetime.date(2026, 5, 1),   # Dia do Trabalho (feriado)
        datetime.date(2026, 5, 2),   # Sábado
        datetime.date(2026, 5, 3),   # Domingo
        datetime.date(2026, 5, 4),   # Dia útil
        datetime.date(2026, 5, 29),  # Fim de mês
        datetime.date(2026, 5, 30),  # Sábado fim de mês (modified_following recua)
        datetime.date(2026, 11, 2),  # Finados
        datetime.date(2027, 1, 1),   # Confraternização Universal
    ]
    d0 = datetime.date(2026, 5, 4)
    for dt in probes:
        assert bool(cal.isbizday(dt)) == bool(ref.isbizday(dt))
        assert cal.following(dt) == ref.following(dt).date() if isinstance(ref.following(dt), datetime.datetime) else cal.following(dt) == ref.following(dt)
        assert cal.preceding(dt) == (ref.preceding(dt).date() if isinstance(ref.preceding(dt), datetime.datetime) else ref.preceding(dt))
        assert cal.modified_following(dt) == (ref.modified_following(dt).date() if isinstance(ref.modified_following(dt), datetime.datetime) else ref.modified_following(dt))
        assert cal.modified_preceding(dt) == (ref.modified_preceding(dt).date() if isinstance(ref.modified_preceding(dt), datetime.datetime) else ref.modified_preceding(dt))
        assert cal.bizdays(d0, dt) == int(ref.bizdays(d0, dt))
        assert cal.bizdays(dt, d0) == int(ref.bizdays(dt, d0))
        assert cal.bizdays(dt, dt) == 0

    # Inclui início em dia útil e em fim de semana/feriado para validar o fallback
    for base in (datetime.date(2026, 5, 4), datetime.date(2026, 5, 2)):
        for k in (-15, -1, 0, 1, 21):
            got = cal.offset(base, k)
            exp = ref.offset(base, k)
            if isinstance(exp, datetime.datetime):
                exp = exp.date()
            assert got == exp

    assert coerce_date("2026-05-04") == datetime.date(2026, 5, 4)
    assert coerce_date("04/05/2026") == datetime.date(2026, 5, 4)
    assert coerce_date(cal._holidays[0]) == cal._holidays[0].date


def test_composite_curve_fingerprint_and_cached_rates():
    from bz_pricing.core.cache import cached_curve_rates
    from bz_pricing.curves.builder import CrossCouponCurve, CurrencyForwardCurve

    tn = np.array([30.0, 180.0, 360.0], dtype=np.float64)
    c_off = SimpleCurve(tn, np.array([0.04, 0.042, 0.044]), Linear360Interpolator())
    c_fx = SimpleCurve(tn, np.array([0.005, 0.006, 0.007]), Linear360Interpolator())
    xc = CrossCouponCurve(c_off, c_fx)

    c_dom = SimpleCurve(np.array([21.0, 126.0, 252.0]), np.array([0.11, 0.115, 0.12]), FlatForward252Interpolator())
    c_for = SimpleCurve(tn, np.array([0.045, 0.044, 0.043]), Linear360Interpolator())
    cf_c = CurrencyForwardCurve(c_dom, c_for, 5.40, 5.42)

    fp_xc1 = curve_fingerprint(xc)
    fp_xc2 = curve_fingerprint(xc)
    assert fp_xc1 == fp_xc2 and fp_xc1 is not None

    fp_cf1 = curve_fingerprint(cf_c)
    assert fp_cf1 is not None

    clear_caches()
    t_q = np.array([60.0, 180.0, 300.0], dtype=np.float64)
    r_xc1 = cached_curve_rates(xc, t_q, use_cache=True)
    r_xc2 = cached_curve_rates(xc, t_q, use_cache=True)
    np.testing.assert_allclose(r_xc1, r_xc2, atol=0.0, rtol=0.0)

    r_cf1 = cached_curve_rates(cf_c, t_q, use_cache=True)
    r_cf2 = cached_curve_rates(cf_c, t_q, use_cache=True)
    np.testing.assert_allclose(r_cf1, r_cf2, atol=0.0, rtol=0.0)

    # Mutação de atributo da curva composta deve invalidar a assinatura e atualizar o valor
    cf_c.spot_ref = 5.65
    fp_cf_mut = curve_fingerprint(cf_c)
    assert fp_cf_mut != fp_cf1
    r_cf3 = cached_curve_rates(cf_c, t_q, use_cache=True)
    assert not np.allclose(r_cf3, r_cf1)


def test_scenarios_sliding_window_mc_and_sparse_cvar():
    import pandas as pd
    from bz_pricing.instruments.scenarios import ScenarioSet, compute_var_metrics

    rng = np.random.default_rng(7)
    n_days = 40
    spots = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n_days)))
    df_hist = pd.DataFrame({
        "rate_shift": 0.11 + np.cumsum(rng.normal(0.0, 0.001, n_days)),
        "spot_shock:PETR4": spots,
    })
    s_h1 = ScenarioSet.from_historical_returns(
        df_hist, horizon_days=1, compute_changes=True, factor_kinds={"spot_shock:PETR4": "log_return"}
    )
    s_h5 = ScenarioSet.from_historical_returns(
        df_hist, horizon_days=5, compute_changes=True, factor_kinds={"spot_shock:PETR4": "log_return"}
    )
    assert s_h1.n_scenarios == n_days - 1
    assert s_h5.n_scenarios == n_days - 5
    expected_h5_0 = float(spots[5] / spots[0] - 1.0)
    np.testing.assert_allclose(s_h5.spot_shocks["PETR4"][0], expected_h5_0, atol=1e-12, rtol=1e-12)
    assert np.all(np.isfinite(s_h5.spot_shocks["PETR4"]))

    mc_cov = np.array([[1e-5, 5e-6], [5e-6, 1e-5]], dtype=np.float64)
    mc1 = ScenarioSet.from_parametric_mc(["rate_shift", "curve_shift:PRE"], mc_cov, n_scenarios=50, mean=np.array([0.0, 0.0]), seed=123)
    mc2 = ScenarioSet.from_parametric_mc(["rate_shift", "curve_shift:PRE"], mc_cov, n_scenarios=50, mean=np.array([0.0, 0.0]), seed=123)
    np.testing.assert_allclose(mc1.rate_shift, mc2.rate_shift, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(mc1.curve_shifts["PRE"], mc2.curve_shifts["PRE"], atol=0.0, rtol=0.0)

    pnl = np.column_stack([rng.normal(-10.0, 120.0, 80), rng.normal(5.0, 80.0, 80)])
    var_res = compute_var_metrics(
        pnl,
        base_pv=10000.0,
        confidence_levels=(0.95, 0.99),
        scenario_names=[f"SC_{i}" for i in range(80)],
        tickers=["A1", "A2"],
        classes=["Bond", "Bond"],
    )
    assert len(var_res["worst_scenarios"]) == 10
    assert var_res["cvar"][0.99] >= var_res["cvar"][0.95] - 1e-12
    assert np.isclose(var_res["component_cvar"][0.99]["cvar_contribution"].sum(), var_res["cvar"][0.99], atol=1e-9)


def test_portfolio_modular_facade_and_raw_shocks_pv_only_parity():
    import bz_pricing.instruments.portfolio as port_facade
    from bz_pricing.instruments import CompiledFixedIncomePortfolio, CompiledPortfolio, PortfolioPricer
    from bz_pricing.instruments.derivatives import DI1Future
    from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet
    from bz_pricing.instruments.tpf import LTN, NTNB

    assert port_facade.CompiledFixedIncomePortfolio is CompiledFixedIncomePortfolio
    assert port_facade.CompiledPortfolio is CompiledPortfolio
    assert port_facade.PortfolioPricer is PortfolioPricer

    base_dt = datetime.date(2026, 5, 4)
    crv = SimpleCurve(np.array([21.0, 126.0, 252.0, 504.0]), np.array([0.11, 0.115, 0.12, 0.125]), FlatForward252Interpolator())
    crv_real = SimpleCurve(np.array([21.0, 126.0, 252.0, 504.0]), np.array([0.06, 0.062, 0.063, 0.064]), FlatForward252Interpolator())

    positions = [
        {"ticker": "LTN_1", "instrument": LTN("2028-01-03"), "discount_curve": crv, "quantity": 10.0, "curve_key": "PRE"},
        {"ticker": "NTNB_1", "instrument": NTNB("2028-08-15"), "discount_curve": crv_real, "vna": 4200.0, "quantity": 5.0, "curve_key": "IPCA"},
        {"ticker": "DI1_1", "instrument": DI1Future("DI1N27", "2027-07-01"), "rate_or_curve": crv, "contracts": 3, "curve_key": "PRE"},
    ]
    cp = PortfolioPricer.compile(positions, base_dt)
    raw = [
        MarketShock(name="SH1", rate_shift=0.002, curve_shifts={"PRE": SimpleCurve(np.array([21.0, 252.0, 504.0]), np.array([0.112, 0.122, 0.127]), FlatForward252Interpolator())}),
        MarketShock(name="SH2", rate_shift=-0.003, curve_shifts={"IPCA": -0.001}),
        MarketShock(name="SH3", curve_shifts={"PRE": 0.004, "IPCA": 0.002}),
        MarketShock(name="SH4", rate_shift=0.0),
    ] * 3
    scen_raw = ScenarioSet.from_shocks(raw)

    res_1 = cp.stress_scenarios(scen_raw, n_jobs=1)
    res_4 = cp.stress_scenarios(scen_raw, n_jobs=4)
    np.testing.assert_allclose(res_1["pv_matrix"], res_4["pv_matrix"], atol=1e-12, rtol=1e-12)

    for s_idx, sh in enumerate(raw[:4]):
        p_df = cp.price(shock=sh)
        np.testing.assert_allclose(res_1["pv_matrix"][s_idx, :], p_df["pv_total"].to_numpy(dtype=np.float64), atol=1e-12, rtol=1e-12)

