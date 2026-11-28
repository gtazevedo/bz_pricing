import datetime
import math
import os
import pickle
import subprocess
import sys

import bizdays
import numpy as np
import pandas as pd
import pytest

import bz_pricing as bz
from bz_pricing.core import bonds as cb, curves as cc, interpolators as ci
from bz_pricing.core.calendars import get_calendar
from bz_pricing.core.parallel import (
    lin_parts,
    mp_pandas_obj,
    nested_parts,
    process_jobs,
    process_jobs_redux,
    resolve_num_threads,
    spawn_seed_sequences,
)
from bz_pricing.instruments.scenarios import denoise_covariance, find_max_eval


def _worker_inspect_worker_env(tag: int) -> dict:
    return {
        "tag": tag,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "BZ_PRICING_IN_WORKER": os.environ.get("BZ_PRICING_IN_WORKER"),
        "nested_threads": resolve_num_threads(4),
    }


def _worker_series_eval(molecule: pd.Index, curve: cc.Curve) -> pd.Series:
    vals = [float(curve.get_rate(float(t))) for t in molecule]
    return pd.Series(vals, index=molecule, dtype=np.float64)


def _worker_df_bond_eval(df_chunk: pd.DataFrame, curve: cc.Curve) -> pd.DataFrame:
    out = df_chunk.copy()
    out["pv"] = [float(cb.LTN(int(d), 1000.0).present_value(curve)) for d in out["du"]]
    return out


def _worker_array_square(atoms: np.ndarray) -> np.ndarray:
    return np.asarray(atoms, dtype=np.float64) ** 2


def _worker_list_cal_bizdays(dates: list, cal: bizdays.Calendar) -> list:
    base = datetime.date(2026, 1, 2)
    return [int(cal.bizdays(base, dt_val)) for dt_val in dates]


def _worker_dict_chunk(keys: list, curve: cc.Curve) -> dict:
    return {int(k): float(curve.discount_factor(float(k))) for k in keys}


def _redux_add_arrays(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a + b


def _worker_sum_slice(xs: np.ndarray) -> np.ndarray:
    return np.array([float(np.sum(xs)), float(len(xs))], dtype=np.float64)


def test_direct_core_calendars_import_has_no_circular_dependency():
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "from bz_pricing.core.calendars import get_calendar; cal = get_calendar('B3'); assert cal.bizdays('2026-01-02', '2026-01-09') > 0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_calendar_and_instrument_compact_pickle_roundtrip():
    cal_b3 = get_calendar("B3")
    cal_custom = get_calendar("B3", holidays=["2026-12-24"])
    for cal in (cal_b3, get_calendar("US"), get_calendar("TARGET"), cal_custom):
        blob = pickle.dumps(cal)
        assert len(blob) < 4096
        cal2 = pickle.loads(blob)
        assert isinstance(cal2, bizdays.Calendar)
        assert cal2.bizdays("2026-01-02", "2026-06-30") == cal.bizdays("2026-01-02", "2026-06-30")

    ltn = bz.LTN("2028-01-03")
    ltn_blob = pickle.dumps(ltn)
    assert len(ltn_blob) < 4096
    ltn2 = pickle.loads(ltn_blob)
    crv = cc.FlatCurve(0.13)
    assert ltn2.present_value("2026-10-30", crv) == pytest.approx(ltn.present_value("2026-10-30", crv), rel=1e-12)


def test_all_cython_interpolators_curves_and_bonds_pickle_roundtrip():
    t_nodes = np.array([21.0, 126.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.135, 0.138, 0.141, 0.144, 0.146], dtype=np.float64)
    t_sec = np.array([30.0, 182.0, 365.0, 730.0, 1825.0], dtype=np.float64)

    interps = [
        ci.Exponential252Interpolator(),
        ci.FlatForward252Interpolator(),
        ci.FlatForward252LinearInterpolator(),
        ci.Interpolation360Interpolator(),
        ci.Linear360Interpolator(),
        ci.PriceInterpolator(),
        ci.FlatForward252LogInterpolator(),
        ci.LogLinearDiscountInterpolator(day_count_basis=252.0, compounding="exponential"),
        ci.LogCubicDiscountInterpolator(day_count_basis=252.0, compounding="exponential"),
        ci.MonotoneConvexInterpolator(day_count_basis=252.0, compounding="exponential"),
    ]
    for interp in interps:
        interp2 = pickle.loads(pickle.dumps(interp))
        c1 = cc.SimpleCurve(t_nodes, y_nodes, interp, t_sec)
        c2 = cc.SimpleCurve(t_nodes, y_nodes, interp2, t_sec)
        assert c2.get_rate(180.0, 260.0) == pytest.approx(c1.get_rate(180.0, 260.0), rel=1e-12)

    flat = cc.FlatCurve(0.125, round_decimals=6, round_mode="trunc")
    flat_conv = cc.FlatCurve(0.05, day_count=360.0, compounding="simple")
    sc_pre = cc.SimpleCurve(t_nodes, y_nodes, ci.FlatForward252Interpolator())
    sc_fut = cc.SimpleCurve(np.array([1.0, 252.0, 504.0]), np.array([100.0, 111.0, 122.0]), ci.FlatForward252Interpolator())
    sc_real = cc.SimpleCurve(t_nodes, np.full_like(y_nodes, 0.06), ci.FlatForward252Interpolator())
    cplx = cc.ComplexCurve(
        t_nodes,
        y_nodes,
        [ci.Exponential252Interpolator()] * (len(t_nodes) - 1),
        t_sec,
    )
    bbg_cy = cc.BloombergConvenienceYieldCurve(
        spot_price=100.0,
        pre_curve=sc_pre,
        t_nodes=np.array([63.0, 126.0, 252.0]),
        fwd_nodes=np.array([101.2, 102.5, 105.0]),
        is_index=False,
        ex_div_times=np.array([0.2, 0.6]),
        declared_div_times=np.array([0.2]),
        declared_div_amounts=np.array([1.25]),
    )
    curves = [
        flat,
        flat_conv,
        cc.AdditiveCurve([flat, cc.FlatCurve(0.01)]),
        cc.MultiplicativeCurve(sc_pre, 1.05),
        sc_pre,
        cplx,
        cc.InflationCurve(sc_pre, sc_real),
        cc.ConvenienceYieldCurve(100.0, sc_fut, sc_pre),
        cc.SpreadCurve(sc_pre, sc_real),
        cc.NelsonSiegelCurve(0.11, -0.02, 0.01, 1.4, day_count_basis=252.0, compounding="exponential"),
        cc.SvenssonCurve(0.11, -0.02, 0.01, 0.005, 1.2, 3.0, day_count_basis=252.0, compounding="exponential"),
        bbg_cy,
    ]
    for crv in curves:
        crv2 = pickle.loads(pickle.dumps(crv))
        assert crv2.get_rate(180.0, 260.0) == pytest.approx(crv.get_rate(180.0, 260.0), rel=1e-12)
        assert crv2.discount_factor(180.0, 260.0) == pytest.approx(crv.discount_factor(180.0, 260.0), rel=1e-12)

    dus_i = np.array([126, 252, 378, 504], dtype=np.int32)
    bonds = [
        cb.GenericCashflowBond(np.array([126.0, 252.0]), np.array([50.0, 1050.0]), day_count="BUS/252", truncate=True),
        cb.LTN(252, 1000.0),
        cb.NTNF(dus_i, 0.10, 1000.0),
        cb.LFT(252),
        cb.NTNB(dus_i, 0.06),
        cb.NTNBP(252),
        cb.NTNC(dus_i, 0.06),
    ]
    for bnd in bonds:
        bnd2 = pickle.loads(pickle.dumps(bnd))
        if isinstance(bnd, (cb.LFT, cb.NTNB, cb.NTNBP, cb.NTNC)):
            assert bnd2.present_value(sc_real, vna=4000.0) == pytest.approx(bnd.present_value(sc_real, vna=4000.0), rel=1e-12)
        else:
            assert bnd2.present_value(sc_pre) == pytest.approx(bnd.present_value(sc_pre), rel=1e-12)


def test_afml_partitioning_and_parallel_primitives():
    lp = lin_parts(100, 4)
    assert lp.tolist() == [0, 25, 50, 75, 100]

    np_lower = nested_parts(100, 4, upper_triangle=False)
    np_upper = nested_parts(100, 4, upper_triangle=True)
    assert np_lower[0] == 0 and np_lower[-1] == 100
    assert np_upper[0] == 0 and np_upper[-1] == 100
    assert np.diff(np_lower)[0] > np.diff(np_lower)[-1]
    assert np.diff(np_upper)[0] < np.diff(np_upper)[-1]

    crv = cc.SvenssonCurve(0.11, -0.02, 0.01, 0.005, 1.2, 3.0)
    idx = pd.Index([21, 63, 126, 252, 504, 756, 1008, 1260])

    s_seq = mp_pandas_obj(_worker_series_eval, ("molecule", idx), num_threads=1, curve=crv)
    s_proc = mp_pandas_obj(
        _worker_series_eval,
        ("molecule", idx),
        num_threads=2,
        mp_batches=2,
        backend="process",
        curve=crv,
    )
    s_th = mp_pandas_obj(
        _worker_series_eval,
        ("molecule", idx),
        num_threads=2,
        mp_batches=2,
        backend="thread",
        curve=crv,
    )
    pd.testing.assert_series_equal(s_proc, s_seq)
    pd.testing.assert_series_equal(s_th, s_seq)

    df_in = pd.DataFrame({"du": [21, 63, 126, 252, 378, 504]})
    df_seq = mp_pandas_obj(_worker_df_bond_eval, ("df_chunk", df_in), num_threads=1, curve=crv)
    df_proc = mp_pandas_obj(_worker_df_bond_eval, ("df_chunk", df_in), num_threads=2, mp_batches=2, backend="process", curve=crv)
    pd.testing.assert_frame_equal(df_proc, df_seq)

    arr_in = np.arange(1, 21, dtype=np.float64)
    arr_res = mp_pandas_obj(_worker_array_square, ("atoms", arr_in), num_threads=2, mp_batches=2, lin_mols=False, backend="process")
    np.testing.assert_allclose(arr_res, arr_in ** 2)

    cal = get_calendar("B3")
    dates_in = [datetime.date(2026, 2, 10) + datetime.timedelta(days=15 * i) for i in range(6)]
    cal_seq = mp_pandas_obj(_worker_list_cal_bizdays, ("dates", dates_in), num_threads=1, cal=cal)
    cal_proc = mp_pandas_obj(_worker_list_cal_bizdays, ("dates", dates_in), num_threads=2, backend="process", cal=cal)
    assert cal_proc == cal_seq

    dict_res = mp_pandas_obj(_worker_dict_chunk, ("keys", [21, 63, 126, 252]), num_threads=2, backend="process", curve=crv)
    assert list(dict_res.keys()) == [21, 63, 126, 252]

    redux_res = mp_pandas_obj(
        _worker_sum_slice,
        ("xs", arr_in),
        num_threads=2,
        mp_batches=2,
        backend="process",
        redux=_redux_add_arrays,
    )
    np.testing.assert_allclose(redux_res, [float(np.sum(arr_in)), float(len(arr_in))])

    # process_jobs_redux directly
    jobs = [{"func": _worker_sum_slice, "xs": arr_in[i : i + 5]} for i in range(0, 20, 5)]
    tot_pair = process_jobs_redux(jobs, redux=_redux_add_arrays, num_threads=2, backend="thread")
    np.testing.assert_allclose(tot_pair, [float(np.sum(arr_in)), 20.0])
    seq_list = process_jobs(jobs, num_threads=1)
    assert len(seq_list) == 4


def test_portfolio_and_sofr_surface_afml_parallel_parity():
    base_dt = datetime.date(2026, 10, 30)
    t_nodes = np.array([21.0, 126.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.132, 0.135, 0.138, 0.141, 0.143], dtype=np.float64)
    pre_crv = cc.SimpleCurve(t_nodes, y_nodes, ci.FlatForward252Interpolator())

    positions = [
        {"ticker": "LTN", "instrument": bz.LTN("2028-01-03"), "discount_rate": pre_crv, "quantity": 100.0, "curve_key": "PRE"},
        {"ticker": "NTNF", "instrument": bz.NTNF("2031-01-01"), "discount_rate": pre_crv, "quantity": 50.0, "curve_key": "PRE"},
        {"ticker": "DI1", "instrument": bz.DI1Future("DI1F28", "2028-01-03"), "rate_or_curve": pre_crv, "contracts": 25.0, "curve_key": "PRE"},
        {
            "ticker": "BR_5Y",
            "instrument": bz.CDS("BR_5Y", "2031-06-20", running_coupon=0.01, notional=1_000_000.0),
            "discount_curve": 0.045,
            "hazard_curve": bz.HazardRateCurve([1.0, 5.0], [0.015, 0.02]),
            "quantity": 1.0,
            "curve_key": "USD",
        },
        {
            "ticker": "PETR4_C",
            "instrument": bz.EquityOption("PETR4_C", "2027-06-18", 40.0, "CALL"),
            "spot": 40.0,
            "pre_rate_or_curve": 0.135,
            "vol": 0.25,
            "quantity": 100.0,
            "curve_key": "PRE",
        },
    ]

    fi_only = bz.PortfolioPricer.compile_fixed_income(
        [
            {"ticker": "LTN", "instrument": bz.LTN("2028-01-03"), "discount_rate": pre_crv, "quantity": 100.0},
            {"ticker": "NTNF", "instrument": bz.NTNF("2031-01-01"), "discount_rate": pre_crv, "quantity": 50.0},
        ],
        base_dt,
    )
    krd_seq = fi_only.key_rate_dv01(pre_crv, n_jobs=1)
    krd_par = fi_only.key_rate_dv01(pre_crv, n_jobs=2, mp_batches=2)
    pd.testing.assert_frame_equal(krd_par, krd_seq)

    compiled = bz.PortfolioPricer.compile(positions, base_dt)
    rng = np.random.default_rng(42)
    scen = bz.ScenarioSet(
        names=[f"MC_{i}" for i in range(160)],
        rate_shift=rng.normal(0.0, 0.008, 160),
        spread_shift=rng.normal(0.0, 0.002, 160),
        equity_shock=rng.normal(0.0, 0.05, 160),
        vol_shift=rng.normal(0.0, 0.02, 160),
    )
    st_seq = compiled.stress_scenarios(scen, n_jobs=1)
    st_par = compiled.stress_scenarios(scen, n_jobs=2, mp_batches=2)
    np.testing.assert_allclose(st_par["pv_matrix"], st_seq["pv_matrix"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(st_par["total_pv_by_scenario"], st_seq["total_pv_by_scenario"], rtol=1e-12, atol=1e-12)

    var_seq = compiled.var_full_repricing(scen, n_jobs=1)
    var_par = compiled.var_full_repricing(scen, n_jobs=2, mp_batches=2)
    assert math.isclose(var_par["var"][0.95], var_seq["var"][0.95], rel_tol=1e-12)

    # SOFRCapletVolSurface & SOFRSwaptionVolCube multiprocess parity (spawn on Windows)
    disc_curve = cc.FlatCurve(0.043, day_count=365.0, compounding="continuous")
    cap_mats = [1.0, 2.0, 3.0, 5.0]
    spreads = [-0.01, -0.005, 0.0, 0.005, 0.01]
    cap_vols = np.array(
        [
            [0.0110, 0.0102, 0.0098, 0.0103, 0.0112],
            [0.0114, 0.0106, 0.0102, 0.0107, 0.0115],
            [0.0117, 0.0109, 0.0105, 0.0110, 0.0118],
            [0.0120, 0.0112, 0.0108, 0.0113, 0.0121],
        ],
        dtype=np.float64,
    )
    surf_seq = bz.SOFRCapletVolSurface.from_cap_quotes(cap_mats, spreads, cap_vols, disc_curve, n_jobs=1)
    surf_par = bz.SOFRCapletVolSurface.from_cap_quotes(
        cap_mats, spreads, cap_vols, disc_curve, n_jobs=2, mp_batches=2, backend="process"
    )
    assert surf_par.expiries == surf_seq.expiries
    for exp_t in surf_seq.expiries:
        assert surf_par.get_vol(exp_t, strike_spread=0.0025) == pytest.approx(
            surf_seq.get_vol(exp_t, strike_spread=0.0025), rel=1e-12
        )

    exps = [0.5, 1.0, 2.0]
    tens = [2.0, 5.0]
    fwd_swp = np.full((3, 2), 0.041, dtype=np.float64)
    cube_vols = np.broadcast_to(cap_vols[0], (3, 2, len(spreads))).copy()
    cube_seq = bz.SOFRSwaptionVolCube.fit_from_quotes(exps, tens, spreads, cube_vols, fwd_swp, n_jobs=1)
    cube_par = bz.SOFRSwaptionVolCube.fit_from_quotes(
        exps, tens, spreads, cube_vols, fwd_swp, n_jobs=2, mp_batches=2, backend="process"
    )
    assert cube_par.get_vol(1.0, 5.0, strike_spread=0.0025) == pytest.approx(
        cube_seq.get_vol(1.0, 5.0, strike_spread=0.0025), rel=1e-12
    )


def test_worker_oversubscription_and_nested_parallel_guard():
    jobs = [{"func": _worker_inspect_worker_env, "tag": i} for i in range(4)]
    out = process_jobs(jobs, num_threads=2, backend="process")
    assert len(out) == 4
    for info in out:
        assert info["OMP_NUM_THREADS"] == "1"
        assert info["OPENBLAS_NUM_THREADS"] == "1"
        assert info["MKL_NUM_THREADS"] == "1"
        assert info["BZ_PRICING_IN_WORKER"] == "1"
        assert info["nested_threads"] == 1


def test_seed_sequence_and_marchenko_pastur_denoising_and_mc_parity():
    s_a = spawn_seed_sequences(123, 3)
    s_b = spawn_seed_sequences(123, 3)
    assert [np.random.default_rng(x).random() for x in s_a] == [
        np.random.default_rng(x).random() for x in s_b
    ]

    # Matriz empírica ruidosa com fatores colineares (curva DI + spread)
    rng = np.random.default_rng(99)
    n_obs, n_factors = 120, 20
    q = n_obs / n_factors  # 6.0
    common = rng.normal(0.0, 0.01, size=(n_obs, 2))
    loadings = np.vstack([
        np.linspace(0.6, 1.2, n_factors),
        np.linspace(-0.5, 0.5, n_factors),
    ])
    raw_factors = common @ loadings + rng.normal(0.0, 0.004, size=(n_obs, n_factors))
    cov_emp = np.cov(raw_factors, rowvar=False)

    with pytest.raises(ValueError):
        denoise_covariance(cov_emp, q=0.9)

    cov_cr = denoise_covariance(cov_emp, q=q, method="constant_residual")
    cov_ts = denoise_covariance(cov_emp, q=q, method="targeted_shrinkage", alpha=0.2)
    cov_dt = denoise_covariance(cov_emp, q=q, method="constant_residual", detone=True)

    for c_mat in (cov_cr, cov_ts, cov_dt):
        assert np.allclose(c_mat, c_mat.T, atol=1e-12)
        assert np.allclose(np.diag(c_mat), np.diag(cov_emp), rtol=1e-10)
        assert np.all(np.linalg.eigvalsh(c_mat) >= -1e-12)

    assert np.linalg.cond(cov_cr) <= np.linalg.cond(cov_emp)
    e_max, var_noise = find_max_eval(np.linalg.eigvalsh(cov_emp), q=q)
    assert e_max > 0.0 and 0.0 < var_noise < 1.0

    factor_cols = ["rate_shift:PRE", "rate_shift:USD", "spread_shift", "equity_shock", "vol_shift"]
    cov_5 = cov_emp[:5, :5]

    mc_seq = bz.ScenarioSet.from_parametric_mc(
        factor_cols,
        cov_5,
        n_scenarios=2500,
        seed=2026,
        denoise=True,
        q=q,
        n_jobs=1,
        block_size=512,
    )
    mc_par = bz.ScenarioSet.from_parametric_mc(
        factor_cols,
        cov_5,
        n_scenarios=2500,
        seed=2026,
        denoise=True,
        q=q,
        n_jobs=2,
        mp_batches=2,
        block_size=512,
    )
    assert mc_seq.n_scenarios == 2500
    assert np.array_equal(mc_seq.rate_shift, mc_par.rate_shift)
    assert np.array_equal(mc_seq.curve_shifts["PRE"], mc_par.curve_shifts["PRE"])
    assert np.array_equal(mc_seq.spread_shift, mc_par.spread_shift)
    assert np.array_equal(mc_seq.equity_shock, mc_par.equity_shock)
    assert np.array_equal(mc_seq.vol_shift, mc_par.vol_shift)

    mc_t_seq = bz.ScenarioSet.from_parametric_mc(
        factor_cols, cov_5, n_scenarios=1500, seed=77, t_df=5.0, n_jobs=1, block_size=500
    )
    mc_t_par = bz.ScenarioSet.from_parametric_mc(
        factor_cols, cov_5, n_scenarios=1500, seed=77, t_df=5.0, n_jobs=3, mp_batches=2, block_size=500
    )
    assert np.array_equal(mc_t_seq.curve_shifts["USD"], mc_t_par.curve_shifts["USD"])

    mc_empty = bz.ScenarioSet.from_parametric_mc(factor_cols, cov_5, n_scenarios=0)
    assert mc_empty.n_scenarios == 0
