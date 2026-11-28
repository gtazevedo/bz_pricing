import datetime
import math
import pickle

import numpy as np
import pytest

import bz_pricing as bz
from bz_pricing.core.curves import FlatCurve
from bz_pricing.core.parallel import mp_pandas_obj
from bz_pricing.instruments.callable_bonds import CallableBond, PutableBond
from bz_pricing.instruments.offshore_bonds import OffshoreBond


def _worker_price_callable_strikes(strikes: np.ndarray, base_date: datetime.date) -> np.ndarray:
    out = np.empty(len(strikes), dtype=np.float64)
    for i, k in enumerate(strikes):
        bnd = CallableBond(
            maturity_date="2031-06-15",
            coupon_rate=0.06,
            issue_date="2026-06-15",
            call_schedule=[("2028-06-15", float(k)), ("2029-06-15", float(k)), ("2030-06-15", float(k))],
            day_count="ACT/365",
            calendar_name="WeekendsOnly",
        )
        out[i] = bnd.clean_price(base_date, 0.045, mean_reversion=0.03, sigma=0.01, grid_steps=100)
    return out


def _ql_callable_clean_price(
    ql,
    base_dt: datetime.date,
    issue_dt: datetime.date,
    maturity_dt: datetime.date,
    coupon_rate: float,
    flat_cont_rate: float,
    call_dates_prices: list,
    is_put: bool,
    mean_reversion: float,
    sigma: float,
    grid_points: int = 160,
) -> float:
    ql_today = ql.Date(base_dt.day, base_dt.month, base_dt.year)
    ql.Settings.instance().evaluationDate = ql_today
    cal = ql.NullCalendar()
    dc = ql.Actual365Fixed()

    ts = ql.YieldTermStructureHandle(ql.FlatForward(ql_today, flat_cont_rate, dc))
    schedule = ql.Schedule(
        ql.Date(issue_dt.day, issue_dt.month, issue_dt.year),
        ql.Date(maturity_dt.day, maturity_dt.month, maturity_dt.year),
        ql.Period(ql.Semiannual),
        cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    call_sched = ql.CallabilitySchedule()
    opt_type = ql.Callability.Put if is_put else ql.Callability.Call
    for c_dt, c_px in call_dates_prices:
        call_sched.push_back(
            ql.Callability(
                ql.BondPrice(float(c_px), ql.BondPrice.Clean),
                opt_type,
                ql.Date(c_dt.day, c_dt.month, c_dt.year),
            )
        )
    ql_bond = ql.CallableFixedRateBond(
        0, 100.0, schedule, [coupon_rate], dc, ql.Unadjusted, 100.0, ql.Date(issue_dt.day, issue_dt.month, issue_dt.year), call_sched
    )
    model = ql.HullWhite(ts, mean_reversion, sigma)
    ql_bond.setPricingEngine(ql.TreeCallableFixedRateBondEngine(model, grid_points))
    return float(ql_bond.cleanPrice())


def test_quantlib_golden_callable_and_putable_parity():
    ql = pytest.importorskip("QuantLib")
    base_dt = datetime.date(2026, 10, 30)
    issue_dt = datetime.date(2026, 6, 15)
    mat_dt = datetime.date(2031, 6, 15)
    coupon = 0.06
    r_cont = 0.05
    mr, sig = 0.03, 0.012
    call_dates = [
        (datetime.date(2028, 6, 15), 100.0),
        (datetime.date(2029, 6, 15), 100.0),
        (datetime.date(2030, 6, 15), 100.0),
    ]

    bz_call = CallableBond(
        maturity_date=mat_dt,
        coupon_rate=coupon,
        issue_date=issue_dt,
        face_value=100.0,
        freq=2,
        day_count="ACT/365",
        calendar_name="WeekendsOnly",
        call_schedule=call_dates,
    )
    p_bz_call = bz_call.clean_price(base_dt, r_cont, mean_reversion=mr, sigma=sig, grid_steps=160)
    p_ql_call = _ql_callable_clean_price(ql, base_dt, issue_dt, mat_dt, coupon, r_cont, call_dates, False, mr, sig, 160)
    assert abs(p_bz_call - p_ql_call) < 0.05

    oas_call = bz_call.oas(base_dt, p_bz_call, r_cont, clean_input=True, mean_reversion=mr, sigma=sig, grid_steps=160)
    assert abs(oas_call) < 1e-8

    bz_put = PutableBond(
        maturity_date=mat_dt,
        coupon_rate=0.04,
        issue_date=issue_dt,
        face_value=100.0,
        freq=2,
        day_count="ACT/365",
        calendar_name="WeekendsOnly",
        put_schedule=call_dates,
    )
    p_bz_put = bz_put.clean_price(base_dt, r_cont, mean_reversion=mr, sigma=sig, grid_steps=160)
    p_ql_put = _ql_callable_clean_price(ql, base_dt, issue_dt, mat_dt, 0.04, r_cont, call_dates, True, mr, sig, 160)
    assert abs(p_bz_put - p_ql_put) < 0.05

    oas_put = bz_put.oas(base_dt, p_bz_put, r_cont, clean_input=True, mean_reversion=mr, sigma=sig, grid_steps=160)
    assert abs(oas_put) < 1e-8


@pytest.mark.parametrize("mr,sig", [(0.03, 0.015), (0.0, 0.01), (0.05, 0.0)])
def test_option_free_invariance_matches_straight_bond(mr, sig):
    base_dt = datetime.date(2026, 10, 30)
    cb = CallableBond(
        maturity_date="2031-06-15",
        coupon_rate=0.055,
        issue_date="2026-06-15",
        day_count="30/360",
        calendar_name="US",
    )
    straight = cb.straight_price(base_dt, 0.048, oas=0.0025)
    tree_dirty = cb.dirty_price(base_dt, 0.048, mean_reversion=mr, sigma=sig, oas=0.0025, grid_steps=90)
    assert abs(tree_dirty - straight["dirty_price"]) < 1e-10
    assert abs(cb.option_value(base_dt, 0.048, mean_reversion=mr, sigma=sig)["embedded_option_value"]) < 1e-10


def test_arbitrage_bounds_vega_effective_convexity_and_exercise_styles():
    base_dt = datetime.date(2026, 10, 30)
    sched = [("2028-06-15", 100.0), ("2029-06-15", 100.0), ("2030-06-15", 100.0)]

    # Cupom alto (7%) vs juros baixos (3%): call profundamente ITM -> convexidade efetiva negativa
    call_itm = CallableBond("2031-06-15", 0.07, issue_date="2026-06-15", call_schedule=sched, call_style="bermudan")
    call_am = CallableBond("2031-06-15", 0.07, issue_date="2026-06-15", call_schedule=sched, call_style="american")
    put_itm = PutableBond("2031-06-15", 0.07, issue_date="2026-06-15", put_schedule=sched, put_style="bermudan")
    put_am = PutableBond("2031-06-15", 0.07, issue_date="2026-06-15", put_schedule=sched, put_style="american")
    hybrid = CallableBond("2031-06-15", 0.07, issue_date="2026-06-15", call_schedule=sched, put_schedule=sched)

    r = 0.03
    p_straight = call_itm.straight_price(base_dt, r)["dirty_price"]
    p_call = call_itm.dirty_price(base_dt, r, mean_reversion=0.03, sigma=0.015)
    p_put = put_itm.dirty_price(base_dt, r, mean_reversion=0.03, sigma=0.015)
    p_hyb = hybrid.dirty_price(base_dt, r, mean_reversion=0.03, sigma=0.015)

    assert p_call < p_straight < p_put
    assert p_call <= p_hyb <= p_put

    # Dominância estilo Americano sobre Bermudano
    assert call_am.dirty_price(base_dt, r, sigma=0.015) <= p_call + 1e-12
    assert put_am.dirty_price(base_dt, 0.08, sigma=0.015) >= put_itm.dirty_price(base_dt, 0.08, sigma=0.015) - 1e-12

    m_call = call_itm.risk_metrics(base_dt, r, mean_reversion=0.03, sigma=0.015, grid_steps=140)
    m_put = put_itm.risk_metrics(base_dt, 0.08, mean_reversion=0.03, sigma=0.015, grid_steps=140)
    m_straight = CallableBond("2031-06-15", 0.08, issue_date="2026-06-15").risk_metrics(base_dt, 0.08, grid_steps=80)

    assert m_call["embedded_option_value"] < 0.0
    assert m_call["vega"] < 0.0
    assert m_call["effective_convexity"] < 0.0
    assert m_put["embedded_option_value"] > 0.0
    assert m_put["vega"] > 0.0
    assert m_put["effective_convexity"] > m_straight["effective_convexity"]


def test_ytm_ytc_ytp_ytw_and_onshore_bus252_and_from_bond():
    base_dt = datetime.date(2026, 10, 30)
    cb = CallableBond(
        maturity_date="2031-06-15",
        coupon_rate=0.07,
        issue_date="2026-06-15",
        call_schedule=[("2028-06-15", 102.0), ("2029-06-15", 101.0), ("2030-06-15", 100.0)],
        put_schedule=[("2029-06-15", 99.0)],
    )
    # Título negociado com ágio relevante: YTW < YTM e aponta para uma janela de CALL
    res_prem = cb.yield_to_worst(base_dt, 108.5, clean_input=True)
    assert res_prem["worst_event"] == "CALL"
    assert res_prem["yield_to_worst"] < res_prem["ytm"]
    assert len(res_prem["calls"]) == 3 and len(res_prem["puts"]) == 1

    # Título negociado com deságio: YTW == YTM (sem incentivo de call pelo emissor)
    res_disc = cb.yield_to_worst(base_dt, 94.0, clean_input=True)
    assert res_disc["worst_event"] == "MATURITY"
    assert math.isclose(res_disc["yield_to_worst"], res_disc["ytm"], rel_tol=1e-12)

    # Onshore B3 BUS/252 com curva DI pré
    cb_b3 = CallableBond(
        maturity_date="2030-01-02",
        coupon_rate=0.145,
        issue_date="2026-01-02",
        face_value=1000.0,
        freq=2,
        day_count="BUS/252",
        calendar_name="B3",
        call_schedule=[("2028-01-03", 1000.0), ("2029-01-02", 1000.0)],
    )
    crv_b3 = FlatCurve(0.12, day_count=252.0, compounding="exponential")
    assert cb_b3.dirty_price(base_dt, crv_b3, sigma=0.015) < cb_b3.straight_price(base_dt, crv_b3)["dirty_price"]

    # Construção a partir de OffshoreBond existente
    base_off = OffshoreBond("2031-06-15", 0.06, issue_date="2026-06-15", face_value=100.0)
    wrapped = CallableBond.from_bond(base_off, base_dt, call_schedule=[("2029-06-15", 100.0)])
    crv_off = FlatCurve(0.05, day_count=365.0, compounding="continuous")
    assert wrapped.clean_price(base_dt, crv_off) < (
        base_off.present_value(base_dt, crv_off) - base_off.accrued_interest(base_dt)
    )


def test_callable_bond_pickle_parallel_and_portfolio_var():
    base_dt = datetime.date(2026, 10, 30)
    cb = CallableBond(
        maturity_date="2031-06-15",
        coupon_rate=0.06,
        issue_date="2026-06-15",
        call_schedule=[("2028-06-15", 100.0), ("2029-06-15", 100.0)],
        day_count="ACT/365",
        calendar_name="WeekendsOnly",
    )
    pb = PutableBond(
        maturity_date="2031-06-15",
        coupon_rate=0.045,
        issue_date="2026-06-15",
        put_schedule=[("2028-06-15", 100.0)],
        day_count="ACT/365",
        calendar_name="WeekendsOnly",
    )

    blob = pickle.dumps(cb)
    assert len(blob) < 4096
    cb2 = pickle.loads(blob)
    assert cb2.clean_price(base_dt, 0.045) == pytest.approx(cb.clean_price(base_dt, 0.045), rel=1e-12)

    strikes = np.array([98.0, 99.0, 100.0, 101.0], dtype=np.float64)
    p_seq = mp_pandas_obj(_worker_price_callable_strikes, ("strikes", strikes), num_threads=1, base_date=base_dt)
    p_par = mp_pandas_obj(
        _worker_price_callable_strikes, ("strikes", strikes), num_threads=2, mp_batches=2, backend="process", base_date=base_dt
    )
    np.testing.assert_allclose(p_par, p_seq, rtol=1e-12)

    crv_usd = FlatCurve(0.045, day_count=365.0, compounding="continuous")
    port = bz.PortfolioPricer.compile(
        [
            {"ticker": "CALL_31", "instrument": cb, "discount_curve": crv_usd, "quantity": 100.0, "sigma": 0.012, "curve_key": "USD", "credit_key": "CORP"},
            {"ticker": "PUT_31", "instrument": pb, "discount_curve": crv_usd, "quantity": 100.0, "sigma": 0.012, "curve_key": "USD", "credit_key": "CORP"},
            {"ticker": "STRAIGHT_B", "instrument": bz.OffshoreBond("2031-06-15", 0.05, issue_date="2026-06-15"), "discount_rate": crv_usd, "quantity": 50.0, "curve_key": "USD"},
        ],
        base_dt,
    )
    df_sh = port.price_with_shock(bz.MarketShock(name="up_50bp", rate_shift=0.005, vol_shift=0.002))
    assert len(df_sh) == 3
    assert df_sh["cs01_total"].iloc[0] != 0.0
    assert df_sh["dv01_total"].iloc[0] > 0.0

    rng = np.random.default_rng(11)
    scen = bz.ScenarioSet(
        names=[f"MC_{i}" for i in range(160)],
        rate_shift=rng.normal(0.0, 0.008, 160),
        spread_shift=rng.normal(0.0, 0.002, 160),
        vol_shift=np.where(np.arange(160) % 40 == 0, 0.002, 0.0),
    )
    st_seq = port.stress_scenarios(scen, n_jobs=1)
    st_par = port.stress_scenarios(scen, n_jobs=2, mp_batches=2)
    np.testing.assert_allclose(st_par["pv_matrix"], st_seq["pv_matrix"], rtol=1e-12, atol=1e-12)
    var_res = port.var_full_repricing(scen, n_jobs=2, mp_batches=2)
    assert var_res["var"][0.95] > 0.0
