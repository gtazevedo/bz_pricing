import concurrent.futures
import datetime
import logging
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import bz_pricing
from bz_pricing.core.calendars import bizdays_batch, get_calendar
from bz_pricing.data._paths import resolve_data_dir, resolve_ssl_verify
from bz_pricing.data.scrapers import B3Scraper
from bz_pricing.instruments.cds import CDS
from bz_pricing.instruments.derivatives import DI1Future
from bz_pricing.instruments.options import CapFloor, EquityOption, Swaption
from bz_pricing.instruments.portfolio import PortfolioPricer
from bz_pricing.instruments.scenarios import ScenarioSet
from bz_pricing.instruments.tpf import LTN, NTNF


def test_packaging_metadata_exports_and_null_handler():
    assert bz_pricing.__version__ == "0.1.0"
    pkg_logger = logging.getLogger("bz_pricing")
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

    py_typed_path = os.path.join(os.path.dirname(bz_pricing.__file__), "py.typed")
    assert os.path.exists(py_typed_path)

    # Todos os símbolos declarados em __all__ devem resolver sem erro
    for sym in bz_pricing.__all__:
        assert hasattr(bz_pricing, sym), f"Símbolo ausente em bz_pricing: {sym}"


def test_lazy_import_isolated_subprocess_and_no_playwright():
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import bz_pricing as bz; "
        "dt = time.perf_counter() - t0; "
        "assert 'playwright' not in sys.modules; "
        "assert bz.__version__ == '0.1.0'; "
        "print(f'import_ms={dt*1000:.2f}')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        check=True,
    )
    line = res.stdout.strip().splitlines()[-1]
    assert line.startswith("import_ms=")
    ms = float(line.split("=")[1])
    assert ms < 1500.0


def test_resolve_data_dir_ssl_and_no_eager_mkdir(monkeypatch, tmp_path):
    custom_root = str(tmp_path / "bz_cache_root")
    monkeypatch.setenv("BZ_PRICING_DATA_DIR", custom_root)
    assert resolve_data_dir("b3") == os.path.join(custom_root, "b3")
    assert resolve_data_dir("b3", data_dir="override/dir") == "override/dir"

    monkeypatch.delenv("BZ_PRICING_CA_BUNDLE", raising=False)
    assert resolve_ssl_verify() is True
    monkeypatch.setenv("BZ_PRICING_CA_BUNDLE", "/etc/ssl/corp-ca.pem")
    assert resolve_ssl_verify() == "/etc/ssl/corp-ca.pem"
    assert resolve_ssl_verify(False) is False

    target_out = str(tmp_path / "never_created_on_init")
    scraper = B3Scraper(output_dir=target_out)
    assert scraper.verify_ssl == "/etc/ssl/corp-ca.pem"
    assert not os.path.exists(target_out)


def test_calendar_cache_thread_safety_and_custom_isolation():
    base_dt = datetime.date(2026, 10, 30)
    targets = [datetime.date(2027, 1, 4), datetime.date(2027, 7, 1), datetime.date(2028, 1, 3)]

    def _worker(idx: int):
        cal_b3 = get_calendar("B3")
        du_b3 = bizdays_batch(cal_b3, base_dt, targets)
        cal_custom = get_calendar("B3", holidays=[datetime.date(2026, 11, 23)])
        du_custom = bizdays_batch(cal_custom, base_dt, targets)
        return idx, du_b3, du_custom

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(18)))

    ref_b3 = results[0][1]
    ref_custom = results[0][2]
    for _, du_b3, du_cust in results:
        assert np.array_equal(du_b3, ref_b3)
        assert np.array_equal(du_cust, ref_custom)
        assert np.all(du_cust == ref_b3 - 1)


def test_var_full_repricing_n_jobs_exact_parity():
    base_dt = datetime.date(2026, 10, 30)
    pre_r = 0.14
    ltn = LTN("2028-01-03")
    ntnf = NTNF("2029-01-02")
    di1 = DI1Future("DI1F28", "2028-01-03")
    eq = EquityOption("PETR4_C", "2027-06-18", 40.0, "CALL")
    swp = Swaption("SWP_29", "2027-10-30", swap_maturity_date="2029-10-30", strike_rate=0.14, notional=1_000_000.0)
    cap = CapFloor("CAP_28", ["2027-01-04", "2027-07-01"], ["2027-07-01", "2028-01-03"], strike_rate=0.14, notional=1_000_000.0)
    cds = CDS.from_tenor("BR_5Y", base_dt, tenor_years=5.0, running_coupon=0.01, notional=2_000_000.0)

    port = PortfolioPricer.compile([
        {"ticker": "LTN", "instrument": ltn, "discount_rate": pre_r, "quantity": 20.0, "curve_key": "PRE"},
        {"ticker": "NTNF", "instrument": ntnf, "discount_rate": pre_r, "quantity": 10.0, "curve_key": "PRE"},
        {"ticker": "DI1", "instrument": di1, "rate_or_curve": pre_r, "contracts": -2.0, "curve_key": "PRE"},
        {"ticker": "PETR4_C", "instrument": eq, "spot": 40.0, "pre_rate_or_curve": pre_r, "vol": 0.30, "quantity": 500.0, "curve_key": "PRE"},
        {"ticker": "SWP", "instrument": swp, "pre_rate_or_curve": pre_r, "vol": 0.18, "model": "black76", "quantity": 1.0, "curve_key": "PRE"},
        {"ticker": "CAP", "instrument": cap, "pre_rate_or_curve": pre_r, "vol": 0.18, "model": "black76", "quantity": 1.0, "curve_key": "PRE"},
        {"ticker": "BR_5Y", "instrument": cds, "discount_curve": 0.045, "spread": 0.022, "quantity": 1.0, "curve_key": "USD"},
    ], base_dt)

    factors = ["rate_shift:PRE", "rate_shift:USD", "spread_shift", "equity_shock", "vol_shift"]
    vols = np.array([0.002, 0.001, 0.001, 0.02, 0.01], dtype=np.float64)
    scen = ScenarioSet.from_parametric_mc(factors, np.diag(vols ** 2), n_scenarios=512, seed=7)

    v1 = port.var_full_repricing(scen, confidence_levels=(0.95, 0.99), n_jobs=1)
    v2 = port.var_full_repricing(scen, confidence_levels=(0.95, 0.99), n_jobs=2)

    assert np.allclose(v1["pnl_distribution"], v2["pnl_distribution"], atol=1e-12, rtol=1e-12)
    assert abs(v1["var"][0.99] - v2["var"][0.99]) < 1e-12
    assert abs(v1["cvar"][0.99] - v2["cvar"][0.99]) < 1e-12
