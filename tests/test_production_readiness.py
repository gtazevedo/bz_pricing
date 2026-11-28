import concurrent.futures
import datetime
import io
import logging
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pytest
import requests

import bz_pricing
from bz_pricing.core.calendars import bizdays_batch, get_calendar
from bz_pricing.data._paths import resolve_data_dir, resolve_ssl_verify
from bz_pricing.data.loaders import B3DataLoader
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


def _make_double_zip_xml(tag: str, ticker: str, extra_xml: str = "") -> bytes:
    xml_body = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<Root><{tag}><TckrSymb>{ticker}</TckrSymb>{extra_xml}</{tag}></Root>"
    ).encode("utf-8")
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as iz:
        iz.writestr("boletim.xml", xml_body)
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as oz:
        oz.writestr("inner.zip", inner_buf.getvalue())
    return outer_buf.getvalue()


def _make_empty_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    return buf.getvalue()


def _make_cotahist_zip(datpre: str, codneg: str) -> bytes:
    rec = [" "] * 245
    rec[0:2] = list("01")
    rec[2:10] = list(datpre)
    rec[10:12] = list("02")
    rec[12:24] = list(f"{codneg:<12}")
    rec[24:27] = list("010")
    rec[27:39] = list(f"{'PETROBRAS':<12}")
    for start, end, val in [
        (56, 69, "0000000003800"),
        (69, 82, "0000000003900"),
        (82, 95, "0000000003750"),
        (95, 108, "0000000003850"),
        (108, 121, "0000000003880"),
        (121, 134, "0000000003870"),
        (134, 147, "0000000003890"),
        (147, 152, "00100"),
        (152, 170, "000000000000010000"),
        (170, 188, "000000000038500000"),
        (188, 201, "0000000000000"),
        (210, 217, "0000001"),
    ]:
        rec[start:end] = list(val)
    rec[202:210] = list("20261230")
    line = "".join(rec) + "\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"COTAHIST_D{datpre}.TXT", line.encode("latin-1"))
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content
        self.text = content.decode("iso-8859-1", errors="ignore")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def test_b3_scraper_and_loader_onshore_holiday_and_empty_zip_fallback(tmp_path, monkeypatch):
    cal_b3 = get_calendar("B3", data_dir=str(tmp_path))
    scraper = B3Scraper(output_dir=str(tmp_path), calendar=cal_b3)
    requested_urls = []

    sprd_261119 = _make_double_zip_xml("PricRpt", "DI1F27", "<AdjstdQtTax>13.5</AdjstdQtTax>")
    sprd_261223 = _make_double_zip_xml("PricRpt", "DI1F27", "<AdjstdQtTax>13.6</AdjstdQtTax>")
    sprd_261124 = _make_double_zip_xml("PricRpt", "DI1F27", "<AdjstdQtTax>13.7</AdjstdQtTax>")
    in_261124 = _make_double_zip_xml("Instrm", "DI1F27", "<XprtnDt>2027-01-04</XprtnDt><Asst>DI1</Asst>")
    empty_zip = _make_empty_zip()
    anbima_line = "ANBIMA\n20261119@LTN@100000@2026-01-02@2028-01-03@13,5@850,00\n".encode("iso-8859-1")
    cotahist_19 = _make_cotahist_zip("20261119", "PETR4")

    def fake_get(url, **kwargs):
        requested_urls.append(url)
        if "SPRD261119.zip" in url:
            return _FakeResponse(200, sprd_261119)
        if "SPRD261223.zip" in url:
            return _FakeResponse(200, sprd_261223)
        if "SPRD261125.zip" in url:
            return _FakeResponse(200, empty_zip)
        if "SPRD261124.zip" in url:
            return _FakeResponse(200, sprd_261124)
        if "IN261125.zip" in url:
            return _FakeResponse(200, empty_zip)
        if "IN261124.zip" in url:
            return _FakeResponse(200, in_261124)
        if "ms261119.txt" in url:
            return _FakeResponse(200, anbima_line)
        if "ms" in url and url.endswith(".txt"):
            return _FakeResponse(404, b"")
        if "COTAHIST_D19112026.ZIP" in url:
            return _FakeResponse(200, cotahist_19)
        if "COTAHIST_D" in url:
            return _FakeResponse(404, b"")
        return _FakeResponse(404, b"")

    monkeypatch.setattr(scraper.session, "get", fake_get)

    # 1. Feriado nacional 20/11 ajustado antes da requisicao HTTP para 19/11
    out_nov20 = scraper.download_bvbg_187_01(datetime.date(2026, 11, 20))
    assert os.path.basename(out_nov20) == "BVBG_SPRD_20261119.csv"
    assert not any("261120" in u for u in requested_urls)
    assert any("SPRD261119.zip" in u for u in requested_urls)

    # 2. Vespera sem pregao (24/12) pula direto para 23/12
    requested_urls.clear()
    out_dec24 = scraper.download_bvbg_187_01(datetime.date(2026, 12, 24))
    assert os.path.basename(out_dec24) == "BVBG_SPRD_20261223.csv"
    assert not any("261224" in u for u in requested_urls)
    assert any("SPRD261223.zip" in u for u in requested_urls)

    # 3. Feriado local nao listado no calendario: ZIP vazio em 25/11 retrocede para 24/11
    requested_urls.clear()
    out_local_hol = scraper.download_bvbg_187_01(datetime.date(2026, 11, 25))
    assert os.path.basename(out_local_hol) == "BVBG_SPRD_20261124.csv"
    assert requested_urls == [
        "https://www.b3.com.br/pesquisapregao/download?filelist=SPRD261125.zip",
        "https://www.b3.com.br/pesquisapregao/download?filelist=SPRD261124.zip",
    ]

    # 4. adjust_non_bizday=False preserva falha imediata em ZIP vazio
    with pytest.raises(ValueError, match="ZIP externo"):
        scraper.download_bvbg_187_01(datetime.date(2026, 11, 25), adjust_non_bizday=False)

    # 5. Timeout de rede propaga imediatamente sem retroceder datas
    timeout_calls = []

    def timeout_get(url, **kwargs):
        timeout_calls.append(url)
        raise requests.ReadTimeout("timeout")

    monkeypatch.setattr(scraper.session, "get", timeout_get)
    with pytest.raises(requests.ReadTimeout):
        scraper.download_bvbg_187_01(datetime.date(2026, 11, 26), force=True)
    assert len(timeout_calls) == 1

    # 6. ANBIMA MS e COTAHIST tambem ajustam feriado 20/11 e fazem fallback em 404
    monkeypatch.setattr(scraper.session, "get", fake_get)
    ms_path = scraper.download_anbima_ms(datetime.date(2026, 11, 20))
    assert os.path.basename(ms_path) == "ANBIMA_MS_20261119.csv"
    ms_404_fallback = scraper.download_anbima_ms(datetime.date(2026, 11, 23), force=True)
    assert os.path.basename(ms_404_fallback) == "ANBIMA_MS_20261119.csv"

    cota_path = scraper.download_cotahist(datetime.date(2026, 11, 20))
    assert os.path.basename(cota_path) == "COTAHIST_D20261119.csv"
    cota_404_fallback = scraper.download_cotahist(datetime.date(2026, 11, 23), force=True)
    assert os.path.basename(cota_404_fallback) == "COTAHIST_D20261119.csv"

    # 7. B3DataLoader resolve cache de dia util anterior em 20/11 e usa fallback de feriado local em auto_download
    ldr_dir = tmp_path / "loader_cache"
    ldr_dir.mkdir()
    (ldr_dir / "BVBG_SPRD_20261119.csv").write_text("TckrSymb;AdjstdQtTax\nDI1F27;13.5\n", encoding="utf-8")
    (ldr_dir / "BVBG_IN_20261119.csv").write_text("TckrSymb;XprtnDt;Asst\nDI1F27;2027-01-04;DI1\n", encoding="utf-8")

    loader = B3DataLoader(data_dir=str(ldr_dir))
    df_nov20 = loader.load_derivatives(datetime.date(2026, 11, 20), auto_download=False)
    assert not df_nov20.empty and df_nov20["TckrSymb"].iloc[0] == "DI1F27"

    orig_init = B3Scraper.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.session.get = fake_get

    monkeypatch.setattr(B3Scraper, "__init__", _patched_init)
    ldr_dl = B3DataLoader(data_dir=str(tmp_path / "loader_dl"))
    df_local = ldr_dl.load_derivatives(datetime.date(2026, 11, 25), auto_download=True)
    assert not df_local.empty
    assert float(df_local["AdjstdQtTax"].iloc[0]) == pytest.approx(13.7)
    assert os.path.exists(tmp_path / "loader_dl" / "BVBG_SPRD_20261124.csv")
    assert os.path.exists(tmp_path / "loader_dl" / "BVBG_IN_20261124.csv")


def _ro(arr: np.ndarray) -> np.ndarray:
    """Retorna visão somente leitura simulando arrays Copy-on-Write do Pandas 3.0."""
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def test_cython_kernels_accept_readonly_buffers_pandas3_cow():
    from bz_pricing.core.credit_core import cds_legs_isda, evaluate_gross_up_pv
    from bz_pricing.core.curves import SimpleCurve
    from bz_pricing.core.derivatives_core import evaluate_ust_basket_batch
    from bz_pricing.core.discount import evaluate_cashflows_flat_rate
    from bz_pricing.core.interpolators import FlatForward252Interpolator
    from bz_pricing.core.options_core import (
        bloomberg_mixture_prices_vec,
        longest_monotonic_subsequence,
    )
    from bz_pricing.core.portfolio_core import price_cashflow_portfolio_csr
    from bz_pricing.core.short_rate_core import hw1f_bond_price

    vals = _ro(np.array([10.0, 8.0, 9.0, 5.0, 3.0], dtype=np.float64))
    idx_sub = longest_monotonic_subsequence(vals, True)
    assert list(idx_sub) == [0, 1, 3, 4]

    mix_px = bloomberg_mixture_prices_vec(
        _ro(np.array([95.0, 100.0, 105.0], dtype=np.float64)),
        _ro(np.array([1, 1, 0], dtype=np.uint8)),
        100.0,
        0.04,
        1.0,
        _ro(np.array([0.4, 0.6], dtype=np.float64)),
        _ro(np.array([0.95, 1.03], dtype=np.float64)),
        _ro(np.array([0.30, 0.18], dtype=np.float64)),
        0.0,
    )
    assert mix_px.shape == (3,)
    assert np.all(np.isfinite(mix_px))

    pu, pv_pos, *_ = price_cashflow_portfolio_csr(
        _ro(np.array([0, 2], dtype=np.int32)),
        _ro(np.array([126.0, 252.0], dtype=np.float64)),
        _ro(np.array([50.0, 1050.0], dtype=np.float64)),
        _ro(np.array([0.11, 0.11], dtype=np.float64)),
        _ro(np.array([252.0], dtype=np.float64)),
        _ro(np.array([0], dtype=np.int32)),
        _ro(np.array([1], dtype=np.int32)),
        _ro(np.array([-1], dtype=np.int32)),
        _ro(np.array([-1], dtype=np.int32)),
        _ro(np.array([1], dtype=np.int32)),
        _ro(np.array([-1], dtype=np.int32)),
        _ro(np.array([2.0], dtype=np.float64)),
    )
    assert pu.shape == (1,)
    assert np.isclose(pv_pos[0], 2.0 * pu[0])

    ust_res = evaluate_ust_basket_batch(
        110.0,
        _ro(np.array([98.5], dtype=np.float64)),
        _ro(np.array([1.2], dtype=np.float64)),
        _ro(np.array([1.5], dtype=np.float64)),
        _ro(np.array([0.0], dtype=np.float64)),
        _ro(np.array([0.85], dtype=np.float64)),
        _ro(np.array([0.045], dtype=np.float64)),
        45.0,
    )
    assert all(len(a) == 1 and np.isfinite(a[0]) for a in ust_res)

    pv_gu = evaluate_gross_up_pv(
        _ro(np.array([126, 252], dtype=np.int32)),
        _ro(np.array([40.0, 1040.0], dtype=np.float64)),
        0.12,
    )
    assert np.isfinite(pv_gu) and pv_gu > 0.0

    pv_flat = evaluate_cashflows_flat_rate(
        _ro(np.array([126.0, 252.0], dtype=np.float64)),
        _ro(np.array([40.0, 1040.0], dtype=np.float64)),
        0.12,
    )
    assert np.isfinite(pv_flat[0]) and pv_flat[0] > 0.0

    crv = SimpleCurve(
        _ro(np.array([21.0, 252.0, 504.0], dtype=np.float64)),
        _ro(np.array([0.11, 0.115, 0.12], dtype=np.float64)),
        FlatForward252Interpolator(),
    )
    rates = crv.get_rates(_ro(np.array([63.0, 300.0], dtype=np.float64)))
    assert rates.shape == (2,) and np.all(np.isfinite(rates))

    dirty_hw, straight_hw = hw1f_bond_price(
        _ro(np.array([0.0, 0.5, 1.0], dtype=np.float64)),
        _ro(np.array([1.0, 0.96, 0.92], dtype=np.float64)),
        _ro(np.array([0.0, 5.0, 105.0], dtype=np.float64)),
        _ro(np.array([0, 1, 0], dtype=np.int32)),
        _ro(np.array([0.0, 100.0, 0.0], dtype=np.float64)),
        _ro(np.array([0, 0, 0], dtype=np.int32)),
        _ro(np.array([0.0, 0.0, 0.0], dtype=np.float64)),
    )
    assert np.isfinite(dirty_hw) and dirty_hw <= straight_hw + 1e-9

    cds_out = cds_legs_isda(
        _ro(np.array([0.0, 0.25], dtype=np.float64)),
        _ro(np.array([0.25, 0.50], dtype=np.float64)),
        _ro(np.array([0.25, 0.25], dtype=np.float64)),
        _ro(np.array([0.25, 0.50], dtype=np.float64)),
        _ro(np.array([0.99, 0.98], dtype=np.float64)),
        _ro(np.array([0.50], dtype=np.float64)),
        _ro(np.array([0.015], dtype=np.float64)),
        0.0,
        0.50,
        3.0 / 365.0,
        1_000_000.0,
        0.01,
    )
    assert len(cds_out) == 8 and all(np.isfinite(v) for v in cds_out)


def test_bz_calendar_and_schedules_normalize_numpy_scalars(monkeypatch):
    import bizdays
    from bz_pricing.instruments.cds import generate_imm_cds_schedule
    from bz_pricing.instruments.offshore_bonds import _modified_following

    cal = get_calendar("WeekendsOnly")
    monkeypatch.setattr(bizdays.Calendar, "following", lambda self, d: np.datetime64("2026-03-20"))
    monkeypatch.setattr(bizdays.Calendar, "preceding", lambda self, d: np.datetime64("2026-03-31"))
    monkeypatch.setattr(bizdays.Calendar, "offset", lambda self, d, n: np.datetime64("2026-03-23"))
    monkeypatch.setattr(
        bizdays.Calendar,
        "bizdays",
        lambda self, d1, d2: np.array([5.0, 10.0]) if isinstance(d1, (list, np.ndarray)) else np.float64(5.0),
    )

    f_res = cal.following(datetime.date(2026, 3, 20))
    o_res = cal.offset(datetime.date(2026, 3, 20), 1)
    b_res = cal.bizdays(datetime.date(2026, 3, 18), datetime.date(2026, 3, 25))
    b_vec = cal.bizdays([datetime.date(2026, 3, 18)], [datetime.date(2026, 3, 25)])

    assert type(f_res) is datetime.date and f_res == datetime.date(2026, 3, 20)
    assert type(o_res) is datetime.date and o_res == datetime.date(2026, 3, 23)
    assert type(b_res) is int and b_res == 5
    assert isinstance(b_vec, np.ndarray)

    class _NpCalendar:
        def following(self, d):
            dt = d if isinstance(d, datetime.date) else datetime.date.fromisoformat(str(d))
            if dt.weekday() == 5:
                dt = dt + datetime.timedelta(days=2)
            elif dt.weekday() == 6:
                dt = dt + datetime.timedelta(days=1)
            return np.datetime64(dt.isoformat())

        def preceding(self, d):
            dt = d if isinstance(d, datetime.date) else datetime.date.fromisoformat(str(d))
            return np.datetime64(dt.isoformat())

    np_cal = _NpCalendar()
    mf = _modified_following(np_cal, datetime.date(2026, 5, 30))
    assert type(mf) is datetime.date
    sched = generate_imm_cds_schedule("2025-03-25", "2026-06-20")
    assert len(sched) > 0 and all(isinstance(s, datetime.date) and isinstance(e, datetime.date) for s, e, _, _ in sched)


def test_pandas3_stringdtype_brazilian_decimal_parsing(tmp_path, monkeypatch):
    import pandas as pd
    from bz_pricing.data.cricra import CRICRAClient

    df_raw = pd.DataFrame(
        {
            "codigo": pd.Series(["25A0001234", "25A0005678"], dtype=pd.StringDtype()),
            "tipo_ativo": pd.Series(["CRI", "CRA"], dtype=pd.StringDtype()),
            "vencimento": pd.Series(["15/10/2028", "20/11/2029"], dtype=pd.StringDtype()),
            "taxa_indicativa": pd.Series(["7,1520", pd.NA], dtype=pd.StringDtype()),
            "pu_mercado": pd.Series(["1.042,356789", "998,10"], dtype=pd.StringDtype()),
        }
    )
    out = CRICRAClient._standardize_market_df(df_raw)
    assert np.isclose(float(out.loc[0, "taxa_indicativa"]), 7.1520)
    assert np.isnan(out.loc[1, "taxa_indicativa"])
    assert np.isclose(float(out.loc[0, "pu_mercado"]), 1042.356789)

    df_td = pd.DataFrame(
        {
            "Vencimento do Titulo": pd.Series(["15/08/2030"], dtype=pd.StringDtype()),
            "Data Resgate": pd.Series(["15/08/2026"], dtype=pd.StringDtype()),
            "PU": pd.Series(["29,5612"], dtype=pd.StringDtype()),
        }
    )
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: df_td.copy())
    loader = B3DataLoader(data_dir=str(tmp_path))
    parsed_td = loader.load_tesouro_transparente_cupons()
    assert np.isclose(float(parsed_td.loc[0, "PU"]), 29.5612)
