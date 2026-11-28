import datetime
import os

import numpy as np
import pandas as pd
import pytest

from bz_pricing import (
    CMEClient,
    FlatCurve,
    SOFRCapletVolSurface,
    SOFRFuture,
    ShiftedSABRSlice,
    USTreasuryFuture,
    USTreasuryNoteBond,
    bootstrap_ois_curve,
)
from bz_pricing.core.derivatives_core import (
    cme_conversion_factor,
    evaluate_ust_basket_batch,
    sofr_convexity_adjustment_hw,
    sofr_convexity_z_hw,
    sr1_arithmetic_convexity_adj,
)
from bz_pricing.curves.exceptions import DataUnavailableError


@pytest.mark.parametrize("a", [1e-7, 0.03, 0.10])
def test_sofr_convexity_adjustment_hw_vs_quantlib(a: float):
    ql = pytest.importorskip("QuantLib")
    futures_rate = 0.05
    futures_price = 100.0 * (1.0 - futures_rate)
    t1, t2 = 2.0, 2.25
    sigma_n = 0.01

    ql_bias = ql.HullWhite.convexityBias(futures_price, t1, t2, sigma_n, a)
    bz_fwd_looking = sofr_convexity_adjustment_hw(
        t1, t2, sigma_n, a, rate_ref=futures_rate, is_in_arrears=False, from_futures_rate=True
    )
    assert abs(bz_fwd_looking - ql_bias) < 1e-10

    bz_in_arrears = sofr_convexity_adjustment_hw(
        t1, t2, sigma_n, a, rate_ref=futures_rate, is_in_arrears=True, from_futures_rate=True
    )
    assert bz_in_arrears > bz_fwd_looking

    # Verifica consistência entre from_futures_rate=False e True via round-trip
    fwd_rate = futures_rate - bz_in_arrears
    ca_from_fwd = sofr_convexity_adjustment_hw(
        t1, t2, sigma_n, a, rate_ref=fwd_rate, is_in_arrears=True, from_futures_rate=False
    )
    assert abs(ca_from_fwd - bz_in_arrears) < 1e-12


def test_sofr_convexity_holee_sr1_and_ois_bootstrap():
    # Para mean_reversion=0 (Ho-Lee), o fator Z in-arrears possui forma fechada sigma^2 * delta * (t1^2/2 + t1*delta + delta^2/3)
    t1, t2, sigma_n = 1.5, 1.75, 0.011
    delta = t2 - t1
    z_val = sofr_convexity_z_hw(t1, t2, sigma_n, 0.0, True)
    expected_z = (sigma_n ** 2) * delta * (0.5 * (t1 ** 2) + t1 * delta + (delta ** 2) / 3.0)
    assert abs(z_val - expected_z) < 1e-14

    # Média aritmética SR1 Ho-Lee: (sigma^2 / 2) * (t1 * t2 + delta^2 / 3)
    t1_m, t2_m = 1.0, 1.0 + 1.0 / 12.0
    dm = t2_m - t1_m
    ca_sr1 = sr1_arithmetic_convexity_adj(t1_m, t2_m, sigma_n, 0.0)
    expected_sr1 = 0.5 * (sigma_n ** 2) * (t1_m * t2_m + (dm ** 2) / 3.0)
    assert abs(ca_sr1 - expected_sr1) < 1e-14

    # Integração com SOFRFuture e superfície SOFRCapletVolSurface
    base_dt = datetime.date(2026, 3, 18)
    sr3 = SOFRFuture("SR3Z27", "2027-12-15", "2028-03-15", contract_type="SR3")
    sr1 = SOFRFuture("SR1Z27", "2027-12-01", "2028-01-01", contract_type="SR1")
    crv = FlatCurve(0.045)

    r_no_ca = sr3.fair_rate(base_dt, crv)
    r_with_ca = sr3.fair_rate(base_dt, crv, sigma_n=0.010, mean_reversion=0.03)
    ca_sr3 = sr3.convexity_adjustment(base_dt, sigma_n=0.010, mean_reversion=0.03, rate_ref=r_no_ca)
    assert abs((r_with_ca - r_no_ca) - ca_sr3) < 1e-12
    assert sr3.fair_price(base_dt, crv, sigma_n=0.010, mean_reversion=0.03) < sr3.fair_price(base_dt, crv)
    assert sr1.convexity_adjustment(base_dt, sigma_n=0.010) > 0.0

    t_mid = ((sr3.start_date - base_dt).days / 365.0)
    sl_1 = ShiftedSABRSlice(alpha=0.0095, beta=0.0, rho=0.0, nu=0.25, F=0.045, T=max(0.25, t_mid), vol_type="normal")
    surf = SOFRCapletVolSurface.from_sabr_slices({max(0.25, t_mid): sl_1}, mean_reversion=0.03)
    r_surf = sr3.fair_rate(base_dt, crv, vol_surface=surf, mean_reversion=0.03)
    assert r_surf > r_no_ca

    # Bootstrap OIS com ajuste de convexidade reduz a curva zero face a futuros idênticos
    ois_mats = [30, 90, 360, 720, 1080]
    ois_rates = [0.045, 0.045, 0.045, 0.045, 0.045]
    fut_pillars = [(180, 270, 95.40), (270, 360, 95.35), (360, 450, 95.30), (450, 540, 95.25)]
    c_zero_ca = bootstrap_ois_curve(ois_mats, ois_rates, futures_pillars=fut_pillars, convexity_sigma=0.0)
    c_hw_ca = bootstrap_ois_curve(
        ois_mats,
        ois_rates,
        futures_pillars=fut_pillars,
        convexity_sigma=0.011,
        convexity_mean_reversion=0.03,
    )
    assert c_hw_ca.get_rate(540) < c_zero_ca.get_rate(540)


@pytest.mark.parametrize(
    "contract_code,coupon,months,round_to_q,expected_cf",
    [
        ("ZN", 0.06, 90, True, 1.0000),
        ("ZB", 0.06, 219, True, 0.9999),
        ("ZT", 0.06, 24, False, 1.0000),
        ("Z3N", 0.06, 36, False, 1.0000),
        ("ZF", 0.06, 60, False, 1.0000),
        ("TN", 0.06, 114, True, 1.0000),
        ("UB", 0.06, 312, True, 1.0000),
        ("ZN", 0.04, 120, True, None),
        ("ZN", 0.05, 0, True, 1.0000),
    ],
)
def test_cme_conversion_factor_all_contracts(contract_code, coupon, months, round_to_q, expected_cf):
    cf = cme_conversion_factor(coupon, months, round_to_quarter=round_to_q, round_4=True)
    if expected_cf is not None:
        assert abs(cf - expected_cf) < 1e-12
    else:
        assert 0.80 < cf < 0.90


def test_ust_treasury_future_ctd_carry_and_cme_client(tmp_path):
    base_dt = datetime.date(2026, 9, 15)
    deliv_month = datetime.date(2026, 12, 1)

    b1 = USTreasuryNoteBond("2033-11-15", coupon_rate=0.035, face_value=100.0)
    b2 = USTreasuryNoteBond("2034-08-15", coupon_rate=0.0425, face_value=100.0)
    b3 = USTreasuryNoteBond("2036-02-15", coupon_rate=0.045, face_value=100.0)

    # Preços definidos via YTMs realistas, deixando b1 ligeiramente barato para ser o CTD
    basket = [
        {"cusip": "91282C_B1", "bond": b1, "clean_price": b1.clean_price(base_dt, 0.0435)},
        {"cusip": "91282C_B2", "bond": b2, "clean_price": b2.clean_price(base_dt, 0.0420)},
        {"cusip": "91282C_B3", "bond": b3, "clean_price": b3.clean_price(base_dt, 0.0415)},
    ]

    fut = USTreasuryFuture("ZNZ26", contract_code="ZN", delivery_month=deliv_month, basket=basket)
    repo = 0.045
    fair_f = fut.fair_price(base_dt, repo_rate=repo)
    df_b = fut.basket_analysis(base_dt, futures_price=fair_f, repo_rate=repo)

    assert len(df_b) == 3
    assert df_b["is_ctd"].sum() == 1
    ctd = fut.cheapest_to_deliver(base_dt, futures_price=fair_f, repo_rate=repo)
    assert ctd["cusip"] == df_b.iloc[0]["cusip"]

    # No preço futuro justo sem opção de entrega, o net basis do CTD é nulo e a repo implícita equals repo
    assert abs(ctd["net_basis"]) < 1e-8
    assert abs(ctd["implied_repo_rate"] - repo) < 1e-8
    assert abs(ctd["invoice_price"] - (fair_f * ctd["conversion_factor"] + ctd["accrued_delivery"])) < 1e-9

    # b1 possui cupom em 15/11/2026 entre base_dt e entrega, portanto interim_coupon_fv > 0
    row_b1 = df_b[df_b["cusip"] == "91282C_B1"].iloc[0]
    assert row_b1["interim_coupon_fv"] > 1.70

    # DV01 e ajuste diário
    dv01_val = fut.dv01(base_dt, futures_price=fair_f, repo_rate=repo, contracts=10)
    expected_dv01 = (ctd["bond_dv01_per_100"] / ctd["conversion_factor"]) * (fut.contract_size / 100.0) * 10.0
    assert abs(dv01_val - expected_dv01) < 1e-9
    assert abs(fut.daily_settlement(112.50, 112.00, contracts=4, direction=1) - 2000.0) < 1e-9

    # Kernel batch direto
    inv, gb, car, nb, irr = evaluate_ust_basket_batch(
        fair_f,
        df_b["clean_price"].to_numpy(dtype=np.float64),
        df_b["accrued_settle"].to_numpy(dtype=np.float64),
        df_b["accrued_delivery"].to_numpy(dtype=np.float64),
        df_b["interim_coupon_fv"].to_numpy(dtype=np.float64),
        df_b["conversion_factor"].to_numpy(dtype=np.float64),
        df_b["repo_rate"].to_numpy(dtype=np.float64),
        float((fut.delivery_date - base_dt).days),
    )
    assert abs(float(nb[0])) < 1e-8

    # CMEClient: CSV local, normalização de colunas e erro quando download desabilitado
    csv_file = tmp_path / "basket_zn.csv"
    pd.DataFrame({
        "CUSIP": ["B1", "B2"],
        "Coupon": [3.5, 4.25],
        "Maturity": ["2033-11-15", "2034-08-15"],
        "Price": [95.0, 100.2],
    }).to_csv(csv_file, index=False)

    cli = CMEClient(data_dir=str(tmp_path / "cme_cache"))
    loaded = cli.load_deliverable_basket("ZN", "2026-12-01", csv_path=str(csv_file))
    assert list(loaded.columns[:2]) == ["cusip", "coupon_rate"]
    assert abs(float(loaded.loc[0, "coupon_rate"]) - 0.035) < 1e-12
    assert abs(float(loaded.loc[0, "conversion_factor"]) - fut.conversion_factor(b1)) < 1e-12

    with pytest.raises(DataUnavailableError):
        cli.load_deliverable_basket("ZB", "2027-03-01", allow_download=False)
