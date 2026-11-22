import datetime
import math
import numpy as np
import pytest

from bz_pricing.core.curves import FlatCurve, SimpleCurve
from bz_pricing.core.interpolators import FlatForward252Interpolator
from bz_pricing.instruments.tpf import LTN, NTNF, LFT, NTNB, NTNBPrincipal, NTNC
from bz_pricing.curves.builder import B3CurveBuilder
from bz_pricing.curves.manager import CurveManager


def test_ltn_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 4, 1)

    # Vértices e curva prefixada
    t_nodes = np.array([1.0, 102.0, 252.0], dtype=np.float64)
    y_nodes = np.array([0.1415, 0.137844, 0.1420], dtype=np.float64)
    curve_pre = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0))

    ltn = LTN(maturity_date)
    pu = ltn.present_value(base_date, curve_pre)
    dur = ltn.duration(base_date, curve_pre)
    dv01 = ltn.dv01(base_date, curve_pre)

    # PU oficial divulgado pela ANBIMA para LTN 2027-04-01 em 30/10/2026
    pu_oficial = 949.073505
    assert abs(pu - pu_oficial) < 1e-5
    assert dur == 102.0
    assert dv01 > 0.0


def test_ntnf_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 1, 1)

    t_nodes = np.array([1.0, 42.0, 252.0], dtype=np.float64)
    y_nodes = np.array([0.1415, 0.135793, 0.1420], dtype=np.float64)
    curve_pre = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0))

    ntnf = NTNF(maturity_date, coupon_rate=0.10)
    pu = ntnf.present_value(base_date, curve_pre)
    dur = ntnf.duration(base_date, curve_pre)
    mod_dur = ntnf.modified_duration(base_date, curve_pre)
    dv01 = ntnf.dv01(base_date, curve_pre)

    pu_oficial = 1026.785700
    assert abs(pu - pu_oficial) < 1e-5
    assert dur == 42.0
    assert mod_dur > 0.0
    assert dv01 > 0.0


def test_lft_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 3, 1)

    # Curva de ágio/deságio
    curve_agio = FlatCurve(0.000232)
    lft = LFT(maturity_date)

    cotacao = lft.cotacao(base_date, curve_agio)
    assert cotacao == 99.9926

    # VNA oficial de 20201.049997 em 30/10/2026
    vna_oficial = 20201.049997
    pu = lft.present_value(base_date, curve_agio, vna=vna_oficial)
    pu_oficial = 20199.555119
    assert abs(pu - pu_oficial) < 1e-5


def test_ntnb_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 5, 15)

    # Curva real com taxa indicativa oficial de 4.6629% em DU=133
    t_nodes = np.array([10.0, 133.0, 252.0], dtype=np.float64)
    y_nodes = np.array([0.046629, 0.046629, 0.0500], dtype=np.float64)
    curve_real = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0))

    ntnb = NTNB(maturity_date, coupon_rate=0.06)
    cotacao = ntnb.cotacao(base_date, curve_real)
    assert cotacao == 103.4603

    vna_oficial = 4771.575461
    pu = ntnb.present_value(base_date, curve_real, vna=vna_oficial)
    pu_oficial = 4936.686286
    assert abs(pu - pu_oficial) < 1e-5

    dur = ntnb.duration(base_date, curve_real)
    mod_dur = ntnb.modified_duration(base_date, curve_real)
    dv01 = ntnb.dv01(base_date, curve_real, vna=vna_oficial)
    assert 120.0 < dur < 133.0
    assert mod_dur > 0.0
    assert dv01 > 0.0


def test_ntnb_principal_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 5, 15)

    curve_real = FlatCurve(0.046629)
    ntnb_p = NTNBPrincipal(maturity_date)

    cotacao = ntnb_p.cotacao(base_date, curve_real)
    vna_oficial = 4771.575440
    pu = ntnb_p.present_value(base_date, curve_real, vna=vna_oficial)

    du = ntnb_p.calendar.bizdays(base_date, ntnb_p.maturity_date)
    cot_esperada = math.trunc((100.0 / ((1.0 + 0.046629) ** (du / 252.0))) * 1e4) / 1e4
    pu_esperado = math.trunc((vna_oficial * (cot_esperada / 100.0)) * 1e6) / 1e6

    assert cotacao == cot_esperada
    assert abs(pu - pu_esperado) < 1e-5


def test_ntnc_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2031, 1, 1)

    curve_real = FlatCurve(0.077739)
    # Série 2031 possui cupom editalício de 12% a.a. quando coupon_rate é omitido
    ntnc_12 = NTNC(maturity_date)
    assert ntnc_12.coupon_rate == 0.12
    assert ntnc_12.cotacao(base_date, curve_real) == 118.2632
    pu_12 = ntnc_12.present_value(base_date, curve_real, vna=6765.022425)
    assert abs(pu_12 - 8000.532000) < 1e-5

    # Sobrescrita explícita de cupom (ex.: séries antigas de 6% a.a.) continua suportada
    ntnc = NTNC(maturity_date, coupon_rate=0.06)
    cotacao = ntnc.cotacao(base_date, curve_real)
    assert cotacao == 96.1378

    vna_oficial = 8321.942046
    pu = ntnc.present_value(base_date, curve_real, vna=vna_oficial)
    pu_oficial = 8000.532000
    assert abs(pu - pu_oficial) < 1e-5

    dur = ntnc_12.duration(base_date, curve_real)
    mod_dur = ntnc_12.modified_duration(base_date, curve_real)
    dv01 = ntnc_12.dv01(base_date, curve_real, vna=6765.022425)
    assert dur > 0.0
    assert mod_dur > 0.0
    assert dv01 > 0.0


def test_tpf_multi_curve_pricing():
    base_date = datetime.date(2026, 10, 30)
    maturity_date = datetime.date(2027, 5, 15)

    # Objeto 1: Curva de Taxa Real de IPCA para desconto dos cupons e principal
    curve_real = FlatCurve(0.046629)

    # Objeto 2: Curva de Inflação Implícita (DIC) para projetar o VNA a partir do dia 15
    curve_dic = FlatCurve(0.0450)

    ntnb = NTNB(maturity_date, coupon_rate=0.06)

    # Precificação fornecendo ambos os objetos de curvas
    base_vna_date = datetime.date(2026, 9, 15)
    base_vna = 4750.00
    pu_multi = ntnb.present_value(
        base_date,
        real_curve=curve_real,
        inflation_curve=curve_dic,
        base_vna=base_vna,
        base_vna_date=base_vna_date
    )

    assert pu_multi > 0.0
    assert abs(pu_multi - 4941.909732) < 1e-4


def test_curve_rounding_truncation_anbima():
    t_nodes = np.array([1.0, 102.0, 252.0], dtype=np.float64)
    y_nodes = np.array([0.1415, 0.13784429, 0.1420], dtype=np.float64)

    # Curva padrão contínua (round_decimals = -1)
    curve_cont = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0))
    assert curve_cont.round_decimals == -1

    # Curva parametrizada com truncamento oficial ANBIMA (6 decimais unitárias / 4 decimais percentuais)
    curve_anbima = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0), round_decimals=6, round_mode='trunc')
    assert curve_anbima.round_decimals == 6
    assert curve_anbima.round_mode == 'trunc'

    rate_cont = curve_cont.get_rate(50)
    rate_anbima = curve_anbima.get_rate(50)
    assert rate_anbima == math.trunc(rate_cont * 1e6) / 1e6

    # LTN precificada com ambas as curvas
    ltn = LTN(datetime.date(2027, 4, 1))
    pu_cont = ltn.present_value(datetime.date(2026, 10, 30), curve_cont)
    pu_anbima = ltn.present_value(datetime.date(2026, 10, 30), curve_anbima)
    assert pu_cont > 0.0
    assert pu_anbima > 0.0


def test_build_from_vertices():
    builder = B3CurveBuilder()
    manager = CurveManager()

    t_nodes = [10, 50, 100]
    y_nodes = [0.10, 0.11, 0.12]

    # Construção direta por vértices
    c1 = builder.build_from_vertices(t_nodes, y_nodes)
    c2 = manager.build_from_vertices(t_nodes, y_nodes, round_decimals=6, round_mode='trunc')

    assert c1.round_decimals == -1
    assert c2.round_decimals == 6
    assert c2.round_mode == 'trunc'
    assert c1.get_rate(25) > 0.0
    assert c2.get_rate(25) > 0.0


def test_bond_cashflow_tables():
    base_date = datetime.date(2026, 10, 30)

    # LTN
    curve_ltn = FlatCurve(0.137844)
    ltn = LTN(datetime.date(2027, 4, 1))
    pu_ltn, df_ltn = ltn.present_value(base_date, curve_ltn, return_cashflows=True)
    assert len(df_ltn) == 1
    assert "data_fluxo" in df_ltn.columns
    assert "valor_presente" in df_ltn.columns
    assert abs(df_ltn["valor_presente"].iloc[0] - pu_ltn) < 1e-5

    # NTN-F
    curve_ntnf = FlatCurve(0.149501)
    ntnf = NTNF(datetime.date(2029, 1, 1), coupon_rate=0.10)
    pu_ntnf, df_ntnf = ntnf.present_value(base_date, curve_ntnf, return_cashflows=True)
    assert len(df_ntnf) == 5
    assert set(["data_fluxo", "du", "tipo", "fluxo_nominal", "taxa", "fator_desconto", "valor_presente"]).issubset(df_ntnf.columns)
    assert abs(df_ntnf["valor_presente"].sum() - pu_ntnf) < 1e-4

    # NTN-B
    curve_ntnb = FlatCurve(0.046629)
    ntnb = NTNB(datetime.date(2027, 5, 15), coupon_rate=0.06)
    pu_ntnb, df_ntnb = ntnb.present_value(base_date, curve_ntnb, vna=4771.575461, return_cashflows=True)
    assert len(df_ntnb) == 2
    assert set(["data_fluxo", "du", "tipo", "fluxo_cotação", "taxa_real", "fator_desconto", "cotação_descontada", "vna", "valor_presente"]).issubset(df_ntnb.columns)
    assert abs(df_ntnb["valor_presente"].sum() - pu_ntnb) < 1e-2


@pytest.mark.market_data("dados/b3/ANBIMA_MS_20261030.csv")
def test_all_anbima_bonds_20261030():
    import os
    import pandas as pd
    from pathlib import Path

    csv_path = Path(__file__).resolve().parents[1] / "dados" / "b3" / "ANBIMA_MS_20261030.csv"
    if not csv_path.exists():
        pytest.skip("Arquivo ANBIMA_MS_20261030.csv não encontrado no repositório.")

    df = pd.read_csv(csv_path, sep="@", encoding="latin1")
    base_date = datetime.date(2026, 10, 30)

    # VNAs oficiais vigentes em 30/10/2026
    vna_lft = 20201.049997
    vna_ntnb = 4771.575461
    vna_ntnc = 6765.022425

    tested_count = 0
    for _, row in df.iterrows():
        tit = str(row["Titulo"]).strip()
        dt_vcto_str = str(int(row["Data Vencimento"]))
        dt_vcto = datetime.date(int(dt_vcto_str[:4]), int(dt_vcto_str[4:6]), int(dt_vcto_str[6:8]))

        tx_str = str(row["Tx. Indicativas"]).replace(".", "").replace(",", ".")
        tx = float(tx_str) / 100.0

        pu_ofic_str = str(row["PU"]).replace(".", "").replace(",", ".")
        pu_ofic = float(pu_ofic_str)

        curve = FlatCurve(tx)

        if tit == "LTN":
            bond = LTN(dt_vcto)
            pu_calc, cf_df = bond.present_value(base_date, curve, return_cashflows=True)
        elif tit == "NTN-F":
            bond = NTNF(dt_vcto, coupon_rate=0.10)
            pu_calc, cf_df = bond.present_value(base_date, curve, return_cashflows=True)
        elif tit == "LFT":
            bond = LFT(dt_vcto)
            pu_calc, cf_df = bond.present_value(base_date, curve, vna=vna_lft, return_cashflows=True)
        elif tit == "NTN-B":
            bond = NTNB(dt_vcto, coupon_rate=0.06)
            pu_calc, cf_df = bond.present_value(base_date, curve, vna=vna_ntnb, return_cashflows=True)
        elif tit == "NTN-C":
            bond = NTNC(dt_vcto)
            pu_calc, cf_df = bond.present_value(base_date, curve, vna=vna_ntnc, return_cashflows=True)
        else:
            continue

        assert abs(pu_calc - pu_ofic) < 0.01, f"Divergência em {tit} {dt_vcto}: calc={pu_calc}, ofic={pu_ofic}"
        assert abs(pu_calc - pu_ofic) < 1e-4, f"Divergência superior a 1e-4 em {tit} {dt_vcto}"
        assert len(cf_df) > 0
        tested_count += 1

    assert tested_count == 50


def test_ntnb_vna_calculation_offline_and_online():
    from bz_pricing.core.vna_engine import VNAEngine, calculate_ntnb_vna, NTNB_BASE_DATE, NTNB_BASE_VALUE

    # 1. Cálculo offline determinístico a partir de série de IPCA mensal (base 15/07/2000 = R$ 1.000,00)
    ipca_hist = {
        "2000-07-01": 0.0161,
        "2000-08-01": 0.0131,
        "2000-09-01": 0.0023,
    }
    eng = VNAEngine.for_ntnb(ipca_history=ipca_hist, allow_download=False)
    vna_15oct = eng.calculate_vna(datetime.date(2000, 10, 15), truncate_monthly=False)
    expected_15oct = math.trunc((NTNB_BASE_VALUE * 1.0161 * 1.0131 * 1.0023) * 1e6) / 1e6
    assert abs(vna_15oct - expected_15oct) < 1e-6

    # Pró-rata DU com ipca_proj explícito entre 15/09/2000 e 15/10/2000
    vna_pro = calculate_ntnb_vna(
        datetime.date(2000, 9, 29),
        ipca_proj=0.0040,
        ipca_history={"2000-07-01": 0.0161, "2000-08-01": 0.0131},
        allow_download=False,
    )
    assert vna_pro > NTNB_BASE_VALUE * 1.0161 * 1.0131

    # 2. NTNB calcula automaticamente o VNA sem exigir parâmetro vna manual (via vna_engine offline)
    eng_2026 = VNAEngine(datetime.date(2026, 9, 15), 4750.0)
    eng_2026.ipca_history = eng_2026.ipca_history.copy()
    import pandas as _pd
    eng_2026.ipca_history.loc[_pd.Timestamp("2026-09-01")] = 0.0044
    ntnb = NTNB(datetime.date(2027, 5, 15), coupon_rate=0.06)
    vna_ntnb = ntnb.calculate_vna(datetime.date(2026, 10, 30), ipca_proj=0.0020, vna_engine=eng_2026)
    assert vna_ntnb > 4750.0

    pu_auto, df_auto = ntnb.present_value(
        datetime.date(2026, 10, 30),
        FlatCurve(0.06),
        ipca_proj=0.0020,
        vna_engine=eng_2026,
        return_cashflows=True,
    )
    assert pu_auto > 0.0
    assert abs(df_auto["vna"].iloc[0] - vna_ntnb) < 1e-6


@pytest.mark.online
def test_ntnb_vna_calculation_online_bcb():
    from bz_pricing.core.vna_engine import calculate_ntnb_vna

    # Cálculo online oficial (BCB SGS 433) na data-base 30/10/2026 com projeção de mercado ~0.20%
    vna_2026 = calculate_ntnb_vna(datetime.date(2026, 10, 30), ipca_proj=0.001972)
    assert abs(vna_2026 - 4771.575461) < 0.05


def test_tpf_custom_cashflows():
    import pandas as pd
    base_dt = datetime.date(2026, 10, 30)
    curve = FlatCurve(0.12)

    # Fluxos customizados passados via lista de tuplas (data, valor, tipo)
    custom = [
        (datetime.date(2027, 1, 4), 50.0, "Cupom"),
        (datetime.date(2027, 7, 1), 1050.0, "Cupom + Principal"),
    ]
    ntnf_custom = NTNF(custom_cashflows=custom)
    pu_c, df_c = ntnf_custom.present_value(base_dt, curve, return_cashflows=True)
    assert len(df_c) == 2
    assert abs(pu_c - df_c["valor_presente"].sum()) < 1e-6
    assert ntnf_custom.duration(base_dt, curve) > 0.0
    assert ntnf_custom.modified_duration(base_dt, curve) > 0.0
    assert ntnf_custom.dv01(base_dt, curve) > 0.0

    # Mesmo suporte em LTN (dict) e NTNB (DataFrame com fluxo_cotação + VNA)
    ltn_custom = LTN(custom_cashflows={datetime.date(2027, 7, 1): 1000.0})
    assert abs(ltn_custom.present_value(base_dt, curve) - LTN(datetime.date(2027, 7, 1)).present_value(base_dt, curve)) < 1e-4

    df_nb = pd.DataFrame({
        "data_fluxo": [datetime.date(2027, 5, 15)],
        "fluxo_cotação": [103.0],
        "tipo": ["Principal"],
    })
    ntnb_custom = NTNB(datetime.date(2027, 5, 15), custom_cashflows=df_nb)
    pu_nb = ntnb_custom.present_value(base_dt, FlatCurve(0.05), vna=4771.575461)
    assert pu_nb > 4700.0


@pytest.mark.online
def test_lft_vna_online_bcb():
    from bz_pricing.core.vna_engine import calculate_lft_vna

    # LFT oficial (base R$ 1.000,00 em 01/07/2000) na data 30/10/2026 = 20201.049997
    vna_lft = calculate_lft_vna(datetime.date(2026, 10, 30))
    assert abs(vna_lft - 20201.049997) < 1e-6

    lft = LFT(datetime.date(2029, 3, 1))
    pu_lft = lft.present_value(datetime.date(2026, 10, 30), FlatCurve(0.001))
    assert pu_lft > 20000.0


def test_vna_from_vne_all_titles():
    from bz_pricing.core.vna_engine import calculate_vna_from_vne
    from bz_pricing.instruments.credit import Debenture

    # Genérico a partir de VNE offline para SELIC/CDI, IGP-M, IPCA e PRE
    vna_pre = calculate_vna_from_vne(1000.0, "2026-01-02", "2026-10-30", indexador="PRE")
    assert vna_pre == 1000.0

    daily = {"2026-10-28": 0.0005, "2026-10-29": 0.0005}
    vna_cdi = calculate_vna_from_vne(1000.0, "2026-10-28", "2026-10-30", indexador="CDI", history=daily, allow_download=False)
    assert abs(vna_cdi - 1001.00025) < 1e-6

    vna_selic = calculate_vna_from_vne(1000.0, "2026-10-28", "2026-10-30", indexador="SELIC", history=daily, allow_download=False)
    assert abs(vna_selic - 1001.00025) < 1e-6
    lft = LFT(datetime.date(2029, 3, 1))
    pu_lft_off = lft.present_value(datetime.date(2026, 10, 30), FlatCurve(0.001), vna=vna_selic)
    assert pu_lft_off > 990.0

    vna_igpm = calculate_vna_from_vne(
        1000.0, "2026-08-01", "2026-10-01", indexador="IGP-M",
        history={"2026-08-01": 0.0050, "2026-09-01": 0.0040},
        allow_download=False,
    )
    assert abs(vna_igpm - math.trunc((1000.0 * 1.005 * 1.004) * 1e6) / 1e6) < 1e-6

    # 3. Debênture / Crédito calculando VNA a partir do VNE
    deb = Debenture("DEB-VNE", maturity_date="2028-10-15", indexador="IPCA", issue_date="2026-08-15", nominal_value=1000.0)
    vna_deb = deb.calculate_vna(
        "2026-10-15",
        history={"2026-08-01": 0.0030, "2026-09-01": 0.0020},
        allow_download=False,
    )
    assert abs(vna_deb - math.trunc((1000.0 * 1.003 * 1.002) * 1e6) / 1e6) < 1e-6


def test_infer_anbima_vna_and_ntnc_index_ratio():
    from bz_pricing.core.vna_engine import calculate_ntnc_vna, infer_anbima_vna_and_projection

    # Extrai VNA oficial e projeção implícita da NTN-C 2031 (12%) em 30/10/2026
    res_ntnc = infer_anbima_vna_and_projection(
        pu_anbima=8000.532,
        cotacao_anbima=118.2632,
        vna_last_anniv=6671.488370,
        du_calc=20,
        du_total=20,
    )
    assert abs(res_ntnc["vna_oficial"] - 6765.022425) < 1e-6
    assert abs(res_ntnc["proj_implicita"] - 0.014020) < 1e-5

    # Fórmula por razão de Números-Índice FGV offline (com pró-rata)
    vna_idx = calculate_ntnc_vna(
        datetime.date(2026, 10, 15),
        vne=1000.0,
        igpm_proj=0.014,
        base_index=100.0,
        current_index=667.148837,
        allow_download=False,
    )
    assert vna_idx > 6671.488370 and vna_idx < 6765.0


def test_tpf_modified_duration_sloped_curve():
    base_date = datetime.date(2026, 10, 30)
    # Estrutura inclinada acentuada para testar ponderação fluxo a fluxo em M5
    t_nodes = np.array([21.0, 252.0, 504.0, 1260.0], dtype=np.float64)
    y_nodes = np.array([0.08, 0.11, 0.14, 0.17], dtype=np.float64)
    curve_slope = SimpleCurve(t_nodes, y_nodes, FlatForward252Interpolator(0, 0))

    ntnf = NTNF(datetime.date(2031, 1, 1), coupon_rate=0.10)
    mod_dur = ntnf.modified_duration(base_date, curve_slope)
    # Valor de referência fluxo a fluxo (sem usar taxa do último vértice como aproximação)
    cf = ntnf.cashflow_table(base_date, curve_slope)
    expected_md = float(((cf["du"] / 252.0) / (1.0 + cf["taxa"]) * cf["valor_presente"]).sum() / cf["valor_presente"].sum())
    assert abs(mod_dur - expected_md) < 1e-6

    # Em NTN-B inclinada também deve coincidir com o fluxo a fluxo exato
    t_r = np.array([21.0, 252.0, 1008.0], dtype=np.float64)
    y_r = np.array([0.04, 0.06, 0.09], dtype=np.float64)
    curve_real = SimpleCurve(t_r, y_r, FlatForward252Interpolator(0, 0))
    ntnb = NTNB(datetime.date(2030, 8, 15), coupon_rate=0.06)
    cf_b = ntnb.cashflow_table(base_date, curve_real, vna=4771.575461)
    expected_md_b = float(((cf_b["du"] / 252.0) / (1.0 + cf_b["taxa_real"]) * cf_b["valor_presente"]).sum() / cf_b["valor_presente"].sum())
    assert abs(ntnb.modified_duration(base_date, curve_real) - expected_md_b) < 1e-6


def test_tpf_offline_series_and_empirical_real_discount():
    import os
    import pandas as pd
    from bz_pricing.core.calendars import get_calendar
    from bz_pricing.bonds.builder import TPFBuilder
    from bz_pricing.core.vna_engine import VNAEngine
    from bz_pricing.data.loaders import B3DataLoader

    base_date = datetime.date(2026, 10, 30)
    # 1. Histórico mensal sintético completo para garantir operação 100% offline desde 2000 até 2026
    months = pd.date_range("2000-06-01", "2026-10-01", freq="MS")
    ipca_hist = pd.Series(0.004, index=months)
    ipca_projs = pd.Series([0.0045], index=[pd.Timestamp("2026-11-01")])

    ntnb = NTNB(datetime.date(2030, 8, 15), coupon_rate=0.06)
    vna_off = ntnb.calculate_vna(
        base_date,
        ipca_proj=0.0035,
        ipca_history=ipca_hist,
        ipca_projections=ipca_projs,
        allow_download=False,
    )
    assert vna_off > 1000.0
    real_crv = FlatCurve(0.065)
    pu_off, df_off = ntnb.present_value(
        base_date, real_crv, ipca_proj=0.0035, ipca_history=ipca_hist, allow_download=False, return_cashflows=True
    )
    pu_vna = ntnb.present_value(base_date, real_crv, vna=vna_off)
    assert abs(pu_off - pu_vna) < 1e-6
    assert abs(
        ntnb.dv01(base_date, real_crv, ipca_proj=0.0035, ipca_history=ipca_hist, allow_download=False)
        - ntnb.dv01(base_date, real_crv, vna=vna_off)
    ) < 1e-9

    # Sem vna nem ipca_history com allow_download=False deve falhar explicitamente
    with pytest.raises(ValueError):
        ntnb.present_value(base_date, real_crv, allow_download=False)

    # NTNBPrincipal offline
    ntnbp = NTNBPrincipal(datetime.date(2035, 5, 15))
    vna_p = ntnbp.calculate_vna(base_date, ipca_proj=0.0035, ipca_history=ipca_hist, allow_download=False)
    assert abs(vna_p - vna_off) < 1e-6
    assert abs(
        ntnbp.present_value(base_date, real_crv, ipca_proj=0.0035, ipca_history=ipca_hist, allow_download=False)
        - ntnbp.present_value(base_date, real_crv, vna=vna_p)
    ) < 1e-6

    # NTNC offline por séries de IGP-M e por razão de Números-Índice FGV
    ntnc = NTNC(datetime.date(2031, 1, 1), coupon_rate=0.12)
    vna_c_hist = ntnc.calculate_vna(base_date, igpm_proj=0.005, igpm_history=ipca_hist, allow_download=False)
    vna_c_idx = ntnc.calculate_vna(
        base_date, base_index=100.0, current_index=670.0, igpm_proj=0.005, allow_download=False
    )
    assert vna_c_hist > 1000.0 and vna_c_idx > 6700.0
    assert abs(
        ntnc.present_value(
            base_date, real_crv, base_index=100.0, current_index=670.0, igpm_proj=0.005, allow_download=False
        )
        - ntnc.present_value(base_date, real_crv, vna=vna_c_idx)
    ) < 1e-6

    # Custom holidays isolado na instância de TPF
    ltn_std = LTN(datetime.date(2027, 1, 4))
    ltn_custom = LTN(datetime.date(2027, 1, 4), holidays=["2026-11-16"])
    assert ltn_custom.calendar.bizdays(base_date, ltn_custom.maturity_date) == (
        ltn_std.calendar.bizdays(base_date, ltn_std.maturity_date) - 1
    )

    # E7: TPFBuilder com real_discount=True usa VNA na data-base consistente com real_curve
    eng = VNAEngine(base_vna_date=datetime.date(2000, 7, 15), base_vna_value=1000.0)
    eng.ipca_history = ipca_hist
    eng.ipca_projections = pd.Series(0.004, index=pd.date_range("2026-11-01", "2035-06-01", freq="MS"))
    cal = get_calendar("B3")
    ldr = B3DataLoader(data_dir="dados/b3")
    builder = TPFBuilder(ldr, cal)
    gb_real = builder.build_from_empirical_cashflows(
        base_date, "NTN-B", datetime.date(2028, 8, 15), vna_engine=eng, real_discount=True
    )
    gb_nom = builder.build_from_empirical_cashflows(
        base_date, "NTN-B", datetime.date(2028, 8, 15), vna_engine=eng, real_discount=False
    )
    assert gb_nom.present_value(real_crv) > gb_real.present_value(real_crv)
    ntnb_short = NTNB(datetime.date(2028, 8, 15), coupon_rate=0.06)
    pu_expected = ntnb_short.present_value(base_date, real_crv, vna_engine=eng)
    assert abs(gb_real.present_value(real_crv) - pu_expected) / pu_expected < 1e-4


def test_offshore_bonds_ust_tbill_tnote_tips_and_corporate():
    import pandas as pd
    from bz_pricing.curves.offshore import bootstrap_ois_curve, bootstrap_treasury_curve
    from bz_pricing.instruments import (
        HazardRateCurve,
        OffshoreBond,
        TIPS,
        USTreasuryBill,
        USTreasuryNoteBond,
    )

    base_dt = datetime.date(2026, 10, 30)

    # 1. US Treasury Bill (curto <= 182 DC e longo > 182 DC)
    tbill_short = USTreasuryBill(datetime.date(2027, 1, 29), face_value=1_000_000.0)  # 91 dias
    m_short = tbill_short.risk_metrics(base_dt, discount_rate=0.042)
    p100_short = 100.0 * (1.0 - 0.042 * (91.0 / 360.0))
    assert abs(m_short["price_per_100"] - p100_short) < 1e-12
    assert abs(tbill_short.discount_rate_from_price(base_dt, p100_short) - 0.042) < 1e-12
    assert m_short["money_market_yield"] > 0.042
    assert abs(m_short["bond_equivalent_yield"] - ((100.0 - p100_short) / p100_short) * (365.0 / 91.0)) < 1e-12
    assert abs(tbill_short.present_value(base_dt, discount_rate=0.042) - 1_000_000.0 * (p100_short / 100.0)) < 1e-8
    assert tbill_short.dv01(base_dt, 0.042) > 0.0

    tbill_long = USTreasuryBill(datetime.date(2027, 10, 29))  # 364 dias (> 182 DC)
    bey_long = tbill_long.bond_equivalent_yield(base_dt, 0.043)
    p100_long = tbill_long.price_per_100(base_dt, 0.043)
    t_yr = 364.0 / 365.0
    check_bey = (p100_long / 100.0) * (1.0 + bey_long / 2.0) * (1.0 + (bey_long / 2.0) * (2.0 * t_yr - 1.0))
    assert abs(check_bey - 1.0) < 1e-12

    sofr = bootstrap_ois_curve([30, 90, 180, 360, 720, 1800, 3600], [0.041, 0.0415, 0.042, 0.0425, 0.0435, 0.0445, 0.0455], convention="ACT/360")
    assert tbill_short.present_value(base_dt, discount_curve=sofr) > 980_000.0
    assert len(tbill_short.cashflow_table(base_dt, discount_curve=sofr)) == 1

    # 2. US Treasury Note/Bond (ACT/ACT ICMA, regra EOM, Street YTM e curva zero Treasury)
    tnote = USTreasuryNoteBond(datetime.date(2036, 5, 15), coupon_rate=0.0425, issue_date=datetime.date(2026, 5, 15))
    rm_tn = tnote.risk_metrics(base_dt, ytm=0.044)
    assert rm_tn["accrued_interest"] > 0.0
    assert abs(rm_tn["dirty_price"] - (rm_tn["clean_price"] + rm_tn["accrued_interest"])) < 1e-12
    assert abs(tnote.ytm_from_clean_price(base_dt, rm_tn["clean_price"]) - 0.044) < 1e-10
    assert abs(tnote.ytm_from_dirty_price(base_dt, rm_tn["dirty_price"]) - 0.044) < 1e-10
    assert rm_tn["macaulay_duration"] > rm_tn["modified_duration"] > 5.0
    assert rm_tn["dv01"] > 0.0 and rm_tn["convexity"] > 0.0

    # Schedule EOM (fim de fevereiro -> fim de agosto)
    tn_eom = USTreasuryNoteBond(datetime.date(2030, 2, 28), coupon_rate=0.04, end_of_month=True)
    cpns_eom = tn_eom.get_coupon_dates(base_dt)
    assert datetime.date(2029, 8, 31) in cpns_eom

    ust_crv = bootstrap_treasury_curve([90, 182.5, 365, 730, 1825, 3650], [0.041, 0.042, 0.0425, 0.0435, 0.0445, 0.046], coupon_freq=2, day_count_basis=365.0)
    pv_tn_crv, df_tn = tnote.present_value(base_dt, ust_crv, return_cashflows=True)
    assert pv_tn_crv > 90.0 and not df_tn.empty

    # 3. TIPS (interpolação CPI-U 3M/2M e piso par contra deflação)
    cpi_hist = {
        "2026-06-01": 314.0,
        "2026-07-01": 315.0,
        "2026-08-01": 316.55,
    }
    tips = TIPS(datetime.date(2036, 7, 15), coupon_rate=0.0175, issue_cpi=300.0, issue_date=datetime.date(2026, 7, 15))
    ref_cpi = tips.reference_cpi(base_dt, cpi_hist)
    expected_ref = round(315.0 + ((30 - 1) / 31.0) * (316.55 - 315.0), 5)
    assert abs(ref_cpi - expected_ref) < 1e-12
    ir = tips.index_ratio(base_dt, cpi_history=cpi_hist)
    assert abs(ir - round(expected_ref / 300.0, 5)) < 1e-12
    rm_tips = tips.risk_metrics(base_dt, real_ytm=0.019, cpi_history=cpi_hist)
    assert abs(rm_tips["adjusted_dirty_price"] - rm_tips["real_dirty_price"] * ir) < 1e-10
    assert abs(tips.real_ytm_from_clean_price(base_dt, rm_tips["real_clean_price"]) - 0.019) < 1e-10
    assert tips.deflation_floor_principal(terminal_index_ratio=0.92) == 100.0
    assert abs(tips.deflation_floor_principal(terminal_index_ratio=1.18) - 118.0) < 1e-12

    # 4. OffshoreBond (30/360, ACT/365, ACT/360, G-Spread, Z-Spread e Hazard CVA)
    for conv in ("30/360", "ACT/365", "ACT/360", "ACT/ACT_ICMA"):
        corp = OffshoreBond(datetime.date(2031, 8, 15), coupon_rate=0.055, issue_date=datetime.date(2024, 8, 15), day_count=conv, freq=2)
        p_c = corp.clean_price(base_dt, 0.062)
        assert 90.0 < p_c < 105.0
        assert abs(corp.ytm_from_clean_price(base_dt, p_c) - 0.062) < 1e-10

    corp_30 = OffshoreBond(datetime.date(2031, 8, 15), coupon_rate=0.055, issue_date=datetime.date(2024, 8, 15), day_count="30/360", freq=2)
    ust_par_pts = {1.0: 0.042, 3.0: 0.0435, 5.0: 0.045, 10.0: 0.0465}
    g_sp = corp_30.g_spread(base_dt, 0.062, ust_par_pts)
    assert 0.015 < g_sp < 0.020

    clean_97 = corp_30.clean_price(base_dt, 0.062)
    z_sp = corp_30.z_spread(base_dt, clean_97, sofr, clean_input=True)
    assert 0.010 < z_sp < 0.025

    hz = HazardRateCurve([252, 756], [0.02, 0.025], recovery_rate=0.40)
    rv = corp_30.risky_present_value(base_dt, sofr, hazard_curve=hz)
    assert 0.0 < rv["pv_risky"] < rv["pv_risk_free"]
    lam_imp = corp_30.implied_hazard_rate(base_dt, rv["pv_risky"], sofr, recovery_rate=0.40)
    assert lam_imp > 0.01


@pytest.mark.parametrize(
    "day_count,compounding,freq,truncate,times,cfs,rate,expected_basis,expected_trunc",
    [
        ("BUS/252", "exponential", 1, None, [126.0, 252.0, 378.0], [50.0, 50.0, 1050.0], 0.12, 252.0, (14, 8, 6)),
        ("BUS/252", "exponential", 1, False, [126.0, 252.0, 378.0], [50.0, 50.0, 1050.0], 0.12, 252.0, (-1, -1, -1)),
        ("ACT/360", "simple", 1, None, [90.0, 180.0, 270.0], [25.0, 25.0, 1025.0], 0.045, 360.0, (-1, -1, -1)),
        ("ACT/360", "continuous", 1, None, [90.0, 180.0, 360.0], [25.0, 25.0, 1025.0], 0.045, 360.0, (-1, -1, -1)),
        ("ACT/365", "continuous", 1, None, [182.5, 365.0, 730.0], [30.0, 30.0, 1030.0], 0.05, 365.0, (-1, -1, -1)),
        ("30/360", "compound", 2, None, [180.0, 360.0, 540.0], [27.5, 27.5, 1027.5], 0.06, 360.0, (-1, -1, -1)),
        ("ACT/ACT", "compound", 2, None, [182.625, 365.25, 730.5], [22.0, 22.0, 1022.0], 0.044, 365.25, (-1, -1, -1)),
        (1, 1, 1, None, [90.0, 180.0], [20.0, 1020.0], 0.048, 360.0, (-1, -1, -1)),
        (360.0, "simple", 1, None, [90.0, 180.0], [20.0, 1020.0], 0.048, 360.0, (-1, -1, -1)),
        (1.0, "compound", 2, None, [0.5, 1.0, 1.5], [27.5, 27.5, 1027.5], 0.06, 1.0, (-1, -1, -1)),
    ],
)
def test_generic_cashflow_bond_multimarket_conventions(
    day_count, compounding, freq, truncate, times, cfs, rate, expected_basis, expected_trunc
):
    from bz_pricing.core import Compounding, DayCount, discount_factor
    from bz_pricing.core.bonds import GenericCashflowBond

    dc_arg = DayCount(day_count) if isinstance(day_count, int) and day_count == 1 else day_count
    comp_arg = Compounding(compounding) if isinstance(compounding, int) and compounding == 1 else compounding

    bond = GenericCashflowBond(
        times,
        cfs,
        day_count=dc_arg,
        compounding=comp_arg,
        freq=freq,
        truncate=truncate,
    )
    assert bond.day_count_basis == expected_basis
    assert (bond.df_trunc_decimals, bond.flow_trunc_decimals, bond.pv_trunc_decimals) == expected_trunc

    crv = FlatCurve(rate)
    pv = bond.present_value(crv)
    dur = bond.duration(crv)
    mac_dur = bond.macaulay_duration(crv)
    mod_dur = bond.modified_duration(crv)
    dv01 = bond.dv01(crv)
    conv = bond.convexity(crv)
    details = bond.cashflow_details(crv)
    rm = bond.risk_metrics(crv)

    assert len(details) == len(times)
    assert rm["present_value"] == pv
    assert rm["duration"] == dur
    assert rm["macaulay_duration"] == mac_dur
    assert rm["modified_duration"] == mod_dur
    assert rm["dv01"] == dv01
    assert rm["convexity"] == conv
    assert abs(mac_dur - dur / expected_basis) < 1e-12
    assert abs(dv01 - pv * mod_dur * 1e-4) < 1e-12

    if expected_trunc == (-1, -1, -1):
        expected_pvs = [
            cf * float(discount_factor(rate, t / expected_basis, comp_arg, freq, -1))
            for t, cf in zip(times, cfs)
        ]
        expected_pv = sum(expected_pvs)
        assert abs(pv - expected_pv) < 1e-10
        assert abs(sum(row[4] for row in details) - pv) < 1e-10

        eps = 1e-5
        pv_up = bond.present_value(FlatCurve(rate + eps))
        pv_dn = bond.present_value(FlatCurve(rate - eps))
        fd_mod_dur = -(pv_up - pv_dn) / (2.0 * eps * pv)
        fd_conv = (pv_up - 2.0 * pv + pv_dn) / (eps * eps * pv)
        assert abs(mod_dur - fd_mod_dur) < 1e-7
        assert abs(conv - fd_conv) < 1e-5
    else:
        assert abs(sum(row[4] for row in details) - pv) < 1e-5


def test_generic_cashflow_bond_offshore_and_curve_conventions():
    from bz_pricing.core.bonds import GenericCashflowBond
    from bz_pricing.core.curves import SvenssonCurve
    from bz_pricing.core.interpolators import MonotoneConvexInterpolator
    from bz_pricing.curves.offshore import bootstrap_ois_curve
    from bz_pricing.instruments import OffshoreBond

    base_dt = datetime.date(2026, 10, 30)
    corp = OffshoreBond(
        datetime.date(2031, 8, 15),
        coupon_rate=0.055,
        issue_date=datetime.date(2024, 8, 15),
        day_count="30/360",
        freq=2,
    )
    ytm = 0.062
    rm_corp = corp.risk_metrics(base_dt, ytm)
    _, taus, amounts = corp._cashflow_times_and_amounts(base_dt)

    gb_corp = GenericCashflowBond(
        taus,
        amounts,
        day_count=1.0,
        compounding="compound",
        freq=2,
        truncate=False,
    )
    rm_gb = gb_corp.risk_metrics(FlatCurve(ytm))
    assert abs(rm_gb["present_value"] - rm_corp["dirty_price"]) < 1e-10
    assert abs(rm_gb["macaulay_duration"] - rm_corp["macaulay_duration"]) < 1e-10
    assert abs(rm_gb["modified_duration"] - rm_corp["modified_duration"]) < 1e-10
    assert abs(rm_gb["dv01"] - rm_corp["dv01"]) < 1e-10
    assert abs(rm_gb["convexity"] - rm_corp["convexity"]) < 1e-10

    sofr = bootstrap_ois_curve(
        [30, 90, 180, 360, 720, 1800],
        [0.041, 0.0415, 0.042, 0.0425, 0.0435, 0.0445],
        convention="ACT/360",
    )
    assert sofr.has_convention is True
    assert sofr.day_count_basis == 360.0
    assert sofr.compounding == "continuous"

    dcs = np.array([90.0, 180.0, 360.0, 720.0], dtype=np.float64)
    cfs = np.array([25.0, 25.0, 25.0, 1025.0], dtype=np.float64)
    gb_curve = GenericCashflowBond(dcs, cfs, day_count="ACT/360", compounding="simple", use_curve_conventions=True)
    pv_auto = gb_curve.present_value(sofr)
    pv_expected = sum(cf * sofr.discount_factor(dc) for dc, cf in zip(dcs, cfs))
    assert abs(pv_auto - pv_expected) < 1e-10

    sv = SvenssonCurve(0.052, -0.015, -0.012, 0.018, 1.2, 4.5, day_count_basis=365.0)
    gb_sv = GenericCashflowBond(dcs, cfs, day_count="ACT/360", compounding="simple", use_curve_conventions=True)
    assert abs(gb_sv.present_value(sv) - sum(cf * sv.discount_factor(dc) for dc, cf in zip(dcs, cfs))) < 1e-10

    fc_plain = FlatCurve(0.05)
    assert fc_plain.has_convention is False
    assert fc_plain.day_count_basis is None
    assert fc_plain.compounding is None

    fc_offshore = FlatCurve(0.05, day_count="ACT/360", compounding="continuous")
    assert fc_offshore.has_convention is True
    assert fc_offshore.day_count_basis == 360.0
    assert fc_offshore.compounding == "continuous"
    assert abs(fc_offshore.discount_factor(180.0) - math.exp(-0.05 * 0.5)) < 1e-12

    sc_b3 = SimpleCurve(np.array([1.0, 252.0]), np.array([0.12, 0.13]), FlatForward252Interpolator(0, 0))
    assert sc_b3.has_convention is True
    assert sc_b3.day_count_basis == 252.0
    assert sc_b3.compounding == "exponential"
    assert abs(sc_b3.discount_factor(252.0) - (1.0 / 1.13)) < 1e-12

    sc_mc = SimpleCurve(np.array([90.0, 360.0]), np.array([0.04, 0.045]), MonotoneConvexInterpolator(0, 1, 360.0, "continuous"))
    assert sc_mc.has_convention is True
    assert sc_mc.day_count_basis == 360.0
    assert sc_mc.compounding == "continuous"


def test_generic_cashflow_bond_edge_cases():
    from bz_pricing.core import resolve_day_count_basis
    from bz_pricing.core.bonds import GenericCashflowBond

    empty_bond = GenericCashflowBond([], [], day_count="ACT/360", compounding="simple")
    crv = FlatCurve(0.05)
    assert empty_bond.present_value(crv) == 0.0
    assert empty_bond.duration(crv) == 0.0
    assert empty_bond.macaulay_duration(crv) == 0.0
    assert empty_bond.modified_duration(crv) == 0.0
    assert empty_bond.dv01(crv) == 0.0
    assert empty_bond.convexity(crv) == 0.0
    assert empty_bond.cashflow_details(crv) == []

    past_mixed = GenericCashflowBond([-30.0, 0.0, 180.0], [50.0, 50.0, 1000.0], day_count="ACT/360", compounding="simple")
    assert len(past_mixed.cashflow_details(FlatCurve(0.0))) == 1
    assert abs(past_mixed.present_value(FlatCurve(0.0)) - 1000.0) < 1e-12

    with pytest.raises(ValueError):
        GenericCashflowBond([90.0, 180.0], [100.0])
    with pytest.raises(ValueError):
        GenericCashflowBond([90.0], [100.0], day_count="INVALID_CONV")
    with pytest.raises(ValueError):
        GenericCashflowBond([90.0], [100.0], compounding="invalid_comp")
    with pytest.raises(ValueError):
        GenericCashflowBond([90.0], [100.0], day_count=True)
    with pytest.raises(ValueError):
        GenericCashflowBond([90.0], [100.0], day_count=-360.0)
    with pytest.raises(ValueError):
        resolve_day_count_basis(False)


def test_hazard_rate_curve_multimarket_and_custom_credit_conventions():
    from bz_pricing.core import Compounding
    from bz_pricing.core.credit_core import compute_custom_credit_flows, evaluate_gross_up_pv
    from bz_pricing.instruments import HazardRateCurve

    hz_360 = HazardRateCurve([180, 360], [0.02, 0.03], recovery_rate=0.40, day_count="ACT/360")
    assert hz_360.day_count_basis == 360.0
    assert abs(hz_360.survival_prob(180) - math.exp(-0.02 * 0.5)) < 1e-12
    assert abs(hz_360.survival_prob_time(1.0) - math.exp(-(0.02 * 0.5 + 0.03 * 0.5))) < 1e-12
    hz_shift = hz_360.shifted(0.01)
    assert hz_shift.day_count_basis == 360.0
    assert abs(hz_shift.survival_prob(180) - math.exp(-0.03 * 0.5)) < 1e-12

    hz_cont = HazardRateCurve.from_credit_spreads([365, 730], [0.024, 0.030], recovery_rate=0.40, day_count="ACT/365", compounding="continuous")
    assert hz_cont.day_count_basis == 365.0
    assert abs(hz_cont.hazard_rate(365) - (0.024 / 0.60)) < 1e-12

    du_arr = np.array([90, 180, 360], dtype=np.int32)
    fl_arr = np.array([25.0, 25.0, 1025.0], dtype=np.float64)
    r_val = 0.045
    r_arr = np.full(3, r_val, dtype=np.float64)

    df_arr, pv_arr, metrics = compute_custom_credit_flows(
        du_arr,
        fl_arr,
        r_arr,
        1e6,
        day_count_basis=360.0,
        compounding=Compounding.SIMPLE_LINEAR,
        freq=1,
        df_trunc_decimals=-1,
    )
    pu, _, dur_yrs, d_mod, _, conv = metrics
    pv_gross = evaluate_gross_up_pv(
        du_arr,
        fl_arr,
        r_val,
        day_count_basis=360.0,
        compounding=Compounding.SIMPLE_LINEAR,
        freq=1,
    )
    assert abs(pv_gross - float(np.sum(pv_arr))) < 1e-10
    assert abs(df_arr[0] - (1.0 + r_val * 0.25)) < 1e-12
    assert dur_yrs > 0.8

    eps = 1e-5
    pv_center = evaluate_gross_up_pv(du_arr, fl_arr, r_val, day_count_basis=360.0, compounding=Compounding.SIMPLE_LINEAR, freq=1)
    pv_up = evaluate_gross_up_pv(du_arr, fl_arr, r_val + eps, day_count_basis=360.0, compounding=Compounding.SIMPLE_LINEAR, freq=1)
    pv_dn = evaluate_gross_up_pv(du_arr, fl_arr, r_val - eps, day_count_basis=360.0, compounding=Compounding.SIMPLE_LINEAR, freq=1)
    assert abs(d_mod - (-(pv_up - pv_dn) / (2.0 * eps * pv_center))) < 1e-5
    assert abs(conv - ((pv_up - 2.0 * pv_center + pv_dn) / (eps * eps * pv_center))) < 1e-4





