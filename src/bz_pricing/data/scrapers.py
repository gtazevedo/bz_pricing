import datetime
import io
import logging
import os
import threading
import zipfile
from typing import Any, Callable, Optional, Union

import pandas as pd
import requests

from bz_pricing.core.calendars import coerce_date, get_calendar
from bz_pricing.data._paths import resolve_data_dir, resolve_ssl_verify

logger = logging.getLogger(__name__)

# Vésperas sem pregão na B3 mesmo quando há expediente bancário na grade ANBIMA
_B3_NON_TRADING_MONTH_DAYS = frozenset({(12, 24), (12, 31)})


class _NoBulletinDataError(ValueError):
    """Sinaliza ausência de boletim ou arquivo vazio para a data solicitada (feriado/sem pregão)."""


def resolve_onshore_b3_date(
    data: Union[datetime.date, datetime.datetime, pd.Timestamp, str],
    calendar: Optional[Any] = None,
    data_dir: Optional[str] = None,
    skip_b3_non_trading: bool = True,
) -> datetime.date:
    """
    Ajusta uma data para o último dia útil onshore com pregão na B3/ANBIMA,
    retrocedendo em fins de semana, feriados nacionais (incluindo 20/11) e
    vésperas sem pregão (24/12 e 31/12 quando `skip_b3_non_trading=True`).
    """
    d = coerce_date(data)
    cal = calendar if calendar is not None else get_calendar("B3", data_dir=data_dir)
    while (not cal.isbizday(d)) or (
        skip_b3_non_trading and (d.month, d.day) in _B3_NON_TRADING_MONTH_DAYS
    ):
        d -= datetime.timedelta(days=1)
    return d


class B3Scraper:
    def __init__(
        self,
        output_dir: Optional[str] = None,
        verify_ssl: Union[bool, str, None] = None,
        timeout: int = 30,
        calendar: Optional[Any] = None,
        adjust_non_bizday: bool = True,
        max_fallback_bizdays: int = 5,
    ):
        self.output_dir = resolve_data_dir("b3", output_dir)
        self.verify_ssl = resolve_ssl_verify(verify_ssl)
        self.timeout = int(timeout)
        self._calendar = calendar
        self.adjust_non_bizday = bool(adjust_non_bizday)
        self.max_fallback_bizdays = max(0, int(max_fallback_bizdays))

        # Cria a sessão requests para reuso de conexões e controle uniforme de TLS/timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

    def _get_onshore_calendar(self) -> Any:
        if self._calendar is None:
            self._calendar = get_calendar("B3", data_dir=self.output_dir)
        return self._calendar

    def _resolve_onshore_date(
        self,
        data: Union[datetime.date, datetime.datetime, pd.Timestamp, str],
        adjust_non_bizday: Optional[bool] = None,
        skip_b3_non_trading: bool = True,
    ) -> datetime.date:
        orig = coerce_date(data)
        adj = self.adjust_non_bizday if adjust_non_bizday is None else bool(adjust_non_bizday)
        if not adj:
            return orig
        eff = resolve_onshore_b3_date(
            orig,
            calendar=self._get_onshore_calendar(),
            skip_b3_non_trading=skip_b3_non_trading,
        )
        if eff != orig:
            logger.warning("Data %s não possui pregão/dia útil onshore; ajustando para %s.", orig, eff)
        return eff

    def _download_onshore_with_fallback(
        self,
        data: Union[datetime.date, datetime.datetime, pd.Timestamp, str],
        fetch_fn: Callable[[datetime.date], str],
        label: str,
        adjust_non_bizday: Optional[bool] = None,
        skip_b3_non_trading: bool = True,
        max_fallback_bizdays: Optional[int] = None,
    ) -> str:
        orig = coerce_date(data)
        adj = self.adjust_non_bizday if adjust_non_bizday is None else bool(adjust_non_bizday)
        eff = self._resolve_onshore_date(
            orig,
            adjust_non_bizday=adj,
            skip_b3_non_trading=skip_b3_non_trading,
        )
        max_fb = self.max_fallback_bizdays if max_fallback_bizdays is None else max(0, int(max_fallback_bizdays))
        attempts = (max_fb + 1) if adj else 1
        last_err: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                return fetch_fn(eff)
            except _NoBulletinDataError as exc:
                last_err = exc
                if attempt + 1 >= attempts:
                    raise ValueError(
                        f"Boletim {label} indisponível para {orig} (última data testada: {eff}; "
                        f"possível feriado local ou ausência de pregão): {last_err}"
                    ) from exc
                prev = resolve_onshore_b3_date(
                    eff - datetime.timedelta(days=1),
                    calendar=self._get_onshore_calendar(),
                    skip_b3_non_trading=skip_b3_non_trading,
                )
                logger.warning(
                    "Boletim %s vazio/indisponível para %s (possível feriado local ou ausência de pregão); "
                    "tentando dia útil anterior %s.",
                    label,
                    eff,
                    prev,
                )
                eff = prev
        raise ValueError(f"Boletim {label} indisponível para {orig}: {last_err}")

    VALID_PRODUCTS = {
        "ACC": "Ajuste cupom",
        "APR": "Ajuste pré",
        "DCO": "Cupom Cambial OC1",
        "DOC": "Cupom limpo",
        "DOL": "DI x dólar",
        "EUC": "DI x euro",
        "DIM": "DI x IGP-M",
        "DIC": "DI x IPCA",
        "PRE": "DI x pré",
        "TR": "DI x TR",
        "DPL": "DPL - Cupom Limpo de IPCA",
        "INP": "Ibovespa",
        "BRP": "IBrX-50",
        "LIB": "Libor",
        "PDN": "Prob. não default",
        "PTX": "Real x dólar",
        "EUR": "Real x euro",
        "JPY": "Real x iene",
        "SLP": "Selic x pré",
        "SDE": "Spread Libor Euro x Dólar",
        "TFP": "TBF x pré",
        "TP": "TR x pré",
    }

    def download_taxas_referenciais(
        self,
        produto: str,
        data: datetime.date,
        force: bool = False,
        adjust_non_bizday: Optional[bool] = None,
    ) -> str:
        """
        Baixa as Taxas Referenciais (Curvas) da B3 utilizando navegador headless (Playwright)
        para simular a interação com a tela histórica, pois a API JSON ignora as datas solicitadas.
        """
        if produto not in self.VALID_PRODUCTS:
            validos = ", ".join(self.VALID_PRODUCTS.keys())
            raise ValueError(f"Produto '{produto}' inválido. Produtos disponíveis: {validos}")

        data = self._resolve_onshore_date(data, adjust_non_bizday=adjust_non_bizday, skip_b3_non_trading=True)
        date_str = data.strftime("%Y%m%d")
        output_path = os.path.join(self.output_dir, f"taxas_{produto}_{date_str}.csv")

        if not force and os.path.exists(output_path):
            logger.debug("Arquivo de taxas referenciais (%s - %s) já existe em %s.", produto, date_str, output_path)
            return output_path

        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ImportError(
                "Dependência opcional 'playwright' ausente para download histórico de Taxas Referenciais B3. "
                "Instale com: pip install bz-pricing[scrapers]"
            ) from exc

        logger.info("Baixando Taxas Referenciais (%s) para %s via Playwright.", produto, data.strftime("%d/%m/%Y"))
        os.makedirs(self.output_dir, exist_ok=True)
        temp_path = os.path.join(self.output_dir, f"temp_{produto}_{date_str}.csv")
        data_formatada = data.strftime("%d/%m/%Y")
        nome_produto = self.VALID_PRODUCTS[produto]
        error_msg = []

        def _run_playwright():
            import asyncio
            import sys

            if sys.platform == "win32":
                asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    try:
                        page = browser.new_page()
                        page.goto("https://sistemaswebb3-derivativos.b3.com.br/referenceRatesPage/all?language=pt-br", timeout=60000)
                        combo = page.locator("input[aria-label='Selecione um produto']")
                        combo.wait_for(state="visible", timeout=15000)
                        combo.click()

                        option = page.get_by_role("option", name=nome_produto, exact=True)
                        option.wait_for(state="visible", timeout=5000)
                        option.click()

                        btn = page.get_by_role("button", name="Buscar")
                        btn.click()

                        page.wait_for_timeout(3000)
                        page.wait_for_selector("table", timeout=15000)

                        link_data = page.get_by_text(data_formatada, exact=True)
                        try:
                            link_data.first.wait_for(state="visible", timeout=10000)
                        except Exception as wait_exc:
                            logger.debug("Elemento da data %s não ficou visível imediatamente: %s", data_formatada, wait_exc)

                        if link_data.count() == 0:
                            error_msg.append(
                                f"A data informada ({data_formatada}) não está disponível no histórico da página. "
                                "O site fornece apenas os últimos 20 dias."
                            )
                            return

                        with page.expect_download(timeout=30000) as download_info:
                            link_data.first.click()

                        download = download_info.value
                        download.save_as(temp_path)
                    finally:
                        browser.close()
            except Exception as exc:
                error_msg.append(str(exc))

        t = threading.Thread(target=_run_playwright)
        t.start()
        t.join()

        if error_msg:
            raise ValueError(error_msg[0])

        try:
            df_raw = pd.read_csv(temp_path, sep=";", encoding="iso-8859-1")
        except UnicodeDecodeError:
            df_raw = pd.read_csv(temp_path, sep=";", encoding="utf-8")

        if os.path.exists(temp_path):
            os.remove(temp_path)

        if len(df_raw.columns) < 4:
            raise ValueError("O formato do arquivo CSV baixado da B3 não é o esperado.")

        df = pd.DataFrame({
            "code": [produto] * len(df_raw),
            "curve": ["T1"] * len(df_raw),
            "description": df_raw.iloc[:, 0].astype(str).str.strip(),
            "day252": df_raw.iloc[:, 1].astype(int),
            "day360": df_raw.iloc[:, 2].astype(int),
            "rate": df_raw.iloc[:, 3].astype(str).str.replace(",", ".").astype(float),
        })

        df.to_csv(output_path, index=False, sep=";")
        logger.info("Taxas salvas em %s.", output_path)
        return output_path

    def _download_and_extract_xmls(self, url: str, target_tag: str, date_str: str, prefix: str, force: bool = False) -> str:
        """
        Faz o download de um zip duplo contendo XMLs da B3 (como SPRD ou IN).
        Extrai e achata todas as tags iguais a `target_tag`.
        """
        import xml.etree.ElementTree as ET

        csv_path = os.path.join(self.output_dir, f"{prefix}_{date_str}.csv")
        if not force and os.path.exists(csv_path):
            logger.debug("Arquivo já existe em %s.", csv_path)
            return csv_path

        logger.info("Baixando boletim B3: %s", url)
        response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if response.status_code == 404:
            raise _NoBulletinDataError(f"Arquivo da B3 não encontrado (HTTP 404): {url}")
        if response.status_code != 200:
            raise ValueError(f"Erro ao baixar arquivo da B3: HTTP {response.status_code}")

        dfs = []
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as outer_z:
                outer_files = outer_z.namelist()
                if not outer_files:
                    raise _NoBulletinDataError(f"O arquivo ZIP externo está vazio para {prefix}_{date_str}.")

                inner_zip_bytes = outer_z.read(outer_files[0])
                with zipfile.ZipFile(io.BytesIO(inner_zip_bytes)) as inner_z:
                    xml_files = [f for f in inner_z.namelist() if f.endswith(".xml")]
                    for xml_filename in xml_files:
                        logger.debug("Lendo XML interno: %s", xml_filename)
                        xml_bytes = inner_z.read(xml_filename)
                        rows = []
                        context = ET.iterparse(io.BytesIO(xml_bytes), events=("end",))
                        for _, elem in context:
                            tag = elem.tag.split("}", 1)[1] if "}" in elem.tag else elem.tag
                            if tag == target_tag:
                                row_data = {}

                                def flatten_node(node):
                                    node_tag = node.tag.split("}", 1)[1] if "}" in node.tag else node.tag
                                    if len(node) == 0 and node.text and node.text.strip():
                                        row_data[node_tag] = node.text.strip()
                                    else:
                                        for child in node:
                                            flatten_node(child)

                                flatten_node(elem)
                                if "TckrSymb" in row_data or "Id" in row_data:
                                    rows.append(row_data)
                                elem.clear()

                        if rows:
                            df_xml = pd.DataFrame(rows)
                            df_xml["_source_file"] = xml_filename
                            dfs.append(df_xml)
        except zipfile.BadZipFile as exc:
            raise _NoBulletinDataError(
                "O conteúdo retornado não é um ZIP válido (talvez o arquivo não exista para esta data)."
            ) from exc

        if not dfs:
            raise _NoBulletinDataError(f"Nenhum dado encontrado com a tag {target_tag} nos XMLs de {prefix}_{date_str}.")

        final_df = pd.concat(dfs, ignore_index=True)
        uid_col = "TckrSymb" if "TckrSymb" in final_df.columns else ("Id" if "Id" in final_df.columns else None)
        if uid_col:
            final_df = final_df.sort_values(by=[uid_col, "_source_file"], ascending=[True, False])
            final_df = final_df.drop_duplicates(subset=[uid_col], keep="first")
        if "_source_file" in final_df.columns:
            final_df = final_df.drop(columns=["_source_file"])

        os.makedirs(self.output_dir, exist_ok=True)
        final_df.to_csv(csv_path, index=False, sep=";")
        logger.info("CSV salvo em %s.", csv_path)
        return csv_path

    def download_bvbg_187_01(
        self,
        data: datetime.date,
        force: bool = False,
        adjust_non_bizday: Optional[bool] = None,
    ) -> str:
        """Faz o download do boletim de negociação (SPRD) com ajuste para feriados e ausência de pregão."""
        def _fetch(d: datetime.date) -> str:
            date_str = d.strftime("%y%m%d")
            url = f"https://www.b3.com.br/pesquisapregao/download?filelist=SPRD{date_str}.zip"
            return self._download_and_extract_xmls(url, "PricRpt", d.strftime("%Y%m%d"), "BVBG_SPRD", force)

        return self._download_onshore_with_fallback(
            data, _fetch, label="BVBG_SPRD", adjust_non_bizday=adjust_non_bizday, skip_b3_non_trading=True
        )

    def download_instruments(
        self,
        data: datetime.date,
        force: bool = False,
        adjust_non_bizday: Optional[bool] = None,
    ) -> str:
        """Faz o download do cadastro de instrumentos (IN) com ajuste para feriados e ausência de pregão."""
        def _fetch(d: datetime.date) -> str:
            date_str = d.strftime("%y%m%d")
            url = f"https://www.b3.com.br/pesquisapregao/download?filelist=IN{date_str}.zip"
            return self._download_and_extract_xmls(url, "Instrm", d.strftime("%Y%m%d"), "BVBG_IN", force)

        return self._download_onshore_with_fallback(
            data, _fetch, label="BVBG_IN", adjust_non_bizday=adjust_non_bizday, skip_b3_non_trading=True
        )

    def download_anbima_ms(
        self,
        data: datetime.date,
        force: bool = False,
        adjust_non_bizday: Optional[bool] = None,
    ) -> str:
        """Baixa o arquivo do Mercado Secundário da ANBIMA com taxas e PUs indicativos."""
        def _fetch(d: datetime.date) -> str:
            date_str = d.strftime("%y%m%d")
            url = f"https://www.anbima.com.br/informacoes/merc-sec/arqs/ms{date_str}.txt"
            csv_path = os.path.join(self.output_dir, f"ANBIMA_MS_{d.strftime('%Y%m%d')}.csv")

            if not force and os.path.exists(csv_path):
                logger.debug("Arquivo MS ANBIMA já existe em %s.", csv_path)
                return csv_path

            logger.info("Baixando arquivo MS ANBIMA: %s", url)
            response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
            if response.status_code == 404:
                raise _NoBulletinDataError(f"Arquivo MS da ANBIMA não encontrado (HTTP 404) para {d}.")
            if response.status_code != 200:
                raise ValueError(f"Erro ao baixar arquivo MS da ANBIMA para {d}: HTTP {response.status_code}")

            try:
                content = response.content.decode("iso-8859-1")
            except UnicodeDecodeError:
                content = response.text

            valid_lines = [line for line in content.splitlines() if line and "@" in line and not line.startswith("ANBIMA")]
            if not valid_lines:
                raise _NoBulletinDataError(f"Arquivo MS da ANBIMA vazio para {d}.")
            os.makedirs(self.output_dir, exist_ok=True)
            with open(csv_path, "w", encoding="utf-8") as f:
                for line in valid_lines:
                    f.write(line + "\n")

            logger.info("Arquivo MS ANBIMA salvo em %s.", csv_path)
            return csv_path

        return self._download_onshore_with_fallback(
            data, _fetch, label="ANBIMA_MS", adjust_non_bizday=adjust_non_bizday, skip_b3_non_trading=False
        )

    def download_tesouro_transparente_cupons(self) -> str:
        """Baixa o CSV histórico de pagamentos de cupons do Tesouro Direto."""
        url = (
            "https://www.tesourotransparente.gov.br/ckan/dataset/"
            "f30db6e4-6123-416c-b094-be8dfc823601/resource/b04812f4-c453-4298-a12e-0ad190998243/"
            "download/cupomjurostesourodireto.csv"
        )
        csv_path = os.path.join(self.output_dir, "Pagamento_Cupom_Juros_TD.csv")
        logger.info("Baixando Cupons Históricos do Tesouro Transparente: %s", url)

        response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if response.status_code != 200:
            raise ValueError(f"Erro ao baixar arquivo do Tesouro Transparente. HTTP: {response.status_code}")

        os.makedirs(self.output_dir, exist_ok=True)
        with open(csv_path, "wb") as f:
            f.write(response.content)

        logger.info("Arquivo de cupons salvo em %s.", csv_path)
        return csv_path

    def download_anbima_holidays(self, force: bool = False) -> str:
        """Baixa a planilha de feriados nacionais da ANBIMA."""
        url = "https://www.anbima.com.br/feriados/arqs/feriados_nacionais.xls"
        output_path = os.path.join(self.output_dir, "feriados_nacionais.xls")

        if not force and os.path.exists(output_path):
            logger.debug("Arquivo de feriados já existe em %s.", output_path)
            return output_path

        logger.info("Baixando feriados da ANBIMA: %s", url)
        response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if response.status_code != 200:
            raise ValueError(f"Erro ao baixar feriados da ANBIMA. HTTP {response.status_code}")

        os.makedirs(self.output_dir, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(response.content)

        logger.info("Arquivo de feriados salvo em %s.", output_path)
        return output_path

    def download_sofr_overnight(self, data: datetime.date) -> float:
        """Baixa a taxa SOFR (Secured Overnight Financing Rate) do NY Fed."""
        end_date = data.strftime("%Y-%m-%d")
        start_date = (data - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
        url = f"https://markets.newyorkfed.org/api/rates/secured/sofr/search.json?startDate={start_date}&endDate={end_date}"

        logger.info("Baixando SOFR: %s", url)
        res = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if res.status_code != 200:
            raise ValueError(f"Erro ao baixar SOFR: {res.status_code}")

        rates = res.json().get("sofr", {}).get("results", [])
        if not rates and data > datetime.date.today():
            today = datetime.date.today()
            logger.warning("Data %s futura para SOFR; consultando taxa mais recente até %s.", data, today)
            fallback_start = (today - datetime.timedelta(days=10)).strftime("%Y-%m-%d")
            fallback_end = today.strftime("%Y-%m-%d")
            url_fb = f"https://markets.newyorkfed.org/api/rates/secured/sofr/search.json?startDate={fallback_start}&endDate={fallback_end}"
            res = self.session.get(url_fb, timeout=self.timeout, verify=self.verify_ssl)
            if res.status_code == 200:
                rates = res.json().get("sofr", {}).get("results", [])

        if not rates:
            raise ValueError(f"Nenhuma taxa SOFR encontrada para o período até {end_date}")

        return float(rates[0]["percentRate"])

    def download_estr_overnight(self, data: datetime.date) -> float:
        """Baixa a taxa ESTR (Euro Short-Term Rate) do Banco Central Europeu."""
        url = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?lastNObservations=1&format=jsondata"
        logger.info("Baixando ESTR: %s", url)
        res = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if res.status_code != 200:
            raise ValueError(f"Erro ao baixar ESTR: {res.status_code}")

        try:
            series = res.json()["dataSets"][0]["series"]["0:0:0:0:0"]
            return float(series["observations"]["0"][0])
        except KeyError as exc:
            raise ValueError("Formato de resposta inesperado da API do ESTR (ECB).") from exc

    def download_tiie_overnight(self, data: datetime.date) -> float:
        """Baixa a taxa TIIE de Fondeo a 1 dia útil (Banxico) utilizando `BANXICO_TOKEN`."""
        token = os.environ.get("BANXICO_TOKEN")
        if token:
            url = "https://www.banxico.org.mx/SieAPIRest/v1/series/SF43718/dados/oportuno"
            logger.info("Baixando TIIE (Banxico API): %s", url)
            res = self.session.get(url, headers={"Bmx-Token": token}, timeout=self.timeout, verify=self.verify_ssl)
            if res.status_code == 200:
                try:
                    return float(res.json()["bmx"]["series"][0]["dados"][0]["dato"])
                except (KeyError, IndexError, ValueError) as exc:
                    logger.warning("Falha ao interpretar retorno da API Banxico: %s", exc)

        raise RuntimeError("BANXICO_TOKEN não fornecido ou erro ao consultar a API do Banxico para taxa TIIE.")

    def download_focus_expectations(
        self,
        indicator: str = "IPCA",
        limit: int = 200,
        base_date: Optional[datetime.date] = None,
        force: bool = False,
    ) -> pd.DataFrame:
        """Baixa expectativas mensais do Relatório Focus via API Olinda do BCB com cache local em CSV."""
        date_str = base_date.strftime("%Y%m%d") if base_date is not None else "latest"
        csv_path = os.path.join(self.output_dir, f"focus_{indicator}_{date_str}.csv")

        if not force and os.path.exists(csv_path):
            return pd.read_csv(csv_path)

        filter_str = f"Indicador%20eq%20'{indicator}'"
        if base_date is not None:
            dt_str = base_date.strftime("%Y-%m-%d")
            filter_str += f"%20and%20Data%20le%20'{dt_str}'%20and%20baseCalculo%20eq%200"
        url = (
            f"https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
            f"ExpectativaMercadoMensais?$top={limit}&$filter={filter_str}&$orderby=Data%20desc&$format=json"
        )

        logger.info("Baixando Focus (%s): %s", indicator, url)
        res = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        if res.status_code != 200:
            raise ValueError(f"Erro ao baixar Focus ({indicator}): {res.status_code}")

        df = pd.DataFrame(res.json().get("value", []))
        if not df.empty:
            os.makedirs(self.output_dir, exist_ok=True)
            df.to_csv(csv_path, index=False)
        return df

    def download_bcb_ptax(self, data: datetime.date) -> pd.DataFrame:
        """Obtém a PTAX diária do dólar via `python-bcb`."""
        try:
            from bcb import currency
        except ImportError as exc:
            raise ImportError(
                "Dependência opcional 'python-bcb' não instalada. Execute: pip install bz-pricing[data]"
            ) from exc

        start_date = data - datetime.timedelta(days=5)
        df = currency.get(["USD"], start=start_date.strftime("%Y-%m-%d"), end=data.strftime("%Y-%m-%d"))
        if df.empty:
            return pd.DataFrame()
        return pd.DataFrame([{"simbolo": "USD", "cotacaoVenda": df.iloc[-1]["USD"]}])

    def download_ibge_ipca_calendar(self) -> pd.DataFrame:
        """Retorna calendário sintético de referência para divulgação do IPCA (IBGE)."""
        logger.debug("Gerando calendário de referência do IPCA.")
        dates = [datetime.date(2026, i, 10).strftime("%Y-%m-%d") for i in range(1, 13)]
        return pd.DataFrame({"DataReferencia": [f"2026-{i:02d}" for i in range(1, 13)], "DataDivulgacao": dates})

    def download_fgv_igpm_calendar(self) -> pd.DataFrame:
        """Retorna calendário sintético de referência para divulgação do IGP-M (FGV)."""
        logger.debug("Gerando calendário de referência do IGP-M.")
        dates = [datetime.date(2026, i, 28).strftime("%Y-%m-%d") for i in range(1, 13)]
        return pd.DataFrame({"DataReferencia": [f"2026-{i:02d}" for i in range(1, 13)], "DataDivulgacao": dates})

    def download_cotahist(
        self,
        data: datetime.date,
        force: bool = False,
        adjust_non_bizday: Optional[bool] = None,
    ) -> str:
        """Baixa e extrai o boletim diário COTAHIST da B3 para CSV padronizado."""
        def _fetch(d: datetime.date) -> str:
            ymd = d.strftime("%Y%m%d")
            dmy = d.strftime("%d%m%Y")
            csv_path = os.path.join(self.output_dir, f"COTAHIST_D{ymd}.csv")
            if os.path.exists(csv_path) and not force:
                return csv_path

            url = f"https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_D{dmy}.ZIP"
            resp = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
            if resp.status_code == 404:
                raise _NoBulletinDataError(f"COTAHIST indisponível (HTTP 404) em {url}.")
            resp.raise_for_status()

            rows = []
            try:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    txt_names = [n for n in zf.namelist() if n.upper().endswith(".TXT")]
                    if not txt_names:
                        raise _NoBulletinDataError(f"Arquivo TXT não encontrado dentro de {url}")
                    with zf.open(txt_names[0]) as fh:
                        for raw_line in fh:
                            line = raw_line.decode("latin-1", errors="ignore")
                            if not line.startswith("01"):
                                continue
                            tp_merc = line[24:27].strip()
                            if tp_merc not in ("010", "070", "080"):
                                continue
                            rows.append({
                                "DATPRE": line[2:10].strip(),
                                "CODBDI": line[10:12].strip(),
                                "CODNEG": line[12:24].strip(),
                                "TPMERC": int(tp_merc),
                                "NOMRES": line[27:39].strip(),
                                "PREABE": int(line[56:69]) / 100.0,
                                "PREMAX": int(line[69:82]) / 100.0,
                                "PREMIN": int(line[82:95]) / 100.0,
                                "PREMED": int(line[95:108]) / 100.0,
                                "PREULT": int(line[108:121]) / 100.0,
                                "PREOFC": int(line[121:134]) / 100.0,
                                "PREOFV": int(line[134:147]) / 100.0,
                                "TOTNEG": int(line[147:152]),
                                "QUATOT": int(line[152:170]),
                                "VOLTOT": int(line[170:188]) / 100.0,
                                "PREEXE": int(line[188:201]) / 100.0,
                                "DATVEN": line[202:210].strip(),
                                "FATCOT": int(line[210:217]),
                            })
            except zipfile.BadZipFile as exc:
                raise _NoBulletinDataError(f"COTAHIST inválido/vazio para {d}: {url}") from exc

            df = pd.DataFrame(rows)
            os.makedirs(self.output_dir, exist_ok=True)
            df.to_csv(csv_path, index=False, sep=";")
            return csv_path

        return self._download_onshore_with_fallback(
            data, _fetch, label="COTAHIST", adjust_non_bizday=adjust_non_bizday, skip_b3_non_trading=True
        )
