import datetime
import os
from typing import Any, Dict, Optional, Union

import pandas as pd
import requests

from bz_pricing.core.calendars import coerce_date as _to_date
from bz_pricing.core.derivatives_core import cme_conversion_factor
from bz_pricing.curves.exceptions import DataUnavailableError
from bz_pricing.data._paths import resolve_data_dir


CME_CONTRACT_SPECS: Dict[str, Dict[str, Any]] = {
    "ZT": {
        "name": "2-Year US Treasury Note Future",
        "contract_size": 200_000.0,
        "tick_size": 1.0 / 128.0,
        "round_to_quarter": False,
        "min_years": 1.75,
        "max_years": 2.0,
        "cme_product_id": "ZT",
    },
    "Z3N": {
        "name": "3-Year US Treasury Note Future",
        "contract_size": 200_000.0,
        "tick_size": 1.0 / 128.0,
        "round_to_quarter": False,
        "min_years": 2.75,
        "max_years": 3.0,
        "cme_product_id": "Z3N",
    },
    "ZF": {
        "name": "5-Year US Treasury Note Future",
        "contract_size": 100_000.0,
        "tick_size": 1.0 / 128.0,
        "round_to_quarter": False,
        "min_years": 4.1667,
        "max_years": 5.25,
        "cme_product_id": "ZF",
    },
    "ZN": {
        "name": "10-Year US Treasury Note Future",
        "contract_size": 100_000.0,
        "tick_size": 1.0 / 64.0,
        "round_to_quarter": True,
        "min_years": 6.5,
        "max_years": 10.0,
        "cme_product_id": "ZN",
    },
    "TN": {
        "name": "Ultra 10-Year US Treasury Note Future",
        "contract_size": 100_000.0,
        "tick_size": 1.0 / 64.0,
        "round_to_quarter": True,
        "min_years": 9.4167,
        "max_years": 10.0,
        "cme_product_id": "TN",
    },
    "ZB": {
        "name": "US Treasury Bond Future",
        "contract_size": 100_000.0,
        "tick_size": 1.0 / 32.0,
        "round_to_quarter": True,
        "min_years": 15.0,
        "max_years": 25.0,
        "cme_product_id": "ZB",
    },
    "UB": {
        "name": "Ultra US Treasury Bond Future",
        "contract_size": 100_000.0,
        "tick_size": 1.0 / 32.0,
        "round_to_quarter": True,
        "min_years": 25.0,
        "max_years": 30.0,
        "cme_product_id": "UB",
    },
    "ES": {
        "name": "E-mini S&P 500 Future",
        "contract_size": 50.0,
        "multiplier": 50.0,
        "tick_size": 0.25,
        "round_to_quarter": False,
        "asset_class": "equity_index",
        "cme_product_id": "ES",
    },
    "ESH": {
        "name": "E-mini S&P 500 Future (March Quarterly)",
        "contract_size": 50.0,
        "multiplier": 50.0,
        "tick_size": 0.25,
        "round_to_quarter": False,
        "asset_class": "equity_index",
        "cme_product_id": "ES",
    },
}


def whole_months_between(start_date: datetime.date, end_date: datetime.date) -> int:
    """Calcula a quantidade inteira de meses completos entre start_date e end_date."""
    if end_date <= start_date:
        return 0
    months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if end_date.day < start_date.day:
        months -= 1
    return max(0, months)


class CMEClient:
    """
    Cliente para obtenção e normalização de cestas entregáveis e fatores de conversão
    de futuros de US Treasury da CME Group, com operação prioritária offline via CSV,
    DataFrame ou lista informada pelo usuário e cache local opcional.
    """

    CONVERSION_FACTOR_URL = (
        "https://www.cmegroup.com/CmeWS/mvc/Quotes/TreasuryConversionFactors"
    )

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = resolve_data_dir("cme", data_dir)

    @staticmethod
    def get_contract_spec(contract_code: str) -> Dict[str, Any]:
        code = str(contract_code).strip().upper()
        if code not in CME_CONTRACT_SPECS:
            raise ValueError(
                f"Contrato '{contract_code}' não suportado. Use: {', '.join(sorted(CME_CONTRACT_SPECS.keys()))}."
            )
        return dict(CME_CONTRACT_SPECS[code])

    @staticmethod
    def normalize_basket_dataframe(
        raw_df: pd.DataFrame,
        contract_code: str,
        delivery_month: Union[datetime.date, str],
    ) -> pd.DataFrame:
        """Normaliza colunas de cesta CME/Bloomberg e calcula o Fator de Conversão ausente."""
        if raw_df is None or raw_df.empty:
            raise ValueError("A cesta de títulos elegíveis fornecida está vazia.")

        spec = CMEClient.get_contract_spec(contract_code)
        deliv_dt = _to_date(delivery_month).replace(day=1)
        df = raw_df.copy()

        col_map: Dict[str, str] = {}
        for col in df.columns:
            low = str(col).strip().lower().replace(" ", "_")
            if low in ("cusip", "isin", "id", "ticker", "bond_id"):
                col_map[col] = "cusip"
            elif low in ("coupon", "coupon_rate", "cpn", "taxa_cupom"):
                col_map[col] = "coupon_rate"
            elif low in ("maturity", "maturity_date", "vencimento", "mat_date"):
                col_map[col] = "maturity_date"
            elif low in ("issue_date", "emissao", "data_emissao"):
                col_map[col] = "issue_date"
            elif low in ("conversion_factor", "cf", "fator_conversao"):
                col_map[col] = "conversion_factor"
            elif low in ("clean_price", "price", "preco_limpo", "px"):
                col_map[col] = "clean_price"
            elif low in ("ytm", "yield", "taxa"):
                col_map[col] = "ytm"
            elif low in ("repo_rate", "repo"):
                col_map[col] = "repo_rate"

        df = df.rename(columns=col_map)
        if "coupon_rate" not in df.columns or "maturity_date" not in df.columns:
            raise ValueError("A cesta deve conter colunas de cupom ('coupon_rate') e vencimento ('maturity_date').")

        df["coupon_rate"] = pd.to_numeric(df["coupon_rate"], errors="coerce")
        if (df["coupon_rate"] > 1.0).any():
            df["coupon_rate"] = df["coupon_rate"] / 100.0
        df["maturity_date"] = [ _to_date(d) for d in df["maturity_date"] ]

        if "cusip" not in df.columns:
            df["cusip"] = [
                f"UST_{cpn * 100:.3f}_{mat.strftime('%Y%m%d')}"
                for cpn, mat in zip(df["coupon_rate"], df["maturity_date"])
            ]
        if "issue_date" in df.columns:
            df["issue_date"] = [
                _to_date(d) if pd.notna(d) else None for d in df["issue_date"]
            ]

        if "conversion_factor" not in df.columns:
            df["conversion_factor"] = [
                float(
                    cme_conversion_factor(
                        float(cpn),
                        whole_months_between(deliv_dt, mat),
                        bool(spec["round_to_quarter"]),
                        True,
                    )
                )
                for cpn, mat in zip(df["coupon_rate"], df["maturity_date"])
            ]
        else:
            df["conversion_factor"] = pd.to_numeric(df["conversion_factor"], errors="coerce")

        return df.reset_index(drop=True)

    def load_deliverable_basket(
        self,
        contract_code: str,
        delivery_month: Union[datetime.date, str],
        source: Any = None,
        csv_path: Optional[str] = None,
        allow_download: bool = False,
        force: bool = False,
    ) -> pd.DataFrame:
        """
        Carrega a cesta de títulos elegíveis de um futuro de US Treasury a partir de DataFrame/lista
        fornecida pelo usuário, arquivo CSV local, cache em `dados/cme/` ou consulta opcional à CME.
        """
        code = str(contract_code).strip().upper()
        deliv_dt = _to_date(delivery_month).replace(day=1)

        if source is not None:
            if isinstance(source, pd.DataFrame):
                return self.normalize_basket_dataframe(source, code, deliv_dt)
            if isinstance(source, (list, tuple)):
                rows = []
                for idx, item in enumerate(source):
                    if isinstance(item, dict):
                        rows.append(dict(item))
                    else:
                        rows.append({
                            "cusip": getattr(item, "cusip", f"BOND_{idx}"),
                            "coupon_rate": float(item.coupon_rate),
                            "maturity_date": item.maturity_date,
                            "issue_date": getattr(item, "issue_date", None),
                        })
                return self.normalize_basket_dataframe(pd.DataFrame(rows), code, deliv_dt)
            raise TypeError(f"Formato não suportado para source: {type(source)}")

        if csv_path is not None:
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"Arquivo CSV de cesta CME não encontrado: {csv_path}")
            return self.normalize_basket_dataframe(pd.read_csv(csv_path), code, deliv_dt)

        cache_file = os.path.join(self.data_dir, f"cme_basket_{code}_{deliv_dt.strftime('%Y%m')}.csv")
        if os.path.exists(cache_file) and not force:
            return self.normalize_basket_dataframe(pd.read_csv(cache_file), code, deliv_dt)

        if not allow_download:
            raise DataUnavailableError(
                f"Cesta CME para {code} ({deliv_dt.strftime('%Y-%m')}) ausente em '{cache_file}' "
                "e download desabilitado (allow_download=False)."
            )

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json, text/csv, */*",
            "Referer": "https://www.cmegroup.com/",
        }
        try:
            resp = requests.get(
                self.CONVERSION_FACTOR_URL,
                params={"productCode": code, "contractMonth": deliv_dt.strftime("%Y%m")},
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            ctype = str(resp.headers.get("Content-Type", "")).lower()
            if "json" in ctype:
                payload = resp.json()
                records = payload.get("items", payload) if isinstance(payload, dict) else payload
                df_raw = pd.DataFrame(records)
            else:
                from io import StringIO
                df_raw = pd.read_csv(StringIO(resp.text))
            df_norm = self.normalize_basket_dataframe(df_raw, code, deliv_dt)
            os.makedirs(self.data_dir, exist_ok=True)
            df_norm.to_csv(cache_file, index=False)
            return df_norm
        except Exception as exc:
            raise DataUnavailableError(
                f"Falha ao consultar cesta CME para {code} ({deliv_dt.strftime('%Y-%m')}): {exc}"
            ) from exc
