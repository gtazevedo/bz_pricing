import datetime
import os
from typing import Dict, Optional, Sequence, Tuple, Union

import bizdays
import numpy as np
import pandas as pd

from bz_pricing.core._anbima_holidays import (
    ANBIMA_HOLIDAYS_ISO,
    build_target_holidays,
    build_uk_holidays,
    build_us_holidays,
)

_URL_ANBIMA_FERIADOS = "https://www.anbima.com.br/feriados/arqs/feriados_nacionais.xls"

# Cache segregado por identificador de calendário para evitar colisões globais.
_CALENDARS_CACHE: Dict[str, bizdays.Calendar] = {}
_CALENDAR_BIZ_ORDS_CACHE: Dict[int, Tuple[Tuple[str, int, int, int], np.ndarray]] = {}
_WEEKDAY_IDX = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def _load_embedded_anbima_holidays():
    return [datetime.date.fromisoformat(s) for s in ANBIMA_HOLIDAYS_ISO]


def get_calendar(
    calendar_name: str = "B3",
    data_dir: str = "dados/b3",
    holidays: Optional[Sequence] = None,
    allow_download: bool = False,
) -> bizdays.Calendar:
    """
    Retorna o calendário `bizdays` solicitado sem acessar rede por padrão.

    Calendários embutidos em memória:
    - 'B3', 'ANBIMA', 'BR', 'BRAZIL': feriados nacionais ANBIMA (2001–2099);
    - 'US', 'USA', 'SIFMA', 'NYSE', 'FED': mercado financeiro norte-americano;
    - 'TARGET', 'EUR', 'EU', 'ECB': sistema TARGET2 da Zona do Euro;
    - 'UK', 'GBP', 'SONIA', 'LCH': praça financeira de Londres;
    - 'ACTUAL', 'DC', 'CALENDAR': dias corridos sem exclusão de feriados.

    Se `holidays` for informado, constrói um calendário dedicado com essa lista
    sem sobrescrever o cache dos calendários padrão.
    """
    cal_key = str(calendar_name).strip().upper()
    if holidays is not None:
        hol_dates = [pd.to_datetime(d).date() for d in holidays]
        if cal_key in ("CUSTOM", "USER", "NONE"):
            return bizdays.Calendar(
                holidays=hol_dates,
                weekdays=["Saturday", "Sunday"],
                startdate=datetime.date(1970, 1, 1),
                enddate=datetime.date(2100, 12, 31),
                name=str(calendar_name),
            )
        base_cal = get_calendar(
            calendar_name=calendar_name,
            data_dir=data_dir,
            holidays=None,
            allow_download=allow_download,
        )
        merged = sorted(set(base_cal.holidays) | set(hol_dates))
        return bizdays.Calendar(
            holidays=merged,
            weekdays=list(base_cal.weekdays),
            startdate=datetime.date(1970, 1, 1),
            enddate=datetime.date(2100, 12, 31),
            name=f"{calendar_name}_CUSTOM",
        )
    if cal_key in ("B3", "ANBIMA", "BR", "BRAZIL"):
        cache_key = f"B3::{os.path.abspath(data_dir)}"
        if cache_key in _CALENDARS_CACHE:
            return _CALENDARS_CACHE[cache_key]

        xls_path = os.path.join(data_dir, "feriados_nacionais.xls")
        holidays_dates = None
        if os.path.exists(xls_path):
            try:
                df = pd.read_excel(xls_path)
                df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
                df = df.dropna(subset=["Data"])
                holidays_dates = [d.date() for d in df["Data"]]
            except Exception:
                holidays_dates = None

        if holidays_dates is None and allow_download:
            try:
                import requests
                import urllib3

                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                os.makedirs(data_dir, exist_ok=True)
                response = requests.get(_URL_ANBIMA_FERIADOS, verify=False, timeout=5)
                if response.status_code == 200:
                    with open(xls_path, "wb") as f:
                        f.write(response.content)
                    df = pd.read_excel(xls_path)
                    df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
                    df = df.dropna(subset=["Data"])
                    holidays_dates = [d.date() for d in df["Data"]]
            except Exception:
                holidays_dates = None

        if holidays_dates is None:
            holidays_dates = _load_embedded_anbima_holidays()

        cal = bizdays.Calendar(holidays=holidays_dates, weekdays=["Saturday", "Sunday"], name="B3")
        _CALENDARS_CACHE[cache_key] = cal
        return cal

    if cal_key in _CALENDARS_CACHE:
        return _CALENDARS_CACHE[cal_key]

    if cal_key in ("US", "USA", "SIFMA", "NYSE", "FED"):
        cal = bizdays.Calendar(holidays=build_us_holidays(), weekdays=["Saturday", "Sunday"], name="US")
    elif cal_key in ("TARGET", "EUR", "EU", "ECB"):
        cal = bizdays.Calendar(holidays=build_target_holidays(), weekdays=["Saturday", "Sunday"], name="TARGET")
    elif cal_key in ("UK", "GBP", "SONIA", "LCH"):
        cal = bizdays.Calendar(holidays=build_uk_holidays(), weekdays=["Saturday", "Sunday"], name="UK")
    else:
        cal = bizdays.Calendar(weekdays=[], name="Actual")

    _CALENDARS_CACHE[cal_key] = cal
    return cal


def _get_calendar_biz_ordinals(cal: bizdays.Calendar) -> Tuple[int, int, np.ndarray]:
    """Retorna e armazena em cache o vetor ordenado de ordinais de dias úteis do calendário."""
    start_ord = cal.startdate.toordinal()
    end_ord = cal.enddate.toordinal()
    sig = (str(cal.name), start_ord, end_ord, len(cal.holidays))
    cached = _CALENDAR_BIZ_ORDS_CACHE.get(id(cal))
    if cached is not None and cached[0] == sig:
        return start_ord, end_ord, cached[1]

    mask = np.ones(end_ord - start_ord + 1, dtype=bool)
    all_ords = np.arange(start_ord, end_ord + 1, dtype=np.int64)
    if cal.weekdays:
        wk_days = {
            _WEEKDAY_IDX[str(w).strip().lower()]
            for w in cal.weekdays
            if str(w).strip().lower() in _WEEKDAY_IDX
        }
        if wk_days:
            wdays = (all_ords - 1) % 7
            for wd in wk_days:
                mask &= (wdays != wd)

    if len(cal.holidays) > 0:
        hol_ords = np.fromiter(
            (h.toordinal() for h in cal.holidays),
            dtype=np.int64,
            count=len(cal.holidays),
        )
        in_range = (hol_ords >= start_ord) & (hol_ords <= end_ord)
        if np.any(in_range):
            mask[hol_ords[in_range] - start_ord] = False

    biz_ords = all_ords[mask]
    _CALENDAR_BIZ_ORDS_CACHE[id(cal)] = (sig, biz_ords)
    return start_ord, end_ord, biz_ords


def bizdays_batch(
    cal: bizdays.Calendar,
    base_date: Union[datetime.date, str],
    target_dates: Union[Sequence[Union[datetime.date, str]], np.ndarray],
) -> np.ndarray:
    """
    Calcula dias úteis em lote entre `base_date` e `target_dates` via busca binária NumPy,
    preservando exatamente a convenção de fronteira de `bizdays.Calendar.bizdays`.
    """
    if isinstance(base_date, str):
        base_dt = pd.to_datetime(base_date, dayfirst="/" in base_date).date()
    elif isinstance(base_date, datetime.datetime):
        base_dt = base_date.date()
    else:
        base_dt = base_date

    if isinstance(target_dates, np.ndarray) and np.issubdtype(target_dates.dtype, np.integer):
        target_ords = np.asarray(target_dates, dtype=np.int64).ravel()
    else:
        n_t = len(target_dates)
        if n_t == 0:
            return np.empty(0, dtype=np.int32)
        target_ords = np.empty(n_t, dtype=np.int64)
        for i, d in enumerate(target_dates):
            if isinstance(d, datetime.date) and not isinstance(d, datetime.datetime):
                target_ords[i] = d.toordinal()
            elif isinstance(d, datetime.datetime):
                target_ords[i] = d.date().toordinal()
            else:
                target_ords[i] = pd.to_datetime(str(d), dayfirst="/" in str(d)).date().toordinal()

    if len(target_ords) == 0:
        return np.empty(0, dtype=np.int32)

    base_ord = base_dt.toordinal()
    if len(cal.holidays) == 0 and not cal.weekdays:
        return (target_ords - base_ord).astype(np.int32)

    start_ord, end_ord, biz_ords = _get_calendar_biz_ordinals(cal)
    if base_ord < start_ord or base_ord > end_ord or np.any((target_ords < start_ord) | (target_ords > end_ord)):
        return np.array(
            [int(cal.bizdays(base_dt, datetime.date.fromordinal(int(o)))) for o in target_ords],
            dtype=np.int32,
        )

    out = np.zeros(len(target_ords), dtype=np.int32)
    fwd = target_ords >= base_ord
    if np.any(fwd):
        i1 = int(np.searchsorted(biz_ords, base_ord, side="left"))
        i2 = np.searchsorted(biz_ords, target_ords[fwd], side="right") - 1
        out[fwd] = np.maximum(0, i2 - i1).astype(np.int32)

    rev = ~fwd
    if np.any(rev):
        t_rev = target_ords[rev]
        i1_r = np.searchsorted(biz_ords, t_rev, side="left")
        i2_r = int(np.searchsorted(biz_ords, base_ord, side="right")) - 1
        out[rev] = (-np.maximum(0, i2_r - i1_r)).astype(np.int32)

    return out
