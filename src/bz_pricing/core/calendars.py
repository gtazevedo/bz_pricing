import datetime
import hashlib
import json
import os
import tempfile
import threading
import weakref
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
from bz_pricing.core._paths import resolve_data_dir, resolve_ssl_verify

_URL_ANBIMA_FERIADOS = "https://www.anbima.com.br/feriados/arqs/feriados_nacionais.xls"

# Cache segregado por identificador de calendário protegido por RLock.
_CACHE_LOCK = threading.RLock()
_CALENDARS_CACHE: Dict[str, "_BzCalendar"] = {}
_CALENDAR_BIZ_ORDS_CACHE: "weakref.WeakKeyDictionary[bizdays.Calendar, Tuple[Tuple[str, int, int, int], np.ndarray]]" = (
    weakref.WeakKeyDictionary()
)


def _restore_bz_calendar(
    calendar_name: str,
    data_dir: Optional[str],
    custom_holidays_iso: Optional[Tuple[str, ...]],
    allow_download: bool,
) -> "_BzCalendar":
    """Reconstrói calendário serializado reutilizando cache em memória no processo trabalhador."""
    holidays = (
        [datetime.date.fromisoformat(s) for s in custom_holidays_iso]
        if custom_holidays_iso is not None
        else None
    )
    return get_calendar(
        calendar_name=calendar_name,
        data_dir=data_dir,
        holidays=holidays,
        allow_download=allow_download,
    )


def _coerce_scalar_date(val):
    """Normaliza escalar `np.datetime64`/`datetime`/`Timestamp` para `datetime.date`, preservando vetores."""
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    if isinstance(val, np.datetime64):
        if np.isnat(val):
            return val
        return val.astype("datetime64[D]").item()
    return val


def _coerce_scalar_int(val):
    """Normaliza contagens escalares (`np.float64`/`np.integer`) para `int` nativo, preservando vetores."""
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if np.isfinite(val) and float(val).is_integer():
            return int(val)
    return val


class _BzCalendar(bizdays.Calendar):
    """Subclasse de `bizdays.Calendar` com redução leve para execução paralela em múltiplos processos."""

    def __init__(self, *args, _bz_reduce_args: Optional[Tuple[str, Optional[str], Optional[Tuple[str, ...]], bool]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._bz_reduce_args = _bz_reduce_args

    def following(self, *args, **kwargs):
        return _coerce_scalar_date(super().following(*args, **kwargs))

    def preceding(self, *args, **kwargs):
        return _coerce_scalar_date(super().preceding(*args, **kwargs))

    def modified_following(self, *args, **kwargs):
        return _coerce_scalar_date(super().modified_following(*args, **kwargs))

    def modified_preceding(self, *args, **kwargs):
        return _coerce_scalar_date(super().modified_preceding(*args, **kwargs))

    def adjust_next(self, *args, **kwargs):
        return _coerce_scalar_date(super().adjust_next(*args, **kwargs))

    def adjust_previous(self, *args, **kwargs):
        return _coerce_scalar_date(super().adjust_previous(*args, **kwargs))

    def offset(self, *args, **kwargs):
        return _coerce_scalar_date(super().offset(*args, **kwargs))

    def bizdays(self, *args, **kwargs):
        return _coerce_scalar_int(super().bizdays(*args, **kwargs))

    def __reduce__(self):
        if self._bz_reduce_args is not None:
            return (_restore_bz_calendar, self._bz_reduce_args)
        hol_iso = tuple(
            coerce_date(h).isoformat()
            for h in self.holidays
        )
        return (
            _restore_bz_calendar,
            (str(self.name or "CUSTOM"), None, hol_iso, False),
        )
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


def _load_xls_holidays_cached(xls_path: str) -> Optional[list]:
    """Lê feriados de arquivo `.xls` reutilizando sidecar JSON em diretório temporário do sistema."""
    abs_path = os.path.abspath(xls_path)
    st = os.stat(abs_path)
    digest = hashlib.sha256(abs_path.encode("utf-8")).hexdigest()[:16]
    cache_path = os.path.join(tempfile.gettempdir(), f"bz_pricing_hols_{digest}.json")

    try:
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            if (
                payload.get("path") == abs_path
                and payload.get("mtime_ns") == st.st_mtime_ns
                and payload.get("size") == st.st_size
            ):
                return [datetime.date.fromisoformat(s) for s in payload["dates"]]
    except Exception:
        pass

    df = pd.read_excel(abs_path)
    df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
    df = df.dropna(subset=["Data"])
    hol_dates = [d.date() for d in df["Data"]]

    try:
        with open(cache_path, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "path": abs_path,
                    "mtime_ns": st.st_mtime_ns,
                    "size": st.st_size,
                    "dates": [d.isoformat() for d in hol_dates],
                },
                fp,
            )
    except Exception:
        pass

    return hol_dates


def get_calendar(
    calendar_name: str = "B3",
    data_dir: Optional[str] = None,
    holidays: Optional[Sequence] = None,
    allow_download: bool = False,
    verify_ssl: Union[bool, str, None] = None,
) -> bizdays.Calendar:
    """
    Retorna o calendário `bizdays` solicitado sem acessar rede por padrão.

    Calendários embutidos em memória:
    - 'B3', 'ANBIMA', 'BR', 'BRAZIL': feriados nacionais ANBIMA (2001–2099);
    - 'US', 'USA', 'SIFMA', 'NYSE', 'FED': mercado financeiro norte-americano;
    - 'TARGET', 'EUR', 'EU', 'ECB': sistema TARGET2 da Zona do Euro;
    - 'UK', 'GBP', 'SONIA', 'LCH': praça financeira de Londres;
    - 'ACTUAL', 'DC', 'CALENDAR': dias corridos sem exclusão de feriados.
    """
    cal_key = str(calendar_name).strip().upper()
    if holidays is not None:
        hol_dates = [pd.to_datetime(d).date() for d in holidays]
        hol_iso = tuple(h.isoformat() for h in hol_dates)
        if cal_key in ("CUSTOM", "USER", "NONE"):
            return _BzCalendar(
                holidays=hol_dates,
                weekdays=["Saturday", "Sunday"],
                startdate=datetime.date(1970, 1, 1),
                enddate=datetime.date(2100, 12, 31),
                name=str(calendar_name),
                _bz_reduce_args=(str(calendar_name), data_dir, hol_iso, False),
            )
        base_cal = get_calendar(
            calendar_name=calendar_name,
            data_dir=data_dir,
            holidays=None,
            allow_download=allow_download,
            verify_ssl=verify_ssl,
        )
        merged = sorted({coerce_date(h) for h in base_cal.holidays} | set(hol_dates))
        return _BzCalendar(
            holidays=merged,
            weekdays=list(base_cal.weekdays),
            startdate=datetime.date(1970, 1, 1),
            enddate=datetime.date(2100, 12, 31),
            name=f"{calendar_name}_CUSTOM",
            _bz_reduce_args=(str(calendar_name), data_dir, hol_iso, False),
        )
    if cal_key in ("B3", "ANBIMA", "BR", "BRAZIL"):
        resolved_dir = resolve_data_dir("b3", data_dir)
        cache_key = f"B3::{os.path.abspath(resolved_dir)}"
        with _CACHE_LOCK:
            if cache_key in _CALENDARS_CACHE:
                return _CALENDARS_CACHE[cache_key]

        xls_path = os.path.join(resolved_dir, "feriados_nacionais.xls")
        holidays_dates = None
        if os.path.exists(xls_path):
            try:
                holidays_dates = _load_xls_holidays_cached(xls_path)
            except Exception:
                holidays_dates = None

        if holidays_dates is None and allow_download:
            try:
                import requests

                os.makedirs(resolved_dir, exist_ok=True)
                response = requests.get(_URL_ANBIMA_FERIADOS, verify=resolve_ssl_verify(verify_ssl), timeout=10)
                if response.status_code == 200:
                    with open(xls_path, "wb") as f:
                        f.write(response.content)
                    holidays_dates = _load_xls_holidays_cached(xls_path)
            except Exception:
                holidays_dates = None

        if holidays_dates is None:
            holidays_dates = _load_embedded_anbima_holidays()

        cal = _BzCalendar(
            holidays=holidays_dates,
            weekdays=["Saturday", "Sunday"],
            name="B3",
            _bz_reduce_args=(str(calendar_name), data_dir, None, False),
        )
        with _CACHE_LOCK:
            _CALENDARS_CACHE.setdefault(cache_key, cal)
            return _CALENDARS_CACHE[cache_key]

    with _CACHE_LOCK:
        if cal_key in _CALENDARS_CACHE:
            return _CALENDARS_CACHE[cal_key]

    if cal_key in ("US", "USA", "SIFMA", "NYSE", "FED"):
        cal = _BzCalendar(
            holidays=build_us_holidays(),
            weekdays=["Saturday", "Sunday"],
            name="US",
            _bz_reduce_args=(str(calendar_name), None, None, False),
        )
    elif cal_key in ("TARGET", "EUR", "EU", "ECB"):
        cal = _BzCalendar(
            holidays=build_target_holidays(),
            weekdays=["Saturday", "Sunday"],
            name="TARGET",
            _bz_reduce_args=(str(calendar_name), None, None, False),
        )
    elif cal_key in ("UK", "GBP", "SONIA", "LCH"):
        cal = _BzCalendar(
            holidays=build_uk_holidays(),
            weekdays=["Saturday", "Sunday"],
            name="UK",
            _bz_reduce_args=(str(calendar_name), None, None, False),
        )
    elif cal_key in ("WEEKENDS", "WEEKENDSONLY", "ISDA", "NOHOLIDAYS"):
        cal = _BzCalendar(
            holidays=[],
            weekdays=["Saturday", "Sunday"],
            name="WeekendsOnly",
            _bz_reduce_args=(str(calendar_name), None, None, False),
        )
    else:
        cal = _BzCalendar(
            weekdays=[],
            name="Actual",
            _bz_reduce_args=(str(calendar_name), None, None, False),
        )

    with _CACHE_LOCK:
        _CALENDARS_CACHE.setdefault(cal_key, cal)
        return _CALENDARS_CACHE[cal_key]


def coerce_date(d: Union[datetime.date, datetime.datetime, pd.Timestamp, np.datetime64, str]) -> datetime.date:
    """Converte string (ISO ou dd/mm/aaaa), `datetime`, `np.datetime64` ou `Timestamp` para `datetime.date`."""
    if isinstance(d, datetime.datetime):
        return d.date()
    if isinstance(d, datetime.date):
        return d
    if isinstance(d, np.datetime64):
        return d.astype("datetime64[D]").item()
    if isinstance(d, str):
        s = d.strip()
        return pd.to_datetime(s, dayfirst="/" in s).date()
    return pd.to_datetime(d).date()


_coerce_date = coerce_date


def _to_ordinals(dates_or_ords: Union[Sequence[Union[datetime.date, str]], np.ndarray]) -> np.ndarray:
    if isinstance(dates_or_ords, np.ndarray) and np.issubdtype(dates_or_ords.dtype, np.integer):
        return np.asarray(dates_or_ords, dtype=np.int64).ravel()
    n = len(dates_or_ords)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    for i, item in enumerate(dates_or_ords):
        out[i] = _coerce_date(item).toordinal()
    return out


def _get_calendar_biz_ordinals(cal: bizdays.Calendar) -> Tuple[int, int, np.ndarray]:
    """Retorna e armazena em cache o vetor ordenado de ordinais de dias úteis do calendário."""
    start_ord = _coerce_date(cal.startdate).toordinal()
    end_ord = _coerce_date(cal.enddate).toordinal()
    sig = (str(cal.name), start_ord, end_ord, len(cal.holidays))
    with _CACHE_LOCK:
        cached = _CALENDAR_BIZ_ORDS_CACHE.get(cal)
        if cached is not None and cached[0] == sig:
            return start_ord, end_ord, cached[1]

    mask = np.ones(end_ord - start_ord + 1, dtype=bool)
    all_ords = np.arange(start_ord, end_ord + 1, dtype=np.int64)
    if cal.weekdays:
        wk_days = {_WEEKDAY_IDX[str(w).strip().lower()] for w in cal.weekdays if str(w).strip().lower() in _WEEKDAY_IDX}
        if wk_days:
            wdays = (all_ords - 1) % 7
            for wd in wk_days:
                mask &= (wdays != wd)

    if len(cal.holidays) > 0:
        hol_ords = np.fromiter((_coerce_date(h).toordinal() for h in cal.holidays), dtype=np.int64, count=len(cal.holidays))
        in_range = (hol_ords >= start_ord) & (hol_ords <= end_ord)
        if np.any(in_range):
            mask[hol_ords[in_range] - start_ord] = False

    biz_ords = all_ords[mask]
    with _CACHE_LOCK:
        _CALENDAR_BIZ_ORDS_CACHE[cal] = (sig, biz_ords)
    return start_ord, end_ord, biz_ords


def _count_bizdays_ords(cal: bizdays.Calendar, start_ords: np.ndarray, end_ords: np.ndarray) -> np.ndarray:
    """Conta dias úteis entre pares alinhados de ordinais preservando exatamente `cal.bizdays`."""
    n = len(end_ords)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if len(cal.holidays) == 0 and not cal.weekdays:
        return (end_ords - start_ords).astype(np.int32)

    s_min, s_max, biz_ords = _get_calendar_biz_ordinals(cal)
    out_range = (
        (start_ords < s_min)
        | (start_ords > s_max)
        | (end_ords < s_min)
        | (end_ords > s_max)
    )
    if np.any(out_range):
        return np.array(
            [
                int(cal.bizdays(datetime.date.fromordinal(int(s)), datetime.date.fromordinal(int(e))))
                for s, e in zip(start_ords, end_ords)
            ],
            dtype=np.int32,
        )

    out = np.zeros(n, dtype=np.int32)
    fwd = end_ords >= start_ords
    if np.any(fwd):
        i1 = np.searchsorted(biz_ords, start_ords[fwd], side="left")
        i2 = np.searchsorted(biz_ords, end_ords[fwd], side="right") - 1
        out[fwd] = np.maximum(0, i2 - i1).astype(np.int32)

    rev = ~fwd
    if np.any(rev):
        i1_r = np.searchsorted(biz_ords, end_ords[rev], side="left")
        i2_r = np.searchsorted(biz_ords, start_ords[rev], side="right") - 1
        out[rev] = (-np.maximum(0, i2_r - i1_r)).astype(np.int32)
    return out


def bizdays_batch(
    cal: bizdays.Calendar,
    base_date: Union[datetime.date, str],
    target_dates: Union[Sequence[Union[datetime.date, str]], np.ndarray],
) -> np.ndarray:
    """Calcula dias úteis em lote entre `base_date` e cada data de `target_dates`."""
    end_ords = _to_ordinals(target_dates)
    if len(end_ords) == 0:
        return np.empty(0, dtype=np.int32)
    base_ord = _coerce_date(base_date).toordinal()
    start_ords = np.full(len(end_ords), base_ord, dtype=np.int64)
    return _count_bizdays_ords(cal, start_ords, end_ords)


def bizdays_pairs_batch(
    cal: bizdays.Calendar,
    start_dates: Union[Sequence[Union[datetime.date, str]], np.ndarray],
    end_dates: Union[Sequence[Union[datetime.date, str]], np.ndarray],
) -> np.ndarray:
    """Calcula dias úteis em lote para pares alinhados `(start_dates[i], end_dates[i])`."""
    start_ords = _to_ordinals(start_dates)
    end_ords = _to_ordinals(end_dates)
    if len(start_ords) != len(end_ords):
        raise ValueError("start_dates e end_dates devem possuir o mesmo comprimento.")
    return _count_bizdays_ords(cal, start_ords, end_ords)
