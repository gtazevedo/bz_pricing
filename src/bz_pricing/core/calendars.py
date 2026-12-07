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
_DEFAULT_B3_CAL: Optional["_BzCalendar"] = None
_DEFAULT_B3_KEY: Optional[str] = None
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
        self._has_restrictions: bool = bool(
            getattr(self, "_holidays", None) or getattr(self, "_nonwork_weekdays", None)
        )
        self._fast_tbl: Optional[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int, int, int]] = None

    def _get_fast_tbl(self):
        tbl = self._fast_tbl
        hols = getattr(self, "_holidays", None)
        hol_cnt = len(hols) if hols is not None else len(self.holidays)
        if tbl is not None and tbl[5] == hol_cnt:
            return tbl
        tbl = _build_calendar_fast_table(self)
        self._fast_tbl = tbl
        return tbl

    def isbizday(self, dates, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)):
            if not self._has_restrictions:
                return True
            d_ord = coerce_date(dates).toordinal()
            s_min, s_max, _, _, mask, _, _, _ = self._get_fast_tbl()
            if s_min <= d_ord <= s_max:
                return bool(mask[d_ord - s_min])
        return super().isbizday(dates, *args, **kwargs)

    def following(self, dates, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)):
            d_dt = coerce_date(dates)
            if not self._has_restrictions:
                return d_dt
            o = d_dt.toordinal()
            s_min, s_max, biz_ords, prefix, _, _, _, b_last = self._get_fast_tbl()
            if s_min <= o <= s_max and o <= b_last:
                return datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min])]))
        return _coerce_scalar_date(super().following(dates, *args, **kwargs))

    def preceding(self, dates, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)):
            d_dt = coerce_date(dates)
            if not self._has_restrictions:
                return d_dt
            o = d_dt.toordinal()
            s_min, s_max, biz_ords, prefix, _, _, b_first, _ = self._get_fast_tbl()
            if s_min <= o <= s_max and o >= b_first:
                return datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min + 1]) - 1]))
        return _coerce_scalar_date(super().preceding(dates, *args, **kwargs))

    def modified_following(self, dates, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)):
            d_dt = coerce_date(dates)
            if not self._has_restrictions:
                return d_dt
            o = d_dt.toordinal()
            s_min, s_max, biz_ords, prefix, _, _, b_first, b_last = self._get_fast_tbl()
            if s_min <= o <= s_max and b_first <= o <= b_last:
                f_dt = datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min])]))
                if f_dt.month != d_dt.month:
                    return datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min + 1]) - 1]))
                return f_dt
        return _coerce_scalar_date(super().modified_following(dates, *args, **kwargs))

    def modified_preceding(self, dates, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)):
            d_dt = coerce_date(dates)
            if not self._has_restrictions:
                return d_dt
            o = d_dt.toordinal()
            s_min, s_max, biz_ords, prefix, _, _, b_first, b_last = self._get_fast_tbl()
            if s_min <= o <= s_max and b_first <= o <= b_last:
                p_dt = datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min + 1]) - 1]))
                if p_dt.month != d_dt.month:
                    return datetime.date.fromordinal(int(biz_ords[int(prefix[o - s_min])]))
                return p_dt
        return _coerce_scalar_date(super().modified_preceding(dates, *args, **kwargs))

    def adjust_next(self, dates, *args, **kwargs):
        return self.following(dates, *args, **kwargs) if not args and not kwargs else _coerce_scalar_date(super().adjust_next(dates, *args, **kwargs))

    def adjust_previous(self, dates, *args, **kwargs):
        return self.preceding(dates, *args, **kwargs) if not args and not kwargs else _coerce_scalar_date(super().adjust_previous(dates, *args, **kwargs))

    def offset(self, dates, n, *args, **kwargs):
        if not args and not kwargs and isinstance(dates, (datetime.date, str)) and isinstance(n, (int, np.integer)):
            d_dt = coerce_date(dates)
            n_i = int(n)
            if not self._has_restrictions:
                return d_dt + datetime.timedelta(days=n_i)
            o = d_dt.toordinal()
            s_min, s_max, biz_ords, prefix, mask, _, _, _ = self._get_fast_tbl()
            if s_min <= o <= s_max and mask[o - s_min]:
                pos = int(prefix[o - s_min]) + n_i
                if 0 <= pos < len(biz_ords):
                    return datetime.date.fromordinal(int(biz_ords[pos]))
        return _coerce_scalar_date(super().offset(dates, n, *args, **kwargs))

    def bizdays(self, date_from, date_to=None, *args, **kwargs):
        if (
            date_to is not None
            and not args
            and not kwargs
            and isinstance(date_from, (datetime.date, str))
            and isinstance(date_to, (datetime.date, str))
        ):
            d1 = coerce_date(date_from).toordinal()
            d2 = coerce_date(date_to).toordinal()
            if not self._has_restrictions:
                return int(d2 - d1)
            s_min, s_max, _, prefix, _, _, _, _ = self._get_fast_tbl()
            if s_min <= d1 <= s_max and s_min <= d2 <= s_max:
                if d2 >= d1:
                    cnt = int(prefix[d2 - s_min + 1]) - 1 - int(prefix[d1 - s_min])
                    return cnt if cnt > 0 else 0
                cnt = int(prefix[d1 - s_min + 1]) - 1 - int(prefix[d2 - s_min])
                return -(cnt if cnt > 0 else 0)
        if date_to is None and not args and not kwargs:
            return _coerce_scalar_int(super().bizdays(date_from))
        return _coerce_scalar_int(super().bizdays(date_from, date_to, *args, **kwargs))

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
    global _DEFAULT_B3_CAL, _DEFAULT_B3_KEY
    if cal_key in ("B3", "ANBIMA", "BR", "BRAZIL"):
        if data_dir is None and _DEFAULT_B3_CAL is not None and _DEFAULT_B3_KEY in _CALENDARS_CACHE:
            return _DEFAULT_B3_CAL
        resolved_dir = resolve_data_dir("b3", data_dir)
        cache_key = f"B3::{os.path.abspath(resolved_dir)}"
        with _CACHE_LOCK:
            if cache_key in _CALENDARS_CACHE:
                cal_cached = _CALENDARS_CACHE[cache_key]
                if data_dir is None:
                    _DEFAULT_B3_CAL = cal_cached
                    _DEFAULT_B3_KEY = cache_key
                return cal_cached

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
            cal_res = _CALENDARS_CACHE[cache_key]
            if data_dir is None:
                _DEFAULT_B3_CAL = cal_res
                _DEFAULT_B3_KEY = cache_key
            return cal_res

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
    if type(d) is datetime.date:
        return d
    if isinstance(d, datetime.datetime):
        return d.date()
    if isinstance(d, datetime.date):
        return d
    if isinstance(d, np.datetime64):
        return d.astype("datetime64[D]").item()
    if isinstance(d, str):
        s = d.strip()
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            try:
                return datetime.date.fromisoformat(s)
            except ValueError:
                pass
        elif len(s) == 10 and s[2] == "/" and s[5] == "/":
            try:
                return datetime.date(int(s[6:10]), int(s[3:5]), int(s[0:2]))
            except ValueError:
                pass
        return pd.to_datetime(s, dayfirst="/" in s).date()
    inner_dt = getattr(d, "date", None)
    if isinstance(inner_dt, datetime.date):
        return inner_dt
    return pd.to_datetime(d).date()


_coerce_date = coerce_date
_UNIX_EPOCH_ORD = 719163


def _to_ordinals(dates_or_ords: Union[Sequence[Union[datetime.date, str]], np.ndarray]) -> np.ndarray:
    if isinstance(dates_or_ords, np.ndarray):
        if np.issubdtype(dates_or_ords.dtype, np.integer):
            return np.asarray(dates_or_ords, dtype=np.int64).ravel()
        if np.issubdtype(dates_or_ords.dtype, np.datetime64):
            return (dates_or_ords.astype("datetime64[D]").astype(np.int64) + _UNIX_EPOCH_ORD).ravel()
    n = len(dates_or_ords)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    return np.fromiter((_coerce_date(item).toordinal() for item in dates_or_ords), dtype=np.int64, count=n)


def _build_calendar_fast_table(
    cal: bizdays.Calendar,
) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Constrói tabelas ordinais O(1) para dias úteis de `cal` sem copiar listas de feriados."""
    start_ord = _coerce_date(cal.startdate).toordinal()
    end_ord = _coerce_date(cal.enddate).toordinal()
    span = end_ord - start_ord + 1
    mask = np.ones(span, dtype=bool)
    all_ords = np.arange(start_ord, end_ord + 1, dtype=np.int64)
    wkdays = getattr(cal, "_nonwork_weekdays", None)
    if wkdays is None:
        wkdays = cal.weekdays
    if wkdays:
        wk_days = set()
        for w in wkdays:
            if isinstance(w, (int, np.integer)):
                wk_days.add(int(w))
            else:
                idx = _WEEKDAY_IDX.get(str(w).strip().lower())
                if idx is not None:
                    wk_days.add(idx)
        if wk_days:
            wdays = (all_ords - 1) % 7
            for wd in wk_days:
                mask &= (wdays != wd)
    hols = getattr(cal, "_holidays", None)
    if hols is None:
        hols = cal.holidays
    hol_cnt = len(hols)
    if hol_cnt > 0:
        hol_ords = np.fromiter(
            ((h.date if isinstance(getattr(h, "date", None), datetime.date) else _coerce_date(h)).toordinal() for h in hols),
            dtype=np.int64,
            count=hol_cnt,
        )
        in_range = (hol_ords >= start_ord) & (hol_ords <= end_ord)
        if np.any(in_range):
            mask[hol_ords[in_range] - start_ord] = False
    biz_ords = all_ords[mask]
    prefix = np.empty(span + 1, dtype=np.int32)
    prefix[0] = 0
    np.cumsum(mask, dtype=np.int32, out=prefix[1:])
    b0 = int(biz_ords[0]) if len(biz_ords) > 0 else end_ord + 1
    b1 = int(biz_ords[-1]) if len(biz_ords) > 0 else start_ord - 1
    return (start_ord, end_ord, biz_ords, prefix, mask, hol_cnt, b0, b1)


def _get_calendar_lookup_tables(cal: bizdays.Calendar) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Retorna e armazena em cache `(start_ord, end_ord, biz_ords, prefix_counts)` do calendário."""
    if isinstance(cal, _BzCalendar):
        s_min, s_max, biz_ords, prefix, _, _, _, _ = cal._get_fast_tbl()
        return s_min, s_max, biz_ords, prefix
    start_ord = _coerce_date(cal.startdate).toordinal()
    end_ord = _coerce_date(cal.enddate).toordinal()
    hols = getattr(cal, "_holidays", None)
    hol_cnt = len(hols) if hols is not None else len(cal.holidays)
    sig = (str(cal.name), start_ord, end_ord, hol_cnt)
    with _CACHE_LOCK:
        cached = _CALENDAR_BIZ_ORDS_CACHE.get(cal)
        if cached is not None and cached[0] == sig:
            return start_ord, end_ord, cached[1], cached[2]

    s_min, s_max, biz_ords, prefix, _, _, _, _ = _build_calendar_fast_table(cal)
    with _CACHE_LOCK:
        _CALENDAR_BIZ_ORDS_CACHE[cal] = (sig, biz_ords, prefix)
    return s_min, s_max, biz_ords, prefix


def _get_calendar_biz_ordinals(cal: bizdays.Calendar) -> Tuple[int, int, np.ndarray]:
    """Retorna e armazena em cache o vetor ordenado de ordinais de dias úteis do calendário."""
    s_min, s_max, biz_ords, _ = _get_calendar_lookup_tables(cal)
    return s_min, s_max, biz_ords


def _count_bizdays_ords(cal: bizdays.Calendar, start_ords: np.ndarray, end_ords: np.ndarray) -> np.ndarray:
    """Conta dias úteis entre pares alinhados de ordinais em O(1) via tabela prefixada."""
    n = len(end_ords)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if isinstance(cal, _BzCalendar):
        if not cal._has_restrictions:
            return (end_ords - start_ords).astype(np.int32)
    elif not getattr(cal, "_holidays", cal.holidays) and not getattr(cal, "_nonwork_weekdays", cal.weekdays):
        return (end_ords - start_ords).astype(np.int32)

    s_min, s_max, _, prefix = _get_calendar_lookup_tables(cal)
    if (
        int(start_ords.min()) < s_min
        or int(start_ords.max()) > s_max
        or int(end_ords.min()) < s_min
        or int(end_ords.max()) > s_max
    ):
        return np.array(
            [
                int(cal.bizdays(datetime.date.fromordinal(int(s)), datetime.date.fromordinal(int(e))))
                for s, e in zip(start_ords, end_ords)
            ],
            dtype=np.int32,
        )

    i1 = prefix[start_ords - s_min]
    i2 = prefix[end_ords - s_min + 1] - 1
    out = np.where(
        end_ords >= start_ords,
        np.maximum(0, i2 - i1),
        -np.maximum(0, (prefix[start_ords - s_min + 1] - 1) - prefix[end_ords - s_min]),
    )
    return out.astype(np.int32, copy=False)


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
