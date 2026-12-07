from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import threading
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from bz_pricing.core.curves import (
    AdditiveCurve,
    ComplexCurve,
    Curve,
    FlatCurve,
    InflationCurve,
    MultiplicativeCurve,
    NelsonSiegelCurve,
    SimpleCurve,
    SpreadCurve,
    SvenssonCurve,
)

_DEFAULT_MAX_BYTES = 32 * 1024 * 1024
_DEFAULT_MAX_ENTRIES = 256
_MAX_CACHED_POINTS = 8192

_KNOWN_CURVE_TYPES = (
    FlatCurve,
    SimpleCurve,
    NelsonSiegelCurve,
    SvenssonCurve,
    SpreadCurve,
    InflationCurve,
    AdditiveCurve,
    MultiplicativeCurve,
    ComplexCurve,
)


@dataclass
class CacheConfig:
    """Configuração do cache em memória para curvas interpoladas e planos estruturais."""

    enabled: bool = True
    max_bytes: int = _DEFAULT_MAX_BYTES
    max_entries: int = _DEFAULT_MAX_ENTRIES


class BoundedMemoryCache:
    """Cache LRU protegido por trava com teto explícito de memória em bytes e entradas."""

    def __init__(self, max_bytes: int = _DEFAULT_MAX_BYTES, max_entries: int = _DEFAULT_MAX_ENTRIES):
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self.max_bytes = max(0, int(max_bytes))
        self.max_entries = max(0, int(max_entries))
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        entry_bytes = max(0, int(nbytes))
        with self._lock:
            if self.max_bytes <= 0 or self.max_entries <= 0:
                return False
            per_item_limit = max(4096, self.max_bytes // 4)
            if entry_bytes > per_item_limit:
                return False
            old = self._entries.pop(key, None)
            if old is not None:
                self.current_bytes -= old[1]
            while self._entries and (
                self.current_bytes + entry_bytes > self.max_bytes
                or len(self._entries) >= self.max_entries
            ):
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self.current_bytes -= ev_bytes
                self.evictions += 1
            self._entries[key] = (value, entry_bytes)
            self.current_bytes += entry_bytes
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.current_bytes = 0

    def resize(self, max_bytes: int, max_entries: int) -> None:
        with self._lock:
            self.max_bytes = max(0, int(max_bytes))
            self.max_entries = max(0, int(max_entries))
            if self.max_bytes == 0 or self.max_entries == 0:
                self._entries.clear()
                self.current_bytes = 0
                return
            while self._entries and (
                self.current_bytes > self.max_bytes
                or len(self._entries) > self.max_entries
            ):
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self.current_bytes -= ev_bytes
                self.evictions += 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "current_bytes": self.current_bytes,
                "max_bytes": self.max_bytes,
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


_CONFIG_LOCK = threading.RLock()
_CACHE_CONFIG = CacheConfig()
_CACHE_GENERATION = 0
_CURVE_RATE_CACHE = BoundedMemoryCache(
    max_bytes=_CACHE_CONFIG.max_bytes,
    max_entries=_CACHE_CONFIG.max_entries,
)
_THREAD_CACHE_LOCAL = threading.local()


def get_cache_config() -> CacheConfig:
    """Retorna uma cópia da configuração global ativa do cache."""
    with _CONFIG_LOCK:
        return CacheConfig(
            enabled=_CACHE_CONFIG.enabled,
            max_bytes=_CACHE_CONFIG.max_bytes,
            max_entries=_CACHE_CONFIG.max_entries,
        )


def set_cache_config(
    enabled: Optional[bool] = None,
    max_bytes: Optional[int] = None,
    max_entries: Optional[int] = None,
) -> CacheConfig:
    """Atualiza a configuração global de cache e ajusta os limites sem reiniciar o processo."""
    global _CACHE_GENERATION
    with _CONFIG_LOCK:
        if enabled is not None:
            _CACHE_CONFIG.enabled = bool(enabled)
            if not _CACHE_CONFIG.enabled:
                _CURVE_RATE_CACHE.clear()
                _CACHE_GENERATION += 1
        if max_bytes is not None:
            _CACHE_CONFIG.max_bytes = max(0, int(max_bytes))
        if max_entries is not None:
            _CACHE_CONFIG.max_entries = max(0, int(max_entries))
        _CURVE_RATE_CACHE.resize(_CACHE_CONFIG.max_bytes, _CACHE_CONFIG.max_entries)
        return CacheConfig(
            enabled=_CACHE_CONFIG.enabled,
            max_bytes=_CACHE_CONFIG.max_bytes,
            max_entries=_CACHE_CONFIG.max_entries,
        )


def is_cache_enabled(use_cache: Optional[bool] = None) -> bool:
    """Indica se o cache está habilitado considerando a flag explícita, o contexto e o padrão global."""
    if use_cache is not None:
        return bool(use_cache)
    local_override = getattr(_THREAD_CACHE_LOCAL, "enabled_override", None)
    if local_override is not None:
        return bool(local_override)
    return bool(_CACHE_CONFIG.enabled)


def get_cache_generation() -> int:
    """Retorna o contador monotônico de invalidação de caches de instância."""
    return _CACHE_GENERATION


def clear_caches() -> None:
    """Limpa o cache global de curvas e invalida caches internos de carteiras compiladas."""
    global _CACHE_GENERATION
    with _CONFIG_LOCK:
        _CURVE_RATE_CACHE.clear()
        _CACHE_GENERATION += 1


def get_cache_stats() -> Dict[str, Any]:
    """Retorna estatísticas de uso, acertos e teto de memória do cache."""
    stats = _CURVE_RATE_CACHE.stats()
    stats["enabled"] = is_cache_enabled()
    stats["generation"] = _CACHE_GENERATION
    return stats


@contextmanager
def cache_context(
    enabled: Optional[bool] = None,
    max_bytes: Optional[int] = None,
    max_entries: Optional[int] = None,
) -> Iterator[CacheConfig]:
    """Contexto temporário para habilitar/desabilitar ou limitar o cache e restaurar ao sair."""
    prev_cfg = get_cache_config()
    prev_local = getattr(_THREAD_CACHE_LOCAL, "enabled_override", None)
    try:
        if enabled is not None:
            _THREAD_CACHE_LOCAL.enabled_override = bool(enabled)
        if max_bytes is not None or max_entries is not None:
            set_cache_config(max_bytes=max_bytes, max_entries=max_entries)
        cfg = get_cache_config()
        if enabled is not None:
            cfg.enabled = bool(enabled)
        yield cfg
    finally:
        _THREAD_CACHE_LOCAL.enabled_override = prev_local
        if max_bytes is not None or max_entries is not None:
            set_cache_config(
                max_bytes=prev_cfg.max_bytes,
                max_entries=prev_cfg.max_entries,
            )


def _array_digest(arr: np.ndarray) -> Tuple[str, Tuple[int, ...], bytes]:
    c_arr = np.ascontiguousarray(arr)
    return (c_arr.dtype.str, c_arr.shape, hashlib.blake2b(memoryview(c_arr), digest_size=16).digest())


def _freeze_value(val: Any) -> Optional[Any]:
    if isinstance(val, type):
        return ("type", val.__module__, val.__qualname__)
    if isinstance(val, Curve):
        return curve_fingerprint(val)
    if isinstance(val, np.ndarray):
        return ("arr",) + _array_digest(val)
    if isinstance(val, (int, float, str, bool, bytes, type(None))):
        return val
    if isinstance(val, (tuple, list)):
        items = []
        for item in val:
            frozen = _freeze_value(item)
            if frozen is None and item is not None:
                return None
            items.append(frozen)
        return tuple(items)
    if hasattr(val, "__reduce__"):
        reduced = val.__reduce__()
        if isinstance(reduced, tuple) and len(reduced) >= 2:
            tail_frozen = _freeze_value(reduced[1:])
            if tail_frozen is None:
                return None
            head = reduced[0]
            head_k = (head.__module__, head.__qualname__) if hasattr(head, "__qualname__") else str(head)
            return (head_k, tail_frozen)
    return None


def curve_fingerprint(curve: Any) -> Optional[Tuple[Any, ...]]:
    """Gera assinatura determinística por conteúdo para curvas suportadas em cache."""
    if type(curve) not in _KNOWN_CURVE_TYPES:
        cls_name = type(curve).__name__
        if cls_name == "CrossCouponCurve" and hasattr(curve, "doc_curve") and hasattr(curve, "spread_curve"):
            d_fp = curve_fingerprint(curve.doc_curve)
            s_fp = curve_fingerprint(curve.spread_curve)
            if d_fp is not None and s_fp is not None:
                return (cls_name, d_fp, s_fp, int(curve._round_decimals), bool(curve._is_trunc))
        elif cls_name == "CurrencyForwardCurve" and hasattr(curve, "pre_curve") and hasattr(curve, "foreign_curve"):
            p_fp = curve_fingerprint(curve.pre_curve)
            f_fp = curve_fingerprint(curve.foreign_curve)
            if p_fp is not None and f_fp is not None:
                return (
                    cls_name, p_fp, f_fp, float(curve.spot_t0), float(curve.spot_ref),
                    bool(curve.is_ptx), bool(curve.linear_comp), int(curve._round_decimals), bool(curve._is_trunc),
                    _array_digest(curve._t_nodes), _array_digest(curve._t_sec_nodes),
                )
        return None
    if isinstance(curve, SimpleCurve):
        interp = curve.interpolator
        interp_red = interp.__reduce__()
        interp_args = _freeze_value(interp_red[1:]) if len(interp_red) >= 2 else ()
        if interp_args is None:
            return None
        t_sec = curve.t_sec_nodes
        return (
            SimpleCurve,
            type(interp),
            interp_args,
            int(curve.round_decimals),
            str(curve.round_mode),
            _array_digest(curve.t_nodes),
            _array_digest(curve.y_nodes),
            _array_digest(t_sec) if t_sec is not None else b"",
        )
    reduced = curve.__reduce__()
    if not isinstance(reduced, tuple) or len(reduced) < 2:
        return None
    frozen_args = _freeze_value(reduced[1:])
    if frozen_args is None:
        return None
    return (type(curve), frozen_args)


def cached_curve_rates(
    curve: Curve,
    times_arr: np.ndarray,
    use_cache: Optional[bool] = None,
) -> np.ndarray:
    """Avalia taxas de uma curva utilizando cache LRU limitado por memória quando habilitado."""
    t_arr = np.ascontiguousarray(times_arr, dtype=np.float64)
    n = len(t_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    cache_on = is_cache_enabled(use_cache) and (n <= _MAX_CACHED_POINTS)
    fp = curve_fingerprint(curve) if cache_on else None
    key = None
    if fp is not None:
        key = (fp, hashlib.blake2b(memoryview(t_arr), digest_size=16).digest())
        cached = _CURVE_RATE_CACHE.get(key)
        if cached is not None:
            return cached.copy()

    out = np.ascontiguousarray(curve.get_rates(t_arr), dtype=np.float64)
    non_pos = t_arr <= 0.0
    if np.any(non_pos):
        out = out.copy()
        out[non_pos] = 0.0

    if key is not None:
        _CURVE_RATE_CACHE.put(key, out.copy(), out.nbytes + t_arr.nbytes)
    return out
