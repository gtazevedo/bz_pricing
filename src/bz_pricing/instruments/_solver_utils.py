from typing import Callable, Optional

from scipy.optimize import brentq


def brentq_warm(
    fn: Callable[[float], float],
    low: float,
    high: float,
    initial_guess: Optional[float] = None,
    half_width: float = 0.02,
    xtol: float = 1e-10,
    expand_high: bool = False,
    max_high: float = 100.0,
    error_msg: str = "Não foi possível isolar a raiz no intervalo especificado.",
) -> float:
    """Resolve raiz escalar com tentativa inicial estreita em torno de `initial_guess` e fallback amplo."""
    lo_base = float(low)
    hi_top = float(max_high) if expand_high else float(high)
    if initial_guess is not None:
        g = float(initial_guess)
        lo_n = max(lo_base, g - float(half_width))
        hi_n = min(hi_top, g + float(half_width))
        if hi_n > lo_n and fn(lo_n) * fn(hi_n) <= 0.0:
            return float(brentq(fn, lo_n, hi_n, xtol=xtol))

    lo = lo_base
    hi = float(high)
    f_lo = fn(lo)
    f_hi = fn(hi)
    if expand_high:
        while f_lo * f_hi > 0.0 and hi < float(max_high):
            hi *= 2.0
            f_hi = fn(hi)
    if f_lo * f_hi > 0.0:
        raise ValueError(error_msg)
    return float(brentq(fn, lo, hi, xtol=xtol))
