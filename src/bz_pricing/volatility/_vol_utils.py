import math
from typing import Sequence

import numpy as np

from bz_pricing.core.options_core import (
    exp_smile_eval as _cy_exp_smile_eval,
    monotone_cubic_eval as _cy_monotone_cubic_eval,
    monotone_cubic_eval_vec as _cy_monotone_cubic_eval_vec,
    norm_cdf as _cy_norm_cdf,
    norm_ppf as _cy_norm_ppf,
)


def _normalize_vol_type(vol_type: str) -> str:
    vt = str(vol_type).strip().lower()
    if vt in ("lognormal", "black", "black76", "bsm"):
        return "lognormal"
    if vt in ("normal", "bachelier"):
        return "normal"
    raise ValueError(f"vol_type inválido: {vol_type}. Use 'lognormal' ou 'normal'.")


def delta_to_strike(delta_fwd: float, forward_price: float, vol: float, T: float) -> float:
    """
    Conversão de Delta forward (Delta_F = N(d1)) para Strike (padrão B3):
        K = A * exp(0.5 * sigma^2 * T - N^-1(Delta_F) * sigma * sqrt(T))
    """
    d_clamped = min(0.9999, max(0.0001, float(delta_fwd)))
    inv_n = _cy_norm_ppf(d_clamped)
    return float(forward_price) * math.exp(0.5 * vol * vol * T - inv_n * vol * math.sqrt(max(1e-12, T)))


def strike_to_delta(strike: float, forward_price: float, vol: float, T: float) -> float:
    """Conversão inversa de Strike para Delta forward N(d1)."""
    if T <= 0.0 or vol <= 0.0:
        return 1.0 if forward_price > strike else 0.0
    d1 = (math.log(float(forward_price) / float(strike)) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    return float(_cy_norm_cdf(d1))


def monotone_cubic_interp(x_nodes: Sequence[float], y_nodes: Sequence[float], x_eval: float) -> float:
    """
    Interpolação por spline cúbico monótono de Fritsch-Carlson via núcleo Cython.
    """
    x = np.ascontiguousarray(x_nodes, dtype=np.float64)
    y = np.ascontiguousarray(y_nodes, dtype=np.float64)
    if len(x) == 0:
        raise ValueError("Nós de interpolação vazios.")
    return float(_cy_monotone_cubic_eval(x, y, float(x_eval)))


def monotone_cubic_interp_vec(
    x_nodes: Sequence[float],
    y_nodes: Sequence[float],
    x_eval_arr: Sequence[float],
) -> np.ndarray:
    """Versão em lote de `monotone_cubic_interp` pré-calculando tangentes uma única vez em C."""
    x = np.ascontiguousarray(x_nodes, dtype=np.float64)
    y = np.ascontiguousarray(y_nodes, dtype=np.float64)
    if len(x) == 0:
        raise ValueError("Nós de interpolação vazios.")
    xq = np.ascontiguousarray(x_eval_arr, dtype=np.float64)
    return np.asarray(_cy_monotone_cubic_eval_vec(x, y, xq), dtype=np.float64)


def exp_smile_interp(x_nodes: Sequence[float], y_nodes: Sequence[float], x_eval: float) -> float:
    """Interpolação exponencial por partes entre vértices do smile via núcleo Cython."""
    x = np.ascontiguousarray(x_nodes, dtype=np.float64)
    y = np.ascontiguousarray(y_nodes, dtype=np.float64)
    if len(x) == 0:
        raise ValueError("Nós de interpolação vazios.")
    return float(_cy_exp_smile_eval(x, y, float(x_eval)))
