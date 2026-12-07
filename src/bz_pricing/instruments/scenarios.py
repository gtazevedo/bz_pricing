import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bz_pricing.core.curves import Curve
from bz_pricing.core.parallel import (
    lin_parts,
    process_jobs,
    resolve_num_threads,
    spawn_seed_sequences,
)

CurveShockSpec = Union[float, Curve, Tuple[Sequence[float], Sequence[float]]]


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Converte matriz de covariância em matriz de correlação com proteção para variância nula."""
    cov_arr = np.asarray(cov, dtype=np.float64)
    std = np.sqrt(np.maximum(0.0, np.diag(cov_arr)))
    denom = np.outer(std, std)
    corr = np.zeros_like(cov_arr, dtype=np.float64)
    valid = denom > 0.0
    corr[valid] = cov_arr[valid] / denom[valid]
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def corr_to_cov(corr: np.ndarray, std: Sequence[float]) -> np.ndarray:
    """Reconstrói matriz de covariância a partir da matriz de correlação e dos desvios-padrão."""
    std_arr = np.asarray(std, dtype=np.float64)
    return np.asarray(corr, dtype=np.float64) * np.outer(std_arr, std_arr)


def _mp_pdf(var: float, q: float, pts: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    q_f = float(q)
    inv_sq = (1.0 / q_f) ** 0.5
    e_min = float(var) * (1.0 - inv_sq) ** 2
    e_max = float(var) * (1.0 + inv_sq) ** 2
    e_val = np.linspace(e_min, e_max, int(pts), dtype=np.float64)
    rad = np.maximum(0.0, (e_max - e_val) * (e_val - e_min))
    pdf = np.zeros_like(e_val)
    pos = e_val > 1e-15
    pdf[pos] = q_f / (2.0 * np.pi * float(var) * e_val[pos]) * np.sqrt(rad[pos])
    return e_val, pdf


def _fit_kde_gaussian(obs: np.ndarray, x_eval: np.ndarray, b_width: float) -> np.ndarray:
    bw = max(1e-8, float(b_width))
    inv_bw = 1.0 / bw
    norm = inv_bw / math.sqrt(2.0 * math.pi)
    n_obs = len(obs)
    if n_obs == 0:
        return np.zeros(len(x_eval), dtype=np.float64)
    n_eval = len(x_eval)
    obs_2d = np.ascontiguousarray(obs, dtype=np.float64)[None, :]
    x_f = np.ascontiguousarray(x_eval, dtype=np.float64)
    if n_eval * n_obs <= 200_000:
        scaled = (x_f[:, None] - obs_2d) * inv_bw
        return np.mean(np.exp(-0.5 * (scaled * scaled)), axis=1) * norm
    out = np.empty(n_eval, dtype=np.float64)
    chunk = max(1, 200_000 // max(1, n_obs))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        scaled = (x_f[s0:s1, None] - obs_2d) * inv_bw
        out[s0:s1] = np.mean(np.exp(-0.5 * (scaled * scaled)), axis=1) * norm
    return out


def find_max_eval(
    e_val: np.ndarray,
    q: float,
    b_width: float = 0.01,
) -> Tuple[float, float]:
    """
    Ajusta a variância de ruído `var` da distribuição de Marchenko-Pastur contra os autovalores
    empíricos via KDE gaussiano e retorna `(e_max, var)` (López de Prado, MLAM Cap. 2).
    """
    q_f = float(q)
    if q_f <= 1.0:
        raise ValueError("q = T / N deve ser estritamente maior que 1.0 para filtragem Marchenko-Pastur.")
    e_arr = np.asarray(e_val, dtype=np.float64).ravel()

    def _err_pdfs(var_arr: np.ndarray) -> float:
        x_grid, pdf0 = _mp_pdf(float(var_arr[0]), q_f, pts=1000)
        pdf1 = _fit_kde_gaussian(e_arr, x_grid, b_width)
        diff = pdf1 - pdf0
        return float(np.dot(diff, diff))

    res = minimize(_err_pdfs, np.array([0.5], dtype=np.float64), method="L-BFGS-B", bounds=[(1e-5, 1.0 - 1e-5)])
    var_opt = float(res.x[0]) if res.success else 0.5
    e_max = var_opt * (1.0 + (1.0 / q_f) ** 0.5) ** 2
    return float(e_max), var_opt


def denoise_corr(
    e_val: np.ndarray,
    e_vec: np.ndarray,
    n_facts: int,
    method: str = "constant_residual",
    alpha: float = 0.0,
) -> np.ndarray:
    """
    Filtra os autovalores associados ao ruído aleatório pelos métodos `constant_residual`
    ou `targeted_shrinkage` (López de Prado, MLAM Cap. 2).
    """
    evals = np.asarray(e_val, dtype=np.float64).copy()
    evecs = np.asarray(e_vec, dtype=np.float64)
    n_tot = len(evals)
    n_f = max(0, min(int(n_facts), n_tot))
    meth = str(method).strip().lower()
    if meth == "constant_residual":
        if n_f < n_tot:
            evals[n_f:] = float(np.mean(evals[n_f:]))
        corr1 = (evecs * evals[None, :]) @ evecs.T
        return cov_to_corr(corr1)
    if meth == "targeted_shrinkage":
        corr0 = (evecs[:, :n_f] * evals[:n_f][None, :]) @ evecs[:, :n_f].T if n_f > 0 else np.zeros((n_tot, n_tot), dtype=np.float64)
        corr1 = (evecs[:, n_f:] * evals[n_f:][None, :]) @ evecs[:, n_f:].T if n_f < n_tot else np.zeros((n_tot, n_tot), dtype=np.float64)
        a = float(np.clip(alpha, 0.0, 1.0))
        corr2 = corr0 + a * corr1 + (1.0 - a) * np.diag(np.diag(corr1))
        return cov_to_corr(corr2)
    raise ValueError(f"Método de denoising inválido: '{method}'. Use 'constant_residual' ou 'targeted_shrinkage'.")


def denoise_covariance(
    cov: np.ndarray,
    q: float,
    b_width: float = 0.01,
    method: str = "constant_residual",
    alpha: float = 0.0,
    detone: bool = False,
    n_market_components: int = 1,
) -> np.ndarray:
    """
    Aplica filtragem de Marchenko-Pastur (e *detoning* opcional dos componentes de mercado)
    sobre uma matriz de covariância empírica de fatores de risco (MLAM Cap. 2).
    """
    cov_arr = np.asarray(cov, dtype=np.float64)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1]:
        raise ValueError("cov deve ser uma matriz quadrada.")
    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    std = np.sqrt(np.maximum(0.0, np.diag(cov_sym)))
    corr0 = cov_to_corr(cov_sym)

    eig_vals, eig_vecs = np.linalg.eigh(corr0)
    order = np.argsort(eig_vals)[::-1]
    e_val = np.maximum(0.0, eig_vals[order])
    e_vec = eig_vecs[:, order]

    e_max, _ = find_max_eval(e_val, q=float(q), b_width=b_width)
    n_facts = int(np.sum(e_val > e_max))
    corr1 = denoise_corr(e_val, e_vec, n_facts, method=method, alpha=alpha)

    if detone and corr1.shape[0] > 1:
        k_mkt = max(1, min(int(n_market_components), corr1.shape[0] - 1))
        ev_d, evec_d = np.linalg.eigh(corr1)
        ord_d = np.argsort(ev_d)[::-1]
        ev_d = np.maximum(0.0, ev_d[ord_d])[k_mkt:]
        evec_d = evec_d[:, ord_d][:, k_mkt:]
        corr1 = cov_to_corr((evec_d * ev_d[None, :]) @ evec_d.T)

    cov_out = corr_to_cov(corr1, std)
    return 0.5 * (cov_out + cov_out.T)


def _mc_draw_blocks_worker(
    block_specs: Sequence[Tuple[int, np.random.SeedSequence]],
    factor_mat: np.ndarray,
    t_df: Optional[float],
) -> np.ndarray:
    """Gera blocos independentes Monte Carlo usando `SeedSequence` e fatoração espectral PSD."""
    k = factor_mat.shape[0]
    use_t = t_df is not None and float(t_df) > 2.0
    df_t = float(t_df) if use_t else 0.0
    parts: List[np.ndarray] = []
    for n_rows, child_seq in block_specs:
        rng = np.random.default_rng(child_seq)
        z = rng.standard_normal((int(n_rows), k))
        draws = z @ factor_mat.T
        if use_t:
            chi = rng.chisquare(df_t, size=int(n_rows))
            draws = draws * np.sqrt((df_t - 2.0) / chi)[:, None]
        parts.append(draws)
    return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


@dataclass
class MarketShock:
    """
    Especificação unificada de choques simultâneos sobre fatores de mercado para
    reprecificação integral de carteiras multi-asset, cenários de estresse e VaR.
    """

    name: str = ""
    rate_shift: float = 0.0
    curve_shifts: Optional[Dict[str, CurveShockSpec]] = None
    spread_shift: float = 0.0
    spread_shifts: Optional[Dict[str, float]] = None
    equity_shock: float = 0.0
    fx_shock: float = 0.0
    spot_shocks: Optional[Dict[str, float]] = None
    vol_shift: float = 0.0
    vol_rel_shift: float = 0.0
    vol_shifts: Optional[Dict[str, float]] = None
    recovery_shift: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MarketShock":
        return cls(
            name=str(data.get("name", data.get("scenario", ""))),
            rate_shift=float(data.get("rate_shift", 0.0)),
            curve_shifts=data.get("curve_shifts"),
            spread_shift=float(data.get("spread_shift", 0.0)),
            spread_shifts=data.get("spread_shifts"),
            equity_shock=float(data.get("equity_shock", 0.0)),
            fx_shock=float(data.get("fx_shock", 0.0)),
            spot_shocks=data.get("spot_shocks"),
            vol_shift=float(data.get("vol_shift", 0.0)),
            vol_rel_shift=float(data.get("vol_rel_shift", 0.0)),
            vol_shifts=data.get("vol_shifts"),
            recovery_shift=float(data.get("recovery_shift", 0.0)),
        )

    def is_zero(self) -> bool:
        return (
            self.rate_shift == 0.0
            and not self.curve_shifts
            and self.spread_shift == 0.0
            and not self.spread_shifts
            and self.equity_shock == 0.0
            and self.fx_shock == 0.0
            and not self.spot_shocks
            and self.vol_shift == 0.0
            and self.vol_rel_shift == 0.0
            and not self.vol_shifts
            and self.recovery_shift == 0.0
        )

    @classmethod
    def combine(cls, *shocks: "MarketShock", name: str = "") -> "MarketShock":
        """Soma múltiplos choques compondo deslocamentos aditivos e retornos relativos multiplicativos."""
        c_sh: Dict[str, CurveShockSpec] = {}
        sp_sh: Dict[str, float] = {}
        st_sh: Dict[str, float] = {}
        vl_sh: Dict[str, float] = {}
        r_tot = 0.0
        s_tot = 0.0
        eq_mult = 1.0
        fx_mult = 1.0
        v_add = 0.0
        v_rel_mult = 1.0
        rec_tot = 0.0

        for sh in shocks:
            r_tot += float(sh.rate_shift)
            s_tot += float(sh.spread_shift)
            eq_mult *= (1.0 + float(sh.equity_shock))
            fx_mult *= (1.0 + float(sh.fx_shock))
            v_add += float(sh.vol_shift)
            v_rel_mult *= (1.0 + float(sh.vol_rel_shift))
            rec_tot += float(sh.recovery_shift)
            if sh.curve_shifts:
                for k, v in sh.curve_shifts.items():
                    if isinstance(v, (int, float)) and isinstance(c_sh.get(k, 0.0), (int, float)):
                        c_sh[k] = float(c_sh.get(k, 0.0)) + float(v)
                    else:
                        c_sh[k] = v
            if sh.spread_shifts:
                for k, v in sh.spread_shifts.items():
                    sp_sh[k] = sp_sh.get(k, 0.0) + float(v)
            if sh.spot_shocks:
                for k, v in sh.spot_shocks.items():
                    st_sh[k] = (1.0 + st_sh.get(k, 0.0)) * (1.0 + float(v)) - 1.0
            if sh.vol_shifts:
                for k, v in sh.vol_shifts.items():
                    vl_sh[k] = vl_sh.get(k, 0.0) + float(v)

        return cls(
            name=name or "+".join(sh.name for sh in shocks if sh.name),
            rate_shift=r_tot,
            curve_shifts=c_sh or None,
            spread_shift=s_tot,
            spread_shifts=sp_sh or None,
            equity_shock=eq_mult - 1.0,
            fx_shock=fx_mult - 1.0,
            spot_shocks=st_sh or None,
            vol_shift=v_add,
            vol_rel_shift=v_rel_mult - 1.0,
            vol_shifts=vl_sh or None,
            recovery_shift=rec_tot,
        )


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> Optional[np.ndarray]:
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64).ravel()
    if len(w) != n:
        raise ValueError("weights deve ter o mesmo tamanho que o número de cenários.")
    w = np.maximum(0.0, w)
    tot = float(np.sum(w))
    if tot <= 0.0:
        raise ValueError("A soma dos pesos dos cenários deve ser estritamente positiva.")
    return np.ascontiguousarray(w / tot, dtype=np.float64)


class ScenarioSet:
    """
    Conjunto contíguo de cenários de choque multi-fator em arrays NumPy `(n_scenarios,)`
    para avaliação direta em lote nos núcleos Cython (`nogil`).
    """

    def __init__(
        self,
        names: Sequence[str],
        rate_shift: np.ndarray,
        curve_shifts: Optional[Dict[str, np.ndarray]] = None,
        spread_shift: Optional[np.ndarray] = None,
        spread_shifts: Optional[Dict[str, np.ndarray]] = None,
        equity_shock: Optional[np.ndarray] = None,
        fx_shock: Optional[np.ndarray] = None,
        spot_shocks: Optional[Dict[str, np.ndarray]] = None,
        vol_shift: Optional[np.ndarray] = None,
        vol_rel_shift: Optional[np.ndarray] = None,
        vol_shifts: Optional[Dict[str, np.ndarray]] = None,
        recovery_shift: Optional[np.ndarray] = None,
        weights: Optional[Sequence[float]] = None,
        raw_shocks: Optional[List[MarketShock]] = None,
    ):
        n = len(rate_shift)
        self.n_scenarios = int(n)
        self.names = list(names)
        self.rate_shift = np.ascontiguousarray(rate_shift, dtype=np.float64)
        self.curve_shifts = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in (curve_shifts or {}).items()}
        self.spread_shift = np.ascontiguousarray(spread_shift if spread_shift is not None else np.zeros(n), dtype=np.float64)
        self.spread_shifts = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in (spread_shifts or {}).items()}
        self.equity_shock = np.ascontiguousarray(equity_shock if equity_shock is not None else np.zeros(n), dtype=np.float64)
        self.fx_shock = np.ascontiguousarray(fx_shock if fx_shock is not None else np.zeros(n), dtype=np.float64)
        self.spot_shocks = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in (spot_shocks or {}).items()}
        self.vol_shift = np.ascontiguousarray(vol_shift if vol_shift is not None else np.zeros(n), dtype=np.float64)
        self.vol_rel_shift = np.ascontiguousarray(vol_rel_shift if vol_rel_shift is not None else np.zeros(n), dtype=np.float64)
        self.vol_shifts = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in (vol_shifts or {}).items()}
        self.recovery_shift = np.ascontiguousarray(recovery_shift if recovery_shift is not None else np.zeros(n), dtype=np.float64)
        self.weights = _normalize_weights(weights, n)
        self.raw_shocks = raw_shocks

    @classmethod
    def from_shocks(
        cls,
        shocks: Sequence[Union[MarketShock, Dict[str, Any]]],
        weights: Optional[Sequence[float]] = None,
    ) -> "ScenarioSet":
        n = len(shocks)
        names: List[str] = [f"SCEN_{i}" for i in range(n)]
        rate_arr = np.zeros(n, dtype=np.float64)
        spread_arr = np.zeros(n, dtype=np.float64)
        eq_arr = np.zeros(n, dtype=np.float64)
        fx_arr = np.zeros(n, dtype=np.float64)
        vol_arr = np.zeros(n, dtype=np.float64)
        vrel_arr = np.zeros(n, dtype=np.float64)
        rec_arr = np.zeros(n, dtype=np.float64)

        c_map: Dict[str, np.ndarray] = {}
        sp_map: Dict[str, np.ndarray] = {}
        st_map: Dict[str, np.ndarray] = {}
        vl_map: Dict[str, np.ndarray] = {}
        has_non_scalar_curve = False

        for i, sh in enumerate(shocks):
            if isinstance(sh, dict):
                nm = sh.get("name", sh.get("scenario", ""))
                if nm:
                    names[i] = str(nm)
                v = sh.get("rate_shift")
                if v:
                    rate_arr[i] = float(v)
                v = sh.get("spread_shift")
                if v:
                    spread_arr[i] = float(v)
                v = sh.get("equity_shock")
                if v:
                    eq_arr[i] = float(v)
                v = sh.get("fx_shock")
                if v:
                    fx_arr[i] = float(v)
                v = sh.get("vol_shift")
                if v:
                    vol_arr[i] = float(v)
                v = sh.get("vol_rel_shift")
                if v:
                    vrel_arr[i] = float(v)
                v = sh.get("recovery_shift")
                if v:
                    rec_arr[i] = float(v)
                c_m = sh.get("curve_shifts")
                sp_m = sh.get("spread_shifts")
                st_m = sh.get("spot_shocks")
                vl_m = sh.get("vol_shifts")
            else:
                if sh.name:
                    names[i] = sh.name
                rate_arr[i] = float(sh.rate_shift)
                spread_arr[i] = float(sh.spread_shift)
                eq_arr[i] = float(sh.equity_shock)
                fx_arr[i] = float(sh.fx_shock)
                vol_arr[i] = float(sh.vol_shift)
                vrel_arr[i] = float(sh.vol_rel_shift)
                rec_arr[i] = float(sh.recovery_shift)
                c_m = sh.curve_shifts
                sp_m = sh.spread_shifts
                st_m = sh.spot_shocks
                vl_m = sh.vol_shifts

            if c_m and not has_non_scalar_curve:
                for k, val in c_m.items():
                    if isinstance(val, (Curve, tuple, list, np.ndarray)):
                        has_non_scalar_curve = True
                        break
                    if isinstance(val, (int, float)):
                        arr = c_map.get(k)
                        if arr is None:
                            arr = np.zeros(n, dtype=np.float64)
                            c_map[k] = arr
                        arr[i] = float(val)
            if sp_m:
                for k, val in sp_m.items():
                    arr = sp_map.get(k)
                    if arr is None:
                        arr = np.zeros(n, dtype=np.float64)
                        sp_map[k] = arr
                    arr[i] = float(val)
            if st_m:
                for k, val in st_m.items():
                    arr = st_map.get(k)
                    if arr is None:
                        arr = np.zeros(n, dtype=np.float64)
                        st_map[k] = arr
                    arr[i] = float(val)
            if vl_m:
                for k, val in vl_m.items():
                    arr = vl_map.get(k)
                    if arr is None:
                        arr = np.zeros(n, dtype=np.float64)
                        vl_map[k] = arr
                    arr[i] = float(val)

        if has_non_scalar_curve:
            raw_shocks = [sh if isinstance(sh, MarketShock) else MarketShock.from_dict(sh) for sh in shocks]
            c_out: Dict[str, np.ndarray] = {}
        else:
            raw_shocks = None
            c_out = {k: c_map[k] for k in sorted(c_map)}

        return cls(
            names=names,
            rate_shift=rate_arr,
            curve_shifts=c_out,
            spread_shift=spread_arr,
            spread_shifts={k: sp_map[k] for k in sorted(sp_map)},
            equity_shock=eq_arr,
            fx_shock=fx_arr,
            spot_shocks={k: st_map[k] for k in sorted(st_map)},
            vol_shift=vol_arr,
            vol_rel_shift=vrel_arr,
            vol_shifts={k: vl_map[k] for k in sorted(vl_map)},
            recovery_shift=rec_arr,
            weights=weights,
            raw_shocks=raw_shocks,
        )

    @classmethod
    def _from_factor_columns(
        cls,
        names: Sequence[str],
        cols_dict: Dict[str, np.ndarray],
        n: int,
        weights: Optional[np.ndarray] = None,
    ) -> "ScenarioSet":
        zeros = lambda: np.zeros(n, dtype=np.float64)
        c_sh: Dict[str, np.ndarray] = {}
        sp_sh: Dict[str, np.ndarray] = {}
        st_sh: Dict[str, np.ndarray] = {}
        vl_sh: Dict[str, np.ndarray] = {}
        for c_str, arr in cols_dict.items():
            if c_str.startswith(("rate_shift:", "curve_shift:")):
                c_sh[c_str.split(":", 1)[1]] = arr
            elif c_str.startswith("spread_shift:"):
                sp_sh[c_str.split(":", 1)[1]] = arr
            elif c_str.startswith("spot_shock:"):
                st_sh[c_str.split(":", 1)[1]] = arr
            elif c_str.startswith("vol_shift:"):
                vl_sh[c_str.split(":", 1)[1]] = arr

        return cls(
            names=names,
            rate_shift=cols_dict.get("rate_shift") if "rate_shift" in cols_dict else zeros(),
            curve_shifts=c_sh,
            spread_shift=cols_dict.get("spread_shift") if "spread_shift" in cols_dict else zeros(),
            spread_shifts=sp_sh,
            equity_shock=cols_dict.get("equity_shock") if "equity_shock" in cols_dict else zeros(),
            fx_shock=cols_dict.get("fx_shock") if "fx_shock" in cols_dict else zeros(),
            spot_shocks=st_sh,
            vol_shift=cols_dict.get("vol_shift") if "vol_shift" in cols_dict else zeros(),
            vol_rel_shift=cols_dict.get("vol_rel_shift") if "vol_rel_shift" in cols_dict else zeros(),
            vol_shifts=vl_sh,
            recovery_shift=cols_dict.get("recovery_shift") if "recovery_shift" in cols_dict else zeros(),
            weights=weights,
        )

    @staticmethod
    def _series_to_float(s: pd.Series) -> np.ndarray:
        if np.issubdtype(s.dtype, np.number):
            arr = s.to_numpy(dtype=np.float64, copy=False)
            return np.nan_to_num(arr, copy=False, nan=0.0) if np.isnan(arr).any() else arr
        return np.nan_to_num(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64), copy=False, nan=0.0)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "ScenarioSet":
        """Constrói um `ScenarioSet` diretamente a partir de colunas de fatores sem alocar objetos `MarketShock`."""
        n = len(df)
        name_col = next((c for c in ("scenario", "name", "date") if c in df.columns), None)
        names = df[name_col].astype(str).tolist() if name_col is not None else [f"SCEN_{i}" for i in range(n)]

        cols_dict: Dict[str, np.ndarray] = {}
        scalar_keys = {
            "rate_shift", "spread_shift", "equity_shock", "fx_shock",
            "vol_shift", "vol_rel_shift", "recovery_shift",
        }
        prefix_tuple = ("rate_shift:", "curve_shift:", "spread_shift:", "spot_shock:", "vol_shift:")
        for col in df.columns:
            c_str = str(col)
            if c_str in scalar_keys or c_str.startswith(prefix_tuple):
                cols_dict[c_str] = cls._series_to_float(df[col])

        weights = df["weight"].to_numpy(dtype=np.float64) if "weight" in df.columns else None
        return cls._from_factor_columns(names, cols_dict, n, weights=weights)

    @classmethod
    def from_historical_returns(
        cls,
        df_factors: pd.DataFrame,
        horizon_days: int = 1,
        compute_changes: bool = False,
        factor_kinds: Optional[Dict[str, str]] = None,
        decay_lambda: Optional[float] = None,
    ) -> "ScenarioSet":
        """
        Gera cenários históricos a partir de séries de níveis ou variações de fatores de risco,
        com janela de holding period `horizon_days` e ponderação exponencial EWMA opcional (`decay_lambda`).
        """
        kinds = factor_kinds or {}
        if compute_changes:
            chg_cols: Dict[str, pd.Series] = {}
            for col in df_factors.columns:
                c_str = str(col)
                kind = kinds.get(c_str, "additive")
                if kind == "relative" or c_str.startswith(("equity_shock", "fx_shock", "spot_shock:")):
                    chg_cols[c_str] = df_factors[col].pct_change()
                else:
                    chg_cols[c_str] = df_factors[col].diff()
            work = pd.DataFrame(chg_cols, index=df_factors.index).dropna()
        else:
            work = df_factors

        h = max(1, int(horizon_days))
        meta_cols = {"scenario", "name", "date", "weight"}
        factor_cols = [c for c in work.columns if str(c) not in meta_cols]
        name_col = next((c for c in ("scenario", "name", "date") if c in work.columns), None)

        if h > 1 and factor_cols:
            mat_raw = work[factor_cols].to_numpy(dtype=np.float64)
            valid_rows = ~np.isnan(mat_raw).any(axis=1)
            if len(mat_raw) < h:
                mat_out = np.empty((0, len(factor_cols)), dtype=np.float64)
                names_out: List[str] = []
            else:
                win = np.lib.stride_tricks.sliding_window_view(mat_raw, h, axis=0)
                n_out, n_f, _ = win.shape
                row_valid = np.lib.stride_tricks.sliding_window_view(valid_rows, h, axis=0).all(axis=1)
                mat_out = np.empty((n_out, n_f), dtype=np.float64)
                rel_mask = np.fromiter(
                    (
                        kinds.get(str(c)) == "relative"
                        or str(c).startswith(("equity_shock", "fx_shock", "spot_shock:", "vol_rel_shift"))
                        for c in factor_cols
                    ),
                    dtype=bool,
                    count=n_f,
                )
                if np.any(~rel_mask):
                    mat_out[:, ~rel_mask] = np.sum(win[:, ~rel_mask, :], axis=2)
                if np.any(rel_mask):
                    mat_out[:, rel_mask] = np.prod(1.0 + win[:, rel_mask, :], axis=2) - 1.0
                if not np.all(row_valid):
                    mat_out = mat_out[row_valid]
                idx_slice = work.index[h - 1 :]
                if not np.all(row_valid):
                    idx_slice = idx_slice[row_valid]
                names_out = (
                    work[name_col].iloc[h - 1 :].loc[idx_slice].astype(str).tolist()
                    if name_col is not None
                    else [str(i_v) for i_v in idx_slice]
                )
            n_fin = len(mat_out)
            cols_dict = {str(c): np.ascontiguousarray(mat_out[:, j], dtype=np.float64) for j, c in enumerate(factor_cols)}
        else:
            if name_col is not None:
                names_out = work[name_col].astype(str).tolist()
            elif "scenario" in work.columns:
                names_out = work["scenario"].astype(str).tolist()
            else:
                names_out = [str(idx) for idx in work.index]
            n_fin = len(work)
            cols_dict = {str(c): cls._series_to_float(work[c]) for c in factor_cols}

        weights = work["weight"].to_numpy(dtype=np.float64) if ("weight" in work.columns and h == 1) else None
        if decay_lambda is not None and n_fin > 0:
            lam = float(decay_lambda)
            exps = np.arange(n_fin - 1, -1, -1, dtype=np.float64)
            w_raw = (1.0 - lam) * (lam ** exps)
            weights = w_raw / np.sum(w_raw)

        return cls._from_factor_columns(names_out, cols_dict, n_fin, weights=weights)

    @classmethod
    def from_parametric_mc(
        cls,
        factor_names: Sequence[str],
        cov_matrix: np.ndarray,
        n_scenarios: int = 1000,
        mean: Optional[Sequence[float]] = None,
        seed: Union[int, np.random.SeedSequence] = 42,
        t_df: Optional[float] = None,
        denoise: bool = False,
        q: Optional[float] = None,
        denoise_method: str = "constant_residual",
        denoise_alpha: float = 0.0,
        denoise_b_width: float = 0.01,
        n_jobs: int = 1,
        mp_batches: int = 1,
        block_size: int = 1024,
    ) -> "ScenarioSet":
        """
        Gera cenários Monte Carlo correlacionados (Normal multivariada ou t de Student)
        com suporte opcional a filtragem espectral Marchenko-Pastur (`denoise=True`, `q=T/N`)
        e reprodutibilidade estocástica invariante ao paralelismo via `SeedSequence`.
        """
        n_scen = int(n_scenarios)
        k = len(factor_names)
        cov = np.asarray(cov_matrix, dtype=np.float64)
        if cov.shape != (k, k):
            raise ValueError("cov_matrix deve possuir dimensão (n_factors, n_factors).")
        mu = np.zeros(k, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)

        if n_scen <= 0:
            return cls._from_factor_columns([], {str(fn): np.empty(0, dtype=np.float64) for fn in factor_names}, 0)

        if denoise:
            if q is None:
                raise ValueError("Informe `q = T / N` (> 1.0) ao ativar `denoise=True`.")
            cov = denoise_covariance(
                cov,
                q=float(q),
                b_width=denoise_b_width,
                method=denoise_method,
                alpha=denoise_alpha,
            )

        cov_sym = 0.5 * (cov + cov.T)
        eig_vals, eig_vecs = np.linalg.eigh(cov_sym)
        factor_mat = np.ascontiguousarray(
            eig_vecs * np.sqrt(np.maximum(0.0, eig_vals))[None, :],
            dtype=np.float64,
        )

        b_sz = max(1, int(block_size))
        block_sizes: List[int] = []
        rem = n_scen
        while rem > 0:
            take = min(b_sz, rem)
            block_sizes.append(take)
            rem -= take
        child_seeds = spawn_seed_sequences(seed, len(block_sizes))
        block_specs = list(zip(block_sizes, child_seeds))

        workers = resolve_num_threads(n_jobs)
        if workers > 1 and len(block_specs) >= 2:
            parts = lin_parts(len(block_specs), workers * max(1, int(mp_batches)))
            jobs = [
                {
                    "func": _mc_draw_blocks_worker,
                    "block_specs": block_specs[int(parts[i - 1]) : int(parts[i])],
                    "factor_mat": factor_mat,
                    "t_df": t_df,
                }
                for i in range(1, len(parts))
                if parts[i] > parts[i - 1]
            ]
            chunks = process_jobs(jobs, task="mc_scenarios", num_threads=workers, backend="thread")
            draws = np.concatenate(chunks, axis=0)
        else:
            draws = _mc_draw_blocks_worker(block_specs, factor_mat, t_df)

        draws = draws + mu[None, :]
        names = [f"MC_{i}" for i in range(n_scen)]
        cols_dict = {str(fn): np.ascontiguousarray(draws[:, j], dtype=np.float64) for j, fn in enumerate(factor_names)}
        return cls._from_factor_columns(names, cols_dict, n_scen)


def _weighted_quantile_and_cvar(
    losses: np.ndarray,
    weights: Optional[np.ndarray],
    alpha: float,
) -> Tuple[float, float, np.ndarray]:
    """Calcula VaR, CVaR e máscara dos cenários de cauda sobre o vetor de perdas."""
    n = len(losses)
    if n == 0:
        return 0.0, 0.0, np.zeros(0, dtype=bool)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    order = np.argsort(losses)
    l_ord = losses[order]
    w_ord = w[order]
    cum_w = np.cumsum(w_ord)
    q_idx = min(n - 1, int(np.searchsorted(cum_w, float(alpha), side="left")))
    var_val = float(l_ord[q_idx])

    tail_prob = 1.0 - float(alpha)
    if tail_prob <= 1e-12:
        mask = np.zeros(n, dtype=bool)
        mask[order[-1]] = True
        return var_val, float(l_ord[-1]), np.where(mask, 1.0, 0.0)

    # Pesos fracionários de cauda preservam decomposição aditiva exata no CVaR ponderado
    tail_weights = np.zeros(n, dtype=np.float64)
    if q_idx < n:
        cum_prev = float(cum_w[q_idx - 1]) if q_idx > 0 else 0.0
        above_in_q = max(0.0, float(cum_w[q_idx]) - float(alpha))
        tail_weights[order[q_idx]] = min(float(w_ord[q_idx]), above_in_q)
        if q_idx + 1 < n:
            tail_weights[order[q_idx + 1 :]] = w_ord[q_idx + 1 :]
    tail_sum = float(np.sum(tail_weights))
    if tail_sum <= 1e-15:
        tail_weights[order[-1]] = 1.0
    else:
        tail_weights /= tail_sum
    cvar_val = float(np.dot(tail_weights, losses))
    return var_val, cvar_val, tail_weights


def compute_var_metrics(
    pnl_matrix: np.ndarray,
    base_pv: float,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    weights: Optional[np.ndarray] = None,
    scenario_names: Optional[Sequence[str]] = None,
    tickers: Optional[Sequence[str]] = None,
    classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Calcula métricas completas de risco de cauda (VaR, CVaR/ES e decomposição por ativo)
    a partir da matriz de PnL por cenário e posição obtida via full repricing.
    """
    pnl_mat = np.asarray(pnl_matrix, dtype=np.float64)
    pnl_tot = np.sum(pnl_mat, axis=1)
    losses_tot = -pnl_tot
    n_scen, n_pos = pnl_mat.shape

    var_dict: Dict[float, float] = {}
    cvar_dict: Dict[float, float] = {}
    comp_dict: Dict[float, pd.DataFrame] = {}

    t_list = list(tickers) if tickers is not None else [f"ASSET_{j}" for j in range(n_pos)]
    c_list = list(classes) if classes is not None else ["Asset"] * n_pos
    s_names = list(scenario_names) if scenario_names is not None else [f"SCEN_{i}" for i in range(n_scen)]

    if n_scen == 0:
        for alpha in confidence_levels:
            a_f = float(alpha)
            var_dict[a_f] = 0.0
            cvar_dict[a_f] = 0.0
            comp_dict[a_f] = pd.DataFrame({
                "ticker": t_list,
                "classe": c_list,
                "cvar_contribution": np.zeros(n_pos, dtype=np.float64),
                "pct_contribution": np.zeros(n_pos, dtype=np.float64),
            })
        worst_order = np.empty(0, dtype=np.intp)
    else:
        w = np.full(n_scen, 1.0 / n_scen, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        order = np.argsort(losses_tot)
        l_ord = losses_tot[order]
        w_ord = w[order]
        cum_w = np.cumsum(w_ord)

        for alpha in confidence_levels:
            a_f = float(alpha)
            q_idx = min(n_scen - 1, int(np.searchsorted(cum_w, a_f, side="left")))
            var_v = float(l_ord[q_idx])
            if 1.0 - a_f <= 1e-12:
                cvar_v = float(l_ord[-1])
                if n_pos > 0:
                    comp_cvar = -np.asarray(pnl_mat[order[-1]], dtype=np.float64).copy()
                else:
                    comp_cvar = np.empty(0, dtype=np.float64)
            else:
                tail_idx = order[q_idx:]
                tail_w_sub = np.empty(len(tail_idx), dtype=np.float64)
                above_in_q = max(0.0, float(cum_w[q_idx]) - a_f)
                tail_w_sub[0] = min(float(w_ord[q_idx]), above_in_q)
                if len(tail_idx) > 1:
                    tail_w_sub[1:] = w_ord[q_idx + 1 :]
                tail_sum = float(np.sum(tail_w_sub))
                if tail_sum <= 1e-15:
                    tail_w_sub.fill(0.0)
                    tail_w_sub[-1] = 1.0
                else:
                    tail_w_sub /= tail_sum
                cvar_v = float(np.dot(tail_w_sub, l_ord[q_idx:]))
                comp_cvar = -(tail_w_sub @ pnl_mat[tail_idx]) if n_pos > 0 else np.empty(0, dtype=np.float64)

            var_dict[a_f] = var_v
            cvar_dict[a_f] = cvar_v
            comp_dict[a_f] = pd.DataFrame({
                "ticker": t_list,
                "classe": c_list,
                "cvar_contribution": comp_cvar,
                "pct_contribution": (comp_cvar / cvar_v) if abs(cvar_v) > 1e-12 else np.zeros(n_pos, dtype=np.float64),
            })

        k_top = min(10, n_scen)
        if k_top < n_scen:
            cand = np.argpartition(pnl_tot, k_top - 1)[:k_top]
            worst_order = cand[np.argsort(pnl_tot[cand], kind="stable")]
        else:
            worst_order = np.argsort(pnl_tot, kind="stable")

    worst_df = pd.DataFrame({
        "scenario": [s_names[i] for i in worst_order],
        "portfolio_pv": base_pv + pnl_tot[worst_order],
        "pnl": pnl_tot[worst_order],
        "loss": -pnl_tot[worst_order],
    })

    return {
        "base_pv": float(base_pv),
        "confidence_levels": [float(a) for a in confidence_levels],
        "var": var_dict,
        "cvar": cvar_dict,
        "expected_shortfall": cvar_dict,
        "component_cvar": comp_dict,
        "pnl_distribution": pnl_tot,
        "pnl_matrix": pnl_mat,
        "scenario_totals": base_pv + pnl_tot,
        "worst_scenarios": worst_df,
    }
