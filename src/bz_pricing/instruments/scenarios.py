from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.curves import Curve

CurveShockSpec = Union[float, Curve, Tuple[Sequence[float], Sequence[float]]]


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
        parsed = [sh if isinstance(sh, MarketShock) else MarketShock.from_dict(sh) for sh in shocks]
        n = len(parsed)
        has_non_scalar_curve = any(
            isinstance(val, (Curve, tuple, list, np.ndarray))
            for sh in parsed
            if sh.curve_shifts
            for val in sh.curve_shifts.values()
        )
        names = [sh.name or f"SCEN_{i}" for i, sh in enumerate(parsed)]
        rate_arr = np.array([sh.rate_shift for sh in parsed], dtype=np.float64)
        spread_arr = np.array([sh.spread_shift for sh in parsed], dtype=np.float64)
        eq_arr = np.array([sh.equity_shock for sh in parsed], dtype=np.float64)
        fx_arr = np.array([sh.fx_shock for sh in parsed], dtype=np.float64)
        vol_arr = np.array([sh.vol_shift for sh in parsed], dtype=np.float64)
        vrel_arr = np.array([sh.vol_rel_shift for sh in parsed], dtype=np.float64)
        rec_arr = np.array([sh.recovery_shift for sh in parsed], dtype=np.float64)

        def _collect_map(attr: str, allow_curve_only: bool = False) -> Dict[str, np.ndarray]:
            keys = sorted({k for sh in parsed if getattr(sh, attr) for k in getattr(sh, attr).keys()})
            out: Dict[str, np.ndarray] = {}
            for k in keys:
                arr = np.zeros(n, dtype=np.float64)
                if allow_curve_only:
                    for i, sh in enumerate(parsed):
                        m = getattr(sh, attr)
                        if m and k in m and isinstance(m[k], (int, float)):
                            arr[i] = float(m[k])
                else:
                    for i, sh in enumerate(parsed):
                        m = getattr(sh, attr)
                        if m and k in m:
                            arr[i] = float(m[k])
                out[k] = arr
            return out

        return cls(
            names=names,
            rate_shift=rate_arr,
            curve_shifts={} if has_non_scalar_curve else _collect_map("curve_shifts", allow_curve_only=True),
            spread_shift=spread_arr,
            spread_shifts=_collect_map("spread_shifts"),
            equity_shock=eq_arr,
            fx_shock=fx_arr,
            spot_shocks=_collect_map("spot_shocks"),
            vol_shift=vol_arr,
            vol_rel_shift=vrel_arr,
            vol_shifts=_collect_map("vol_shifts"),
            recovery_shift=rec_arr,
            weights=weights,
            raw_shocks=parsed if has_non_scalar_curve else None,
        )

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "ScenarioSet":
        """Constrói um `ScenarioSet` diretamente a partir de colunas de fatores sem alocar objetos `MarketShock`."""
        n = len(df)
        name_col = next((c for c in ("scenario", "name", "date") if c in df.columns), None)
        names = df[name_col].astype(str).tolist() if name_col is not None else [f"SCEN_{i}" for i in range(n)]

        def _col_or_zero(col_name: str) -> np.ndarray:
            if col_name in df.columns:
                return pd.to_numeric(df[col_name], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            return np.zeros(n, dtype=np.float64)

        c_sh, sp_sh, st_sh, vl_sh = {}, {}, {}, {}
        for col in df.columns:
            c_str = str(col)
            if c_str.startswith(("rate_shift:", "curve_shift:")):
                key = c_str.split(":", 1)[1]
                c_sh[key] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            elif c_str.startswith("spread_shift:"):
                key = c_str.split(":", 1)[1]
                sp_sh[key] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            elif c_str.startswith("spot_shock:"):
                key = c_str.split(":", 1)[1]
                st_sh[key] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            elif c_str.startswith("vol_shift:"):
                key = c_str.split(":", 1)[1]
                vl_sh[key] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        weights = df["weight"].to_numpy(dtype=np.float64) if "weight" in df.columns else None
        return cls(
            names=names,
            rate_shift=_col_or_zero("rate_shift"),
            curve_shifts=c_sh,
            spread_shift=_col_or_zero("spread_shift"),
            spread_shifts=sp_sh,
            equity_shock=_col_or_zero("equity_shock"),
            fx_shock=_col_or_zero("fx_shock"),
            spot_shocks=st_sh,
            vol_shift=_col_or_zero("vol_shift"),
            vol_rel_shift=_col_or_zero("vol_rel_shift"),
            vol_shifts=vl_sh,
            recovery_shift=_col_or_zero("recovery_shift"),
            weights=weights,
        )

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
        work = df_factors.copy()
        if compute_changes:
            kinds = factor_kinds or {}
            chg_cols: Dict[str, pd.Series] = {}
            for col in work.columns:
                c_str = str(col)
                kind = kinds.get(c_str, "additive")
                if kind == "relative" or c_str.startswith(("equity_shock", "fx_shock", "spot_shock:")):
                    chg_cols[c_str] = work[col].pct_change()
                else:
                    chg_cols[c_str] = work[col].diff()
            work = pd.DataFrame(chg_cols, index=work.index).dropna()

        h = max(1, int(horizon_days))
        if h > 1:
            rolled: Dict[str, pd.Series] = {}
            for col in work.columns:
                c_str = str(col)
                is_rel = (factor_kinds or {}).get(c_str) == "relative" or c_str.startswith(("equity_shock", "fx_shock", "spot_shock:", "vol_rel_shift"))
                if is_rel:
                    rolled[c_str] = (1.0 + work[col]).rolling(h).apply(np.prod, raw=True) - 1.0
                else:
                    rolled[c_str] = work[col].rolling(h).sum()
            work = pd.DataFrame(rolled, index=work.index).dropna()

        work = work.copy()
        if "scenario" not in work.columns:
            work["scenario"] = [str(idx) for idx in work.index]
        if decay_lambda is not None and len(work) > 0:
            lam = float(decay_lambda)
            exps = np.arange(len(work) - 1, -1, -1, dtype=np.float64)
            w_raw = (1.0 - lam) * (lam ** exps)
            work["weight"] = w_raw / np.sum(w_raw)
        return cls.from_dataframe(work)

    @classmethod
    def from_parametric_mc(
        cls,
        factor_names: Sequence[str],
        cov_matrix: np.ndarray,
        n_scenarios: int = 1000,
        mean: Optional[Sequence[float]] = None,
        seed: int = 42,
        t_df: Optional[float] = None,
    ) -> "ScenarioSet":
        """Gera cenários Monte Carlo correlacionados (Normal multivariada ou t de Student)."""
        rng = np.random.default_rng(int(seed))
        k = len(factor_names)
        cov = np.asarray(cov_matrix, dtype=np.float64)
        if cov.shape != (k, k):
            raise ValueError("cov_matrix deve possuir dimensão (n_factors, n_factors).")
        mu = np.zeros(k, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        draws = rng.multivariate_normal(np.zeros(k, dtype=np.float64), cov, size=int(n_scenarios))
        if t_df is not None and float(t_df) > 2.0:
            df_t = float(t_df)
            chi = rng.chisquare(df_t, size=int(n_scenarios))
            scale = np.sqrt((df_t - 2.0) / chi)[:, None]
            draws = draws * scale
        draws = draws + mu[None, :]
        df_mc = pd.DataFrame(draws, columns=list(factor_names))
        df_mc["scenario"] = [f"MC_{i}" for i in range(int(n_scenarios))]
        return cls.from_dataframe(df_mc)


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
    pnl_tot = np.sum(pnl_matrix, axis=1)
    losses_tot = -pnl_tot
    losses_pos = -pnl_matrix
    n_scen, n_pos = pnl_matrix.shape

    var_dict: Dict[float, float] = {}
    cvar_dict: Dict[float, float] = {}
    comp_dict: Dict[float, pd.DataFrame] = {}

    t_list = list(tickers) if tickers is not None else [f"ASSET_{j}" for j in range(n_pos)]
    c_list = list(classes) if classes is not None else ["Asset"] * n_pos
    s_names = list(scenario_names) if scenario_names is not None else [f"SCEN_{i}" for i in range(n_scen)]

    for alpha in confidence_levels:
        a_f = float(alpha)
        var_v, cvar_v, tail_w = _weighted_quantile_and_cvar(losses_tot, weights, a_f)
        var_dict[a_f] = var_v
        cvar_dict[a_f] = cvar_v
        comp_cvar = tail_w @ losses_pos if n_pos > 0 else np.empty(0, dtype=np.float64)
        comp_dict[a_f] = pd.DataFrame({
            "ticker": t_list,
            "classe": c_list,
            "cvar_contribution": comp_cvar,
            "pct_contribution": (comp_cvar / cvar_v) if abs(cvar_v) > 1e-12 else np.zeros(n_pos, dtype=np.float64),
        })

    worst_order = np.argsort(pnl_tot)[: min(10, n_scen)]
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
        "pnl_matrix": pnl_matrix,
        "scenario_totals": base_pv + pnl_tot,
        "worst_scenarios": worst_df,
    }
