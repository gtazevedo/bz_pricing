import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from bz_pricing.core.options_core import (
    black76_price_greeks as _cy_black76,
    implied_vol_bachelier as _cy_iv_bachelier,
    implied_vol_black76 as _cy_iv_black76,
    bachelier_price_greeks as _cy_bachelier,
)
from bz_pricing.volatility._vol_utils import _normalize_vol_type, monotone_cubic_interp


def _gatheral_g(k: np.ndarray, w: np.ndarray, wp: np.ndarray, wpp: np.ndarray) -> np.ndarray:
    """Avalia a função densidade de borboleta de Gatheral g(k) na variância total."""
    w_safe = np.maximum(1e-14, w)
    t1 = 1.0 - (k * wp) / (2.0 * w_safe)
    t2 = 0.25 * (wp * wp) * (1.0 / w_safe + 0.25)
    return t1 * t1 - t2 + 0.5 * wpp


def _slice_vol_raw(
    sl: Any,
    k_arr: np.ndarray,
    forward: float,
    r_cont: float = 0.0,
) -> np.ndarray:
    """Avalia volatilidade implícita de uma fatia arbitrária dada log-moneyness `k = ln(K/F)`."""
    cls_name = type(sl).__name__
    if cls_name == "SVISlice":
        return np.asarray(sl.implied_vol(k_arr), dtype=np.float64)
    strikes = float(forward) * np.exp(k_arr)
    if cls_name in ("LognormalMixtureSlice",):
        return np.asarray(sl.implied_vol(strikes, r_cont=r_cont), dtype=np.float64)
    if cls_name == "ChimeraSlice":
        return np.asarray(sl.implied_vol(strikes, r_cont=r_cont), dtype=np.float64)
    return np.asarray(sl.implied_vol(strikes), dtype=np.float64)


def _slice_total_var(
    sl: Any,
    k_arr: np.ndarray,
    forward: float,
    T: float,
    r_cont: float = 0.0,
) -> np.ndarray:
    """Avalia variância total `w(k) = sigma(k)^2 * T` para qualquer fatia suportada."""
    if type(sl).__name__ in ("SVISlice", "ChimeraSlice") and hasattr(sl, "total_variance"):
        return np.asarray(sl.total_variance(k_arr), dtype=np.float64)
    vols = _slice_vol_raw(sl, k_arr, forward, r_cont=r_cont)
    return (vols * vols) * max(1e-8, float(T))


def _slice_local_jets(
    sl: Any,
    k0: float,
    forward: float,
    T: float,
    r_cont: float = 0.0,
    eps: float = 1e-3,
) -> Tuple[float, float, float]:
    """Extrai `(w(k0), w'(k0), w''(k0))` no ponto de emenda `k0`."""
    grid = np.array([k0 - 2.0 * eps, k0 - eps, k0, k0 + eps, k0 + 2.0 * eps], dtype=np.float64)
    w = _slice_total_var(sl, grid, forward, T, r_cont=r_cont)
    w0 = float(w[2])
    # Diferenças finitas centrais de 4ª ordem em grade uniforme
    wp = float((w[0] - 8.0 * w[1] + 8.0 * w[3] - w[4]) / (12.0 * eps))
    wpp = float((-w[0] + 16.0 * w[1] - 30.0 * w[2] + 16.0 * w[3] - w[4]) / (12.0 * eps * eps))
    return w0, wp, wpp


class ExpQuadraticWing:
    """
    Cauda analítica com continuidade exata C^2 sobre a variância total:
        w(x) = w_0 + s_inf * x + (a_1 * x + a_2 * x^2) * exp(-lam * x),  x >= 0
    onde x = k - k_anchor (asa direita) ou x = k_anchor - k (asa esquerda),
    a_1 = s_0 - s_inf, a_2 = 0.5 * c_0 + lam * a_1 e 0 <= s_inf < 2 (limite de Lee).
    """

    def __init__(
        self,
        k_anchor: float,
        w0: float,
        s0: float,
        c0: float,
        T: float,
        side: str = "right",
        s_inf: Optional[float] = None,
        lam: Optional[float] = None,
        vol_type: str = "lognormal",
    ):
        side_low = str(side).strip().lower()
        if side_low not in ("left", "right"):
            raise ValueError("side deve ser 'left' ou 'right'.")
        self.side = side_low
        self._sign = 1.0 if side_low == "right" else -1.0
        self.k_anchor = float(k_anchor)
        self.w0 = max(1e-14, float(w0))
        self.s0 = float(s0)
        self.c0 = float(c0)
        self.T = max(1e-8, float(T))
        self.vol_type = _normalize_vol_type(vol_type)

        max_lee = 1.98 if self.vol_type == "lognormal" else max(10.0, abs(self.s0) + 1.0)
        if s_inf is None:
            s_inf_base = min(max_lee, max(0.0, self.s0))
        else:
            s_inf_base = float(s_inf)
            if self.vol_type == "lognormal":
                s_inf_base = min(1.989999, max(0.0, s_inf_base))
            else:
                s_inf_base = max(0.0, s_inf_base)

        if lam is not None:
            self.lam = max(1e-4, float(lam))
            self.s_inf = s_inf_base
        else:
            self.s_inf, self.lam = self._auto_tune_params(s_inf_base, max_lee)

        self.a1 = self.s0 - self.s_inf
        self.a2 = 0.5 * self.c0 + self.lam * self.a1

    def _eval_x_derivatives(
        self, x: np.ndarray, s_inf: float, lam: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a1 = self.s0 - s_inf
        a2 = 0.5 * self.c0 + lam * a1
        e = np.exp(-lam * x)
        w = self.w0 + s_inf * x + (a1 * x + a2 * x * x) * e
        wpx = s_inf + (a1 + (2.0 * a2 - lam * a1) * x - lam * a2 * x * x) * e
        wppx = ((2.0 * a2 - 2.0 * lam * a1) + (lam * lam * a1 - 4.0 * lam * a2) * x + (lam * lam * a2) * x * x) * e
        return w, self._sign * wpx, wppx

    def _auto_tune_params(self, s_inf_base: float, max_lee: float) -> Tuple[float, float]:
        x_grid = np.concatenate([np.linspace(0.0, 1.5, 41), np.linspace(1.75, 6.0, 20)])
        k_grid = self.k_anchor + self._sign * x_grid
        s_candidates = [s_inf_base]
        if s_inf is None if False else True:
            for extra in (max(s_inf_base, min(max_lee, abs(self.s0) * 0.5)), 0.5, 1.0, 1.5, min(max_lee, 1.90)):
                if extra <= max_lee and all(abs(extra - prev) > 1e-6 for prev in s_candidates):
                    s_candidates.append(extra)
        lam_grid = (0.35, 0.6, 1.0, 1.5, 2.2, 3.2, 4.8, 7.0, 10.0, 14.0)

        best_pair = (s_inf_base, 2.0)
        best_score = -1e18
        for s_try in s_candidates:
            for lam_try in lam_grid:
                w_g, wp_k, wpp_k = self._eval_x_derivatives(x_grid, s_try, lam_try)
                min_w = float(np.min(w_g))
                if min_w <= 1e-12:
                    continue
                if self.vol_type == "lognormal":
                    g_vals = _gatheral_g(k_grid, w_g, wp_k, wpp_k)
                    min_g = float(np.min(g_vals))
                else:
                    min_g = 1.0
                if min_g >= 0.0:
                    return float(s_try), float(lam_try)
                score = min_g - 0.01 * abs(s_try - s_inf_base) - 0.001 * lam_try
                if score > best_score:
                    best_score = score
                    best_pair = (float(s_try), float(lam_try))
        return best_pair

    def total_variance(self, k: Union[float, Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        scalar = np.isscalar(k)
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        x = np.maximum(0.0, self._sign * (k_arr - self.k_anchor))
        w = self.w0 + self.s_inf * x + (self.a1 * x + self.a2 * x * x) * np.exp(-self.lam * x)
        w = np.maximum(1e-16, w)
        return float(w[0]) if scalar else w

    def derivatives(self, k: Union[float, Sequence[float], np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        x = np.maximum(0.0, self._sign * (k_arr - self.k_anchor))
        return self._eval_x_derivatives(x, self.s_inf, self.lam)

    def implied_vol(self, k: Union[float, Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        scalar = np.isscalar(k)
        w = np.atleast_1d(self.total_variance(k))
        vols = np.sqrt(np.maximum(1e-16, w) / self.T)
        return float(vols[0]) if scalar else vols

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "ExpQuadraticWing",
            "k_anchor": self.k_anchor,
            "w0": self.w0,
            "s0": self.s0,
            "c0": self.c0,
            "T": self.T,
            "side": self.side,
            "s_inf": self.s_inf,
            "lam": self.lam,
            "vol_type": self.vol_type,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpQuadraticWing":
        return cls(
            k_anchor=float(data["k_anchor"]),
            w0=float(data["w0"]),
            s0=float(data["s0"]),
            c0=float(data["c0"]),
            T=float(data["T"]),
            side=str(data.get("side", "right")),
            s_inf=float(data["s_inf"]) if data.get("s_inf") is not None else None,
            lam=float(data["lam"]) if data.get("lam") is not None else None,
            vol_type=str(data.get("vol_type", "lognormal")),
        )


def _build_linear_wing_params(w0: float, s0: float, max_slope: float = 1.98, vol_type: str = "lognormal") -> float:
    if vol_type == "normal":
        return max(0.0, float(s0))
    return min(float(max_slope), max(0.0, float(s0)))


class ChimeraSlice:
    """
    Fatia quimera combinando um modelo paramétrico central (SVI, SABR, Shifted-SABR ou
    LognormalMixtureSlice) com caudas configuráveis (`none`, `linear_var`, `exp_quadratic`)
    e âncoras exatas em múltiplos pontos (incluindo ATM).
    """

    def __init__(
        self,
        body: Any,
        forward: float,
        T: float,
        k_left: Optional[float] = None,
        k_right: Optional[float] = None,
        wing_left: str = "exp_quadratic",
        wing_right: str = "exp_quadratic",
        left_wing_obj: Optional[ExpQuadraticWing] = None,
        right_wing_obj: Optional[ExpQuadraticWing] = None,
        anchors: Optional[Sequence[Tuple[float, float]]] = None,
        anchor_in_log_moneyness: bool = True,
        anchor_bandwidth: float = 0.06,
        vol_type: str = "lognormal",
        r_cont: float = 0.0,
        s_inf_left: Optional[float] = None,
        s_inf_right: Optional[float] = None,
    ):
        self.body = body
        self.F = float(forward)
        self.T = max(1e-8, float(T))
        self.r_cont = float(r_cont)
        self.vol_type = _normalize_vol_type(getattr(body, "vol_type", vol_type))
        self.wing_left_mode = str(wing_left).strip().lower()
        self.wing_right_mode = str(wing_right).strip().lower()
        for wm in (self.wing_left_mode, self.wing_right_mode):
            if wm not in ("none", "linear_var", "exp_quadratic"):
                raise ValueError(f"wing mode inválido '{wm}'; use 'none', 'linear_var' ou 'exp_quadratic'.")

        # Define pontos de corte se wings habilitadas
        self.k_left = float(k_left) if k_left is not None else (-0.25 if self.wing_left_mode != "none" else -1e9)
        self.k_right = float(k_right) if k_right is not None else (0.25 if self.wing_right_mode != "none" else 1e9)

        self.left_wing: Optional[ExpQuadraticWing] = left_wing_obj
        self.right_wing: Optional[ExpQuadraticWing] = right_wing_obj
        self._left_lin: Optional[Tuple[float, float]] = None
        self._right_lin: Optional[Tuple[float, float]] = None

        if self.wing_left_mode == "exp_quadratic" and self.left_wing is None:
            w0_l, wp_l, wpp_l = _slice_local_jets(self.body, self.k_left, self.F, self.T, r_cont=self.r_cont)
            self.left_wing = ExpQuadraticWing(
                k_anchor=self.k_left,
                w0=w0_l,
                s0=-wp_l,
                c0=wpp_l,
                T=self.T,
                side="left",
                s_inf=s_inf_left,
                vol_type=self.vol_type,
            )
        elif self.wing_left_mode == "linear_var":
            w0_l, wp_l, _ = _slice_local_jets(self.body, self.k_left, self.F, self.T, r_cont=self.r_cont)
            self._left_lin = (max(1e-16, w0_l), _build_linear_wing_params(w0_l, -wp_l, vol_type=self.vol_type))

        if self.wing_right_mode == "exp_quadratic" and self.right_wing is None:
            w0_r, wp_r, wpp_r = _slice_local_jets(self.body, self.k_right, self.F, self.T, r_cont=self.r_cont)
            self.right_wing = ExpQuadraticWing(
                k_anchor=self.k_right,
                w0=w0_r,
                s0=wp_r,
                c0=wpp_r,
                T=self.T,
                side="right",
                s_inf=s_inf_right,
                vol_type=self.vol_type,
            )
        elif self.wing_right_mode == "linear_var":
            w0_r, wp_r, _ = _slice_local_jets(self.body, self.k_right, self.F, self.T, r_cont=self.r_cont)
            self._right_lin = (max(1e-16, w0_r), _build_linear_wing_params(w0_r, wp_r, vol_type=self.vol_type))

        # Calibração exata de âncoras via sistema RBF suave em variância total
        self.anchor_bandwidth = max(1e-4, float(anchor_bandwidth))
        self._raw_anchors: List[Tuple[float, float]] = []
        self._anchor_ks = np.empty(0, dtype=np.float64)
        self._anchor_weights = np.empty(0, dtype=np.float64)
        if anchors:
            pts: List[Tuple[float, float]] = []
            for pt_x, pt_vol in anchors:
                k_a = float(pt_x) if anchor_in_log_moneyness else math.log(max(1e-12, float(pt_x)) / self.F)
                pts.append((k_a, float(pt_vol)))
            # Deduplica nós idênticos preservando a última âncora
            dedup: Dict[float, float] = {}
            for k_a, v_a in pts:
                dedup[round(k_a, 10)] = v_a
            sorted_ks = sorted(dedup.keys())
            self._raw_anchors = [(float(k_a), float(dedup[k_a])) for k_a in sorted_ks]
            self._anchor_ks = np.array([p[0] for p in self._raw_anchors], dtype=np.float64)
            target_ws = np.array([(p[1] ** 2) * self.T for p in self._raw_anchors], dtype=np.float64)
            base_ws = self._base_total_variance_vec(self._anchor_ks)
            delta_w = target_ws - base_ws
            m = len(self._anchor_ks)
            diff_mat = (self._anchor_ks[:, None] - self._anchor_ks[None, :]) / self.anchor_bandwidth
            k_mat = np.exp(-0.5 * diff_mat * diff_mat)
            k_mat[np.diag_indices(m)] += 1e-13
            self._anchor_weights = np.linalg.solve(k_mat, delta_w)

    def _base_total_variance_vec(self, k_arr: np.ndarray) -> np.ndarray:
        out = np.empty(len(k_arr), dtype=np.float64)
        left_m = (k_arr < self.k_left) if self.wing_left_mode != "none" else np.zeros(len(k_arr), dtype=bool)
        right_m = (k_arr > self.k_right) if self.wing_right_mode != "none" else np.zeros(len(k_arr), dtype=bool)
        mid_m = ~(left_m | right_m)

        if np.any(mid_m):
            out[mid_m] = _slice_total_var(self.body, k_arr[mid_m], self.F, self.T, r_cont=self.r_cont)
        if np.any(left_m):
            if self.wing_left_mode == "exp_quadratic" and self.left_wing is not None:
                out[left_m] = np.asarray(self.left_wing.total_variance(k_arr[left_m]), dtype=np.float64)
            elif self._left_lin is not None:
                w0_l, sl_l = self._left_lin
                out[left_m] = np.maximum(1e-16, w0_l + sl_l * (self.k_left - k_arr[left_m]))
        if np.any(right_m):
            if self.wing_right_mode == "exp_quadratic" and self.right_wing is not None:
                out[right_m] = np.asarray(self.right_wing.total_variance(k_arr[right_m]), dtype=np.float64)
            elif self._right_lin is not None:
                w0_r, sl_r = self._right_lin
                out[right_m] = np.maximum(1e-16, w0_r + sl_r * (k_arr[right_m] - self.k_right))
        return np.maximum(1e-16, out)

    def total_variance(self, k_log: Union[float, Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        scalar = np.isscalar(k_log)
        k_arr = np.atleast_1d(np.asarray(k_log, dtype=np.float64))
        w = self._base_total_variance_vec(k_arr)
        if len(self._anchor_ks) > 0:
            diff = (k_arr[:, None] - self._anchor_ks[None, :]) / self.anchor_bandwidth
            bump = np.exp(-0.5 * diff * diff) @ self._anchor_weights
            w = np.maximum(1e-16, w + bump)
        return float(w[0]) if scalar else w

    def implied_vol(
        self,
        strikes: Union[float, Sequence[float], np.ndarray],
        r_cont: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        scalar = np.isscalar(strikes)
        k_strikes = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
        k_log = np.log(np.maximum(1e-12, k_strikes) / self.F)
        w = np.atleast_1d(self.total_variance(k_log))
        vols = np.sqrt(np.maximum(1e-16, w) / self.T)
        return float(vols[0]) if scalar else vols

    def implied_vol_from_log_moneyness(self, k_log: Union[float, Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        scalar = np.isscalar(k_log)
        w = np.atleast_1d(self.total_variance(k_log))
        vols = np.sqrt(np.maximum(1e-16, w) / self.T)
        return float(vols[0]) if scalar else vols

    @classmethod
    def fit(
        cls,
        strikes: Sequence[float],
        vols_or_prices: Sequence[float],
        forward: float,
        T: float,
        body_model: str = "svi",
        input_is_prices: bool = False,
        option_types: Optional[Sequence[str]] = None,
        r_cont: float = 0.0,
        vol_type: str = "lognormal",
        beta: Optional[float] = None,
        shift: float = 0.0,
        weights: Optional[Sequence[float]] = None,
        wing_mode: str = "exp_quadratic",
        wing_left: Optional[str] = None,
        wing_right: Optional[str] = None,
        k_left: Optional[float] = None,
        k_right: Optional[float] = None,
        anchor_atm: bool = False,
        atm_vol: Optional[float] = None,
        anchors: Optional[Sequence[Tuple[float, float]]] = None,
        anchor_in_log_moneyness: bool = False,
        init_params: Optional[Any] = None,
        n_components: int = 4,
    ) -> "ChimeraSlice":
        """Calibra fatia Chimera selecionando o modelo central e aplicando caudas C^2 e âncoras."""
        from bz_pricing.volatility.surface import SABRSlice, SVISlice

        vt = _normalize_vol_type(vol_type)
        fwd = float(forward)
        t_val = max(1e-8, float(T))
        r_c = float(r_cont)
        k_strikes = np.asarray(strikes, dtype=np.float64)
        vals = np.asarray(vols_or_prices, dtype=np.float64)
        is_c = (
            np.array([str(t).lower().startswith("c") for t in option_types], dtype=bool)
            if option_types is not None
            else (k_strikes >= fwd)
        )

        if input_is_prices:
            prices = vals
            df_r = math.exp(-r_c * t_val)
            if vt == "normal":
                vols = np.array(
                    [_cy_iv_bachelier(float(p), fwd, float(k), df_r, t_val, bool(ic)) for p, k, ic in zip(prices, k_strikes, is_c)],
                    dtype=np.float64,
                )
            else:
                vols = np.array(
                    [_cy_iv_black76(float(p), fwd, float(k), r_c, t_val, bool(ic)) for p, k, ic in zip(prices, k_strikes, is_c)],
                    dtype=np.float64,
                )
        else:
            vols = vals
            df_r = math.exp(-r_c * t_val)
            if vt == "normal":
                prices = np.array(
                    [_cy_bachelier(fwd, float(k), df_r, t_val, float(v), bool(ic))[0] for k, v, ic in zip(k_strikes, vols, is_c)],
                    dtype=np.float64,
                )
            else:
                prices = np.array(
                    [_cy_black76(fwd, float(k), r_c, t_val, float(v), bool(ic))[0] for k, v, ic in zip(k_strikes, vols, is_c)],
                    dtype=np.float64,
                )

        k_logs = np.log(np.maximum(1e-12, k_strikes) / fwd)
        mdl = str(body_model).strip().lower()
        body_init = init_params.body if isinstance(init_params, ChimeraSlice) else init_params

        if mdl == "svi":
            body = SVISlice.fit(
                k_logs, vols, t_val, weights=weights, vol_type=vt,
                anchor_atm=anchor_atm, atm_vol=atm_vol, init_params=body_init,
            )
        elif mdl == "sabr":
            body = SABRSlice.fit(
                fwd, k_strikes, vols, t_val, beta=beta, weights=weights, vol_type=vt,
                anchor_atm=anchor_atm, atm_vol=atm_vol, init_params=body_init,
            )
        elif mdl in ("shifted_sabr", "sofr_sabr"):
            from bz_pricing.volatility.sofr_surface import ShiftedSABRSlice

            body = ShiftedSABRSlice.fit(
                fwd, k_strikes, vols, t_val, beta=(0.5 if beta is None else float(beta)),
                shift=float(shift), weights=weights, vol_type=vt,
                anchor_atm=anchor_atm, atm_vol=atm_vol, init_params=body_init,
            )
        elif mdl in ("lnm", "bloomberg_mixture", "lognormal_mixture"):
            from bz_pricing.volatility.bloomberg_surface import LognormalMixtureSlice

            tp_strs = ["CALL" if bool(ic) else "PUT" for ic in is_c]
            body = LognormalMixtureSlice.fit(
                strikes=k_strikes,
                market_prices=prices,
                option_types=tp_strs,
                forward=fwd,
                r_cont=r_c,
                T=t_val,
                n_components=n_components,
                init_params=body_init,
                anchor_atm=anchor_atm,
                atm_vol=atm_vol,
            )
        else:
            raise ValueError(f"body_model inválido: '{body_model}'.")

        anchor_list: List[Tuple[float, float]] = []
        if anchors:
            for ax, av in anchors:
                k_a = float(ax) if anchor_in_log_moneyness else math.log(max(1e-12, float(ax)) / fwd)
                anchor_list.append((k_a, float(av)))
        if (anchor_atm or atm_vol is not None):
            if atm_vol is not None:
                v_atm = float(atm_vol)
            else:
                ord_k = np.argsort(k_strikes)
                ks_u, u_idx = np.unique(k_strikes[ord_k], return_index=True)
                vs_u = vols[ord_k][u_idx]
                if ks_u[0] <= fwd <= ks_u[-1] and len(ks_u) >= 2:
                    v_atm = monotone_cubic_interp(ks_u, vs_u, fwd)
                else:
                    v_atm = float(vs_u[int(np.argmin(np.abs(ks_u - fwd)))])
            anchor_list.append((0.0, float(v_atm)))

        kl_eff = float(k_left) if k_left is not None else float(np.min(k_logs))
        kr_eff = float(k_right) if k_right is not None else float(np.max(k_logs))
        wl = wing_mode if wing_left is None else wing_left
        wr = wing_mode if wing_right is None else wing_right
        return cls(
            body=body,
            forward=fwd,
            T=t_val,
            k_left=kl_eff,
            k_right=kr_eff,
            wing_left=wl,
            wing_right=wr,
            anchors=anchor_list if anchor_list else None,
            anchor_in_log_moneyness=True,
            vol_type=vt,
            r_cont=r_c,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "ChimeraSlice",
            "forward": self.F,
            "T": self.T,
            "k_left": self.k_left,
            "k_right": self.k_right,
            "wing_left": self.wing_left_mode,
            "wing_right": self.wing_right_mode,
            "left_wing": self.left_wing.to_dict() if self.left_wing is not None else None,
            "right_wing": self.right_wing.to_dict() if self.right_wing is not None else None,
            "anchors": [list(p) for p in self._raw_anchors],
            "anchor_bandwidth": self.anchor_bandwidth,
            "vol_type": self.vol_type,
            "r_cont": self.r_cont,
            "body": self.body.to_dict() if hasattr(self.body, "to_dict") else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChimeraSlice":
        from bz_pricing.volatility.surface import SABRSlice, SVISlice

        body_d = data.get("body")
        body = None
        if isinstance(body_d, dict):
            kind = body_d.get("kind", "")
            if kind == "SVISlice":
                body = SVISlice.from_dict(body_d)
            elif kind == "SABRSlice":
                body = SABRSlice.from_dict(body_d)
            elif kind == "ShiftedSABRSlice":
                from bz_pricing.volatility.sofr_surface import ShiftedSABRSlice

                body = ShiftedSABRSlice.from_dict(body_d)
            elif kind == "LognormalMixtureSlice":
                from bz_pricing.volatility.bloomberg_surface import LognormalMixtureSlice

                body = LognormalMixtureSlice.from_dict(body_d)
            elif kind == "ChimeraSlice":
                body = ChimeraSlice.from_dict(body_d)
        lw = ExpQuadraticWing.from_dict(data["left_wing"]) if data.get("left_wing") is not None else None
        rw = ExpQuadraticWing.from_dict(data["right_wing"]) if data.get("right_wing") is not None else None
        anc = [tuple(p) for p in data.get("anchors", [])] or None
        return cls(
            body=body,
            forward=float(data["forward"]),
            T=float(data["T"]),
            k_left=float(data["k_left"]),
            k_right=float(data["k_right"]),
            wing_left=str(data.get("wing_left", "exp_quadratic")),
            wing_right=str(data.get("wing_right", "exp_quadratic")),
            left_wing_obj=lw,
            right_wing_obj=rw,
            anchors=anc,
            anchor_in_log_moneyness=True,
            anchor_bandwidth=float(data.get("anchor_bandwidth", 0.06)),
            vol_type=str(data.get("vol_type", "lognormal")),
            r_cont=float(data.get("r_cont", 0.0)),
        )


class ChimeraSurface:
    """
    Superfície de volatilidade heterogênea composta por fatias arbitrárias por vencimento
    (SVI, SABR, Shifted-SABR, LNM ou ChimeraSlice), com interpolação temporal em variância
    total ou Hermite cúbica monótona, auditoria/reparo de arbitragem e densidade B-L.
    """

    def __init__(
        self,
        slices_by_du: Dict[int, Any],
        time_interp: str = "total_variance",
        slice_forwards: Optional[Dict[int, float]] = None,
        day_count_basis: float = 252.0,
        vol_type: Optional[str] = None,
    ):
        self.slices: Dict[int, Any] = {int(k): v for k, v in slices_by_du.items()}
        self.dus = sorted(self.slices.keys())
        self.time_interp = str(time_interp).strip().lower()
        self.day_count_basis = float(day_count_basis)
        if slice_forwards is not None:
            self.slice_forwards = {int(k): float(v) for k, v in slice_forwards.items()}
        else:
            self.slice_forwards = {
                du_k: float(getattr(sl, "F"))
                for du_k, sl in self.slices.items()
                if hasattr(sl, "F")
            }
        first_sl = self.slices[self.dus[0]] if self.dus else None
        self.vol_type = _normalize_vol_type(vol_type or getattr(first_sl, "vol_type", "lognormal"))

    def _resolve_forward(
        self,
        du: int,
        forward: Optional[Union[float, Dict[int, float], Callable[[int], float]]],
    ) -> Optional[float]:
        if callable(forward):
            return float(forward(du))
        if isinstance(forward, dict):
            if du in forward:
                return float(forward[du])
            ks = sorted(forward.keys())
            if not ks:
                return None
            return float(np.interp(du, ks, [float(forward[k]) for k in ks]))
        if forward is not None:
            return float(forward)
        if du in self.slice_forwards:
            return float(self.slice_forwards[du])
        if self.slice_forwards:
            ks = sorted(self.slice_forwards.keys())
            log_v = [math.log(max(1e-12, float(self.slice_forwards[k]))) for k in ks]
            return math.exp(float(np.interp(du, ks, log_v)))
        return None

    def _eval_slice_vec(self, du: int, strikes: np.ndarray, forward: Optional[float] = None) -> np.ndarray:
        sl = self.slices[du]
        fwd = self._resolve_forward(du, forward)
        cls_name = type(sl).__name__
        if cls_name == "SVISlice":
            if fwd is None:
                raise ValueError("Informe 'forward' para avaliar fatia SVI na ChimeraSurface.")
            return np.asarray(sl.implied_vol(np.log(np.maximum(1e-12, strikes) / fwd)), dtype=np.float64)
        if cls_name == "LognormalMixtureSlice":
            return np.asarray(sl.implied_vol(strikes), dtype=np.float64)
        return np.asarray(sl.implied_vol(strikes), dtype=np.float64)

    def get_vols(
        self,
        du: int,
        strikes: Sequence[float],
        forward: Optional[Union[float, Dict[int, float], Callable[[int], float]]] = None,
    ) -> np.ndarray:
        k_arr = np.ascontiguousarray(strikes, dtype=np.float64)
        if len(k_arr) == 0:
            return np.empty(0, dtype=np.float64)
        du_i = int(du)
        if du_i in self.slices:
            return self._eval_slice_vec(du_i, k_arr, self._resolve_forward(du_i, forward))
        if du_i <= self.dus[0]:
            return self._eval_slice_vec(self.dus[0], k_arr, self._resolve_forward(self.dus[0], forward))
        if du_i >= self.dus[-1]:
            return self._eval_slice_vec(self.dus[-1], k_arr, self._resolve_forward(self.dus[-1], forward))
        if self.time_interp == "monotone_cubic":
            mat = np.column_stack(
                [self._eval_slice_vec(d, k_arr, self._resolve_forward(d, forward)) for d in self.dus]
            )
            dus_arr = np.asarray(self.dus, dtype=np.float64)
            return np.array([monotone_cubic_interp(dus_arr, mat[j], float(du_i)) for j in range(len(k_arr))], dtype=np.float64)

        idx = int(np.searchsorted(self.dus, du_i, side="right") - 1)
        du_a, du_p = self.dus[idx], self.dus[idx + 1]
        v_a = self._eval_slice_vec(du_a, k_arr, self._resolve_forward(du_a, forward))
        v_p = self._eval_slice_vec(du_p, k_arr, self._resolve_forward(du_p, forward))
        t_a = du_a / self.day_count_basis
        t_p = du_p / self.day_count_basis
        t_q = du_i / self.day_count_basis
        w_q = v_a * v_a * t_a + ((v_p * v_p * t_p - v_a * v_a * t_a) / (t_p - t_a)) * (t_q - t_a)
        return np.sqrt(np.maximum(1e-16, w_q) / t_q)

    def get_vol(
        self,
        du: int,
        strike: float,
        forward: Optional[Union[float, Dict[int, float], Callable[[int], float]]] = None,
    ) -> float:
        return float(self.get_vols(du, [float(strike)], forward=forward)[0])

    def _as_volatility_surface(self):
        from bz_pricing.volatility.surface import VolatilitySurface

        surf = VolatilitySurface(
            self.dus,
            smile_mode="chimera",
            smile_interp="chimera",
            time_interp=self.time_interp,
            slice_forwards=self.slice_forwards,
            vol_type=self.vol_type,
        )
        surf._slices = dict(self.slices)
        return surf

    def check_no_arbitrage(
        self,
        forward_by_du: Union[float, Dict[int, float], Callable[[int], float]],
        r_cont_by_du: Union[float, Dict[int, float], Callable[[int], float]] = 0.0,
        strikes: Optional[Union[Sequence[float], Dict[int, Sequence[float]]]] = None,
        tol: float = 1e-8,
    ) -> Dict[str, object]:
        return self._as_volatility_surface().check_no_arbitrage(
            forward_by_du, r_cont_by_du=r_cont_by_du, strikes=strikes, tol=tol
        )

    def repair_arbitrage(
        self,
        forward_by_du: Union[float, Dict[int, float], Callable[[int], float]],
        r_cont_by_du: Union[float, Dict[int, float], Callable[[int], float]] = 0.0,
        strikes: Optional[Union[Sequence[float], Dict[int, Sequence[float]]]] = None,
        tol: float = 1e-8,
        enforce_calendar: bool = True,
    ) -> Dict[str, object]:
        surf = self._as_volatility_surface()
        res = surf.repair_arbitrage(
            forward_by_du, r_cont_by_du=r_cont_by_du, strikes=strikes, tol=tol, enforce_calendar=enforce_calendar
        )
        self.slices = dict(surf._slices)
        return res

    def breeden_litzenberger_density(
        self,
        du: int,
        forward: float,
        r_cont: float,
        strikes: Optional[Sequence[float]] = None,
    ) -> Dict[str, object]:
        return self._as_volatility_surface().breeden_litzenberger_density(du, forward, r_cont, strikes=strikes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "ChimeraSurface",
            "time_interp": self.time_interp,
            "day_count_basis": self.day_count_basis,
            "vol_type": self.vol_type,
            "slice_forwards": {str(k): v for k, v in self.slice_forwards.items()},
            "slices": {str(k): sl.to_dict() for k, sl in self.slices.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChimeraSurface":
        from bz_pricing.volatility.bloomberg_surface import LognormalMixtureSlice
        from bz_pricing.volatility.sofr_surface import ShiftedSABRSlice
        from bz_pricing.volatility.surface import SABRSlice, SVISlice

        decoders = {
            "SVISlice": SVISlice.from_dict,
            "SABRSlice": SABRSlice.from_dict,
            "ShiftedSABRSlice": ShiftedSABRSlice.from_dict,
            "LognormalMixtureSlice": LognormalMixtureSlice.from_dict,
            "ChimeraSlice": ChimeraSlice.from_dict,
        }
        slices = {}
        for k_s, sl_d in data.get("slices", {}).items():
            kind = sl_d.get("kind", "")
            if kind not in decoders:
                raise ValueError(f"Tipo de fatia desconhecido em ChimeraSurface.from_dict: {kind}")
            slices[int(k_s)] = decoders[kind](sl_d)
        fwds = {int(k): float(v) for k, v in data.get("slice_forwards", {}).items()}
        return cls(
            slices_by_du=slices,
            time_interp=str(data.get("time_interp", "total_variance")),
            slice_forwards=fwds if fwds else None,
            day_count_basis=float(data.get("day_count_basis", 252.0)),
            vol_type=str(data.get("vol_type", "lognormal")),
        )
