import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq, least_squares

from bz_pricing.core.curves import Curve
from bz_pricing.core.options_core import (
    bachelier_price_greeks as _cy_bachelier,
    sabr_shifted_alpha_from_atm_vol as _cy_sabr_shifted_alpha,
    sabr_shifted_eval_vec as _cy_sabr_shifted_vec,
    sabr_shifted_implied_vol as _cy_sabr_shifted_vol,
    sofr_caplet_effective_time as _cy_sofr_eff_time,
)
from bz_pricing.volatility.surface import _normalize_vol_type, monotone_cubic_interp


class ShiftedSABRSlice:
    """
    Fatia temporal parametrizada por Shifted-SABR em volatilidade Normal (Bachelier) ou
    Lognormal deslocada (`F + shift`, `K + shift`), adequada para curvas de juros SOFR
    em regimes de taxas baixas ou negativas e smiles indexados por spread de strike `K - F`.
    """

    def __init__(
        self,
        alpha: float,
        beta: float,
        rho: float,
        nu: float,
        F: float,
        T: float,
        shift: float = 0.0,
        vol_type: str = "normal",
        atm_vol: Optional[float] = None,
    ):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rho = float(rho)
        self.nu = float(nu)
        self.F = float(F)
        self.T = float(T)
        self.shift = float(shift)
        self.vol_type = _normalize_vol_type(vol_type)
        self.atm_vol = float(atm_vol) if atm_vol is not None else None

    def implied_vol(self, K: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        is_norm = self.vol_type == "normal"
        if isinstance(K, np.ndarray):
            return _cy_sabr_shifted_vec(
                self.F,
                K.astype(np.float64),
                self.T,
                self.alpha,
                self.beta,
                self.rho,
                self.nu,
                self.shift,
                is_norm,
            )
        return float(
            _cy_sabr_shifted_vol(
                self.F,
                float(K),
                self.T,
                self.alpha,
                self.beta,
                self.rho,
                self.nu,
                self.shift,
                is_norm,
            )
        )

    def implied_vol_spread(self, strike_spread: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Avalia a volatilidade implícita para deslocamento aditivo `strike_spread = K - F`."""
        return self.implied_vol(self.F + strike_spread)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "ShiftedSABRSlice",
            "alpha": self.alpha,
            "beta": self.beta,
            "rho": self.rho,
            "nu": self.nu,
            "F": self.F,
            "T": self.T,
            "shift": self.shift,
            "vol_type": self.vol_type,
            "atm_vol": self.atm_vol,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShiftedSABRSlice":
        return cls(
            alpha=float(data["alpha"]),
            beta=float(data["beta"]),
            rho=float(data["rho"]),
            nu=float(data["nu"]),
            F=float(data["F"]),
            T=float(data["T"]),
            shift=float(data.get("shift", 0.0)),
            vol_type=str(data.get("vol_type", "normal")),
            atm_vol=float(data["atm_vol"]) if data.get("atm_vol") is not None else None,
        )

    @classmethod
    def fit(
        cls,
        F: float,
        K_arr: Sequence[float],
        vols: Sequence[float],
        T: float,
        beta: float = 0.0,
        shift: float = 0.0,
        weights: Optional[Sequence[float]] = None,
        vol_type: str = "normal",
        anchor_atm: bool = True,
        atm_vol: Optional[float] = None,
    ) -> "ShiftedSABRSlice":
        """
        Calibra `(alpha, rho, nu)` para o modelo Shifted-SABR com `beta` e `shift` fixos
        e ancoragem opcional exata na volatilidade ATM.
        """
        vt = _normalize_vol_type(vol_type)
        is_norm = vt == "normal"
        beta_val = float(beta)
        shift_val = float(shift)
        fwd = float(F)
        t_val = max(1e-6, float(T))
        k_np = np.asarray(K_arr, dtype=np.float64)
        v_np = np.asarray(vols, dtype=np.float64)
        if len(k_np) == 0 or len(k_np) != len(v_np):
            raise ValueError("K_arr e vols devem ser não vazios e possuir o mesmo comprimento.")

        if beta_val > 0.0 or not is_norm:
            min_shifted = min(fwd + shift_val, float(np.min(k_np + shift_val)))
            if min_shifted <= 0.0:
                raise ValueError(
                    "Para beta > 0 ou vol_type='lognormal', F + shift e todos os K + shift devem ser positivos."
                )

        if weights is None:
            wt = np.ones_like(k_np)
        else:
            w_raw = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
            w_mean = float(np.mean(w_raw)) if len(w_raw) > 0 else 1.0
            wt = np.sqrt(w_raw / w_mean) if w_mean > 0.0 else np.ones_like(k_np)

        v_scale = max(1e-8, float(np.median(v_np)))
        use_anchor = bool(anchor_atm or (atm_vol is not None))

        if use_anchor:
            if atm_vol is not None:
                atm_target = float(atm_vol)
            else:
                ord_k = np.argsort(k_np)
                ks_u, u_idx = np.unique(k_np[ord_k], return_index=True)
                vs_u = v_np[ord_k][u_idx]
                if ks_u[0] <= fwd <= ks_u[-1] and len(ks_u) >= 2:
                    atm_target = monotone_cubic_interp(ks_u, vs_u, fwd)
                else:
                    atm_target = float(vs_u[int(np.argmin(np.abs(ks_u - fwd)))])

            def _res_anchored(params):
                rh, nu = float(params[0]), float(params[1])
                al = _cy_sabr_shifted_alpha(fwd, t_val, atm_target, beta_val, rh, nu, shift_val, is_norm)
                pred = _cy_sabr_shifted_vec(fwd, k_np, t_val, al, beta_val, rh, nu, shift_val, is_norm)
                return wt * (pred - v_np) / v_scale

            res = least_squares(
                _res_anchored,
                np.array([0.0, 0.35], dtype=np.float64),
                bounds=(np.array([-0.999, 1e-4]), np.array([0.999, 10.0])),
                x_scale="jac",
                max_nfev=1500,
            )
            rh, nu = float(res.x[0]), float(res.x[1])
            al = float(_cy_sabr_shifted_alpha(fwd, t_val, atm_target, beta_val, rh, nu, shift_val, is_norm))
            return cls(al, beta_val, rh, nu, fwd, t_val, shift=shift_val, vol_type=vt, atm_vol=atm_target)

        f_s = max(1e-8, fwd + shift_val)
        alpha0 = (v_scale / (f_s ** beta_val)) if is_norm else (v_scale * (f_s ** (1.0 - beta_val)))
        lb_a = max(1e-10, alpha0 * 1e-4)
        ub_a = max(10.0, alpha0 * 50.0)
        x0 = np.array([min(ub_a * 0.95, max(lb_a * 1.05, alpha0)), 0.0, 0.35], dtype=np.float64)

        def _res(params):
            al, rh, nu = float(params[0]), float(params[1]), float(params[2])
            pred = _cy_sabr_shifted_vec(fwd, k_np, t_val, al, beta_val, rh, nu, shift_val, is_norm)
            return wt * (pred - v_np) / v_scale

        res = least_squares(
            _res,
            x0,
            bounds=(np.array([lb_a, -0.999, 1e-4]), np.array([ub_a, 0.999, 10.0])),
            x_scale="jac",
            max_nfev=1500,
        )
        al, rh, nu = [float(v) for v in res.x]
        return cls(al, beta_val, rh, nu, fwd, t_val, shift=shift_val, vol_type=vt)


def _eval_slice_at_spread(sl: ShiftedSABRSlice, strike_spread: float) -> float:
    return max(1e-8, float(sl.implied_vol(sl.F + float(strike_spread))))


def _interp_normal_var_time(
    expiries: Sequence[float],
    slices: Sequence[ShiftedSABRSlice],
    target_t: float,
    strike_spread: float,
) -> float:
    """Interpola volatilidade normal pela variância total `sigma_N^2 * T` ao longo do vencimento."""
    if len(expiries) == 1 or target_t <= expiries[0]:
        return _eval_slice_at_spread(slices[0], strike_spread)
    if target_t >= expiries[-1]:
        return _eval_slice_at_spread(slices[-1], strike_spread)
    for i in range(len(expiries) - 1):
        t1, t2 = expiries[i], expiries[i + 1]
        if t1 <= target_t <= t2:
            v1 = _eval_slice_at_spread(slices[i], strike_spread)
            v2 = _eval_slice_at_spread(slices[i + 1], strike_spread)
            if t2 <= t1 + 1e-12:
                return v1
            var1 = v1 * v1 * t1
            var2 = v2 * v2 * t2
            w = (target_t - t1) / (t2 - t1)
            var_t = max(1e-16, var1 + w * (var2 - var1))
            return math.sqrt(var_t / max(1e-12, target_t))
    return _eval_slice_at_spread(slices[-1], strike_spread)


def _audit_bachelier_slice(
    sl: ShiftedSABRSlice,
    spreads: np.ndarray,
    df: float = 1.0,
    is_payer_or_call: bool = True,
) -> Tuple[int, int]:
    """Verifica monotonicidade em strike e convexidade de borboleta sob preços de Bachelier."""
    strikes = sl.F + spreads
    vols = sl.implied_vol(strikes)
    prices = np.array(
        [_cy_bachelier(sl.F, float(k), float(df), sl.T, float(v), is_payer_or_call)[0] for k, v in zip(strikes, vols)],
        dtype=np.float64,
    )
    mono_viol = int(np.sum(np.diff(prices) > 1e-10))
    bfly_viol = 0
    for i in range(1, len(strikes) - 1):
        dk1 = strikes[i] - strikes[i - 1]
        dk2 = strikes[i + 1] - strikes[i]
        slope1 = (prices[i] - prices[i - 1]) / max(1e-12, dk1)
        slope2 = (prices[i + 1] - prices[i]) / max(1e-12, dk2)
        if slope2 - slope1 < -1e-9:
            bfly_viol += 1
    return mono_viol, bfly_viol


class SOFRCapletVolSurface:
    """
    Superfície 2D de volatilidade normal implícita para caplets/floorlets SOFR
    indexada por vencimento em anos (`ACT/365` ou `ACT/360`) e deslocamento de strike `K - F`.
    Suporta stripping exato a partir de volatilidades flat de Caps com ajuste in-arrears.
    """

    def __init__(
        self,
        slices_by_expiry: Dict[float, ShiftedSABRSlice],
        day_count_basis: float = 365.0,
        in_arrears: bool = True,
        mean_reversion: float = 0.0,
    ):
        if not slices_by_expiry:
            raise ValueError("slices_by_expiry não pode estar vazio.")
        self.slices: Dict[float, ShiftedSABRSlice] = {float(k): v for k, v in sorted(slices_by_expiry.items())}
        self.expiries: List[float] = sorted(self.slices.keys())
        self.day_count_basis = float(day_count_basis)
        self.in_arrears = bool(in_arrears)
        self.mean_reversion = float(mean_reversion)

    @classmethod
    def from_sabr_slices(
        cls,
        slices_by_expiry: Dict[float, ShiftedSABRSlice],
        day_count_basis: float = 365.0,
        in_arrears: bool = True,
        mean_reversion: float = 0.0,
    ) -> "SOFRCapletVolSurface":
        return cls(
            slices_by_expiry=slices_by_expiry,
            day_count_basis=day_count_basis,
            in_arrears=in_arrears,
            mean_reversion=mean_reversion,
        )

    def effective_time(self, t_start: float, t_end: float) -> float:
        """Retorna o tempo efetivo de variância normal considerando o acúmulo in-arrears."""
        if not self.in_arrears:
            return max(0.0, float(t_start))
        return float(_cy_sofr_eff_time(float(t_start), float(t_end), self.mean_reversion))

    @classmethod
    def from_cap_quotes(
        cls,
        cap_maturities_years: Sequence[float],
        strike_spreads: Sequence[float],
        flat_normal_vols_matrix: Sequence[Sequence[float]],
        discount_curve: Curve,
        accrual_period_years: float = 0.25,
        day_count_basis: float = 365.0,
        beta: float = 0.0,
        shift: float = 0.0,
        in_arrears: bool = True,
        mean_reversion: float = 0.0,
        include_first_period: Optional[bool] = None,
        anchor_atm: bool = True,
    ) -> "SOFRCapletVolSurface":
        """
        Constrói a superfície de caplets por stripping exato de cotações flat de Caps SOFR
        (matriz `maturidades x spreads`) seguido de ajuste Shifted-SABR por vencimento.
        """
        mats = sorted([float(m) for m in cap_maturities_years])
        spreads = np.asarray(strike_spreads, dtype=np.float64)
        vols_mat = np.asarray(flat_normal_vols_matrix, dtype=np.float64)
        if vols_mat.shape != (len(mats), len(spreads)):
            raise ValueError("flat_normal_vols_matrix deve possuir shape (len(cap_maturities), len(strike_spreads)).")

        delta = float(accrual_period_years)
        if delta <= 0.0:
            raise ValueError("accrual_period_years deve ser estritamente positivo.")
        basis = float(day_count_basis)
        inc_first = (mats[0] <= delta + 1e-6) if include_first_period is None else bool(include_first_period)
        t_first = 0.0 if inc_first else delta

        def _df_at(t_yrs: float) -> float:
            if t_yrs <= 0.0:
                return 1.0
            return float(discount_curve.discount_factor(t_yrs * basis))

        # Pré-computa todos os períodos de caplet até o vencimento máximo
        max_mat = mats[-1]
        caplets: List[Tuple[float, float, float, float, float]] = []
        t1 = t_first
        while t1 + delta <= max_mat + 1e-9:
            t2 = t1 + delta
            df1 = _df_at(t1)
            df2 = _df_at(t2)
            fwd = (df1 / max(1e-15, df2) - 1.0) / delta
            t_eff = float(_cy_sofr_eff_time(t1, t2, mean_reversion)) if in_arrears else max(1e-6, t1)
            caplets.append((t1, t2, df2, fwd, max(1e-6, t_eff)))
            t1 = t2

        if not caplets:
            raise ValueError("Nenhum caplet gerado para as maturidades e periodicidade informadas.")

        stripped_by_bucket: Dict[float, np.ndarray] = {}
        fwd_by_bucket: Dict[float, float] = {}
        teff_by_bucket: Dict[float, float] = {}

        # Stripping por spread de strike
        cum_pv = np.zeros(len(spreads), dtype=np.float64)
        prev_mat = 0.0
        for m_idx, mat_t in enumerate(mats):
            bucket_cpls = [c for c in caplets if prev_mat + 1e-9 < c[1] <= mat_t + 1e-9]
            all_cpls = [c for c in caplets if c[1] <= mat_t + 1e-9]
            if not bucket_cpls:
                raise ValueError(f"Bucket vazio até a maturidade {mat_t}.")

            bucket_vols = np.empty(len(spreads), dtype=np.float64)
            for s_idx, sp in enumerate(spreads):
                sig_flat = float(vols_mat[m_idx, s_idx])
                cap_mkt = sum(
                    df2 * delta * float(_cy_bachelier(fwd, fwd + float(sp), 1.0, t_eff, sig_flat, True)[0])
                    for _, _, df2, fwd, t_eff in all_cpls
                )
                target_bucket = cap_mkt - float(cum_pv[s_idx])

                def _bucket_err(sig_cand: float) -> float:
                    val = sum(
                        df2 * delta * float(_cy_bachelier(fwd, fwd + float(sp), 1.0, t_eff, sig_cand, True)[0])
                        for _, _, df2, fwd, t_eff in bucket_cpls
                    )
                    return val - target_bucket

                if target_bucket <= 0.0 or _bucket_err(1e-6) >= 0.0:
                    raise ValueError(
                        f"Arbitragem de calendário na cotação do Cap em T={mat_t}, spread={sp}: valor incremental abaixo do intrínseco."
                    )

                sig_b = float(brentq(_bucket_err, 1e-6, 0.50, xtol=1e-11))
                bucket_vols[s_idx] = sig_b
                cum_pv[s_idx] += target_bucket

            rep_t = bucket_cpls[-1][1]
            stripped_by_bucket[rep_t] = bucket_vols
            fwd_by_bucket[rep_t] = bucket_cpls[-1][3]
            teff_by_bucket[rep_t] = bucket_cpls[-1][4]
            prev_mat = mat_t

        slices_out: Dict[float, ShiftedSABRSlice] = {}
        atm_idx = int(np.argmin(np.abs(spreads)))
        for rep_t, b_vols in stripped_by_bucket.items():
            f_rep = fwd_by_bucket[rep_t]
            t_eff_rep = teff_by_bucket[rep_t]
            k_abs = f_rep + spreads
            atm_v = float(b_vols[atm_idx]) if abs(spreads[atm_idx]) < 1e-12 else None
            slices_out[rep_t] = ShiftedSABRSlice.fit(
                F=f_rep,
                K_arr=k_abs,
                vols=b_vols,
                T=t_eff_rep,
                beta=beta,
                shift=shift,
                vol_type="normal",
                anchor_atm=anchor_atm,
                atm_vol=atm_v,
            )

        return cls(
            slices_by_expiry=slices_out,
            day_count_basis=day_count_basis,
            in_arrears=in_arrears,
            mean_reversion=mean_reversion,
        )

    def get_vol(
        self,
        expiry_years: float,
        strike: Optional[float] = None,
        strike_spread: Optional[float] = None,
        forward: Optional[float] = None,
    ) -> float:
        """Retorna a volatilidade normal implícita para `expiry_years` e `strike` ou `strike_spread`."""
        t_q = float(expiry_years)
        if strike_spread is not None:
            sp = float(strike_spread)
        elif strike is not None:
            if forward is not None:
                sp = float(strike) - float(forward)
            else:
                fwd_interp = self._interp_forward(t_q)
                sp = float(strike) - fwd_interp
        else:
            raise ValueError("Informe 'strike_spread' ou 'strike' para avaliar a superfície SOFR.")

        ordered_slices = [self.slices[e] for e in self.expiries]
        return float(_interp_normal_var_time(self.expiries, ordered_slices, t_q, sp))

    def _interp_forward(self, expiry_years: float) -> float:
        if len(self.expiries) == 1 or expiry_years <= self.expiries[0]:
            return self.slices[self.expiries[0]].F
        if expiry_years >= self.expiries[-1]:
            return self.slices[self.expiries[-1]].F
        fwds = [self.slices[e].F for e in self.expiries]
        return float(np.interp(expiry_years, self.expiries, fwds))

    def check_no_arbitrage(
        self,
        spreads_bps: Optional[Sequence[float]] = None,
        df: float = 1.0,
    ) -> Dict[str, Any]:
        """Audita ausência de arbitragem de borboleta e calendário na métrica Normal de Bachelier."""
        sp_arr = (
            np.linspace(-0.02, 0.02, 21)
            if spreads_bps is None
            else (np.asarray(spreads_bps, dtype=np.float64) * 1e-4)
        )
        mono_v = 0
        bfly_v = 0
        for e in self.expiries:
            m_v, b_v = _audit_bachelier_slice(self.slices[e], sp_arr, df=df)
            mono_v += m_v
            bfly_v += b_v

        cal_v = 0
        for sp in sp_arr:
            vars_t = []
            for e in self.expiries:
                sl = self.slices[e]
                v = _eval_slice_at_spread(sl, float(sp))
                vars_t.append(v * v * sl.T)
            cal_v += int(np.sum(np.diff(vars_t) < -1e-10))

        return {
            "passed": (mono_v == 0 and bfly_v == 0 and cal_v == 0),
            "strike_monotonicity_violations": mono_v,
            "butterfly_violations": bfly_v,
            "calendar_violations": cal_v,
        }


class SOFRSwaptionVolCube:
    """
    Cubo 3D de volatilidade normal para swaptions SOFR indexado por
    `(expiry_years, swap_tenor_years, strike_spread = K - F_swap)` com modelo Shifted-SABR.
    """

    def __init__(
        self,
        grid: Dict[Tuple[float, float], ShiftedSABRSlice],
        day_count_basis: float = 365.0,
    ):
        if not grid:
            raise ValueError("grid não pode estar vazio em SOFRSwaptionVolCube.")
        self.grid: Dict[Tuple[float, float], ShiftedSABRSlice] = {
            (float(e), float(tn)): sl for (e, tn), sl in grid.items()
        }
        self.expiries: List[float] = sorted({e for e, _ in self.grid.keys()})
        self.tenors: List[float] = sorted({tn for _, tn in self.grid.keys()})
        self.day_count_basis = float(day_count_basis)

    @classmethod
    def from_sabr_grid(
        cls,
        grid: Dict[Tuple[float, float], ShiftedSABRSlice],
        day_count_basis: float = 365.0,
    ) -> "SOFRSwaptionVolCube":
        return cls(grid=grid, day_count_basis=day_count_basis)

    @classmethod
    def fit_from_quotes(
        cls,
        expiries: Sequence[float],
        tenors: Sequence[float],
        strike_spreads: Sequence[float],
        normal_vols_cube: Sequence[Sequence[Sequence[float]]],
        forward_swap_rates: Union[np.ndarray, Sequence[Sequence[float]]],
        beta: float = 0.0,
        shift: float = 0.0,
        anchor_atm: bool = True,
        day_count_basis: float = 365.0,
    ) -> "SOFRSwaptionVolCube":
        """
        Calibra o cubo 3D a partir de tensor `(n_expiries, n_tenors, n_spreads)`
        de volatilidades normais e matriz `(n_expiries, n_tenors)` de taxas forward swap.
        """
        exps = [float(e) for e in expiries]
        tens = [float(t) for t in tenors]
        spreads = np.asarray(strike_spreads, dtype=np.float64)
        cube_arr = np.asarray(normal_vols_cube, dtype=np.float64)
        fwd_mat = np.asarray(forward_swap_rates, dtype=np.float64)

        if cube_arr.shape != (len(exps), len(tens), len(spreads)):
            raise ValueError("normal_vols_cube deve possuir shape (len(expiries), len(tenors), len(strike_spreads)).")
        if fwd_mat.shape != (len(exps), len(tens)):
            raise ValueError("forward_swap_rates deve possuir shape (len(expiries), len(tenors)).")

        atm_idx = int(np.argmin(np.abs(spreads)))
        has_atm = abs(spreads[atm_idx]) < 1e-12
        grid: Dict[Tuple[float, float], ShiftedSABRSlice] = {}

        for i, e in enumerate(exps):
            for j, tn in enumerate(tens):
                f_swp = float(fwd_mat[i, j])
                vols_ij = cube_arr[i, j, :]
                atm_v = float(vols_ij[atm_idx]) if has_atm else None
                grid[(e, tn)] = ShiftedSABRSlice.fit(
                    F=f_swp,
                    K_arr=f_swp + spreads,
                    vols=vols_ij,
                    T=e,
                    beta=beta,
                    shift=shift,
                    vol_type="normal",
                    anchor_atm=anchor_atm,
                    atm_vol=atm_v,
                )
        return cls(grid=grid, day_count_basis=day_count_basis)

    def _vol_for_tenor(self, expiry_years: float, tenor_years: float, strike_spread: float) -> float:
        exps_for_t = sorted([e for (e, tn) in self.grid.keys() if abs(tn - tenor_years) < 1e-9])
        if not exps_for_t:
            raise KeyError(f"Tenor {tenor_years} não encontrado no cubo.")
        slices_t = [self.grid[(e, tenor_years)] for e in exps_for_t]
        return _interp_normal_var_time(exps_for_t, slices_t, expiry_years, strike_spread)

    def get_vol(
        self,
        expiry_years: float,
        tenor_years: float,
        strike: Optional[float] = None,
        strike_spread: Optional[float] = None,
        forward: Optional[float] = None,
    ) -> float:
        """Avalia a volatilidade normal do cubo para `(expiry_years, tenor_years)` e `strike` ou `strike_spread`."""
        e_q = float(expiry_years)
        t_q = float(tenor_years)
        if strike_spread is not None:
            sp = float(strike_spread)
        elif strike is not None:
            if forward is None:
                raise ValueError("Informe 'forward' ao consultar o cubo por 'strike' absoluto.")
            sp = float(strike) - float(forward)
        else:
            raise ValueError("Informe 'strike_spread' ou ('strike', 'forward') para consultar o cubo.")

        vols_by_tenor = [self._vol_for_tenor(e_q, tn, sp) for tn in self.tenors]
        if len(self.tenors) == 1 or t_q <= self.tenors[0]:
            return float(vols_by_tenor[0])
        if t_q >= self.tenors[-1]:
            return float(vols_by_tenor[-1])
        if len(self.tenors) >= 3:
            return max(1e-8, float(monotone_cubic_interp(self.tenors, vols_by_tenor, t_q)))
        return max(1e-8, float(np.interp(t_q, self.tenors, vols_by_tenor)))

    def price_swaption(
        self,
        expiry_years: float,
        tenor_years: float,
        forward_swap_rate: float,
        strike: float,
        annuity: float,
        is_payer: bool = True,
        notional: float = 1.0,
    ) -> Dict[str, float]:
        """Precifica swaption SOFR no modelo Normal de Bachelier usando a volatilidade do cubo."""
        fwd = float(forward_swap_rate)
        k = float(strike)
        t_exp = float(expiry_years)
        sig_n = self.get_vol(t_exp, float(tenor_years), strike=k, forward=fwd)
        scale = float(notional) * float(annuity)
        pr, dl, gm, vg, th = _cy_bachelier(fwd, k, 1.0, t_exp, sig_n, bool(is_payer))
        return {
            "price": float(pr * scale),
            "normal_vol": float(sig_n),
            "delta": float(dl * scale),
            "gamma": float(gm * scale),
            "vega": float(vg * scale),
            "theta": float(th * scale),
        }

    def check_no_arbitrage(
        self,
        spreads_bps: Optional[Sequence[float]] = None,
        df: float = 1.0,
    ) -> Dict[str, Any]:
        """Audita monotonicidade, convexidade de borboleta e consistência temporal de variância em todo o cubo."""
        sp_arr = (
            np.linspace(-0.02, 0.02, 21)
            if spreads_bps is None
            else (np.asarray(spreads_bps, dtype=np.float64) * 1e-4)
        )
        mono_v = 0
        bfly_v = 0
        cal_v = 0
        for sl in self.grid.values():
            m_v, b_v = _audit_bachelier_slice(sl, sp_arr, df=df)
            mono_v += m_v
            bfly_v += b_v

        for tn in self.tenors:
            exps_tn = sorted([e for (e, t_i) in self.grid.keys() if abs(t_i - tn) < 1e-9])
            for sp in sp_arr:
                vars_t = [
                    (_eval_slice_at_spread(self.grid[(e, tn)], float(sp)) ** 2) * e
                    for e in exps_tn
                ]
                cal_v += int(np.sum(np.diff(vars_t) < -1e-10))

        return {
            "passed": (mono_v == 0 and bfly_v == 0 and cal_v == 0),
            "strike_monotonicity_violations": mono_v,
            "butterfly_violations": bfly_v,
            "calendar_violations": cal_v,
        }
