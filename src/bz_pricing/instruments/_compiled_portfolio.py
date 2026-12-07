import datetime
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from bz_pricing.core.cache import get_cache_generation, is_cache_enabled
from bz_pricing.core.credit_core import price_cds_batch, price_cds_scenarios_batch
from bz_pricing.core.curves import Curve
from bz_pricing.core.derivatives_core import (
    price_di1_batch,
    price_di1_scenarios_batch,
    price_sofr_futures_batch,
    price_sofr_futures_scenarios_batch,
)
from bz_pricing.core.options_core import (
    price_bachelier_batch,
    price_bachelier_scenarios_batch,
    price_black76_batch,
    price_black76_scenarios_batch,
    price_capfloor_scenarios_batch,
    price_options_batch,
    price_options_scenarios_batch,
)
from bz_pricing.core.parallel import lin_parts, process_jobs, resolve_num_threads
from bz_pricing.core.short_rate_core import hw1f_bond_price, hw1f_bond_risk_metrics, hw1f_bond_scenarios_batch
from bz_pricing.instruments._compiled_fixed_income import (
    CompiledFixedIncomePortfolio,
    _compute_portfolio_var,
    _dedup_rows_by_signature,
    _factor_unique_mapping,
)
from bz_pricing.instruments._portfolio_adapters import eval_duck_typed
from bz_pricing.instruments.derivatives import USTreasuryFuture
from bz_pricing.instruments.offshore_bonds import _to_date
from bz_pricing.instruments.scenarios import MarketShock, ScenarioSet


def _run_compiled_chunk_molecule(
    portfolio: "CompiledPortfolio",
    scen: ScenarioSet,
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
    prepared: Optional[Dict[str, Any]] = None,
) -> None:
    """Avalia uma molécula `[s0:s1]` de cenários não-RF em núcleos Cython `nogil`."""
    portfolio._run_scenarios_chunk(scen, pv_mat, s0, s1, prepared=prepared)


def _run_fallback_molecule(
    portfolio: "CompiledPortfolio",
    scen: ScenarioSet,
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
) -> None:
    """Avalia instrumentos em fallback (opções/exóticos/custom) para uma molécula `[s0:s1]`."""
    for s_idx in range(s0, s1):
        sh_s = MarketShock(
            name=scen.names[s_idx],
            rate_shift=float(scen.rate_shift[s_idx]),
            curve_shifts={k: float(v[s_idx]) for k, v in scen.curve_shifts.items()} or None,
            spread_shift=float(scen.spread_shift[s_idx]),
            spread_shifts={k: float(v[s_idx]) for k, v in scen.spread_shifts.items()} or None,
            equity_shock=float(scen.equity_shock[s_idx]),
            fx_shock=float(scen.fx_shock[s_idx]),
            spot_shocks={k: float(v[s_idx]) for k, v in scen.spot_shocks.items()} or None,
            vol_shift=float(scen.vol_shift[s_idx]),
            vol_rel_shift=float(scen.vol_rel_shift[s_idx]),
            vol_shifts={k: float(v[s_idx]) for k, v in scen.vol_shifts.items()} or None,
            recovery_shift=float(scen.recovery_shift[s_idx]),
        )
        portfolio._fill_options_exotic_and_other(sh_s, pv_mat[s_idx])


def _run_raw_shocks_molecule(
    portfolio: "CompiledPortfolio",
    raw_shocks: Sequence[MarketShock],
    pv_mat: np.ndarray,
    s0: int,
    s1: int,
) -> None:
    """Avalia uma molécula `[s0:s1]` de choques não-escalares em modo PV-only."""
    for s_idx in range(s0, s1):
        portfolio._eval_arrays(shock=raw_shocks[s_idx], pv_only=True, pv_out=pv_mat[s_idx])



class CompiledPortfolio:
    """
    Representação compilada unificada de carteiras multi-asset em arrays CSR/SoA contíguos,
    reunindo renda fixa, futuros, derivativos de taxa, opções e instrumentos customizados.
    """

    def __init__(
        self,
        base_date: datetime.date,
        n_positions: int,
        tickers: List[str],
        classes: List[str],
        quantities: np.ndarray,
        fixed_income: Optional[CompiledFixedIncomePortfolio] = None,
        fi_indices: Optional[np.ndarray] = None,
        di1_soa: Optional[Dict[str, Any]] = None,
        sofr_soa: Optional[Dict[str, Any]] = None,
        swaption_soa: Optional[Dict[str, Any]] = None,
        capfloor_soa: Optional[Dict[str, Any]] = None,
        bsm_soa: Optional[Dict[str, Any]] = None,
        b76_soa: Optional[Dict[str, Any]] = None,
        cds_soa: Optional[Dict[str, Any]] = None,
        callable_soa: Optional[Dict[str, Any]] = None,
        options_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
        ust_futures_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
        custom_batches: Optional[List[Tuple[Callable[..., pd.DataFrame], List[Tuple[int, Dict[str, Any]]]]]] = None,
        duck_items: Optional[List[Tuple[int, Dict[str, Any]]]] = None,
    ):
        self.base_date = base_date
        self.n_positions = int(n_positions)
        self.tickers = list(tickers)
        self.classes = list(classes)
        self.quantities = np.ascontiguousarray(quantities, dtype=np.float64)
        self.fixed_income = fixed_income
        self.fi_indices = fi_indices
        self.di1_soa = di1_soa
        self.sofr_soa = sofr_soa
        self.swaption_soa = swaption_soa
        self.capfloor_soa = capfloor_soa
        self.bsm_soa = bsm_soa
        self.b76_soa = b76_soa
        self.cds_soa = cds_soa
        self.callable_soa = callable_soa
        self.options_items = list(options_items or [])
        self.ust_futures_items = list(ust_futures_items or [])
        self.custom_batches = list(custom_batches or [])
        self.duck_items = list(duck_items or [])
        self._cache_gen: int = get_cache_generation()
        self._base_pv_cache: Optional[np.ndarray] = None
        self._n_american_bsm: int = (
            int(np.count_nonzero(self.bsm_soa["is_american"])) if self.bsm_soa is not None else 0
        )

        for blk in (self.di1_soa, self.sofr_soa, self.bsm_soa, self.b76_soa, self.cds_soa, self.callable_soa):
            if blk is not None:
                self._attach_soa_groups(blk)
        for nested in (self.swaption_soa, self.capfloor_soa):
            if nested is not None:
                for blk in nested.values():
                    if blk is not None:
                        self._attach_soa_groups(blk)
        self._custom_batch_specs: List[Tuple[Callable[..., pd.DataFrame], np.ndarray, List[Dict[str, Any]], str]] = []
        for batch_fn, batch_items in self.custom_batches:
            b_idx = np.asarray([ix for ix, _ in batch_items], dtype=np.int32)
            b_pos = [p for _, p in batch_items]
            sig_p = inspect.signature(batch_fn).parameters
            mode = "shock" if "shock" in sig_p else ("rate_shift" if "rate_shift" in sig_p else "none")
            self._custom_batch_specs.append((batch_fn, b_idx, b_pos, mode))
        self._init_soa_templates()

    @staticmethod
    def _attach_soa_groups(blk: Dict[str, Any]) -> None:
        if "indices" in blk and blk["indices"] is not None:
            blk["indices_i32"] = np.ascontiguousarray(blk["indices"], dtype=np.int32)
        if "zeros" in blk and blk["zeros"] is not None:
            blk["zeros_i32"] = np.zeros(len(blk["zeros"]), dtype=np.int32)
        if blk.get("curve_keys") is not None:
            u_ck, ck_idx = _factor_unique_mapping(blk["curve_keys"])
            blk["u_curve_keys"] = u_ck
            blk["curve_col_idx"] = ck_idx
        if blk.get("spot_keys") is not None:
            is_fx = blk.get("is_fx")
            sp_items = [
                (int(is_fx[i] != 0) if is_fx is not None else 0, sk)
                for i, sk in enumerate(blk["spot_keys"])
            ]
            u_sp, sp_idx = _factor_unique_mapping(sp_items)
            blk["u_spot_specs"] = u_sp
            blk["spot_col_idx"] = sp_idx
        if blk.get("vol_keys") is not None:
            base_v = blk.get("sigma") if blk.get("sigma") is not None else blk.get("vol")
            if base_v is not None and len(base_v) == len(blk["vol_keys"]):
                vl_items = [(float(base_v[i]), blk["vol_keys"][i]) for i in range(len(blk["vol_keys"]))]
                u_vl, vl_idx = _factor_unique_mapping(vl_items)
                blk["u_vol_specs"] = u_vl
                blk["vol_col_idx"] = vl_idx
            else:
                u_vk, vk_idx = _factor_unique_mapping(blk["vol_keys"])
                blk["u_vol_keys"] = u_vk
                blk["vol_add_col_idx"] = vk_idx
        if blk.get("credit_keys") is not None:
            u_cr, cr_idx = _factor_unique_mapping(blk["credit_keys"])
            blk["u_credit_keys"] = u_cr
            blk["credit_col_idx"] = cr_idx

    def _init_soa_templates(self) -> None:
        if self.di1_soa is not None:
            d = self.di1_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(d["rates"]),
                lambda j: (d["curve_keys"][j], float(d["rates"][j]), int(d["dus"][j])),
            )
            d["uniq_inst_indices"], d["inst_to_uniq"] = u_i, i2u
        if self.sofr_soa is not None:
            sf = self.sofr_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(sf["t1"]),
                lambda j: (
                    sf["curve_keys"][j],
                    float(sf["t1"][j]),
                    float(sf["t2"][j]),
                    float(sf["df_start"][j]),
                    float(sf["df_end"][j]),
                    float(sf["accrued"][j]),
                    float(sf["sigma_n"][j]),
                    int(sf["is_sr1"][j]),
                    float(sf["tau"][j]),
                ),
            )
            sf["uniq_inst_indices"], sf["inst_to_uniq"] = u_i, i2u
        if self.bsm_soa is not None:
            o = self.bsm_soa
            fx_arr = o.get("is_fx")
            u_i, i2u = _dedup_rows_by_signature(
                len(o["S"]),
                lambda j: (
                    o["curve_keys"][j],
                    o["spot_keys"][j],
                    o["vol_keys"][j],
                    int(fx_arr[j] != 0) if fx_arr is not None else 0,
                    int(o["is_call"][j]),
                    int(o["is_american"][j]),
                    float(o["S"][j]),
                    float(o["K"][j]),
                    float(o["r"][j]),
                    float(o["q"][j]),
                    float(o["T"][j]),
                    float(o["sigma"][j]),
                ),
            )
            o["uniq_inst_indices"], o["inst_to_uniq"] = u_i, i2u
        if self.b76_soa is not None:
            b7 = self.b76_soa
            u_i, i2u = _dedup_rows_by_signature(
                len(b7["K"]),
                lambda j: (
                    b7["curve_keys"][j],
                    b7["spot_keys"][j],
                    b7["vol_keys"][j],
                    int(b7["is_call"][j]),
                    int(b7["is_idi"][j]),
                    float(b7["spot_idi"][j]),
                    float(b7["F"][j]),
                    float(b7["K"][j]),
                    float(b7["r"][j]),
                    float(b7["T"][j]),
                    float(b7["sigma"][j]),
                ),
            )
            b7["uniq_inst_indices"], b7["inst_to_uniq"] = u_i, i2u
        if self.swaption_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.swaption_soa.get(mk)
                if blk is None:
                    continue
                u_i, i2u = _dedup_rows_by_signature(
                    len(blk["F"]),
                    lambda j, blk=blk: (
                        blk["curve_keys"][j],
                        blk["vol_keys"][j],
                        int(blk["is_call"][j]),
                        float(blk["F"][j]),
                        float(blk["K"][j]),
                        float(blk["T"][j]),
                        float(blk["vol"][j]),
                    ),
                )
                blk["uniq_inst_indices"], blk["inst_to_uniq"] = u_i, i2u
        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            cb_items = cb_blk["items"]
            vl_specs = [(float(cb_items[j]["sigma"]), cb_blk["vol_keys"][j]) for j in range(len(cb_items))]
            u_vl, vl_idx = _factor_unique_mapping(vl_specs)
            cb_blk["u_vol_specs"] = u_vl
            cb_blk["vol_col_idx"] = vl_idx
            n_cb = len(cb_items)
            u_i, i2u = _dedup_rows_by_signature(
                n_cb,
                lambda j: (
                    cb_blk["curve_keys"][j],
                    cb_blk["credit_keys"][j],
                    cb_blk["vol_keys"][j],
                    bool(cb_items[j]["empty"]),
                    float(cb_items[j]["mean_reversion"]),
                    float(cb_items[j]["sigma"]),
                    float(cb_items[j]["oas"]),
                    cb_items[j]["t_grid"].tobytes(),
                    cb_items[j]["dfs_grid"].tobytes(),
                    cb_items[j]["cf_grid"].tobytes(),
                    cb_items[j]["call_active"].tobytes(),
                    cb_items[j]["call_dirty"].tobytes(),
                    cb_items[j]["put_active"].tobytes(),
                    cb_items[j]["put_dirty"].tobytes(),
                ),
            )
            rep_list = list(u_i) if u_i is not None else list(range(n_cb))
            uniq_cb = [
                {
                    "item": cb_items[rep_j],
                    "rep_pos": int(rep_j),
                    "r_gid": int(cb_blk["curve_col_idx"][rep_j]),
                    "sp_gid": int(cb_blk["credit_col_idx"][rep_j]),
                    "v_gid": int(vl_idx[rep_j]),
                    "members": [],
                }
                for rep_j in rep_list
            ]
            for j, item in enumerate(cb_items):
                uid = int(i2u[j]) if i2u is not None else j
                uniq_cb[uid]["members"].append((int(item["idx"]), float(item["qty"])))
            cb_blk["uniq_items"] = uniq_cb
        if self.capfloor_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.capfloor_soa.get(mk)
                if blk is None:
                    continue
                off = blk["offsets"]
                u_i, i2u = _dedup_rows_by_signature(
                    len(blk["indices"]),
                    lambda j, blk=blk, off=off: (
                        blk["curve_keys"][j],
                        blk["vol_keys"][j],
                        blk["is_call"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["F"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["K"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["df_pay"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["t_fix"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["vol"][int(off[j]):int(off[j + 1])].tobytes(),
                        blk["scale"][int(off[j]):int(off[j + 1])].tobytes(),
                    ),
                )
                blk["uniq_inst_indices"], blk["inst_to_uniq"] = u_i, i2u
        if self.cds_soa is not None:
            cs = self.cds_soa
            n_cs = len(cs["indices"])
            cs["rec_col_idx"] = np.zeros(n_cs, dtype=np.int32)
            sc_off = cs["sched_offsets"]
            df_off = cs["df_offsets"]
            hz_off = cs["hz_offsets"]
            u_i, i2u = _dedup_rows_by_signature(
                n_cs,
                lambda j: (
                    cs["curve_keys"][j],
                    cs["credit_keys"][j],
                    float(cs["notional_eff"][j]),
                    float(cs["running_coupon"][j]),
                    float(cs["recovery_rate"][j]),
                    float(cs["t_prot_start"][j]),
                    float(cs["t_prot_end"][j]),
                    float(cs["t_settle"][j]),
                    float(cs["acc_alpha"][j]),
                    float(cs["base_par_spread"][j]),
                    int(cs["accrued_on_default"][j]),
                    int(cs["half_day_bias"][j]),
                    cs["sched_t_start"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["sched_t_end"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["sched_alpha"][int(sc_off[j]):int(sc_off[j + 1])].tobytes(),
                    cs["df_t_grid"][int(df_off[j]):int(df_off[j + 1])].tobytes(),
                    cs["df_vals"][int(df_off[j]):int(df_off[j + 1])].tobytes(),
                    cs["hz_t_nodes"][int(hz_off[j]):int(hz_off[j + 1])].tobytes(),
                    cs["hz_lambdas"][int(hz_off[j]):int(hz_off[j + 1])].tobytes(),
                ),
            )
            cs["uniq_inst_indices"], cs["inst_to_uniq"] = u_i, i2u

    @staticmethod
    def _coerce_shock(rate_shift: float, shock: Optional[Union[MarketShock, Dict[str, Any]]]) -> MarketShock:
        if shock is None:
            return MarketShock(rate_shift=float(rate_shift))
        return shock if isinstance(shock, MarketShock) else MarketShock.from_dict(shock)

    @staticmethod
    def _vec_rate_shift(
        curve_keys: Sequence[str],
        shock: MarketShock,
        tenors: Optional[np.ndarray] = None,
        base_rates: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n = len(curve_keys)
        out = np.full(n, float(shock.rate_shift), dtype=np.float64)
        if not shock.curve_shifts or n == 0:
            return out
        c_shifts = shock.curve_shifts
        if len(c_shifts) == 1:
            ck0, spec0 = next(iter(c_shifts.items()))
            idxs = [i for i, ck in enumerate(curve_keys) if ck == ck0]
            if not idxs:
                return out
            if isinstance(spec0, (int, float)):
                out[idxs] = float(spec0)
                return out
        by_ck: Dict[str, List[int]] = {}
        for i, ck in enumerate(curve_keys):
            if ck in c_shifts:
                by_ck.setdefault(ck, []).append(i)
        for ck, idxs in by_ck.items():
            spec = c_shifts[ck]
            idx_arr = np.asarray(idxs, dtype=np.intp)
            if isinstance(spec, (int, float)):
                out[idx_arr] = float(spec)
            elif isinstance(spec, Curve):
                t_q = np.maximum(1.0, tenors[idx_arr]) if tenors is not None else np.full(len(idx_arr), 252.0, dtype=np.float64)
                r_new = np.asarray(spec.get_rates(t_q), dtype=np.float64) if hasattr(spec, "get_rates") else np.fromiter(
                    (float(spec.get_rate(float(t))) for t in t_q), dtype=np.float64, count=len(idx_arr)
                )
                out[idx_arr] = (r_new - base_rates[idx_arr]) if base_rates is not None else r_new
            else:
                ten_arr, sh_arr = spec
                ten_np = np.asarray(ten_arr, dtype=np.float64)
                sh_np = np.asarray(sh_arr, dtype=np.float64)
                ord_t = np.argsort(ten_np)
                if tenors is not None:
                    out[idx_arr] = np.interp(tenors[idx_arr], ten_np[ord_t], sh_np[ord_t])
                else:
                    out[idx_arr] = float(np.mean(sh_np))
        return out

    @staticmethod
    def _vec_spot_mult(spot_keys: Sequence[str], is_fx: Optional[np.ndarray], shock: MarketShock) -> np.ndarray:
        n = len(spot_keys)
        base_ret = (
            np.where(is_fx != 0, float(shock.fx_shock), float(shock.equity_shock))
            if is_fx is not None
            else np.full(n, float(shock.equity_shock), dtype=np.float64)
        )
        if shock.spot_shocks:
            for i, sk in enumerate(spot_keys):
                if sk in shock.spot_shocks:
                    base_ret[i] = float(shock.spot_shocks[sk])
        return np.maximum(1e-8, 1.0 + base_ret)

    @staticmethod
    def _vec_vol(base_vol: np.ndarray, vol_keys: Sequence[str], shock: MarketShock) -> np.ndarray:
        out = base_vol * (1.0 + float(shock.vol_rel_shift)) + float(shock.vol_shift)
        if shock.vol_shifts:
            for i, vk in enumerate(vol_keys):
                if vk in shock.vol_shifts:
                    out[i] += float(shock.vol_shifts[vk])
        return np.maximum(1e-6, out)

    @staticmethod
    def _vec_spread_shift(credit_keys: Sequence[str], shock: MarketShock) -> np.ndarray:
        out = np.full(len(credit_keys), float(shock.spread_shift), dtype=np.float64)
        if shock.spread_shifts:
            for i, ck in enumerate(credit_keys):
                if ck in shock.spread_shifts:
                    out[i] += float(shock.spread_shifts[ck])
        return out

    def _fill_fixed_income(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.fixed_income is None or self.fi_indices is None:
            return
        idx = self.fi_indices
        if pu_all is None and dv01_all is None:
            if shock.is_zero():
                pv_fi = self.fixed_income._base_pv_vec()
            else:
                pv_fi = self.fixed_income.price_with_shock(shock, return_df=False, pv_only=True)
            pv_all[idx] = pv_fi
            return
        if shock.is_zero():
            pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_arrays(rate_shift=0.0)
        else:
            pu_fi, pv_fi, _, _, _, dv01_fi, _ = self.fixed_income.price_with_shock(shock, return_df=False)
        if pu_all is not None:
            pu_all[idx] = pu_fi
        pv_all[idx] = pv_fi
        if dv01_all is not None:
            dv01_all[idx] = dv01_fi

    def _fill_cds(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
        cs01_all: Optional[np.ndarray] = None,
    ) -> None:
        if self.cds_soa is None:
            return
        c = self.cds_soa
        n_c = len(c["indices"])
        r_sh = self._vec_rate_shift(c["curve_keys"], shock, tenors=c["t_prot_end"] * 365.0)
        sp_sh = self._vec_spread_shift(c["credit_keys"], shock)
        rec_sh = np.full(n_c, float(shock.recovery_shift), dtype=np.float64)
        calc_sens = (dv01_all is not None) or (cs01_all is not None)
        cl_npv, _, cs01_c, irdv_c, _, _ = price_cds_batch(
            c["notional_eff"],
            c["running_coupon"],
            c["recovery_rate"],
            c["side_sign"],
            c["t_prot_start"],
            c["t_prot_end"],
            c["t_settle"],
            c["acc_alpha"],
            c["base_par_spread"],
            c["accrued_on_default"],
            c["half_day_bias"],
            c["sched_offsets"],
            c["sched_t_start"],
            c["sched_t_end"],
            c["sched_alpha"],
            c["df_offsets"],
            c["df_t_grid"],
            c["df_vals"],
            c["hz_offsets"],
            c["hz_t_nodes"],
            c["hz_lambdas"],
            r_sh,
            sp_sh,
            rec_sh,
            calc_sens,
        )
        idx, qty = c["indices"], c["qty"]
        if pu_all is not None:
            pu_all[idx] = cl_npv
        pv_all[idx] = cl_npv * qty
        if dv01_all is not None:
            dv01_all[idx] = irdv_c * qty
        if cs01_all is not None:
            cs01_all[idx] = cs01_c * qty

    def _fill_callable_bonds(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
        cs01_all: Optional[np.ndarray] = None,
    ) -> None:
        if self.callable_soa is None:
            return
        cb_blk = self.callable_soa
        r_sh = self._vec_rate_shift(cb_blk["curve_keys"], shock)
        sp_sh = self._vec_spread_shift(cb_blk["credit_keys"], shock)
        calc_risk = (dv01_all is not None) or (cs01_all is not None)
        dy_m = 1e-3
        uniq_items = cb_blk.get("uniq_items")
        if uniq_items is not None:
            v_shifts = shock.vol_shifts
            v_rel = float(shock.vol_rel_shift)
            v_sh = float(shock.vol_shift)
            for ug in uniq_items:
                item = ug["item"]
                members = ug["members"]
                if item["empty"]:
                    continue
                pos_k = ug["rep_pos"]
                vk = cb_blk["vol_keys"][pos_k]
                v_add = v_sh + float(v_shifts.get(vk, 0.0) if v_shifts else 0.0)
                sig_eff = max(1e-8, item["sigma"] * (1.0 + v_rel) + v_add)
                oas_eff = item["oas"] + float(r_sh[pos_k]) + float(sp_sh[pos_k])
                if not calc_risk:
                    dirty, _ = hw1f_bond_price(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], sig_eff, oas_eff,
                    )
                    for idx_m, qty_m in members:
                        if pu_all is not None:
                            pu_all[idx_m] = dirty
                        pv_all[idx_m] = dirty * qty_m
                else:
                    dfs_up = np.ascontiguousarray(item["dfs_grid"] * np.exp(-dy_m * item["t_grid"]), dtype=np.float64)
                    dfs_dn = np.ascontiguousarray(item["dfs_grid"] * np.exp(dy_m * item["t_grid"]), dtype=np.float64)
                    dirty, _, _, _, eff_dv01, _, oas_dv01, _, _ = hw1f_bond_risk_metrics(
                        item["t_grid"], item["dfs_grid"], dfs_up, dfs_dn, item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], sig_eff, oas_eff,
                        dy_m, 1e-4, 1e-4,
                    )
                    for idx_m, qty_m in members:
                        if pu_all is not None:
                            pu_all[idx_m] = dirty
                        pv_all[idx_m] = dirty * qty_m
                        if dv01_all is not None:
                            dv01_all[idx_m] = eff_dv01 * qty_m
                        if cs01_all is not None:
                            cs01_all[idx_m] = oas_dv01 * qty_m
            return

        for j, item in enumerate(cb_blk["items"]):
            idx = item["idx"]
            if item["empty"]:
                continue
            vk = cb_blk["vol_keys"][j]
            v_add = float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0)
            sig_eff = max(1e-8, item["sigma"] * (1.0 + float(shock.vol_rel_shift)) + v_add)
            oas_eff = item["oas"] + float(r_sh[j]) + float(sp_sh[j])
            qty = item["qty"]
            if not calc_risk:
                dirty, _ = hw1f_bond_price(
                    item["t_grid"], item["dfs_grid"], item["cf_grid"],
                    item["call_active"], item["call_dirty"],
                    item["put_active"], item["put_dirty"],
                    item["mean_reversion"], sig_eff, oas_eff,
                )
                if pu_all is not None:
                    pu_all[idx] = dirty
                pv_all[idx] = dirty * qty
                continue
            dfs_up = np.ascontiguousarray(item["dfs_grid"] * np.exp(-dy_m * item["t_grid"]), dtype=np.float64)
            dfs_dn = np.ascontiguousarray(item["dfs_grid"] * np.exp(dy_m * item["t_grid"]), dtype=np.float64)
            dirty, _, _, _, eff_dv01, _, oas_dv01, _, _ = hw1f_bond_risk_metrics(
                item["t_grid"], item["dfs_grid"], dfs_up, dfs_dn, item["cf_grid"],
                item["call_active"], item["call_dirty"],
                item["put_active"], item["put_dirty"],
                item["mean_reversion"], sig_eff, oas_eff,
                dy_m, 1e-4, 1e-4,
            )
            if pu_all is not None:
                pu_all[idx] = dirty
            pv_all[idx] = dirty * qty
            if dv01_all is not None:
                dv01_all[idx] = eff_dv01 * qty
            if cs01_all is not None:
                cs01_all[idx] = oas_dv01 * qty

    def _fill_futures(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.di1_soa is not None:
            d = self.di1_soa
            r_sh = self._vec_rate_shift(d["curve_keys"], shock, tenors=d["dus"].astype(np.float64), base_rates=d["rates"])
            pus, dv01s = price_di1_batch(d["rates"] + r_sh, d["dus"], d["qty"], calc_dv01=(dv01_all is not None))
            idx = d["indices"]
            if pu_all is not None:
                pu_all[idx] = pus
            pv_all[idx] = pus * d["qty"]
            if dv01_all is not None:
                dv01_all[idx] = dv01s

        if self.sofr_soa is not None:
            s = self.sofr_soa
            r_sh = self._vec_rate_shift(s["curve_keys"], shock, tenors=s["t2"] * 365.0)
            df_end = s["df_end"]
            if np.any(r_sh != 0.0):
                df_end = s["df_start"] / np.maximum(
                    1e-12, (s["df_start"] / np.maximum(1e-15, s["df_end"])) + r_sh * s["tau"]
                )
            _, prices_s, _, dv01_s = price_sofr_futures_batch(
                s["t1"], s["t2"], s["df_start"], df_end, s["accrued"],
                s["sigma_n"], s["is_sr1"], s["mult"], s["qty"], 0.0, s["tau"],
            )
            idx = s["indices"]
            if pu_all is not None:
                pu_all[idx] = prices_s
            pv_all[idx] = prices_s * s["mult"] * s["qty"]
            if dv01_all is not None:
                dv01_all[idx] = dv01_s

        for idx, pos in self.ust_futures_items:
            fut: USTreasuryFuture = pos["instrument"]
            qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
            deliv_ref = pos.get("delivery_date")
            deliv_dt = _to_date(deliv_ref) if deliv_ref is not None else fut.delivery_date
            t_q = np.array([max(1.0, float((deliv_dt - self.base_date).days))], dtype=np.float64)
            r_sh_u = float(self._vec_rate_shift([str(pos.get("curve_key", "default"))], shock, tenors=t_q)[0])
            repo_r = float(pos.get("repo_rate", 0.045)) + r_sh_u
            basket, mkt_p = pos.get("basket"), pos.get("market_prices")
            px_fut = pos.get("futures_price")
            if px_fut is None:
                px_fut = fut.fair_price(self.base_date, repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt)
            pv_unit = float(px_fut) * (fut.contract_size / 100.0)
            if pu_all is not None:
                pu_all[idx] = pv_unit
            pv_all[idx] = pv_unit * qty
            if dv01_all is not None:
                ctd = fut.cheapest_to_deliver(
                    self.base_date, float(px_fut), repo_rate=repo_r, basket=basket, market_prices=mkt_p, delivery_date=deliv_dt
                )
                dv01_all[idx] = float(ctd["future_dv01"]) * qty

    def _fill_options(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.bsm_soa is not None:
            o = self.bsm_soa
            r_eff = o["r"] + self._vec_rate_shift(o["curve_keys"], shock, tenors=o["T"] * 252.0, base_rates=o["r"])
            s_eff = o["S"] * self._vec_spot_mult(o["spot_keys"], o["is_fx"], shock)
            sig_eff = self._vec_vol(o["sigma"], o["vol_keys"], shock)
            pb, _, _, _, _, rb = price_options_batch(
                o["is_call"], o["is_american"], s_eff, o["K"], r_eff, o["q"], o["T"], sig_eff, o["crr_steps"]
            )
            idx, qty = o["indices"], o["qty"]
            if pu_all is not None:
                pu_all[idx] = pb
            pv_all[idx] = pb * qty
            if dv01_all is not None:
                dv01_all[idx] = rb * qty * 1e-4

        if self.b76_soa is not None:
            b7 = self.b76_soa
            r_sh = self._vec_rate_shift(b7["curve_keys"], shock, tenors=b7["T"] * 252.0, base_rates=b7["r"])
            r_eff = b7["r"] + r_sh
            sp_mult = self._vec_spot_mult(b7["spot_keys"], None, shock)
            sig_eff = self._vec_vol(b7["sigma"], b7["vol_keys"], shock)
            f_eff = np.where(b7["is_idi"] != 0, b7["spot_idi"] * sp_mult * np.exp(r_eff * b7["T"]), b7["F"])
            pb, _, _, _, _, rb = price_black76_batch(b7["is_call"], f_eff, b7["K"], r_eff, b7["T"], sig_eff, b7["scale"])
            idx, qty = b7["indices"], b7["qty"]
            if pu_all is not None:
                pu_all[idx] = pb
            pv_all[idx] = pb * qty
            if dv01_all is not None:
                dv01_all[idx] = rb * qty * 1e-4

        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            opt_pos = [self._shock_option_pos(p, shock, self.base_date) for _, p in self.options_items] if not shock.is_zero() else [p for _, p in self.options_items]
            df_opt = price_options_portfolio(opt_pos, self.base_date)
            if pu_all is not None:
                pu_all[opt_idx] = df_opt["price"].to_numpy(dtype=np.float64)
            pv_all[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
            if dv01_all is not None:
                dv01_all[opt_idx] = df_opt["rho"].to_numpy(dtype=np.float64) * df_opt["quantity"].to_numpy(dtype=np.float64) * 1e-4

    @classmethod
    def _shock_option_pos(cls, pos: Dict[str, Any], shock: MarketShock, base_date: Optional[datetime.date] = None) -> Dict[str, Any]:
        out = dict(pos)
        inst = pos["instrument"]
        tk = str(pos.get("ticker", getattr(inst, "ticker", "")))
        sk = str(pos.get("spot_key", pos.get("underlying", tk)))
        vk = str(pos.get("vol_key", pos.get("underlying", tk)))
        ck = str(pos.get("curve_key", "default"))

        t_q = None
        if base_date is not None and hasattr(inst, "du"):
            t_q = np.array([max(1.0, float(inst.du(base_date)))], dtype=np.float64)
        elif base_date is not None and hasattr(inst, "maturity_date"):
            t_q = np.array([max(1.0, float((inst.maturity_date - base_date).days))], dtype=np.float64)
        pre_src = out.get("pre_rate_or_curve")
        if shock.curve_shifts and ck in shock.curve_shifts and isinstance(shock.curve_shifts[ck], Curve):
            if isinstance(pre_src, Curve):
                out["pre_rate_or_curve"] = shock.curve_shifts[ck]
            else:
                r_sh = float(shock.curve_shifts[ck].get_rate(float(t_q[0]) if t_q is not None else 252.0)) - (float(pre_src) if isinstance(pre_src, (int, float)) else 0.0)
                if isinstance(pre_src, (int, float)):
                    out["pre_rate_or_curve"] = float(pre_src) + r_sh
        else:
            r_sh = float(cls._vec_rate_shift([ck], shock, tenors=t_q)[0])
            if isinstance(pre_src, (int, float)) and r_sh != 0.0:
                out["pre_rate_or_curve"] = float(pre_src) + r_sh
            elif isinstance(pre_src, Curve) and r_sh != 0.0:
                from bz_pricing.core.curves import AdditiveCurve, FlatCurve
                out["pre_rate_or_curve"] = AdditiveCurve([pre_src, FlatCurve(r_sh)])
        if "spot" in out:
            ret_s = float(shock.spot_shocks[sk]) if (shock.spot_shocks and sk in shock.spot_shocks) else float(shock.equity_shock)
            out["spot"] = max(1e-8, float(out["spot"]) * (1.0 + ret_s))
        if "spot_ptax" in out:
            ret_fx = float(shock.spot_shocks[sk]) if (shock.spot_shocks and sk in shock.spot_shocks) else float(shock.fx_shock)
            out["spot_ptax"] = max(1e-8, float(out["spot_ptax"]) * (1.0 + ret_fx))
        if isinstance(out.get("vol"), (int, float)):
            v_add = float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0)
            out["vol"] = max(1e-6, float(out["vol"]) * (1.0 + float(shock.vol_rel_shift)) + v_add)
        return out

    def _fill_swaptions(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.swaption_soa is None:
            return
        for model_key, blk in (("bachelier", self.swaption_soa.get("bachelier")), ("black76", self.swaption_soa.get("black76"))):
            if blk is None:
                continue
            f_shifted = blk["F"] + self._vec_rate_shift(blk["curve_keys"], shock, tenors=blk.get("tenor_days"))
            vol_eff = self._vec_vol(blk["vol"], blk["vol_keys"], shock)
            if model_key == "bachelier":
                bp, bd, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df"], blk["T"], vol_eff, blk["scale"])
            else:
                bp, bd, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["T"], vol_eff, blk["scale"])
            idx, qty = blk["indices"], blk["qty"]
            if pu_all is not None:
                pu_all[idx] = bp
            pv_all[idx] = bp * qty
            if dv01_all is not None:
                dv01_all[idx] = bd * qty * 1e-4

    def _fill_capfloors(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        if self.capfloor_soa is None:
            return
        for model_key, blk in (("bachelier", self.capfloor_soa.get("bachelier")), ("black76", self.capfloor_soa.get("black76"))):
            if blk is None:
                continue
            offsets = blk["offsets"]
            counts = np.diff(offsets)
            if len(counts) > 0:
                caplet_cks = [ck for ck, cnt in zip(blk["curve_keys"], counts) for _ in range(int(cnt))]
                r_sh_cap = self._vec_rate_shift(caplet_cks, shock, tenors=blk.get("tenor_days"))
            else:
                r_sh_cap = np.empty(0, dtype=np.float64)
            v_add_cap = np.repeat(
                np.array([float(shock.vol_shift) + float(shock.vol_shifts.get(vk, 0.0) if shock.vol_shifts else 0.0) for vk in blk["vol_keys"]], dtype=np.float64),
                counts,
            ) if len(counts) > 0 else np.empty(0, dtype=np.float64)
            f_shifted = blk["F"] + r_sh_cap
            vol_eff = np.maximum(1e-6, blk["vol"] * (1.0 + float(shock.vol_rel_shift)) + v_add_cap)
            if model_key == "bachelier":
                cp_p, cp_d, _, _, _ = price_bachelier_batch(blk["is_call"], f_shifted, blk["K"], blk["df_pay"], blk["t_fix"], vol_eff, blk["scale"])
            else:
                cp_p, cp_d, _, _, _, _ = price_black76_batch(blk["is_call"], np.maximum(1e-8, f_shifted), blk["K"], blk["zeros"], blk["t_fix"], vol_eff, blk["scale"])
                cp_p = cp_p * blk["df_pay"]
                cp_d = cp_d * blk["df_pay"]

            cap_pu = np.add.reduceat(cp_p, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
            idx, qty = blk["indices"], blk["qty"]
            if pu_all is not None:
                pu_all[idx] = cap_pu
            pv_all[idx] = cap_pu * qty
            if dv01_all is not None:
                cap_dl = np.add.reduceat(cp_d, offsets[:-1]) if len(offsets) > 1 else np.empty(0, dtype=np.float64)
                dv01_all[idx] = cap_dl * qty * 1e-4

    def _fill_custom(
        self,
        shock: MarketShock,
        pu_all: Optional[np.ndarray],
        pv_all: np.ndarray,
        dv01_all: Optional[np.ndarray],
    ) -> None:
        shift = float(shock.rate_shift)
        for batch_fn, b_idx, b_pos, mode in self._custom_batch_specs:
            if mode == "shock":
                df_b = batch_fn(b_pos, self.base_date, shock=shock)
            elif mode == "rate_shift":
                df_b = batch_fn(b_pos, self.base_date, rate_shift=shift)
            else:
                df_b = batch_fn(b_pos, self.base_date)
            if pu_all is not None:
                pu_all[b_idx] = df_b["pu"].to_numpy(dtype=np.float64)
            pv_all[b_idx] = df_b["pv_total"].to_numpy(dtype=np.float64)
            if dv01_all is not None and "dv01_total" in df_b.columns:
                dv01_all[b_idx] = df_b["dv01_total"].to_numpy(dtype=np.float64)

        for idx, pos in self.duck_items:
            row = eval_duck_typed(pos, self.base_date, rate_shift=shift)
            if pu_all is not None:
                pu_all[idx] = float(row["pu"])
            pv_all[idx] = float(row["pv_total"])
            if dv01_all is not None:
                dv01_all[idx] = float(row["dv01_total"])

    def _eval_arrays(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
        cs01_out: Optional[np.ndarray] = None,
        pv_only: bool = False,
        pv_out: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Avalia todos os blocos compilados diretamente em arrays NumPy sem alocar DataFrames."""
        n = self.n_positions
        pv_all = pv_out if pv_out is not None else np.zeros(n, dtype=np.float64)
        if pv_only:
            if pv_out is not None:
                pv_all.fill(0.0)
            if n == 0:
                empty = np.empty(0, dtype=np.float64)
                return empty, pv_all, empty
            sh = self._coerce_shock(rate_shift, shock)
            self._fill_fixed_income(sh, None, pv_all, None)
            self._fill_cds(sh, None, pv_all, None, cs01_all=cs01_out)
            self._fill_callable_bonds(sh, None, pv_all, None, cs01_all=cs01_out)
            self._fill_futures(sh, None, pv_all, None)
            self._fill_options(sh, None, pv_all, None)
            self._fill_swaptions(sh, None, pv_all, None)
            self._fill_capfloors(sh, None, pv_all, None)
            self._fill_custom(sh, None, pv_all, None)
            empty = np.empty(0, dtype=np.float64)
            return empty, pv_all, empty

        pu_all = np.zeros(n, dtype=np.float64)
        dv01_all = np.zeros(n, dtype=np.float64)
        if n == 0:
            return pu_all, pv_all, dv01_all

        sh = self._coerce_shock(rate_shift, shock)
        self._fill_fixed_income(sh, pu_all, pv_all, dv01_all)
        self._fill_cds(sh, pu_all, pv_all, dv01_all, cs01_all=cs01_out)
        self._fill_callable_bonds(sh, pu_all, pv_all, dv01_all, cs01_all=cs01_out)
        self._fill_futures(sh, pu_all, pv_all, dv01_all)
        self._fill_options(sh, pu_all, pv_all, dv01_all)
        self._fill_swaptions(sh, pu_all, pv_all, dv01_all)
        self._fill_capfloors(sh, pu_all, pv_all, dv01_all)
        self._fill_custom(sh, pu_all, pv_all, dv01_all)
        return pu_all, pv_all, dv01_all

    def price_arrays(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna `(pu, pv_total, dv01_total)` em arrays NumPy contíguos sem DataFrame."""
        return self._eval_arrays(rate_shift=rate_shift, shock=shock)

    def price(
        self,
        rate_shift: float = 0.0,
        shock: Optional[Union[MarketShock, Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """Avalia todos os blocos compilados em Cython mantendo a ordem de entrada da carteira."""
        if self.n_positions == 0:
            return pd.DataFrame(columns=["ticker", "classe", "quantity", "pu", "pv_total", "dv01_total"])
        pu_all, pv_all, dv01_all = self._eval_arrays(rate_shift=rate_shift, shock=shock)
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "pu": pu_all,
            "pv_total": pv_all,
            "dv01_total": dv01_all,
        })

    def price_with_shock(self, shock: Union[MarketShock, Dict[str, Any]]) -> pd.DataFrame:
        """Retorna comparação entre o valuation base e o cenário de choque com PnL, DV01 e CS01."""
        sh = self._coerce_shock(0.0, shock)
        if self.n_positions == 0:
            return pd.DataFrame(
                columns=["ticker", "classe", "quantity", "base_pu", "shocked_pu", "base_pv", "shocked_pv", "pnl", "dv01_total", "cs01_total"]
            )
        base_pu, base_pv, _ = self._eval_arrays(0.0)
        cs01_sh = np.zeros(self.n_positions, dtype=np.float64)
        sh_pu, sh_pv, sh_dv01 = self._eval_arrays(shock=sh, cs01_out=cs01_sh)
        return pd.DataFrame({
            "ticker": self.tickers,
            "classe": self.classes,
            "quantity": self.quantities,
            "base_pu": base_pu,
            "shocked_pu": sh_pu,
            "base_pv": base_pv,
            "shocked_pv": sh_pv,
            "pnl": sh_pv - base_pv,
            "dv01_total": sh_dv01,
            "cs01_total": cs01_sh,
        })

    @staticmethod
    def _mat_rate_shift_compact(
        u_curve_keys: Sequence[str],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_curve_keys)
        mat = np.broadcast_to(scen.rate_shift[s0:s1, None], (c, ng)).copy()
        if scen.curve_shifts:
            for g_i, ck in enumerate(u_curve_keys):
                if ck in scen.curve_shifts:
                    mat[:, g_i] = scen.curve_shifts[ck][s0:s1]
        return np.ascontiguousarray(mat, dtype=np.float64)

    @staticmethod
    def _mat_spot_mult_compact(
        u_spot_specs: Sequence[Tuple[int, str]],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_spot_specs)
        mat = np.empty((c, ng), dtype=np.float64)
        fx_v = scen.fx_shock[s0:s1]
        eq_v = scen.equity_shock[s0:s1]
        st_sh = scen.spot_shocks
        for g_i, (is_fx_f, sk) in enumerate(u_spot_specs):
            if st_sh and sk in st_sh:
                mat[:, g_i] = st_sh[sk][s0:s1]
            else:
                mat[:, g_i] = fx_v if is_fx_f else eq_v
        mat += 1.0
        np.maximum(mat, 1e-8, out=mat)
        return mat

    @staticmethod
    def _mat_vol_compact(
        u_vol_specs: Sequence[Tuple[float, str]],
        scen: ScenarioSet,
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_vol_specs)
        mat = np.empty((c, ng), dtype=np.float64)
        v_rel = scen.vol_rel_shift[s0:s1]
        v_sh = scen.vol_shift[s0:s1]
        vl_map = scen.vol_shifts
        for g_i, (base_v, vk) in enumerate(u_vol_specs):
            col = base_v * (1.0 + v_rel) + v_sh
            if vl_map and vk in vl_map:
                col += vl_map[vk][s0:s1]
            mat[:, g_i] = col
        np.maximum(mat, 1e-6, out=mat)
        return mat

    @staticmethod
    def _mat_additive_shift_compact(
        u_keys: Sequence[str],
        base_arr: np.ndarray,
        shift_map: Optional[Dict[str, np.ndarray]],
        s0: int,
        s1: int,
    ) -> np.ndarray:
        c = s1 - s0
        ng = len(u_keys)
        mat = np.broadcast_to(base_arr[s0:s1, None], (c, ng)).copy()
        if shift_map:
            for g_i, key in enumerate(u_keys):
                if key in shift_map:
                    mat[:, g_i] += shift_map[key][s0:s1]
        return np.ascontiguousarray(mat, dtype=np.float64)

    def _prepare_soa_scenario_matrices(self, scen: ScenarioSet, s0: int, s1: int) -> Dict[str, Any]:
        prep: Dict[str, Any] = {}
        c = s1 - s0
        if self.cds_soa is not None:
            cs = self.cds_soa
            prep["cds"] = {
                "r": self._mat_rate_shift_compact(cs["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_additive_shift_compact(cs["u_credit_keys"], scen.spread_shift, scen.spread_shifts, s0, s1),
                "rec": np.ascontiguousarray(scen.recovery_shift[s0:s1, None], dtype=np.float64),
            }
        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            r_T = np.ascontiguousarray(self._mat_rate_shift_compact(cb_blk["u_curve_keys"], scen, s0, s1).T, dtype=np.float64)
            sp_T = np.ascontiguousarray(
                self._mat_additive_shift_compact(cb_blk["u_credit_keys"], scen.spread_shift, scen.spread_shifts, s0, s1).T,
                dtype=np.float64,
            )
            u_vl = cb_blk["u_vol_specs"]
            v_T = np.empty((len(u_vl), c), dtype=np.float64)
            v_rel = scen.vol_rel_shift[s0:s1]
            v_sh = scen.vol_shift[s0:s1]
            vl_map = scen.vol_shifts
            for g_i, (sig_v, vk) in enumerate(u_vl):
                row_v = sig_v * v_rel + v_sh
                if vl_map and vk in vl_map:
                    row_v = row_v + vl_map[vk][s0:s1]
                np.maximum(row_v, 1e-8 - sig_v, out=v_T[g_i])
            prep["callable"] = {"r_T": r_T, "sp_T": sp_T, "v_T": v_T}
        if self.di1_soa is not None:
            d = self.di1_soa
            prep["di1"] = {"r": self._mat_rate_shift_compact(d["u_curve_keys"], scen, s0, s1)}
        if self.sofr_soa is not None:
            sf = self.sofr_soa
            prep["sofr"] = {"r": self._mat_rate_shift_compact(sf["u_curve_keys"], scen, s0, s1)}
        if self.bsm_soa is not None:
            o = self.bsm_soa
            prep["bsm"] = {
                "r": self._mat_rate_shift_compact(o["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_spot_mult_compact(o["u_spot_specs"], scen, s0, s1),
                "v": self._mat_vol_compact(o["u_vol_specs"], scen, s0, s1),
            }
        if self.b76_soa is not None:
            b7 = self.b76_soa
            prep["b76"] = {
                "r": self._mat_rate_shift_compact(b7["u_curve_keys"], scen, s0, s1),
                "sp": self._mat_spot_mult_compact(b7["u_spot_specs"], scen, s0, s1),
                "v": self._mat_vol_compact(b7["u_vol_specs"], scen, s0, s1),
            }
        if self.swaption_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.swaption_soa.get(mk)
                if blk is not None:
                    prep[f"swp_{mk}"] = {
                        "r": self._mat_rate_shift_compact(blk["u_curve_keys"], scen, s0, s1),
                        "v": self._mat_vol_compact(blk["u_vol_specs"], scen, s0, s1),
                    }
        if self.capfloor_soa is not None:
            for mk in ("bachelier", "black76"):
                blk = self.capfloor_soa.get(mk)
                if blk is not None and len(blk["indices"]) > 0:
                    prep[f"cf_{mk}"] = {
                        "r": self._mat_rate_shift_compact(blk["u_curve_keys"], scen, s0, s1),
                        "v_add": self._mat_additive_shift_compact(
                            blk["u_vol_keys"], scen.vol_shift, scen.vol_shifts, s0, s1
                        ),
                    }
        return prep

    def _run_scenarios_chunk(
        self,
        scen: ScenarioSet,
        pv_mat: np.ndarray,
        s0: int,
        s1: int,
        prepared: Optional[Dict[str, Any]] = None,
    ) -> None:
        c = s1 - s0
        if prepared is None:
            prep = self._prepare_soa_scenario_matrices(scen, s0, s1)
            ls0, ls1 = 0, c
        else:
            prep = prepared
            ls0, ls1 = s0, s1

        dst_buf = pv_mat[s0:s1, :]
        if self.cds_soa is not None:
            cs = self.cds_soa
            cp_ = prep["cds"]
            price_cds_scenarios_batch(
                cs["notional_eff"], cs["qty"], cs["running_coupon"], cs["recovery_rate"], cs["side_sign"],
                cs["t_prot_start"], cs["t_prot_end"], cs["t_settle"], cs["acc_alpha"], cs["base_par_spread"],
                cs["accrued_on_default"], cs["half_day_bias"],
                cs["sched_offsets"], cs["sched_t_start"], cs["sched_t_end"], cs["sched_alpha"],
                cs["df_offsets"], cs["df_t_grid"], cs["df_vals"],
                cs["hz_offsets"], cs["hz_t_nodes"], cs["hz_lambdas"],
                cp_["r"][ls0:ls1], cp_["sp"][ls0:ls1], cp_["rec"][ls0:ls1],
                cs["curve_col_idx"], cs["credit_col_idx"], cs["rec_col_idx"],
                cs.get("uniq_inst_indices"), cs.get("inst_to_uniq"),
                cs["indices_i32"], dst_buf,
            )

        if self.callable_soa is not None:
            cb_blk = self.callable_soa
            cb_p = prep["callable"]
            r_T = cb_p["r_T"]
            sp_T = cb_p["sp_T"]
            v_T = cb_p["v_T"]
            for ug in cb_blk["uniq_items"]:
                item = ug["item"]
                members = ug["members"]
                if item["empty"]:
                    for idx_m, _ in members:
                        dst_buf[:, idx_m] = 0.0
                    continue
                r_row = r_T[ug["r_gid"], ls0:ls1]
                sp_row = sp_T[ug["sp_gid"], ls0:ls1]
                v_row = v_T[ug["v_gid"], ls0:ls1]
                if len(members) == 1:
                    idx_m, qty_m = members[0]
                    hw1f_bond_scenarios_batch(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], item["sigma"], item["oas"],
                        r_row, sp_row, v_row, qty_m, dst_buf, idx_m,
                    )
                else:
                    px_vec = hw1f_bond_scenarios_batch(
                        item["t_grid"], item["dfs_grid"], item["cf_grid"],
                        item["call_active"], item["call_dirty"],
                        item["put_active"], item["put_dirty"],
                        item["mean_reversion"], item["sigma"], item["oas"],
                        r_row, sp_row, v_row,
                    )
                    for idx_m, qty_m in members:
                        dst_buf[:, idx_m] = px_vec * qty_m

        if self.di1_soa is not None:
            d = self.di1_soa
            dp = prep["di1"]
            price_di1_scenarios_batch(
                d["rates"], d["dus"], d["qty"], dp["r"][ls0:ls1],
                d["curve_col_idx"], d.get("uniq_inst_indices"), d.get("inst_to_uniq"),
                d["indices_i32"], dst_buf,
            )

        if self.sofr_soa is not None:
            sf = self.sofr_soa
            sp_ = prep["sofr"]
            price_sofr_futures_scenarios_batch(
                sf["t1"], sf["t2"], sf["df_start"], sf["df_end"], sf["accrued"],
                sf["sigma_n"], sf["is_sr1"], sf["mult"], sf["qty"], sf["tau"], sp_["r"][ls0:ls1], 0.0,
                sf["curve_col_idx"], sf.get("uniq_inst_indices"), sf.get("inst_to_uniq"),
                sf["indices_i32"], dst_buf,
            )

        if self.bsm_soa is not None:
            o = self.bsm_soa
            op = prep["bsm"]
            price_options_scenarios_batch(
                o["is_call"], o["is_american"], o["S"], o["K"], o["r"], o["q"], o["T"], o["qty"],
                op["sp"][ls0:ls1], op["r"][ls0:ls1], op["v"][ls0:ls1], o["crr_steps"],
                o["curve_col_idx"], o["spot_col_idx"], o["vol_col_idx"],
                o.get("uniq_inst_indices"), o.get("inst_to_uniq"),
                o["indices_i32"], dst_buf,
            )

        if self.b76_soa is not None:
            b7 = self.b76_soa
            bp = prep["b76"]
            price_black76_scenarios_batch(
                b7["is_call"], b7["F"], b7["spot_idi"], b7["is_idi"], b7["K"], b7["r"], b7["T"],
                b7["scale"], b7["qty"], bp["sp"][ls0:ls1], bp["r"][ls0:ls1], bp["v"][ls0:ls1], 0,
                b7["curve_col_idx"], b7["spot_col_idx"], b7["vol_col_idx"],
                b7.get("uniq_inst_indices"), b7.get("inst_to_uniq"),
                b7["indices_i32"], dst_buf,
            )

        if self.swaption_soa is not None:
            for model_key, blk in (("bachelier", self.swaption_soa.get("bachelier")), ("black76", self.swaption_soa.get("black76"))):
                if blk is None:
                    continue
                sp_blk = prep[f"swp_{model_key}"]
                r_c = sp_blk["r"][ls0:ls1]
                v_c = sp_blk["v"][ls0:ls1]
                if model_key == "bachelier":
                    price_bachelier_scenarios_batch(
                        blk["is_call"], blk["F"], blk["K"], blk["df"], blk["T"], blk["scale"], blk["qty"], r_c, v_c,
                        blk["curve_col_idx"], blk["vol_col_idx"],
                        blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                        blk["indices_i32"], dst_buf,
                    )
                else:
                    price_black76_scenarios_batch(
                        blk["is_call"], blk["F"], blk["zeros"], blk["zeros_i32"],
                        blk["K"], blk["zeros"], blk["T"], blk["scale"], blk["qty"],
                        r_c, r_c, v_c, 1,
                        blk["curve_col_idx"], blk["curve_col_idx"], blk["vol_col_idx"],
                        blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                        blk["indices_i32"], dst_buf,
                    )

        if self.capfloor_soa is not None:
            v_rel_slice = scen.vol_rel_shift[s0:s1]
            for model_key, blk in (("bachelier", self.capfloor_soa.get("bachelier")), ("black76", self.capfloor_soa.get("black76"))):
                if blk is None or len(blk["indices"]) == 0:
                    continue
                cf_p = prep[f"cf_{model_key}"]
                price_capfloor_scenarios_batch(
                    blk["offsets"], blk["is_call"], blk["F"], blk["K"], blk["df_pay"],
                    blk["t_fix"], blk["scale"], blk["vol"], blk["qty"],
                    cf_p["r"][ls0:ls1], cf_p["v_add"][ls0:ls1], v_rel_slice,
                    model_key == "bachelier",
                    blk["curve_col_idx"], blk["vol_add_col_idx"],
                    blk.get("uniq_inst_indices"), blk.get("inst_to_uniq"),
                    blk["indices_i32"], dst_buf,
                )

    def _run_scenarios_vectorized(
        self,
        scen: ScenarioSet,
        pv_mat: np.ndarray,
        chunk_size: int = 1024,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> None:
        m = scen.n_scenarios
        workers = resolve_num_threads(n_jobs)
        n_batches = max(1, int(mp_batches))

        if self.fixed_income is not None and self.fi_indices is not None:
            self.fixed_income._stress_scenarios_into(
                scen,
                out_mat_buf=pv_mat,
                col_indices=self.fi_indices,
                n_jobs=n_jobs,
                mp_batches=n_batches,
                use_cache=use_cache,
            )

        prepared = self._prepare_soa_scenario_matrices(scen, 0, m)
        non_fi_pos = self.n_positions - (len(self.fi_indices) if self.fi_indices is not None else 0)
        heavy_soa = (
            (self.cds_soa is not None and m * len(self.cds_soa["indices"]) >= 500)
            or (self.callable_soa is not None and m * len(self.callable_soa["indices"]) >= 200)
            or (self._n_american_bsm > 0 and m * self._n_american_bsm >= 200)
        )
        if workers > 1 and m >= 2 and (m * max(1, non_fi_pos) >= 50_000 or heavy_soa):
            parts = lin_parts(m, workers * n_batches)
            jobs = [
                {
                    "func": _run_compiled_chunk_molecule,
                    "portfolio": self,
                    "scen": scen,
                    "pv_mat": pv_mat,
                    "s0": int(parts[i - 1]),
                    "s1": int(parts[i]),
                    "prepared": prepared,
                }
                for i in range(1, len(parts))
                if parts[i] > parts[i - 1]
            ]
            process_jobs(jobs, task="portfolio_scenarios_chunk", num_threads=workers, backend="thread")
        else:
            for s0 in range(0, m, chunk_size):
                self._run_scenarios_chunk(scen, pv_mat, s0, min(m, s0 + chunk_size), prepared=prepared)

        has_fallback = bool(self.options_items or self.ust_futures_items or self.custom_batches or self.duck_items)
        if has_fallback:
            if workers > 1 and m >= 8:
                parts_fb = lin_parts(m, workers * n_batches)
                jobs_fb = [
                    {
                        "func": _run_fallback_molecule,
                        "portfolio": self,
                        "scen": scen,
                        "pv_mat": pv_mat,
                        "s0": int(parts_fb[i - 1]),
                        "s1": int(parts_fb[i]),
                    }
                    for i in range(1, len(parts_fb))
                    if parts_fb[i] > parts_fb[i - 1]
                ]
                process_jobs(jobs_fb, task="portfolio_fallback_scenarios", num_threads=workers, backend="thread")
            else:
                _run_fallback_molecule(self, scen, pv_mat, 0, m)

    def _fill_options_exotic_and_other(self, shock: MarketShock, pv_row: np.ndarray) -> None:
        if self.options_items:
            from bz_pricing.instruments.options import price_options_portfolio
            opt_idx = np.asarray([ix for ix, _ in self.options_items], dtype=np.int32)
            opt_pos = [self._shock_option_pos(p, shock, self.base_date) for _, p in self.options_items]
            df_opt = price_options_portfolio(opt_pos, self.base_date)
            pv_row[opt_idx] = df_opt["mtm"].to_numpy(dtype=np.float64)
        if self.ust_futures_items:
            for idx, pos in self.ust_futures_items:
                fut: USTreasuryFuture = pos["instrument"]
                qty = float(pos.get("contracts", pos.get("quantity", 1.0)))
                repo_r = float(pos.get("repo_rate", 0.045)) + float(shock.rate_shift)
                px_fut = pos.get("futures_price")
                if px_fut is None:
                    px_fut = fut.fair_price(self.base_date, repo_rate=repo_r, basket=pos.get("basket"), market_prices=pos.get("market_prices"), delivery_date=pos.get("delivery_date"))
                pv_row[idx] = float(px_fut) * (fut.contract_size / 100.0) * qty
        if self.custom_batches or self.duck_items:
            self._fill_custom(shock, None, pv_row, None)

    def _base_pv_vec(self, use_cache: Optional[bool] = None) -> np.ndarray:
        """Calcula apenas o vetor de PVs base da carteira sem computar gregas descartadas."""
        if self.n_positions == 0:
            return np.zeros(0, dtype=np.float64)
        cache_on = is_cache_enabled(use_cache)
        if cache_on:
            gen = get_cache_generation()
            if gen != self._cache_gen:
                self._base_pv_cache = None
                self._cache_gen = gen
            elif self._base_pv_cache is not None:
                return self._base_pv_cache
        zero_scen = ScenarioSet(names=["BASE"], rate_shift=np.zeros(1, dtype=np.float64))
        buf = np.zeros((1, self.n_positions), dtype=np.float64)
        self._run_scenarios_vectorized(zero_scen, buf, n_jobs=1, use_cache=use_cache)
        pv_vec = buf[0]
        if cache_on:
            self._base_pv_cache = pv_vec
        return pv_vec

    def stress_scenarios(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        chunk_size: int = 1024,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Executa estresse multi-fator com reprecificação integral em lotes Cython (`nogil`) sem DataFrames por cenário."""
        scen_set = scenarios if isinstance(scenarios, ScenarioSet) else ScenarioSet.from_shocks(scenarios)
        m = scen_set.n_scenarios
        base_pv_vec = self._base_pv_vec(use_cache=use_cache)
        base_pv = float(np.sum(base_pv_vec))
        pv_mat = np.zeros((m, self.n_positions), dtype=np.float64)

        if m > 0 and self.n_positions > 0:
            if scen_set.raw_shocks is not None:
                raw_shocks = scen_set.raw_shocks
                workers = resolve_num_threads(n_jobs)
                if workers > 1 and m >= 4:
                    parts = lin_parts(m, workers * max(1, int(mp_batches)))
                    jobs = [
                        {
                            "func": _run_raw_shocks_molecule,
                            "portfolio": self,
                            "raw_shocks": raw_shocks,
                            "pv_mat": pv_mat,
                            "s0": int(parts[i - 1]),
                            "s1": int(parts[i]),
                        }
                        for i in range(1, len(parts))
                        if parts[i] > parts[i - 1]
                    ]
                    process_jobs(jobs, task="portfolio_raw_shocks", num_threads=workers, backend="thread")
                else:
                    _run_raw_shocks_molecule(self, raw_shocks, pv_mat, 0, m)
            else:
                self._run_scenarios_vectorized(
                    scen_set,
                    pv_mat,
                    chunk_size=chunk_size,
                    n_jobs=n_jobs,
                    mp_batches=mp_batches,
                    use_cache=use_cache,
                )

        totals = np.sum(pv_mat, axis=1)
        pnl_mat = pv_mat - base_pv_vec[None, :]
        return {
            "scenario_names": list(scen_set.names),
            "pv_matrix": pv_mat,
            "pnl_matrix": pnl_mat,
            "total_pv_by_scenario": totals,
            "pnl_by_scenario": totals - base_pv,
            "base_pv": base_pv,
        }

    def stress_parallel(
        self,
        shifts: Sequence[float],
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Avalia choques paralelos sem alocar DataFrames por cenário."""
        shifts_arr = np.ascontiguousarray(shifts, dtype=np.float64)
        scen_set = ScenarioSet(
            names=[f"SHIFT_{sh}" for sh in shifts_arr],
            rate_shift=shifts_arr,
        )
        res = self.stress_scenarios(scen_set, n_jobs=n_jobs, mp_batches=mp_batches, use_cache=use_cache)
        res["shifts"] = shifts_arr
        return res


    def var_full_repricing(
        self,
        scenarios: Union[ScenarioSet, Sequence[Union[MarketShock, Dict[str, Any]]]],
        confidence_levels: Sequence[float] = (0.95, 0.99),
        weights: Optional[Sequence[float]] = None,
        n_jobs: int = 1,
        mp_batches: int = 1,
        use_cache: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Calcula VaR, CVaR (Expected Shortfall) e contribuições marginais por reprecificação integral."""
        return _compute_portfolio_var(
            self.stress_scenarios,
            scenarios,
            self.tickers,
            self.classes,
            confidence_levels=confidence_levels,
            weights=weights,
            n_jobs=n_jobs,
            mp_batches=mp_batches,
            use_cache=use_cache,
        )
