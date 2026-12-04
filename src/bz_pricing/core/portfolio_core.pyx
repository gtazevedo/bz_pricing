# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport exp, fabs, log
from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as np

from bz_pricing.core.conventions cimport CONTINUOUS, EXPONENTIAL_B3, SIMPLE_LINEAR
from bz_pricing.core.discount cimport (
    apply_precision_c,
    apply_precision_inline_c,
    compounding_factor_c,
    compounding_factor_inline_c,
    convexity_weight_c,
    modified_duration_weight_c,
)
from bz_pricing.core.interpolators cimport Interpolator


cpdef tuple price_cashflow_portfolio_csr(
    const int[:] offsets,
    const double[:] times,
    const double[:] cashflows,
    const double[:] rates,
    const double[:] day_count_bases,
    const int[:] compoundings,
    const int[:] freqs,
    const int[:] df_truncs,
    const int[:] flow_truncs,
    const int[:] flow_is_truncs,
    const int[:] pv_truncs,
    const double[:] quantities,
    double rate_shift=0.0,
    const double[:] post_scales=None,
    const int[:] final_truncs=None,
):
    """
    Avalia em passagem única uma carteira heterogênea de títulos de renda fixa
    em formato CSR (Compressed Sparse Row) em Cython (`nogil`), retornando
    (pu, pv_total, duration, macaulay_duration, modified_duration, dv01_total, convexity).
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef np.ndarray[np.float64_t, ndim=1] out_pu = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_pv_pos = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_dur = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_mac = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_mod = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_dv01 = np.zeros(n_bonds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_conv = np.zeros(n_bonds, dtype=np.float64)

    cdef Py_ssize_t k
    cdef int idx, start_i, end_i, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef double basis, qty, t, cf, r, tau, comp_f, pv_i, p_scale
    cdef double total_pv, sum_t_pv, sum_mod_pv, sum_conv_pv, pu, dur, mac_d, mod_d

    with nogil:
        for k in range(n_bonds):
            start_i = offsets[k]
            end_i = offsets[k + 1]
            basis = day_count_bases[k]
            if basis <= 0.0:
                basis = 252.0
            comp = compoundings[k]
            freq = freqs[k] if freqs[k] > 0 else 1
            df_tr = df_truncs[k]
            fl_tr = flow_truncs[k]
            fl_is_tr = (flow_is_truncs[k] != 0)
            pv_tr = pv_truncs[k]
            fin_tr = final_truncs[k] if has_fin else -1
            p_scale = post_scales[k] if has_post else 1.0
            qty = quantities[k]

            total_pv = 0.0
            sum_t_pv = 0.0
            sum_mod_pv = 0.0
            sum_conv_pv = 0.0

            for idx in range(start_i, end_i):
                t = times[idx]
                if t <= 0.0:
                    continue
                cf = cashflows[idx]
                r = rates[idx] + rate_shift
                tau = t / basis
                comp_f = compounding_factor_inline_c(r, tau, comp, freq, df_tr)
                pv_i = cf / comp_f
                if fl_tr >= 0:
                    pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                total_pv += pv_i
                sum_t_pv += t * pv_i
                sum_mod_pv += modified_duration_weight_c(tau, r, comp, freq) * pv_i
                sum_conv_pv += convexity_weight_c(tau, r, comp, freq) * pv_i

            pu = apply_precision_inline_c(total_pv, pv_tr, True) if pv_tr >= 0 else total_pv
            if p_scale != 1.0 or fin_tr >= 0:
                pu = apply_precision_inline_c(pu * p_scale, fin_tr, True) if fin_tr >= 0 else (pu * p_scale)
            out_pu[k] = pu
            out_pv_pos[k] = pu * qty
            if total_pv > 0.0:
                dur = sum_t_pv / total_pv
                mac_d = dur / basis
                mod_d = sum_mod_pv / total_pv
                out_dur[k] = dur
                out_mac[k] = mac_d
                out_mod[k] = mod_d
                out_dv01[k] = (pu * qty) * mod_d * 1e-4
                out_conv[k] = sum_conv_pv / total_pv

    return (out_pu, out_pv_pos, out_dur, out_mac, out_mod, out_dv01, out_conv)


cpdef tuple price_cashflow_scenarios_csr(
    const int[:] offsets,
    const double[:] times,
    const double[:] cashflows,
    const double[:] rates,
    const double[:] day_count_bases,
    const int[:] compoundings,
    const int[:] freqs,
    const int[:] df_truncs,
    const int[:] flow_truncs,
    const int[:] flow_is_truncs,
    const int[:] pv_truncs,
    const double[:] quantities,
    const double[:] rate_shifts,
    const double[:] post_scales=None,
    const int[:] final_truncs=None,
):
    """
    Reavalia uma carteira CSR completa sob múltiplos choques paralelos de taxa em Cython (`nogil`),
    retornando a matriz de valores presentes por cenário (n_scenarios, n_bonds) e os totais por cenário.
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_flows = times.shape[0]
    cdef Py_ssize_t n_scen = rate_shifts.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)
    if n_scen == 0 or n_bonds == 0:
        return (out_mat, out_tot)

    cdef double *taus = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    if taus == NULL:
        raise MemoryError("Falha ao alocar taus no kernel CSR.")

    cdef Py_ssize_t s, k
    cdef int idx, start_i, end_i, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr, has_prev
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef double shift, basis, inv_basis, qty, tau, r_eff, prev_r, ln1pr, base, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale

    with nogil:
        for k in range(n_bonds):
            basis = day_count_bases[k]
            inv_basis = 1.0 / (basis if basis > 0.0 else 252.0)
            start_i = offsets[k]
            end_i = offsets[k + 1]
            for idx in range(start_i, end_i):
                taus[idx] = times[idx] * inv_basis

        for s in range(n_scen):
            shift = rate_shifts[s]
            scen_sum = 0.0
            for k in range(n_bonds):
                start_i = offsets[k]
                end_i = offsets[k + 1]
                comp = compoundings[k]
                freq = freqs[k] if freqs[k] > 0 else 1
                df_tr = df_truncs[k]
                fl_tr = flow_truncs[k]
                fl_is_tr = (flow_is_truncs[k] != 0)
                pv_tr = pv_truncs[k]
                fin_tr = final_truncs[k] if has_fin else -1
                p_scale = post_scales[k] if has_post else 1.0
                qty = quantities[k]

                total_pv = 0.0
                if comp == EXPONENTIAL_B3:
                    has_prev = False
                    prev_r = 0.0
                    ln1pr = 0.0
                    for idx in range(start_i, end_i):
                        tau = taus[idx]
                        if tau <= 0.0:
                            continue
                        r_eff = rates[idx] + shift
                        if not has_prev or r_eff != prev_r:
                            base = 1.0 + r_eff
                            ln1pr = log(base if base > 1e-12 else 1e-12)
                            prev_r = r_eff
                            has_prev = True
                        if df_tr < 0:
                            pv_i = cashflows[idx] * exp(-tau * ln1pr)
                        else:
                            comp_f = apply_precision_inline_c(exp(tau * ln1pr), df_tr, True)
                            pv_i = cashflows[idx] / comp_f
                        if fl_tr >= 0:
                            pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                        total_pv += pv_i
                else:
                    for idx in range(start_i, end_i):
                        tau = taus[idx]
                        if tau <= 0.0:
                            continue
                        comp_f = compounding_factor_inline_c(rates[idx] + shift, tau, comp, freq, df_tr)
                        pv_i = cashflows[idx] / comp_f
                        if fl_tr >= 0:
                            pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                        total_pv += pv_i

                pu = apply_precision_inline_c(total_pv, pv_tr, True) if pv_tr >= 0 else total_pv
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_inline_c(pu * p_scale, fin_tr, True) if fin_tr >= 0 else (pu * p_scale)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

    free(taus)
    return (out_mat, out_tot)


cpdef tuple price_cashflow_matrix_scenarios_csr(
    const int[:] offsets,
    const double[:] times,
    const double[:] cashflows,
    const double[:] rates,
    const double[:] day_count_bases,
    const int[:] compoundings,
    const int[:] freqs,
    const int[:] df_truncs,
    const int[:] flow_truncs,
    const int[:] flow_is_truncs,
    const int[:] pv_truncs,
    const double[:] quantities,
    const double[:, :] bond_rate_shifts,
    const double[:] post_scales=None,
    const int[:] final_truncs=None,
    const double[:, :] flow_rate_shifts=None,
    const int[:] shift_group_ids=None,
):
    """
    Reavalia uma carteira CSR de renda fixa sob cenários heterogêneos por ativo (taxas e spreads
    por instrumento em `bond_rate_shifts` ou por fluxo em `flow_rate_shifts`) em Cython (`nogil`).
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_flows = times.shape[0]
    cdef Py_ssize_t n_scen = bond_rate_shifts.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)
    if n_scen == 0 or n_bonds == 0:
        return (out_mat, out_tot)

    cdef double *taus = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    if taus == NULL:
        raise MemoryError("Falha ao alocar taus no kernel matricial CSR.")

    cdef Py_ssize_t s, k
    cdef int idx, start_i, end_i, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr, has_prev
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef bint has_flow_sh = flow_rate_shifts is not None
    cdef double b_shift, basis, inv_basis, qty, tau, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale, r_eff, prev_r, ln1pr, base

    with nogil:
        for k in range(n_bonds):
            basis = day_count_bases[k]
            inv_basis = 1.0 / (basis if basis > 0.0 else 252.0)
            start_i = offsets[k]
            end_i = offsets[k + 1]
            for idx in range(start_i, end_i):
                taus[idx] = times[idx] * inv_basis

    cdef bint use_dedup = False
    cdef Py_ssize_t n_uniq_e = 0, n_exp_flows = 0, u
    cdef int *flow_to_u = NULL
    cdef int *u_rep_bond = NULL
    cdef double *u_tau = NULL
    cdef double *u_base_r = NULL
    cdef double *u_df = NULL
    cdef double *u_cf = NULL

    cdef np.ndarray exp_idx_arr
    cdef np.ndarray exp_bond_arr
    cdef np.ndarray keys_rec
    cdef np.ndarray uniq_pos_idx
    cdef np.ndarray inv_u
    cdef int[::1] grp_flow
    cdef double[::1] tau_flow, r_flow
    cdef Py_ssize_t[::1] exp_pos_v
    cdef int[::1] exp_b_v
    cdef int u_idx

    if (not has_flow_sh) and (shift_group_ids is not None) and (n_bonds >= 32) and (n_flows > 0):
        exp_pos_list = []
        exp_bond_list = []
        for k in range(n_bonds):
            if compoundings[k] == EXPONENTIAL_B3:
                start_i = offsets[k]
                end_i = offsets[k + 1]
                for idx in range(start_i, end_i):
                    if taus[idx] > 0.0:
                        exp_pos_list.append(idx)
                        exp_bond_list.append(k)
        n_exp_flows = len(exp_pos_list)
        if n_exp_flows > 0:
            exp_idx_arr = np.asarray(exp_pos_list, dtype=np.intp)
            exp_bond_arr = np.asarray(exp_bond_list, dtype=np.int32)
            keys_rec = np.empty(n_exp_flows, dtype=[("g", np.int32), ("t", np.float64), ("r", np.float64)])
            keys_rec["g"] = np.asarray(shift_group_ids, dtype=np.int32)[exp_bond_arr]
            tau_np = np.empty(n_exp_flows, dtype=np.float64)
            tau_flow = tau_np
            exp_pos_v = exp_idx_arr
            for u in range(n_exp_flows):
                tau_flow[u] = taus[exp_pos_v[u]]
            keys_rec["t"] = tau_np
            keys_rec["r"] = np.asarray(rates, dtype=np.float64)[exp_idx_arr]
            _, uniq_pos_idx, inv_u = np.unique(keys_rec, return_index=True, return_inverse=True)
            n_uniq_e = uniq_pos_idx.shape[0]
            if n_uniq_e < n_exp_flows:
                flow_to_u = <int *>malloc(n_flows * sizeof(int))
                u_rep_bond = <int *>malloc(n_uniq_e * sizeof(int))
                u_tau = <double *>malloc(n_uniq_e * sizeof(double))
                u_base_r = <double *>malloc(n_uniq_e * sizeof(double))
                u_df = <double *>malloc(n_uniq_e * sizeof(double))
                u_cf = <double *>malloc(n_uniq_e * sizeof(double))
                if (flow_to_u != NULL and u_rep_bond != NULL and u_tau != NULL and
                        u_base_r != NULL and u_df != NULL and u_cf != NULL):
                    use_dedup = True
                    for idx in range(n_flows):
                        flow_to_u[idx] = -1
                    for u in range(n_exp_flows):
                        flow_to_u[exp_pos_v[u]] = <int>inv_u[u]
                    exp_b_v = exp_bond_arr
                    for u in range(n_uniq_e):
                        idx = <int>uniq_pos_idx[u]
                        u_rep_bond[u] = exp_b_v[idx]
                        u_tau[u] = tau_flow[idx]
                        u_base_r[u] = rates[exp_pos_v[idx]]
                else:
                    free(flow_to_u); free(u_rep_bond); free(u_tau); free(u_base_r); free(u_df); free(u_cf)
                    flow_to_u = NULL; u_rep_bond = NULL; u_tau = NULL; u_base_r = NULL; u_df = NULL; u_cf = NULL

    with nogil:
        for s in range(n_scen):
            if use_dedup:
                for u in range(n_uniq_e):
                    r_eff = u_base_r[u] + bond_rate_shifts[s, u_rep_bond[u]]
                    base = 1.0 + r_eff
                    ln1pr = log(base if base > 1e-12 else 1e-12)
                    u_df[u] = exp(-u_tau[u] * ln1pr)
                    u_cf[u] = exp(u_tau[u] * ln1pr)

            scen_sum = 0.0
            for k in range(n_bonds):
                start_i = offsets[k]
                end_i = offsets[k + 1]
                comp = compoundings[k]
                freq = freqs[k] if freqs[k] > 0 else 1
                df_tr = df_truncs[k]
                fl_tr = flow_truncs[k]
                fl_is_tr = (flow_is_truncs[k] != 0)
                pv_tr = pv_truncs[k]
                fin_tr = final_truncs[k] if has_fin else -1
                p_scale = post_scales[k] if has_post else 1.0
                qty = quantities[k]
                b_shift = bond_rate_shifts[s, k]

                total_pv = 0.0
                if comp == EXPONENTIAL_B3:
                    if use_dedup:
                        for idx in range(start_i, end_i):
                            u_idx = flow_to_u[idx]
                            if u_idx < 0:
                                continue
                            if df_tr < 0:
                                pv_i = cashflows[idx] * u_df[u_idx]
                            else:
                                comp_f = apply_precision_inline_c(u_cf[u_idx], df_tr, True)
                                pv_i = cashflows[idx] / comp_f
                            if fl_tr >= 0:
                                pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                            total_pv += pv_i
                    else:
                        has_prev = False
                        prev_r = 0.0
                        ln1pr = 0.0
                        for idx in range(start_i, end_i):
                            tau = taus[idx]
                            if tau <= 0.0:
                                continue
                            r_eff = rates[idx] + b_shift
                            if has_flow_sh:
                                r_eff += flow_rate_shifts[s, idx]
                            if not has_prev or r_eff != prev_r:
                                base = 1.0 + r_eff
                                ln1pr = log(base if base > 1e-12 else 1e-12)
                                prev_r = r_eff
                                has_prev = True
                            if df_tr < 0:
                                pv_i = cashflows[idx] * exp(-tau * ln1pr)
                            else:
                                comp_f = apply_precision_inline_c(exp(tau * ln1pr), df_tr, True)
                                pv_i = cashflows[idx] / comp_f
                            if fl_tr >= 0:
                                pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                            total_pv += pv_i
                else:
                    for idx in range(start_i, end_i):
                        tau = taus[idx]
                        if tau <= 0.0:
                            continue
                        r_eff = rates[idx] + b_shift
                        if has_flow_sh:
                            r_eff += flow_rate_shifts[s, idx]
                        comp_f = compounding_factor_inline_c(r_eff, tau, comp, freq, df_tr)
                        pv_i = cashflows[idx] / comp_f
                        if fl_tr >= 0:
                            pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                        total_pv += pv_i

                pu = apply_precision_inline_c(total_pv, pv_tr, True) if pv_tr >= 0 else total_pv
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_inline_c(pu * p_scale, fin_tr, True) if fin_tr >= 0 else (pu * p_scale)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

    if flow_to_u != NULL: free(flow_to_u)
    if u_rep_bond != NULL: free(u_rep_bond)
    if u_tau != NULL: free(u_tau)
    if u_base_r != NULL: free(u_base_r)
    if u_df != NULL: free(u_df)
    if u_cf != NULL: free(u_cf)
    free(taus)
    return (out_mat, out_tot)


cpdef tuple reinterpolate_and_price_curve_scenarios_csr(
    const int[:] offsets,
    const double[:] times,
    const double[:] cashflows,
    const double[:] base_rates,
    const double[:] day_count_bases,
    const int[:] compoundings,
    const int[:] freqs,
    const int[:] df_truncs,
    const int[:] flow_truncs,
    const int[:] flow_is_truncs,
    const int[:] pv_truncs,
    const double[:] quantities,
    const int[:] flow_mask,
    const double[::1] t_nodes,
    const double[:, ::1] y_nodes_scenarios,
    Interpolator interp,
    const double[:] t_sec_nodes=None,
    int round_decimals=-1,
    bint is_trunc=False,
    const double[:] post_scales=None,
    const int[:] final_truncs=None,
    const double[:, :] bond_extra_shifts=None,
):
    """
    Reinterpola nós de curva para M cenários e reavalia toda a carteira CSR em passagem
    única `nogil` sem aquisições de GIL ou reconstrução de objetos Python.
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_flows = times.shape[0]
    cdef Py_ssize_t n_scen = y_nodes_scenarios.shape[0]
    cdef int n_nodes = <int>t_nodes.shape[0]

    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)
    if n_scen == 0 or n_bonds == 0:
        return (out_mat, out_tot)

    cdef bint has_t_sec = (t_sec_nodes is not None)
    cdef const double[::1] t_sec_c = np.ascontiguousarray(t_sec_nodes, dtype=np.float64) if has_t_sec else None
    cdef const double *t_nodes_ptr = &t_nodes[0] if n_nodes > 0 else NULL
    cdef const double *t_sec_ptr = &t_sec_c[0] if (has_t_sec and n_nodes > 0) else NULL

    cdef Py_ssize_t idx_f
    cdef np.ndarray[np.npy_intp, ndim=1] masked_pos = np.flatnonzero((np.asarray(flow_mask) != 0) & (np.asarray(times) > 0.0))
    cdef np.ndarray[np.float64_t, ndim=1] uniq_t = np.empty(0, dtype=np.float64)
    cdef np.ndarray[np.npy_intp, ndim=1] inv_idx = np.empty(0, dtype=np.intp)
    cdef Py_ssize_t n_uniq = 0
    if masked_pos.shape[0] > 0:
        uniq_t, inv_idx = np.unique(np.asarray(times, dtype=np.float64)[masked_pos], return_inverse=True)
        uniq_t = np.ascontiguousarray(uniq_t, dtype=np.float64)
        n_uniq = uniq_t.shape[0]

    cdef const double[::1] uniq_t_c = uniq_t if n_uniq > 0 else np.empty(1, dtype=np.float64)
    cdef const double *uniq_t_ptr = &uniq_t_c[0] if n_uniq > 0 else NULL

    cdef int *flow_to_uniq = <int *>malloc((n_flows if n_flows > 0 else 1) * sizeof(int))
    cdef double *taus = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    cdef double *uniq_r = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    cdef double *uniq_df252 = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    cdef double *uniq_cf252 = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    if flow_to_uniq == NULL or taus == NULL or uniq_r == NULL or uniq_df252 == NULL or uniq_cf252 == NULL:
        free(flow_to_uniq); free(taus); free(uniq_r); free(uniq_df252); free(uniq_cf252)
        raise MemoryError("Falha ao alocar buffers para reinterpolação CSR.")

    for idx_f in range(n_flows):
        flow_to_uniq[idx_f] = -1
    cdef Py_ssize_t j
    for j in range(masked_pos.shape[0]):
        flow_to_uniq[masked_pos[j]] = <int>inv_idx[j]

    cdef Py_ssize_t s, k
    cdef int start_i, end_i, idx, u_idx, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr, has_prev, use_precomp_252
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef bint has_extra = bond_extra_shifts is not None
    cdef double inv_252 = 1.0 / 252.0
    cdef double basis, inv_basis, qty, tau, tau_u, r_eff, prev_r, ln1pr, base, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale, b_ext

    with nogil:
        for k in range(n_bonds):
            basis = day_count_bases[k]
            inv_basis = 1.0 / (basis if basis > 0.0 else 252.0)
            start_i = offsets[k]
            end_i = offsets[k + 1]
            for idx in range(start_i, end_i):
                taus[idx] = times[idx] * inv_basis

        use_precomp_252 = (not has_extra) and (n_uniq > 0) and (n_nodes > 0)
        for s in range(n_scen):
            if n_uniq > 0 and n_nodes > 0:
                interp.interpolate_batch_c(
                    uniq_t_ptr, NULL, n_uniq,
                    t_nodes_ptr, &y_nodes_scenarios[s, 0], n_nodes, t_sec_ptr,
                    round_decimals, is_trunc, uniq_r,
                )
                if use_precomp_252:
                    for j in range(n_uniq):
                        base = 1.0 + uniq_r[j]
                        ln1pr = log(base if base > 1e-12 else 1e-12)
                        tau_u = uniq_t_ptr[j] * inv_252
                        uniq_df252[j] = exp(-tau_u * ln1pr)
                        uniq_cf252[j] = exp(tau_u * ln1pr)

            scen_sum = 0.0
            for k in range(n_bonds):
                start_i = offsets[k]
                end_i = offsets[k + 1]
                basis = day_count_bases[k]
                if basis <= 0.0:
                    basis = 252.0
                comp = compoundings[k]
                freq = freqs[k] if freqs[k] > 0 else 1
                df_tr = df_truncs[k]
                fl_tr = flow_truncs[k]
                fl_is_tr = (flow_is_truncs[k] != 0)
                pv_tr = pv_truncs[k]
                fin_tr = final_truncs[k] if has_fin else -1
                p_scale = post_scales[k] if has_post else 1.0
                qty = quantities[k]
                b_ext = bond_extra_shifts[s, k] if has_extra else 0.0

                total_pv = 0.0
                if comp == EXPONENTIAL_B3:
                    if use_precomp_252 and fabs(basis - 252.0) < 1e-9:
                        for idx in range(start_i, end_i):
                            tau = taus[idx]
                            if tau <= 0.0:
                                continue
                            u_idx = flow_to_uniq[idx]
                            if u_idx >= 0:
                                if df_tr < 0:
                                    pv_i = cashflows[idx] * uniq_df252[u_idx]
                                else:
                                    comp_f = apply_precision_inline_c(uniq_cf252[u_idx], df_tr, True)
                                    pv_i = cashflows[idx] / comp_f
                            else:
                                base = 1.0 + base_rates[idx]
                                ln1pr = log(base if base > 1e-12 else 1e-12)
                                if df_tr < 0:
                                    pv_i = cashflows[idx] * exp(-tau * ln1pr)
                                else:
                                    comp_f = apply_precision_inline_c(exp(tau * ln1pr), df_tr, True)
                                    pv_i = cashflows[idx] / comp_f
                            if fl_tr >= 0:
                                pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                            total_pv += pv_i
                    else:
                        has_prev = False
                        prev_r = 0.0
                        ln1pr = 0.0
                        for idx in range(start_i, end_i):
                            tau = taus[idx]
                            if tau <= 0.0:
                                continue
                            u_idx = flow_to_uniq[idx]
                            r_eff = (uniq_r[u_idx] if u_idx >= 0 else base_rates[idx]) + b_ext
                            if not has_prev or r_eff != prev_r:
                                base = 1.0 + r_eff
                                ln1pr = log(base if base > 1e-12 else 1e-12)
                                prev_r = r_eff
                                has_prev = True
                            if df_tr < 0:
                                pv_i = cashflows[idx] * exp(-tau * ln1pr)
                            else:
                                comp_f = apply_precision_inline_c(exp(tau * ln1pr), df_tr, True)
                                pv_i = cashflows[idx] / comp_f
                            if fl_tr >= 0:
                                pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                            total_pv += pv_i
                else:
                    for idx in range(start_i, end_i):
                        tau = taus[idx]
                        if tau <= 0.0:
                            continue
                        u_idx = flow_to_uniq[idx]
                        r_eff = (uniq_r[u_idx] if u_idx >= 0 else base_rates[idx]) + b_ext
                        comp_f = compounding_factor_inline_c(r_eff, tau, comp, freq, df_tr)
                        pv_i = cashflows[idx] / comp_f
                        if fl_tr >= 0:
                            pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                        total_pv += pv_i

                pu = apply_precision_inline_c(total_pv, pv_tr, True) if pv_tr >= 0 else total_pv
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_inline_c(pu * p_scale, fin_tr, True) if fin_tr >= 0 else (pu * p_scale)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

    free(flow_to_uniq); free(taus); free(uniq_r); free(uniq_df252); free(uniq_cf252)
    return (out_mat, out_tot)
