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
    const int[:] pre_flow_to_u=None,
    const int[:] pre_u_rep_bond=None,
    const double[:] pre_u_tau=None,
    const double[:] pre_u_base_r=None,
    const int[:] pre_u_df_tr=None,
    const int[:] uniq_bond_indices=None,
    const int[:] bond_to_uniq=None,
    double[:, :] out_mat_buf=None,
    double[:] out_tot_buf=None,
    bint shifts_by_group=False,
    const int[:] col_indices=None,
):
    """
    Reavalia uma carteira CSR de renda fixa sob cenários heterogêneos por ativo (taxas e spreads
    por instrumento em `bond_rate_shifts` ou por fluxo em `flow_rate_shifts`) em Cython (`nogil`).
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_flows = times.shape[0]
    cdef Py_ssize_t n_scen = bond_rate_shifts.shape[0]
    cdef bint use_ext_buf = (out_mat_buf is not None) and (out_tot_buf is not None)
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL
    cdef Py_ssize_t n_cols_out = 0
    cdef Py_ssize_t ci
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef np.ndarray[np.float64_t, ndim=1] out_tot
    cdef double[:, :] out_v
    cdef double[:] out_tot_v

    if shifts_by_group and shift_group_ids is None:
        raise ValueError("shift_group_ids é obrigatório quando shifts_by_group=True.")

    if use_ext_buf:
        n_cols_out = out_mat_buf.shape[1]
        if out_mat_buf.shape[0] < n_scen or out_tot_buf.shape[0] < n_scen:
            raise ValueError("Buffers de saída insuficientes em price_cashflow_matrix_scenarios_csr.")
        if use_col_idx:
            if col_indices.shape[0] != n_bonds:
                raise ValueError("col_indices deve ter tamanho igual ao número de títulos CSR.")
            col_idx_c = col_indices if col_indices.is_c_contig() else np.ascontiguousarray(col_indices, dtype=np.int32)
            for ci in range(n_bonds):
                if col_idx_c[ci] < 0 or col_idx_c[ci] >= n_cols_out:
                    raise IndexError("col_indices fora dos limites do buffer de saída.")
            col_idx_ptr = &col_idx_c[0] if n_bonds > 0 else NULL
        elif n_cols_out < n_bonds:
            raise ValueError("Buffers de saída insuficientes em price_cashflow_matrix_scenarios_csr.")
        out_v = out_mat_buf
        out_tot_v = out_tot_buf
        if n_scen == 0 or n_bonds == 0:
            return (np.asarray(out_mat_buf), np.asarray(out_tot_buf))
    else:
        out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
        out_tot = np.zeros(n_scen, dtype=np.float64)
        if n_scen == 0 or n_bonds == 0:
            return (out_mat, out_tot)
        out_v = out_mat
        out_tot_v = out_tot

    cdef bint has_gid = shift_group_ids is not None
    cdef const int[:] gid_c
    cdef const int *gid_ptr = NULL
    if has_gid and n_bonds > 0:
        gid_c = shift_group_ids if shift_group_ids.is_c_contig() else np.ascontiguousarray(shift_group_ids, dtype=np.int32)
        gid_ptr = &gid_c[0]

    cdef double *taus = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    if taus == NULL:
        raise MemoryError("Falha ao alocar taus no kernel matricial CSR.")

    cdef Py_ssize_t s, k, b_i, n_eval_bonds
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

    cdef bint use_bond_dedup = False
    cdef Py_ssize_t n_ub = 0
    cdef const int[:] ub_c
    cdef const int[:] b2u_c
    cdef const int *ub_idx_ptr = NULL
    cdef const int *b2u_ptr = NULL
    cdef double *uniq_pu = NULL

    if (not has_flow_sh) and (uniq_bond_indices is not None) and (bond_to_uniq is not None):
        n_ub = uniq_bond_indices.shape[0]
        if 0 < n_ub < n_bonds and bond_to_uniq.shape[0] == n_bonds:
            ub_c = uniq_bond_indices if uniq_bond_indices.is_c_contig() else np.ascontiguousarray(uniq_bond_indices, dtype=np.int32)
            b2u_c = bond_to_uniq if bond_to_uniq.is_c_contig() else np.ascontiguousarray(bond_to_uniq, dtype=np.int32)
            uniq_pu = <double *>malloc(n_ub * sizeof(double))
            if uniq_pu == NULL:
                free(taus)
                raise MemoryError("Falha ao alocar uniq_pu no kernel matricial CSR.")
            use_bond_dedup = True
            ub_idx_ptr = &ub_c[0]
            b2u_ptr = &b2u_c[0]

    n_eval_bonds = n_ub if use_bond_dedup else n_bonds

    cdef bint use_dedup = False
    cdef bint owns_dedup = False
    cdef Py_ssize_t n_uniq_e = 0, n_exp_flows = 0, u
    cdef const int *flow_to_u_ptr = NULL
    cdef const int *u_rep_bond_ptr = NULL
    cdef const double *u_tau_ptr = NULL
    cdef const double *u_base_r_ptr = NULL
    cdef const int *u_df_tr_ptr = NULL
    cdef int *own_flow_to_u = NULL
    cdef int *own_u_rep_bond = NULL
    cdef double *own_u_tau = NULL
    cdef double *own_u_base_r = NULL
    cdef int *own_u_df_tr = NULL
    cdef double *u_factor = NULL

    cdef const int[:] pre_f2u_c
    cdef const int[:] pre_rep_c
    cdef const double[:] pre_tau_c
    cdef const double[:] pre_r_c
    cdef const int[:] pre_dftr_c
    cdef int u_idx, g_k, u_id, u_df_tr_v
    cdef dict key_map
    cdef list rep_list, tau_list, rate_list, dftr_list
    cdef tuple d_key

    if (not has_flow_sh) and (n_flows > 0):
        if (
            pre_flow_to_u is not None
            and pre_u_rep_bond is not None
            and pre_u_tau is not None
            and pre_u_base_r is not None
            and pre_u_df_tr is not None
            and pre_flow_to_u.shape[0] == n_flows
            and pre_u_tau.shape[0] > 0
        ):
            n_uniq_e = pre_u_tau.shape[0]
            pre_f2u_c = pre_flow_to_u if pre_flow_to_u.is_c_contig() else np.ascontiguousarray(pre_flow_to_u, dtype=np.int32)
            pre_rep_c = pre_u_rep_bond if pre_u_rep_bond.is_c_contig() else np.ascontiguousarray(pre_u_rep_bond, dtype=np.int32)
            pre_tau_c = pre_u_tau if pre_u_tau.is_c_contig() else np.ascontiguousarray(pre_u_tau, dtype=np.float64)
            pre_r_c = pre_u_base_r if pre_u_base_r.is_c_contig() else np.ascontiguousarray(pre_u_base_r, dtype=np.float64)
            pre_dftr_c = pre_u_df_tr if pre_u_df_tr.is_c_contig() else np.ascontiguousarray(pre_u_df_tr, dtype=np.int32)
            u_factor = <double *>malloc(n_uniq_e * sizeof(double))
            if u_factor == NULL:
                if uniq_pu != NULL: free(uniq_pu)
                free(taus)
                raise MemoryError("Falha ao alocar u_factor no kernel matricial CSR.")
            flow_to_u_ptr = &pre_f2u_c[0]
            u_rep_bond_ptr = &pre_rep_c[0]
            u_tau_ptr = &pre_tau_c[0]
            u_base_r_ptr = &pre_r_c[0]
            u_df_tr_ptr = &pre_dftr_c[0]
            use_dedup = True
        elif (shift_group_ids is not None) and (n_bonds >= 32):
            key_map = {}
            rep_list = []
            tau_list = []
            rate_list = []
            dftr_list = []
            n_exp_flows = 0
            for b_i in range(n_eval_bonds):
                k = ub_idx_ptr[b_i] if use_bond_dedup else b_i
                if compoundings[k] == EXPONENTIAL_B3:
                    g_k = shift_group_ids[k]
                    df_tr = df_truncs[k]
                    start_i = offsets[k]
                    end_i = offsets[k + 1]
                    for idx in range(start_i, end_i):
                        tau = taus[idx]
                        if tau > 0.0:
                            n_exp_flows += 1
                            d_key = (g_k, tau, rates[idx], df_tr)
                            if d_key not in key_map:
                                u_id = len(rep_list)
                                key_map[d_key] = u_id
                                rep_list.append(<int>k)
                                tau_list.append(tau)
                                rate_list.append(rates[idx])
                                dftr_list.append(df_tr)
            n_uniq_e = len(rep_list)
            if 0 < n_uniq_e < n_exp_flows:
                own_flow_to_u = <int *>malloc(n_flows * sizeof(int))
                own_u_rep_bond = <int *>malloc(n_uniq_e * sizeof(int))
                own_u_tau = <double *>malloc(n_uniq_e * sizeof(double))
                own_u_base_r = <double *>malloc(n_uniq_e * sizeof(double))
                own_u_df_tr = <int *>malloc(n_uniq_e * sizeof(int))
                u_factor = <double *>malloc(n_uniq_e * sizeof(double))
                if (
                    own_flow_to_u != NULL and own_u_rep_bond != NULL and own_u_tau != NULL
                    and own_u_base_r != NULL and own_u_df_tr != NULL and u_factor != NULL
                ):
                    owns_dedup = True
                    use_dedup = True
                    for idx in range(n_flows):
                        own_flow_to_u[idx] = -1
                    for b_i in range(n_eval_bonds):
                        k = ub_idx_ptr[b_i] if use_bond_dedup else b_i
                        if compoundings[k] == EXPONENTIAL_B3:
                            g_k = shift_group_ids[k]
                            df_tr = df_truncs[k]
                            start_i = offsets[k]
                            end_i = offsets[k + 1]
                            for idx in range(start_i, end_i):
                                tau = taus[idx]
                                if tau > 0.0:
                                    own_flow_to_u[idx] = <int>key_map[(g_k, tau, rates[idx], df_tr)]
                    for u in range(n_uniq_e):
                        own_u_rep_bond[u] = <int>rep_list[u]
                        own_u_tau[u] = <double>tau_list[u]
                        own_u_base_r[u] = <double>rate_list[u]
                        own_u_df_tr[u] = <int>dftr_list[u]
                    flow_to_u_ptr = own_flow_to_u
                    u_rep_bond_ptr = own_u_rep_bond
                    u_tau_ptr = own_u_tau
                    u_base_r_ptr = own_u_base_r
                    u_df_tr_ptr = own_u_df_tr
                else:
                    if own_flow_to_u != NULL: free(own_flow_to_u)
                    if own_u_rep_bond != NULL: free(own_u_rep_bond)
                    if own_u_tau != NULL: free(own_u_tau)
                    if own_u_base_r != NULL: free(own_u_base_r)
                    if own_u_df_tr != NULL: free(own_u_df_tr)
                    if u_factor != NULL: free(u_factor)
                    own_flow_to_u = NULL; own_u_rep_bond = NULL; own_u_tau = NULL
                    own_u_base_r = NULL; own_u_df_tr = NULL; u_factor = NULL

    with nogil:
        for s in range(n_scen):
            if use_dedup:
                if shifts_by_group:
                    for u in range(n_uniq_e):
                        r_eff = u_base_r_ptr[u] + bond_rate_shifts[s, gid_ptr[u_rep_bond_ptr[u]]]
                        base = 1.0 + r_eff
                        ln1pr = log(base if base > 1e-12 else 1e-12)
                        u_df_tr_v = u_df_tr_ptr[u]
                        if u_df_tr_v < 0:
                            u_factor[u] = exp(-u_tau_ptr[u] * ln1pr)
                        else:
                            u_factor[u] = apply_precision_inline_c(exp(u_tau_ptr[u] * ln1pr), u_df_tr_v, True)
                else:
                    for u in range(n_uniq_e):
                        r_eff = u_base_r_ptr[u] + bond_rate_shifts[s, u_rep_bond_ptr[u]]
                        base = 1.0 + r_eff
                        ln1pr = log(base if base > 1e-12 else 1e-12)
                        u_df_tr_v = u_df_tr_ptr[u]
                        if u_df_tr_v < 0:
                            u_factor[u] = exp(-u_tau_ptr[u] * ln1pr)
                        else:
                            u_factor[u] = apply_precision_inline_c(exp(u_tau_ptr[u] * ln1pr), u_df_tr_v, True)

            scen_sum = 0.0
            for b_i in range(n_eval_bonds):
                k = ub_idx_ptr[b_i] if use_bond_dedup else b_i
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
                b_shift = bond_rate_shifts[s, gid_ptr[k]] if shifts_by_group else bond_rate_shifts[s, k]

                total_pv = 0.0
                if comp == EXPONENTIAL_B3:
                    if use_dedup:
                        if df_tr < 0:
                            if fl_tr < 0:
                                for idx in range(start_i, end_i):
                                    u_idx = flow_to_u_ptr[idx]
                                    if u_idx >= 0:
                                        total_pv += cashflows[idx] * u_factor[u_idx]
                            else:
                                for idx in range(start_i, end_i):
                                    u_idx = flow_to_u_ptr[idx]
                                    if u_idx >= 0:
                                        total_pv += apply_precision_inline_c(cashflows[idx] * u_factor[u_idx], fl_tr, fl_is_tr)
                        else:
                            if fl_tr < 0:
                                for idx in range(start_i, end_i):
                                    u_idx = flow_to_u_ptr[idx]
                                    if u_idx >= 0:
                                        total_pv += cashflows[idx] / u_factor[u_idx]
                            else:
                                for idx in range(start_i, end_i):
                                    u_idx = flow_to_u_ptr[idx]
                                    if u_idx >= 0:
                                        total_pv += apply_precision_inline_c(cashflows[idx] / u_factor[u_idx], fl_tr, fl_is_tr)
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
                if use_bond_dedup:
                    uniq_pu[b_i] = pu
                else:
                    pv_pos = pu * quantities[k]
                    out_v[s, col_idx_ptr[k] if use_col_idx else k] = pv_pos
                    scen_sum += pv_pos

            if use_bond_dedup:
                if use_col_idx:
                    for k in range(n_bonds):
                        pv_pos = uniq_pu[b2u_ptr[k]] * quantities[k]
                        out_v[s, col_idx_ptr[k]] = pv_pos
                        scen_sum += pv_pos
                else:
                    for k in range(n_bonds):
                        pv_pos = uniq_pu[b2u_ptr[k]] * quantities[k]
                        out_v[s, k] = pv_pos
                        scen_sum += pv_pos
            out_tot_v[s] = scen_sum

    if owns_dedup:
        if own_flow_to_u != NULL: free(own_flow_to_u)
        if own_u_rep_bond != NULL: free(own_u_rep_bond)
        if own_u_tau != NULL: free(own_u_tau)
        if own_u_base_r != NULL: free(own_u_base_r)
        if own_u_df_tr != NULL: free(own_u_df_tr)
    if u_factor != NULL: free(u_factor)
    if uniq_pu != NULL: free(uniq_pu)
    free(taus)
    return (np.asarray(out_mat_buf), np.asarray(out_tot_buf)) if use_ext_buf else (out_mat, out_tot)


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
    const double[::1] pre_uniq_t=None,
    const int[:] pre_flow_to_uniq=None,
    const int[:] uniq_bond_indices=None,
    const int[:] bond_to_uniq=None,
    double[:, :] out_mat_buf=None,
    double[:] out_tot_buf=None,
    const int[:] col_indices=None,
):
    """
    Reinterpola nós de curva para M cenários e reavalia toda a carteira CSR em passagem
    única `nogil` sem aquisições de GIL ou reconstrução de objetos Python.
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_flows = times.shape[0]
    cdef Py_ssize_t n_scen = y_nodes_scenarios.shape[0]
    cdef int n_nodes = <int>t_nodes.shape[0]
    cdef bint use_ext_buf = (out_mat_buf is not None) and (out_tot_buf is not None)
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL
    cdef Py_ssize_t n_cols_out = 0
    cdef Py_ssize_t ci
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef np.ndarray[np.float64_t, ndim=1] out_tot
    cdef double[:, :] out_v
    cdef double[:] out_tot_v

    if use_ext_buf:
        n_cols_out = out_mat_buf.shape[1]
        if out_mat_buf.shape[0] < n_scen or out_tot_buf.shape[0] < n_scen:
            raise ValueError("Buffers de saída insuficientes em reinterpolate_and_price_curve_scenarios_csr.")
        if use_col_idx:
            if col_indices.shape[0] != n_bonds:
                raise ValueError("col_indices deve ter tamanho igual ao número de títulos CSR.")
            col_idx_c = col_indices if col_indices.is_c_contig() else np.ascontiguousarray(col_indices, dtype=np.int32)
            for ci in range(n_bonds):
                if col_idx_c[ci] < 0 or col_idx_c[ci] >= n_cols_out:
                    raise IndexError("col_indices fora dos limites do buffer de saída.")
            col_idx_ptr = &col_idx_c[0] if n_bonds > 0 else NULL
        elif n_cols_out < n_bonds:
            raise ValueError("Buffers de saída insuficientes em reinterpolate_and_price_curve_scenarios_csr.")
        out_v = out_mat_buf
        out_tot_v = out_tot_buf
        if n_scen == 0 or n_bonds == 0:
            return (np.asarray(out_mat_buf), np.asarray(out_tot_buf))
    else:
        out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
        out_tot = np.zeros(n_scen, dtype=np.float64)
        if n_scen == 0 or n_bonds == 0:
            return (out_mat, out_tot)
        out_v = out_mat
        out_tot_v = out_tot

    cdef bint has_t_sec = (t_sec_nodes is not None)
    cdef const double[::1] t_sec_c = (t_sec_nodes if t_sec_nodes.is_c_contig() else np.ascontiguousarray(t_sec_nodes, dtype=np.float64)) if has_t_sec else None
    cdef const double *t_nodes_ptr = &t_nodes[0] if n_nodes > 0 else NULL
    cdef const double *t_sec_ptr = &t_sec_c[0] if (has_t_sec and n_nodes > 0) else NULL

    cdef Py_ssize_t idx_f, j
    cdef Py_ssize_t n_uniq = 0
    cdef const double *uniq_t_ptr = NULL
    cdef const int *flow_to_uniq_ptr = NULL
    cdef int *own_flow_to_uniq = NULL
    cdef bint owns_flow_map = False
    cdef const double[::1] uniq_t_c
    cdef const int[::1] pre_f2u_c
    cdef np.ndarray[np.npy_intp, ndim=1] masked_pos
    cdef np.ndarray[np.float64_t, ndim=1] uniq_t
    cdef np.ndarray[np.npy_intp, ndim=1] inv_idx

    if (pre_uniq_t is not None) and (pre_flow_to_uniq is not None) and (pre_flow_to_uniq.shape[0] == n_flows):
        n_uniq = pre_uniq_t.shape[0]
        uniq_t_c = pre_uniq_t
        uniq_t_ptr = &uniq_t_c[0] if n_uniq > 0 else NULL
        if n_flows > 0:
            pre_f2u_c = pre_flow_to_uniq if pre_flow_to_uniq.is_c_contig() else np.ascontiguousarray(pre_flow_to_uniq, dtype=np.int32)
            flow_to_uniq_ptr = &pre_f2u_c[0]
    else:
        masked_pos = np.flatnonzero((np.asarray(flow_mask) != 0) & (np.asarray(times) > 0.0))
        uniq_t = np.empty(0, dtype=np.float64)
        inv_idx = np.empty(0, dtype=np.intp)
        if masked_pos.shape[0] > 0:
            uniq_t, inv_idx = np.unique(np.asarray(times, dtype=np.float64)[masked_pos], return_inverse=True)
            uniq_t = np.ascontiguousarray(uniq_t, dtype=np.float64)
            n_uniq = uniq_t.shape[0]
        uniq_t_c = uniq_t if n_uniq > 0 else np.empty(1, dtype=np.float64)
        uniq_t_ptr = &uniq_t_c[0] if n_uniq > 0 else NULL
        own_flow_to_uniq = <int *>malloc((n_flows if n_flows > 0 else 1) * sizeof(int))
        if own_flow_to_uniq == NULL:
            raise MemoryError("Falha ao alocar flow_to_uniq para reinterpolação CSR.")
        owns_flow_map = True
        for idx_f in range(n_flows):
            own_flow_to_uniq[idx_f] = -1
        for j in range(masked_pos.shape[0]):
            own_flow_to_uniq[masked_pos[j]] = <int>inv_idx[j]
        flow_to_uniq_ptr = own_flow_to_uniq

    cdef bint has_extra = bond_extra_shifts is not None
    cdef bint use_bond_dedup = False
    cdef Py_ssize_t n_ub = 0, b_i, n_eval_bonds
    cdef const int[:] ub_c
    cdef const int[:] b2u_c
    cdef const int *ub_idx_ptr = NULL
    cdef const int *b2u_ptr = NULL
    cdef double *uniq_pu = NULL

    if (not has_extra) and (uniq_bond_indices is not None) and (bond_to_uniq is not None):
        n_ub = uniq_bond_indices.shape[0]
        if 0 < n_ub < n_bonds and bond_to_uniq.shape[0] == n_bonds:
            ub_c = uniq_bond_indices if uniq_bond_indices.is_c_contig() else np.ascontiguousarray(uniq_bond_indices, dtype=np.int32)
            b2u_c = bond_to_uniq if bond_to_uniq.is_c_contig() else np.ascontiguousarray(bond_to_uniq, dtype=np.int32)
            uniq_pu = <double *>malloc(n_ub * sizeof(double))
            if uniq_pu == NULL:
                if owns_flow_map and own_flow_to_uniq != NULL: free(own_flow_to_uniq)
                raise MemoryError("Falha ao alocar uniq_pu para reinterpolação CSR.")
            use_bond_dedup = True
            ub_idx_ptr = &ub_c[0]
            b2u_ptr = &b2u_c[0]

    n_eval_bonds = n_ub if use_bond_dedup else n_bonds

    cdef double *taus = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    cdef double *uniq_r = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    cdef double *uniq_df252 = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    cdef double *uniq_cf252 = <double *>malloc((n_uniq if n_uniq > 0 else 1) * sizeof(double))
    if taus == NULL or uniq_r == NULL or uniq_df252 == NULL or uniq_cf252 == NULL:
        if owns_flow_map and own_flow_to_uniq != NULL: free(own_flow_to_uniq)
        if uniq_pu != NULL: free(uniq_pu)
        free(taus); free(uniq_r); free(uniq_df252); free(uniq_cf252)
        raise MemoryError("Falha ao alocar buffers para reinterpolação CSR.")

    cdef Py_ssize_t s, k
    cdef int start_i, end_i, idx, u_idx, comp, freq, df_tr, fl_tr, pv_tr, fin_tr, common_df_tr
    cdef bint fl_is_tr, has_prev, use_precomp_252, need_df252, need_cf252
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef double inv_252 = 1.0 / 252.0
    cdef double basis, inv_basis, tau, tau_u, r_eff, prev_r, ln1pr, base, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale, b_ext

    with nogil:
        for k in range(n_bonds):
            basis = day_count_bases[k]
            inv_basis = 1.0 / (basis if basis > 0.0 else 252.0)
            start_i = offsets[k]
            end_i = offsets[k + 1]
            for idx in range(start_i, end_i):
                taus[idx] = times[idx] * inv_basis

        use_precomp_252 = (not has_extra) and (n_uniq > 0) and (n_nodes > 0)
        need_df252 = False
        need_cf252 = False
        common_df_tr = -1
        if use_precomp_252:
            for b_i in range(n_eval_bonds):
                k = ub_idx_ptr[b_i] if use_bond_dedup else b_i
                if compoundings[k] == EXPONENTIAL_B3:
                    basis = day_count_bases[k]
                    if basis <= 0.0:
                        basis = 252.0
                    if fabs(basis - 252.0) < 1e-9:
                        df_tr = df_truncs[k]
                        if df_tr < 0:
                            need_df252 = True
                        else:
                            need_cf252 = True
                            if common_df_tr == -1:
                                common_df_tr = df_tr
                            elif common_df_tr != df_tr:
                                common_df_tr = -2

        for s in range(n_scen):
            if n_uniq > 0 and n_nodes > 0:
                interp.interpolate_batch_c(
                    uniq_t_ptr, NULL, n_uniq,
                    t_nodes_ptr, &y_nodes_scenarios[s, 0], n_nodes, t_sec_ptr,
                    round_decimals, is_trunc, uniq_r,
                )
                if use_precomp_252 and (need_df252 or need_cf252):
                    for j in range(n_uniq):
                        base = 1.0 + uniq_r[j]
                        ln1pr = log(base if base > 1e-12 else 1e-12)
                        tau_u = uniq_t_ptr[j] * inv_252
                        if need_df252:
                            uniq_df252[j] = exp(-tau_u * ln1pr)
                        if need_cf252:
                            comp_f = exp(tau_u * ln1pr)
                            if common_df_tr >= 0:
                                comp_f = apply_precision_inline_c(comp_f, common_df_tr, True)
                            uniq_cf252[j] = comp_f

            scen_sum = 0.0
            for b_i in range(n_eval_bonds):
                k = ub_idx_ptr[b_i] if use_bond_dedup else b_i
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
                b_ext = bond_extra_shifts[s, k] if has_extra else 0.0

                total_pv = 0.0
                if comp == EXPONENTIAL_B3:
                    if use_precomp_252 and fabs(basis - 252.0) < 1e-9:
                        for idx in range(start_i, end_i):
                            tau = taus[idx]
                            if tau <= 0.0:
                                continue
                            u_idx = flow_to_uniq_ptr[idx] if flow_to_uniq_ptr != NULL else -1
                            if u_idx >= 0:
                                if df_tr < 0:
                                    pv_i = cashflows[idx] * uniq_df252[u_idx]
                                elif df_tr == common_df_tr:
                                    pv_i = cashflows[idx] / uniq_cf252[u_idx]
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
                            u_idx = flow_to_uniq_ptr[idx] if flow_to_uniq_ptr != NULL else -1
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
                        u_idx = flow_to_uniq_ptr[idx] if flow_to_uniq_ptr != NULL else -1
                        r_eff = (uniq_r[u_idx] if u_idx >= 0 else base_rates[idx]) + b_ext
                        comp_f = compounding_factor_inline_c(r_eff, tau, comp, freq, df_tr)
                        pv_i = cashflows[idx] / comp_f
                        if fl_tr >= 0:
                            pv_i = apply_precision_inline_c(pv_i, fl_tr, fl_is_tr)
                        total_pv += pv_i

                pu = apply_precision_inline_c(total_pv, pv_tr, True) if pv_tr >= 0 else total_pv
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_inline_c(pu * p_scale, fin_tr, True) if fin_tr >= 0 else (pu * p_scale)
                if use_bond_dedup:
                    uniq_pu[b_i] = pu
                else:
                    pv_pos = pu * quantities[k]
                    out_v[s, col_idx_ptr[k] if use_col_idx else k] = pv_pos
                    scen_sum += pv_pos

            if use_bond_dedup:
                if use_col_idx:
                    for k in range(n_bonds):
                        pv_pos = uniq_pu[b2u_ptr[k]] * quantities[k]
                        out_v[s, col_idx_ptr[k]] = pv_pos
                        scen_sum += pv_pos
                else:
                    for k in range(n_bonds):
                        pv_pos = uniq_pu[b2u_ptr[k]] * quantities[k]
                        out_v[s, k] = pv_pos
                        scen_sum += pv_pos
            out_tot_v[s] = scen_sum

    if owns_flow_map and own_flow_to_uniq != NULL:
        free(own_flow_to_uniq)
    if uniq_pu != NULL:
        free(uniq_pu)
    free(taus); free(uniq_r); free(uniq_df252); free(uniq_cf252)
    return (np.asarray(out_mat_buf), np.asarray(out_tot_buf)) if use_ext_buf else (out_mat, out_tot)
