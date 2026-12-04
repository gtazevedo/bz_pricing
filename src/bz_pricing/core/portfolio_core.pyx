# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as np

from bz_pricing.core.discount cimport (
    apply_precision_c,
    compounding_factor_c,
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
                comp_f = compounding_factor_c(r, tau, comp, freq, df_tr)
                pv_i = apply_precision_c(cf / comp_f, fl_tr, fl_is_tr)
                total_pv += pv_i
                sum_t_pv += t * pv_i
                sum_mod_pv += modified_duration_weight_c(tau, r, comp, freq) * pv_i
                sum_conv_pv += convexity_weight_c(tau, r, comp, freq) * pv_i

            pu = apply_precision_c(total_pv, pv_tr, True)
            if p_scale != 1.0 or fin_tr >= 0:
                pu = apply_precision_c(pu * p_scale, fin_tr, True)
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
    cdef Py_ssize_t n_scen = rate_shifts.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)

    cdef Py_ssize_t s, k
    cdef int idx, start_i, end_i, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef double shift, basis, qty, t, tau, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale

    with nogil:
        for s in range(n_scen):
            shift = rate_shifts[s]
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

                total_pv = 0.0
                for idx in range(start_i, end_i):
                    t = times[idx]
                    if t <= 0.0:
                        continue
                    tau = t / basis
                    comp_f = compounding_factor_c(rates[idx] + shift, tau, comp, freq, df_tr)
                    pv_i = apply_precision_c(cashflows[idx] / comp_f, fl_tr, fl_is_tr)
                    total_pv += pv_i

                pu = apply_precision_c(total_pv, pv_tr, True)
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_c(pu * p_scale, fin_tr, True)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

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
):
    """
    Reavalia uma carteira CSR de renda fixa sob cenários heterogêneos por ativo (taxas e spreads
    por instrumento em `bond_rate_shifts` ou por fluxo em `flow_rate_shifts`) em Cython (`nogil`).
    """
    cdef Py_ssize_t n_bonds = offsets.shape[0] - 1
    cdef Py_ssize_t n_scen = bond_rate_shifts.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_bonds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)

    cdef Py_ssize_t s, k
    cdef int idx, start_i, end_i, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef bint has_flow_sh = flow_rate_shifts is not None
    cdef double b_shift, basis, qty, t, tau, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale, r_eff

    with nogil:
        for s in range(n_scen):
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
                b_shift = bond_rate_shifts[s, k]

                total_pv = 0.0
                for idx in range(start_i, end_i):
                    t = times[idx]
                    if t <= 0.0:
                        continue
                    tau = t / basis
                    r_eff = rates[idx] + b_shift
                    if has_flow_sh:
                        r_eff += flow_rate_shifts[s, idx]
                    comp_f = compounding_factor_c(r_eff, tau, comp, freq, df_tr)
                    pv_i = apply_precision_c(cashflows[idx] / comp_f, fl_tr, fl_is_tr)
                    total_pv += pv_i

                pu = apply_precision_c(total_pv, pv_tr, True)
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_c(pu * p_scale, fin_tr, True)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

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

    cdef Py_ssize_t idx_f, n_masked = 0
    for idx_f in range(n_flows):
        if flow_mask[idx_f] != 0 and times[idx_f] > 0.0:
            n_masked += 1

    cdef double *r_buf = <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    cdef Py_ssize_t *masked_idx = <Py_ssize_t *>malloc((n_masked if n_masked > 0 else 1) * sizeof(Py_ssize_t))
    cdef double *masked_t = <double *>malloc((n_masked if n_masked > 0 else 1) * sizeof(double))
    cdef double *masked_r = <double *>malloc((n_masked if n_masked > 0 else 1) * sizeof(double))
    if r_buf == NULL or masked_idx == NULL or masked_t == NULL or masked_r == NULL:
        free(r_buf); free(masked_idx); free(masked_t); free(masked_r)
        raise MemoryError("Falha ao alocar buffers para reinterpolação CSR.")

    cdef Py_ssize_t m_pos = 0
    for idx_f in range(n_flows):
        r_buf[idx_f] = base_rates[idx_f] if times[idx_f] > 0.0 else 0.0
        if flow_mask[idx_f] != 0 and times[idx_f] > 0.0:
            masked_idx[m_pos] = idx_f
            masked_t[m_pos] = times[idx_f]
            m_pos += 1

    cdef Py_ssize_t s, k, j
    cdef int start_i, end_i, idx, comp, freq, df_tr, fl_tr, pv_tr, fin_tr
    cdef bint fl_is_tr
    cdef bint has_post = post_scales is not None
    cdef bint has_fin = final_truncs is not None
    cdef bint has_extra = bond_extra_shifts is not None
    cdef double basis, qty, t, tau, r_eff, comp_f, pv_i, total_pv, pu, pv_pos, scen_sum, p_scale, b_ext

    with nogil:
        for s in range(n_scen):
            if n_masked > 0 and n_nodes > 0:
                interp.interpolate_batch_c(
                    masked_t, NULL, n_masked,
                    t_nodes_ptr, &y_nodes_scenarios[s, 0], n_nodes, t_sec_ptr,
                    round_decimals, is_trunc, masked_r,
                )
                for j in range(n_masked):
                    r_buf[masked_idx[j]] = masked_r[j]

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
                for idx in range(start_i, end_i):
                    t = times[idx]
                    if t <= 0.0:
                        continue
                    tau = t / basis
                    r_eff = r_buf[idx] + b_ext
                    comp_f = compounding_factor_c(r_eff, tau, comp, freq, df_tr)
                    pv_i = apply_precision_c(cashflows[idx] / comp_f, fl_tr, fl_is_tr)
                    total_pv += pv_i

                pu = apply_precision_c(total_pv, pv_tr, True)
                if p_scale != 1.0 or fin_tr >= 0:
                    pu = apply_precision_c(pu * p_scale, fin_tr, True)
                pv_pos = pu * qty
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

    free(r_buf); free(masked_idx); free(masked_t); free(masked_r)
    return (out_mat, out_tot)
