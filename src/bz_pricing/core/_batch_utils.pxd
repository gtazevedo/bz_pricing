# cython: language_level=3


cdef inline const int[:] _as_contig_i32(const int[:] arr):
    if arr is None:
        return None
    if arr.is_c_contig():
        return arr
    import numpy as np
    return np.ascontiguousarray(arr, dtype=np.int32)


cdef inline const double[:] _as_contig_f64(const double[:] arr):
    if arr is None:
        return None
    if arr.is_c_contig():
        return arr
    import numpy as np
    return np.ascontiguousarray(arr, dtype=np.float64)


cdef inline const int[:] _validate_ext_buf_and_cols(
    double[:, :] out_mat_buf,
    const int[:] col_indices,
    Py_ssize_t n_scen,
    Py_ssize_t n_inst,
    str fn_name,
):
    """Valida dimensões de `out_mat_buf` e `col_indices`, retornando visão `int32` contígua."""
    cdef Py_ssize_t n_cols_out = out_mat_buf.shape[1]
    if out_mat_buf.shape[0] < n_scen:
        raise ValueError(f"Buffer de saída insuficiente em {fn_name}.")
    cdef const int[:] col_idx_c
    cdef Py_ssize_t ci
    if col_indices is not None:
        if col_indices.shape[0] != n_inst:
            raise ValueError("col_indices deve ter tamanho igual ao número de instrumentos.")
        col_idx_c = _as_contig_i32(col_indices)
        for ci in range(n_inst):
            if col_idx_c[ci] < 0 or col_idx_c[ci] >= n_cols_out:
                raise IndexError("col_indices fora dos limites do buffer de saída.")
        return col_idx_c
    if n_cols_out < n_inst:
        raise ValueError(f"Buffer de saída insuficiente em {fn_name}.")
    return None


cdef inline tuple _prepare_dedup_views(
    const int[:] uniq_inst_indices,
    const int[:] inst_to_uniq,
    Py_ssize_t n_inst,
):
    """Valida e normaliza mapeamentos de deduplicação, retornando `(use_dedup, n_ub, ub_c, i2u_c)`."""
    if uniq_inst_indices is None or inst_to_uniq is None:
        return (False, 0, None, None)
    cdef Py_ssize_t n_ub = uniq_inst_indices.shape[0]
    if not (0 < n_ub < n_inst and inst_to_uniq.shape[0] == n_inst):
        return (False, 0, None, None)
    return (True, n_ub, _as_contig_i32(uniq_inst_indices), _as_contig_i32(inst_to_uniq))


cdef inline void _scatter_dedup_row_c(
    double[:, :] out_v,
    Py_ssize_t s,
    Py_ssize_t n_inst,
    const double *uniq_vals,
    const int *i2u_ptr,
    const double *mult_ptr,
    bint use_col_idx,
    const int *col_idx_ptr,
) noexcept nogil:
    """Espalha linha de preços únicos multiplicados por `mult_ptr` no buffer de cenários."""
    cdef Py_ssize_t j
    if use_col_idx:
        for j in range(n_inst):
            out_v[s, col_idx_ptr[j]] = uniq_vals[i2u_ptr[j]] * mult_ptr[j]
    else:
        for j in range(n_inst):
            out_v[s, j] = uniq_vals[i2u_ptr[j]] * mult_ptr[j]


cdef inline double _scatter_dedup_row_sum_c(
    double[:, :] out_v,
    Py_ssize_t s,
    Py_ssize_t n_inst,
    const double *uniq_vals,
    const int *i2u_ptr,
    const double *mult_ptr,
    bint use_col_idx,
    const int *col_idx_ptr,
) noexcept nogil:
    """Espalha linha de preços únicos no buffer de cenários e retorna o somatório da linha."""
    cdef Py_ssize_t j
    cdef double pv_pos, scen_sum = 0.0
    if use_col_idx:
        for j in range(n_inst):
            pv_pos = uniq_vals[i2u_ptr[j]] * mult_ptr[j]
            out_v[s, col_idx_ptr[j]] = pv_pos
            scen_sum += pv_pos
    else:
        for j in range(n_inst):
            pv_pos = uniq_vals[i2u_ptr[j]] * mult_ptr[j]
            out_v[s, j] = pv_pos
            scen_sum += pv_pos
    return scen_sum
