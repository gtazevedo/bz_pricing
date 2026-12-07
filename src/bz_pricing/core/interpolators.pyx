# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
from libc.math cimport pow, log, log1p, exp, expm1, fabs, sqrt
from libc.stdlib cimport malloc, free

from bz_pricing.core.conventions cimport (
    DayCountConvention,
    CompoundingType,
    EXPONENTIAL_B3,
    SIMPLE_LINEAR,
    COMPOUND_ANNUAL,
    CONTINUOUS,
)
from bz_pricing.core._batch_utils cimport _as_contig_f64
from bz_pricing.core.discount cimport (
    apply_precision_inline_c,
    coerce_compounding as _coerce_compounding,
    compounding_name,
    ln_df_to_rate_inline_c,
    rate_to_ln_df_inline_c,
)
from bz_pricing.core.interpolators cimport EXTRAP_FLAT, EXTRAP_FLAT_FORWARD, EXTRAP_LINEAR


cdef inline bint _is_non_decreasing(const double *a, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t k
    for k in range(1, n):
        if a[k] < a[k - 1]:
            return False
    return True


cdef inline Py_ssize_t _lower_bound(const double *a, Py_ssize_t lo, Py_ssize_t hi, double target) noexcept nogil:
    cdef Py_ssize_t mid
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        if a[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


cdef inline Py_ssize_t _upper_bound(const double *a, Py_ssize_t lo, Py_ssize_t hi, double target) noexcept nogil:
    cdef Py_ssize_t mid
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        if a[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


cdef inline int _find_interval_branchless(double t, const double *starts, int n_intervals) noexcept nogil:
    """Retorna o maior índice `i` em `[0, n_intervals - 1]` com `starts[i] <= t` sem desvios dependentes de dados."""
    cdef int lo = 0
    cdef int length = n_intervals
    cdef int half
    while length > 1:
        half = length >> 1
        lo += half * (starts[lo + half] <= t)
        length -= half
    return lo


cdef inline double _eval_linear360_seg(
    double tv,
    double ts,
    int idx,
    const double *t_nodes,
    const double *y_nodes,
    const double *dc_nodes,
    const double *f_nodes,
    const double *inv_dt,
    const double *inv_dc,
    bint has_sec_nodes,
) noexcept nogil:
    cdef double dc1 = dc_nodes[idx]
    cdef double dc2 = dc_nodes[idx + 1]
    if ts == 0.0:
        ts = (dc1 + (dc2 - dc1) * ((tv - t_nodes[idx]) * inv_dt[idx])) if has_sec_nodes else tv
    if dc1 == dc2:
        return y_nodes[idx]
    if ts == 0.0:
        ts = 1.0
    cdef double fwd = f_nodes[idx] + (f_nodes[idx + 1] - f_nodes[idx]) * ((ts - dc1) * inv_dc[idx])
    return (fwd * 360.0) / ts


cdef inline void _apply_precision_batch_c(double *out, Py_ssize_t n, int round_decimals, bint is_trunc) noexcept nogil:
    if round_decimals < 0:
        return
    cdef Py_ssize_t k
    for k in range(n):
        out[k] = apply_precision_inline_c(out[k], round_decimals, is_trunc)


cdef inline int _find_interval(double t, const double *t_nodes, int n_nodes, int extrap_left, int extrap_right) noexcept nogil:
    """
    Retorna:
      -1 se deve retornar y_nodes[0] (n_nodes <= 1 ou extrapolação flat à esquerda)
      -2 se deve retornar y_nodes[n_nodes - 1] (extrapolação flat à direita)
      i >= 0 indicando o intervalo [t_nodes[i], t_nodes[i+1]] via busca binária O(log n).
    """
    if n_nodes <= 1:
        return -1
    if t <= t_nodes[0]:
        if extrap_left == EXTRAP_FLAT:
            return -1
        return 0
    if t >= t_nodes[n_nodes - 1]:
        if extrap_right == EXTRAP_FLAT:
            return -2
        return n_nodes - 2

    cdef int lo = 0
    cdef int hi = n_nodes - 2
    cdef int mid
    while lo <= hi:
        mid = (lo + hi) >> 1
        if t < t_nodes[mid]:
            hi = mid - 1
        elif t > t_nodes[mid + 1]:
            lo = mid + 1
        else:
            return mid
    return lo


cdef inline int _find_interval_hinted(
    double t,
    const double *t_nodes,
    int n_nodes,
    int extrap_left,
    int extrap_right,
    int *last_idx,
) noexcept nogil:
    """Busca o intervalo [t_nodes[i], t_nodes[i+1]] em O(1) amortizado para grades ordenadas."""
    if n_nodes <= 1:
        return -1
    if t <= t_nodes[0]:
        return -1 if extrap_left == EXTRAP_FLAT else 0
    if t >= t_nodes[n_nodes - 1]:
        return -2 if extrap_right == EXTRAP_FLAT else (n_nodes - 2)

    cdef int h = last_idx[0]
    if h >= 0 and h <= n_nodes - 2:
        if t >= t_nodes[h] and t <= t_nodes[h + 1]:
            return h
        if h + 1 <= n_nodes - 2 and t >= t_nodes[h + 1] and t <= t_nodes[h + 2]:
            last_idx[0] = h + 1
            return h + 1

    cdef int lo = 0
    cdef int hi = n_nodes - 2
    cdef int mid
    while lo <= hi:
        mid = (lo + hi) >> 1
        if t < t_nodes[mid]:
            hi = mid - 1
        elif t > t_nodes[mid + 1]:
            lo = mid + 1
        else:
            last_idx[0] = mid
            return mid
    last_idx[0] = lo
    return lo


cdef inline int _find_segment_tau_hinted(double tau, const double *xs, int hi_max, int *last_idx) noexcept nogil:
    """Busca o segmento [xs[idx], xs[idx+1]] em `0..hi_max` com dica O(1)."""
    cdef int h = last_idx[0]
    if h >= 0 and h <= hi_max:
        if tau >= xs[h] and tau <= xs[h + 1]:
            return h
        if h + 1 <= hi_max and tau >= xs[h + 1] and tau <= xs[h + 2]:
            last_idx[0] = h + 1
            return h + 1
    cdef int lo = 0
    cdef int hi = hi_max
    cdef int mid
    while lo <= hi:
        mid = (lo + hi) >> 1
        if tau < xs[mid]:
            hi = mid - 1
        elif tau > xs[mid + 1]:
            lo = mid + 1
        else:
            last_idx[0] = mid
            return mid
    last_idx[0] = hi_max
    return hi_max


cdef void _build_logcubic_arrays_c(
    const double *t_nodes,
    const double *y_nodes,
    int n_nodes,
    double day_count_basis,
    int compounding,
    int freq,
    int m,
    double *xs,
    double *ys,
    double *h,
    double *d,
    double *slopes,
) noexcept nogil:
    cdef bint prepend_zero = (t_nodes[0] > 0.0)
    cdef int offset = 1 if prepend_zero else 0
    cdef int i
    if prepend_zero:
        xs[0] = 0.0
        ys[0] = 0.0
    for i in range(n_nodes):
        xs[i + offset] = t_nodes[i] / day_count_basis
        ys[i + offset] = rate_to_ln_df_inline_c(y_nodes[i], xs[i + offset], compounding, freq)

    cdef double w1, w2, alpha, beta, r2, sc, span_2
    if m == 2:
        span_2 = xs[1] - xs[0]
        if span_2 < 1e-12:
            span_2 = 1e-12
        d[0] = (ys[1] - ys[0]) / span_2
        slopes[0] = d[0]
        slopes[1] = d[0]
    elif m > 2:
        for i in range(m - 1):
            h[i] = xs[i + 1] - xs[i]
            d[i] = (ys[i + 1] - ys[i]) / h[i] if h[i] > 1e-12 else 0.0

        for i in range(1, m - 1):
            if d[i - 1] * d[i] <= 0.0:
                slopes[i] = 0.0
            else:
                w1 = 2.0 * h[i] + h[i - 1]
                w2 = h[i] + 2.0 * h[i - 1]
                slopes[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

        span_2 = h[0] + h[1]
        if span_2 < 1e-12:
            span_2 = 1e-12
        slopes[0] = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / span_2
        if slopes[0] * d[0] <= 0.0:
            slopes[0] = 0.0
        elif fabs(slopes[0]) > 3.0 * fabs(d[0]):
            slopes[0] = 3.0 * d[0]

        span_2 = h[m - 2] + h[m - 3]
        if span_2 < 1e-12:
            span_2 = 1e-12
        slopes[m - 1] = ((2.0 * h[m - 2] + h[m - 3]) * d[m - 2] - h[m - 2] * d[m - 3]) / span_2
        if slopes[m - 1] * d[m - 2] <= 0.0:
            slopes[m - 1] = 0.0
        elif fabs(slopes[m - 1]) > 3.0 * fabs(d[m - 2]):
            slopes[m - 1] = 3.0 * d[m - 2]

        for i in range(m - 1):
            if fabs(d[i]) < 1e-15:
                slopes[i] = 0.0
                slopes[i + 1] = 0.0
            else:
                alpha = slopes[i] / d[i]
                beta = slopes[i + 1] / d[i]
                r2 = alpha * alpha + beta * beta
                if r2 > 9.0:
                    sc = 3.0 / sqrt(r2)
                    slopes[i] = sc * alpha * d[i]
                    slopes[i + 1] = sc * beta * d[i]


cdef inline void _eval_logcubic_from_arrays_c(
    double t,
    double day_count_basis,
    int compounding,
    int freq,
    int extrap_right,
    int m,
    const double *y_nodes,
    int n_nodes,
    const double *xs,
    const double *ys,
    const double *h,
    const double *d,
    const double *slopes,
    int *last_idx,
    double *out_ln_df,
    double *out_fwd,
) noexcept nogil:
    if m == 1:
        out_ln_df[0] = 0.0
        if out_fwd != NULL:
            out_fwd[0] = 0.0
        return
    cdef double tau = t / day_count_basis
    if m == 2:
        out_ln_df[0] = ys[0] + d[0] * (tau - xs[0])
        if out_fwd != NULL:
            out_fwd[0] = -d[0]
        return
    if tau <= 0.0:
        out_ln_df[0] = 0.0
        if out_fwd != NULL:
            out_fwd[0] = -slopes[0]
        return
    cdef double ln_v, dlndf, dh00, dh10, dh01, dh11
    if tau >= xs[m - 1]:
        if extrap_right == EXTRAP_FLAT:
            ln_v = rate_to_ln_df_inline_c(y_nodes[n_nodes - 1], tau, compounding, freq)
            out_ln_df[0] = ln_v
            if out_fwd != NULL:
                out_fwd[0] = -ln_v / tau
            return
        out_ln_df[0] = ys[m - 1] + slopes[m - 1] * (tau - xs[m - 1])
        if out_fwd != NULL:
            out_fwd[0] = -slopes[m - 1]
        return

    cdef int idx = _find_segment_tau_hinted(tau, xs, m - 2, last_idx)
    cdef double h_seg = h[idx]
    cdef double u = (tau - xs[idx]) / h_seg if h_seg > 1e-12 else 0.0
    cdef double u2 = u * u
    cdef double u3 = u2 * u
    cdef double h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    cdef double h10 = u3 - 2.0 * u2 + u
    cdef double h01 = -2.0 * u3 + 3.0 * u2
    cdef double h11 = u3 - u2

    ln_v = ys[idx] * h00 + h_seg * slopes[idx] * h10 + ys[idx + 1] * h01 + h_seg * slopes[idx + 1] * h11
    out_ln_df[0] = ln_v
    if out_fwd != NULL:
        dh00 = (6.0 * u2 - 6.0 * u) / h_seg if h_seg > 1e-12 else 0.0
        dh10 = 3.0 * u2 - 4.0 * u + 1.0
        dh01 = (-6.0 * u2 + 6.0 * u) / h_seg if h_seg > 1e-12 else 0.0
        dh11 = 3.0 * u2 - 2.0 * u
        dlndf = ys[idx] * dh00 + h_seg * slopes[idx] * dh10 + ys[idx + 1] * dh01 + h_seg * slopes[idx + 1] * dh11
        out_fwd[0] = -dlndf


cdef void _build_monotone_convex_arrays_c(
    const double *t_nodes,
    const double *y_nodes,
    int n_nodes,
    double day_count_basis,
    int compounding,
    int freq,
    bint enforce_positivity,
    int start_idx,
    int m,
    double *taus,
    double *zcum,
    double *fd,
    double *fnodes,
) noexcept nogil:
    cdef double min_fd = 1e99
    cdef double w1, w2, span
    cdef int i
    taus[0] = 0.0
    zcum[0] = 0.0
    fd[0] = 0.0
    fnodes[0] = 0.0
    for i in range(1, m):
        taus[i] = t_nodes[start_idx + i - 1] / day_count_basis
        zcum[i] = -rate_to_ln_df_inline_c(y_nodes[start_idx + i - 1], taus[i], compounding, freq)
        span = taus[i] - taus[i - 1]
        fd[i] = (zcum[i] - zcum[i - 1]) / span if span > 1e-12 else 0.0
        if fd[i] < min_fd:
            min_fd = fd[i]

    if m > 2:
        for i in range(1, m - 1):
            span = taus[i + 1] - taus[i - 1]
            if span > 1e-12:
                w1 = (taus[i] - taus[i - 1]) / span
                w2 = (taus[i + 1] - taus[i]) / span
                fnodes[i] = w1 * fd[i + 1] + w2 * fd[i]
            else:
                fnodes[i] = fd[i]

        fnodes[0] = fd[1] - 0.5 * (fnodes[1] - fd[1])
        fnodes[m - 1] = fd[m - 1] - 0.5 * (fnodes[m - 2] - fd[m - 1])

        if enforce_positivity and min_fd >= 0.0:
            if fnodes[0] < 0.0:
                fnodes[0] = 0.0
            elif fnodes[0] > 2.0 * fd[1]:
                fnodes[0] = 2.0 * fd[1]

            for i in range(1, m - 1):
                w1 = 2.0 * fd[i] if fd[i] < fd[i + 1] else 2.0 * fd[i + 1]
                if fnodes[i] < 0.0:
                    fnodes[i] = 0.0
                elif fnodes[i] > w1:
                    fnodes[i] = w1

            if fnodes[m - 1] < 0.0:
                fnodes[m - 1] = 0.0
            elif fnodes[m - 1] > 2.0 * fd[m - 1]:
                fnodes[m - 1] = 2.0 * fd[m - 1]


cdef inline void _eval_monotone_convex_from_arrays_c(
    double t,
    double day_count_basis,
    int compounding,
    int freq,
    int extrap_right,
    int m,
    const double *y_nodes,
    int n_nodes,
    const double *taus,
    const double *zcum,
    const double *fd,
    const double *fnodes,
    int *last_idx,
    double *out_ln_df,
    double *out_fwd,
) noexcept nogil:
    cdef double tau = t / day_count_basis
    if m <= 1:
        out_ln_df[0] = 0.0
        out_fwd[0] = 0.0
        return
    if m == 2:
        out_ln_df[0] = -fd[1] * tau
        out_fwd[0] = fd[1]
        return
    if tau <= 0.0:
        out_ln_df[0] = 0.0
        out_fwd[0] = fnodes[0]
        return

    cdef double cum_int, inst_fwd, h_seg, x, g0, g1, g_x, G_x, eta, u, A, denom, fd_seg
    if tau >= taus[m - 1]:
        if extrap_right == EXTRAP_FLAT:
            cum_int = -rate_to_ln_df_inline_c(y_nodes[n_nodes - 1], tau, compounding, freq)
            out_ln_df[0] = -cum_int
            out_fwd[0] = fnodes[m - 1]
            return
        cum_int = zcum[m - 1] + fnodes[m - 1] * (tau - taus[m - 1])
        out_ln_df[0] = -cum_int
        out_fwd[0] = fnodes[m - 1]
        return

    cdef int seg_idx = _find_segment_tau_hinted(tau, taus, m - 2, last_idx) + 1
    h_seg = taus[seg_idx] - taus[seg_idx - 1]
    if h_seg <= 1e-12:
        out_ln_df[0] = -zcum[seg_idx]
        out_fwd[0] = fnodes[seg_idx]
        return

    x = (tau - taus[seg_idx - 1]) / h_seg
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0

    fd_seg = fd[seg_idx]
    g0 = fnodes[seg_idx - 1] - fd_seg
    g1 = fnodes[seg_idx] - fd_seg

    if fabs(g0) < 1e-15 and fabs(g1) < 1e-15:
        g_x = 0.0
        G_x = 0.0
    elif (g0 > 0.0 and -2.0 * g0 <= g1 and g1 <= -0.5 * g0) or (g0 < 0.0 and -0.5 * g0 <= g1 and g1 <= -2.0 * g0):
        g_x = g0 + (-4.0 * g0 - 2.0 * g1) * x + (3.0 * g0 + 3.0 * g1) * x * x
        G_x = g0 * x + (-2.0 * g0 - g1) * x * x + (g0 + g1) * x * x * x
    elif (g0 > 0.0 and -0.5 * g0 < g1 and g1 < 0.0) or (g0 < 0.0 and 0.0 < g1 and g1 < -0.5 * g0):
        eta = (3.0 * g1) / (g1 - g0)
        if eta < 1e-12:
            g_x = g1
            G_x = 0.0
        elif x < eta:
            u = (eta - x) / eta
            g_x = g1 + (g0 - g1) * u * u
            G_x = g1 * x + (eta / 3.0) * (g0 - g1) * (1.0 - u * u * u)
        else:
            g_x = g1
            G_x = g1 * x + (eta / 3.0) * (g0 - g1)
    elif (g0 > 0.0 and g1 < -2.0 * g0) or (g0 < 0.0 and g1 > -2.0 * g0):
        eta = (g1 + 2.0 * g0) / (g1 - g0)
        if eta > 1.0 - 1e-12:
            g_x = g0
            G_x = 0.0
        elif x <= eta:
            g_x = g0
            G_x = g0 * x
        else:
            u = (x - eta) / (1.0 - eta)
            g_x = g0 + (g1 - g0) * u * u
            G_x = g0 * x + ((1.0 - eta) / 3.0) * (g1 - g0) * u * u * u
    else:
        denom = g0 + g1
        if fabs(g0) > 1e-15 and fabs(g1) > 1e-15 and fabs(denom) > 1e-15:
            eta = g1 / denom
        else:
            eta = 0.5
        if eta < 0.001:
            eta = 0.001
        elif eta > 0.999:
            eta = 0.999
        A = -0.5 * (eta * g0 + (1.0 - eta) * g1)
        if x <= eta:
            u = (eta - x) / eta
            g_x = A + (g0 - A) * u * u
            G_x = A * x + (eta / 3.0) * (g0 - A) * (1.0 - u * u * u)
        else:
            u = (x - eta) / (1.0 - eta)
            g_x = A + (g1 - A) * u * u
            G_x = A * x + (eta / 3.0) * (g0 - A) + ((1.0 - eta) / 3.0) * (g1 - A) * u * u * u

    cum_int = zcum[seg_idx - 1] + h_seg * (fd_seg * x + G_x)
    inst_fwd = fd_seg + g_x
    out_ln_df[0] = -cum_int
    out_fwd[0] = inst_fwd


cdef class Interpolator:
    """
    Classe base para todas as funções de interpolação.
    Recebe as diretrizes de extrapolação (Esquerda e Direita) no construtor.
    EXTRAP_FLAT (0) = Trava no último/primeiro valor
    EXTRAP_FLAT_FORWARD (1) / EXTRAP_LINEAR (2) = Usa os dois primeiros/últimos vértices
    para projetar a mesma fórmula de interpolação para fora da curva
    """
    def __init__(self, int extrap_left=0, int extrap_right=0):
        self._extrap_left = extrap_left
        self._extrap_right = extrap_right

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        raise NotImplementedError("Método base")

    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        return 0.0

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k
        cdef double ts = 0.0
        for k in range(n):
            ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_inline_c(
                self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, ts, t_sec_nodes),
                round_decimals,
                is_trunc,
            )


cdef class Exponential252Interpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double t1 = t_nodes[i]
        cdef double t2 = t_nodes[i + 1]
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        if t1 == t2:
            return y1
        cdef double f1 = 1.0 + y1
        cdef double f2 = 1.0 + y2
        return f1 * pow(f2 / f1, (t - t1) / (t2 - t1)) - 1.0

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, pos, left_end, right_start, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double stack_ln[64]
        cdef double stack_a[64]
        cdef double stack_b[64]
        cdef double *ln_f = &stack_ln[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *a_seg = &stack_a[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *b_seg = &stack_b[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef int i, idx, cur_idx
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double t0, t_last, y0, y_last, dt_s, sl, tv, cur_t0, cur_t1, cur_a, cur_b
        cdef bint all_pos = True
        if ln_f != NULL and a_seg != NULL and b_seg != NULL:
            for i in range(n_nodes):
                if 1.0 + y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = log(1.0 + y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    dt_s = t_nodes[i + 1] - t_nodes[i]
                    if dt_s != 0.0:
                        sl = (ln_f[i + 1] - ln_f[i]) / dt_s
                        b_seg[i] = sl
                        a_seg[i] = ln_f[i] - sl * t_nodes[i]
                    else:
                        b_seg[i] = 0.0
                        a_seg[i] = ln_f[i]

                t0 = t_nodes[0]
                t_last = t_nodes[n_nodes - 1]
                y0 = y_nodes[0]
                y_last = y_nodes[n_nodes - 1]
                if _is_non_decreasing(t_arr, n):
                    left_end = _upper_bound(t_arr, 0, n, t0)
                    right_start = _lower_bound(t_arr, left_end, n, t_last)
                    if ex_l == EXTRAP_FLAT:
                        for k in range(left_end):
                            out[k] = y0
                    else:
                        cur_a = a_seg[0]
                        cur_b = b_seg[0]
                        for k in range(left_end):
                            out[k] = exp(cur_a + cur_b * t_arr[k]) - 1.0
                    pos = left_end
                    for i in range(n_nodes - 1):
                        seg_end = _upper_bound(t_arr, pos, right_start, t_nodes[i + 1])
                        if seg_end > pos:
                            if t_nodes[i] == t_nodes[i + 1]:
                                cur_a = y_nodes[i]
                                for k in range(pos, seg_end):
                                    out[k] = cur_a
                            else:
                                cur_a = a_seg[i]
                                cur_b = b_seg[i]
                                for k in range(pos, seg_end):
                                    out[k] = exp(cur_a + cur_b * t_arr[k]) - 1.0
                            pos = seg_end
                    if ex_r == EXTRAP_FLAT:
                        for k in range(right_start, n):
                            out[k] = y_last
                    else:
                        cur_a = a_seg[n_nodes - 2]
                        cur_b = b_seg[n_nodes - 2]
                        for k in range(right_start, n):
                            out[k] = exp(cur_a + cur_b * t_arr[k]) - 1.0
                else:
                    for k in range(n):
                        tv = t_arr[k]
                        if tv <= t0:
                            out[k] = y0 if ex_l == EXTRAP_FLAT else (exp(a_seg[0] + b_seg[0] * tv) - 1.0)
                        elif tv >= t_last:
                            out[k] = y_last if ex_r == EXTRAP_FLAT else (exp(a_seg[n_nodes - 2] + b_seg[n_nodes - 2] * tv) - 1.0)
                        else:
                            idx = _find_interval_branchless(tv, t_nodes, n_nodes - 1)
                            out[k] = y_nodes[idx] if t_nodes[idx] == t_nodes[idx + 1] else (exp(a_seg[idx] + b_seg[idx] * tv) - 1.0)

                if n_nodes > 64:
                    free(ln_f); free(a_seg); free(b_seg)
                _apply_precision_batch_c(out, n, round_decimals, is_trunc)
                return

        if n_nodes > 64:
            if ln_f != NULL: free(ln_f)
            if a_seg != NULL: free(a_seg)
            if b_seg != NULL: free(b_seg)
        for k in range(n):
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


cdef bint _eval_flat_forward_252_batch_c(
    const double *t_arr,
    Py_ssize_t n,
    const double *t_nodes,
    const double *y_nodes,
    int n_nodes,
    int ex_l,
    int ex_r,
    int round_decimals,
    bint is_trunc,
    double *out,
) noexcept nogil:
    cdef Py_ssize_t k, pos, left_end, right_start, seg_end
    if n <= 0 or n_nodes <= 0:
        return True
    if n_nodes == 1:
        for k in range(n):
            out[k] = y_nodes[0]
        _apply_precision_batch_c(out, n, round_decimals, is_trunc)
        return True

    cdef double stack_ln[256]
    cdef double stack_a[256]
    cdef double stack_b[256]
    cdef double *ln_f = &stack_ln[0] if n_nodes <= 256 else <double *>malloc(n_nodes * sizeof(double))
    cdef double *a_seg = &stack_a[0] if n_nodes <= 256 else <double *>malloc(n_nodes * sizeof(double))
    cdef double *b_seg = &stack_b[0] if n_nodes <= 256 else <double *>malloc(n_nodes * sizeof(double))
    cdef int i, idx, cur_idx
    cdef double t0, t_last, y0, y_last, dt_s, sl, tv, cur_t0, cur_t1, cur_a, cur_b
    cdef bint all_pos = True
    if ln_f != NULL and a_seg != NULL and b_seg != NULL:
        for i in range(n_nodes):
            if 1.0 + y_nodes[i] <= 0.0:
                all_pos = False
                break
            ln_f[i] = (t_nodes[i] / 252.0) * log(1.0 + y_nodes[i])
        if all_pos:
            for i in range(n_nodes - 1):
                dt_s = t_nodes[i + 1] - t_nodes[i]
                if dt_s != 0.0:
                    sl = (ln_f[i + 1] - ln_f[i]) / dt_s
                    b_seg[i] = 252.0 * sl
                    a_seg[i] = 252.0 * (ln_f[i] - sl * t_nodes[i])
                else:
                    b_seg[i] = 0.0
                    a_seg[i] = 0.0

            t0 = t_nodes[0]
            t_last = t_nodes[n_nodes - 1]
            y0 = y_nodes[0]
            y_last = y_nodes[n_nodes - 1]
            if _is_non_decreasing(t_arr, n):
                left_end = _upper_bound(t_arr, 0, n, t0)
                right_start = _lower_bound(t_arr, left_end, n, t_last)
                if ex_l == EXTRAP_FLAT:
                    for k in range(left_end):
                        out[k] = y0
                else:
                    cur_a = a_seg[0]
                    cur_b = b_seg[0]
                    for k in range(left_end):
                        tv = t_arr[k]
                        out[k] = y0 if fabs(tv) < 1e-12 else (exp(cur_a / tv + cur_b) - 1.0)
                pos = left_end
                for i in range(n_nodes - 1):
                    seg_end = _upper_bound(t_arr, pos, right_start, t_nodes[i + 1])
                    if seg_end > pos:
                        if t_nodes[i] == t_nodes[i + 1]:
                            cur_a = y_nodes[i]
                            for k in range(pos, seg_end):
                                out[k] = cur_a
                        else:
                            cur_a = a_seg[i]
                            cur_b = b_seg[i]
                            if t_nodes[i] >= 1e-12:
                                for k in range(pos, seg_end):
                                    out[k] = exp(cur_a / t_arr[k] + cur_b) - 1.0
                            else:
                                for k in range(pos, seg_end):
                                    tv = t_arr[k]
                                    out[k] = y_nodes[i] if fabs(tv) < 1e-12 else (exp(cur_a / tv + cur_b) - 1.0)
                        pos = seg_end
                if ex_r == EXTRAP_FLAT:
                    for k in range(right_start, n):
                        out[k] = y_last
                else:
                    cur_a = a_seg[n_nodes - 2]
                    cur_b = b_seg[n_nodes - 2]
                    for k in range(right_start, n):
                        tv = t_arr[k]
                        out[k] = y_nodes[n_nodes - 2] if fabs(tv) < 1e-12 else (exp(cur_a / tv + cur_b) - 1.0)
            else:
                for k in range(n):
                    tv = t_arr[k]
                    if tv <= t0:
                        out[k] = y0 if (ex_l == EXTRAP_FLAT or fabs(tv) < 1e-12) else (exp(a_seg[0] / tv + b_seg[0]) - 1.0)
                    elif tv >= t_last:
                        out[k] = y_last if (ex_r == EXTRAP_FLAT or fabs(tv) < 1e-12) else (exp(a_seg[n_nodes - 2] / tv + b_seg[n_nodes - 2]) - 1.0)
                    else:
                        idx = _find_interval_branchless(tv, t_nodes, n_nodes - 1)
                        out[k] = y_nodes[idx] if (t_nodes[idx] == t_nodes[idx + 1] or fabs(tv) < 1e-12) else (exp(a_seg[idx] / tv + b_seg[idx]) - 1.0)

            if n_nodes > 256:
                free(ln_f); free(a_seg); free(b_seg)
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return True

    if n_nodes > 256:
        if ln_f != NULL: free(ln_f)
        if a_seg != NULL: free(a_seg)
        if b_seg != NULL: free(b_seg)
    return False


cdef class FlatForward252Interpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double t1 = t_nodes[i]
        cdef double t2 = t_nodes[i + 1]
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        cdef double ln_f1, ln_f2, ln_f, f1, f2, forward
        if t1 == t2 or fabs(t) < 1e-12:
            return y1
        if 1.0 + y1 > 0.0 and 1.0 + y2 > 0.0:
            ln_f1 = (t1 / 252.0) * log1p(y1)
            ln_f2 = (t2 / 252.0) * log1p(y2)
            ln_f = ln_f1 + (ln_f2 - ln_f1) * ((t - t1) / (t2 - t1))
            return expm1(ln_f * (252.0 / t))
        f1 = pow(1.0 + y1, t1 / 252.0)
        f2 = pow(1.0 + y2, t2 / 252.0)
        forward = f1 * pow(f2 / f1, (t - t1) / (t2 - t1))
        return pow(forward, 252.0 / t) - 1.0

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        if _eval_flat_forward_252_batch_c(
            t_arr, n, t_nodes, y_nodes, n_nodes, self._extrap_left, self._extrap_right, round_decimals, is_trunc, out,
        ):
            return
        cdef Py_ssize_t k
        for k in range(n):
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


cdef class FlatForward252LinearInterpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        if t_sec_nodes == NULL:
            return y_nodes[0] if n_nodes > 0 else 0.0
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double du1 = t_nodes[i]
        cdef double du2 = t_nodes[i + 1]
        cdef double dc1 = t_sec_nodes[i]
        cdef double dc2 = t_sec_nodes[i + 1]
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        if du1 == du2:
            return y1
        cdef double f1 = 1.0 + (y1 * dc1) / 360.0
        cdef double f2 = 1.0 + (y2 * dc2) / 360.0
        cdef double forward = f1 * pow(f2 / f1, (t - du1) / (du2 - du1))
        if t_sec == 0.0:
            t_sec = dc1 + (dc2 - dc1) * ((t - du1) / (du2 - du1))
            if t_sec == 0.0:
                t_sec = 1.0
        return (forward - 1.0) * (360.0 / t_sec)

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        if t_sec_nodes == NULL:
            raise ValueError("t_sec_nodes (DC) é obrigatório para FlatForward252LinearInterpolator")
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0 or t_sec_nodes == NULL:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double stack_ln[64]
        cdef double stack_idt[64]
        cdef double *ln_f = &stack_ln[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = &stack_idt[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, ts, w, fwd_m1, val
        cdef bint all_pos = True
        if ln_f != NULL and inv_dt != NULL:
            for i in range(n_nodes):
                if 1.0 + (y_nodes[i] * t_sec_nodes[i]) / 360.0 <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = log(1.0 + (y_nodes[i] * t_sec_nodes[i]) / 360.0)
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_nodes[idx] == t_nodes[idx + 1]:
                        val = y_nodes[idx]
                    else:
                        w = (tv - t_nodes[idx]) * inv_dt[idx]
                        fwd_m1 = exp(ln_f[idx] + (ln_f[idx + 1] - ln_f[idx]) * w) - 1.0
                        if ts == 0.0:
                            ts = t_sec_nodes[idx] + (t_sec_nodes[idx + 1] - t_sec_nodes[idx]) * w
                            if ts == 0.0:
                                ts = 1.0
                        val = fwd_m1 * (360.0 / ts)
                    out[k] = val
                if n_nodes > 64:
                    free(ln_f); free(inv_dt)
                _apply_precision_batch_c(out, n, round_decimals, is_trunc)
                return
        if n_nodes > 64:
            if ln_f != NULL: free(ln_f)
            if inv_dt != NULL: free(inv_dt)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


cdef class Interpolation360Interpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        if t_sec_nodes == NULL:
            return y_nodes[0] if n_nodes > 0 else 0.0
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double dc1 = t_sec_nodes[i]
        cdef double dc2 = t_sec_nodes[i + 1]
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        if dc1 == dc2:
            return y1
        cdef double f1 = 1.0 + (y1 * dc1) / 360.0
        cdef double f2 = 1.0 + (y2 * dc2) / 360.0
        if t_sec == 0.0:
            t_sec = dc1 + (dc2 - dc1) * ((t - t_nodes[i]) / (t_nodes[i + 1] - t_nodes[i]))
            if t_sec == 0.0:
                return y1
        cdef double forward = f1 * pow(f2 / f1, (t_sec - dc1) / (dc2 - dc1))
        return (forward - 1.0) * (360.0 / t_sec)

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        if t_sec_nodes == NULL:
            raise ValueError("t_sec_nodes (DC) é obrigatório para Interpolation360Interpolator")
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0 or t_sec_nodes == NULL:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double stack_ln[64]
        cdef double stack_idt[64]
        cdef double stack_idc[64]
        cdef double *ln_f = &stack_ln[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = &stack_idt[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *inv_dc = &stack_idc[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, ts, w_dc, fwd_m1, val
        cdef bint all_pos = True
        if ln_f != NULL and inv_dt != NULL and inv_dc != NULL:
            for i in range(n_nodes):
                if 1.0 + (y_nodes[i] * t_sec_nodes[i]) / 360.0 <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = log(1.0 + (y_nodes[i] * t_sec_nodes[i]) / 360.0)
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                    inv_dc[i] = 1.0 / (t_sec_nodes[i + 1] - t_sec_nodes[i]) if t_sec_nodes[i + 1] != t_sec_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_sec_nodes[idx] == t_sec_nodes[idx + 1]:
                        val = y_nodes[idx]
                    else:
                        if ts == 0.0:
                            ts = t_sec_nodes[idx] + (t_sec_nodes[idx + 1] - t_sec_nodes[idx]) * ((tv - t_nodes[idx]) * inv_dt[idx])
                        if ts == 0.0:
                            val = y_nodes[idx]
                        else:
                            w_dc = (ts - t_sec_nodes[idx]) * inv_dc[idx]
                            fwd_m1 = exp(ln_f[idx] + (ln_f[idx + 1] - ln_f[idx]) * w_dc) - 1.0
                            val = fwd_m1 * (360.0 / ts)
                    out[k] = val
                if n_nodes > 64:
                    free(ln_f); free(inv_dt); free(inv_dc)
                _apply_precision_batch_c(out, n, round_decimals, is_trunc)
                return
        if n_nodes > 64:
            if ln_f != NULL: free(ln_f)
            if inv_dt != NULL: free(inv_dt)
            if inv_dc != NULL: free(inv_dc)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


cdef class Linear360Interpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double dc1, dc2
        if t_sec_nodes != NULL:
            dc1 = t_sec_nodes[i]
            dc2 = t_sec_nodes[i + 1]
            if t_sec == 0.0:
                t_sec = dc1 + (dc2 - dc1) * ((t - t_nodes[i]) / (t_nodes[i + 1] - t_nodes[i]))
        else:
            dc1 = t_nodes[i]
            dc2 = t_nodes[i + 1]
            if t_sec == 0.0:
                t_sec = t
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        if dc1 == dc2:
            return y1
        cdef double f1 = (y1 * dc1) / 360.0
        cdef double f2 = (y2 * dc2) / 360.0
        if t_sec == 0.0:
            t_sec = 1.0
        cdef double forward = f1 + (f2 - f1) * ((t_sec - dc1) / (dc2 - dc1))
        return (forward * 360.0) / t_sec

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, left_end, right_start, pos, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef const double *dc_nodes = t_sec_nodes if t_sec_nodes != NULL else t_nodes
        cdef double stack_f[64]
        cdef double stack_idt[64]
        cdef double stack_idc[64]
        cdef double *f_nodes = &stack_f[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = &stack_idt[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *inv_dc = &stack_idc[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef bint has_sec_nodes = (t_sec_nodes != NULL)
        cdef double tv, ts, t0, t_last, y0, y_last, val
        if f_nodes != NULL and inv_dt != NULL and inv_dc != NULL:
            for i in range(n_nodes):
                f_nodes[i] = (y_nodes[i] * dc_nodes[i]) / 360.0
            for i in range(n_nodes - 1):
                inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                inv_dc[i] = 1.0 / (dc_nodes[i + 1] - dc_nodes[i]) if dc_nodes[i + 1] != dc_nodes[i] else 0.0
            t0 = t_nodes[0]
            t_last = t_nodes[n_nodes - 1]
            y0 = y_nodes[0]
            y_last = y_nodes[n_nodes - 1]
            if _is_non_decreasing(t_arr, n):
                left_end = _upper_bound(t_arr, 0, n, t0)
                right_start = _lower_bound(t_arr, left_end, n, t_last)
                if ex_l == EXTRAP_FLAT:
                    for k in range(left_end):
                        out[k] = y0
                else:
                    for k in range(left_end):
                        ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                        out[k] = _eval_linear360_seg(t_arr[k], ts, 0, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
                pos = left_end
                for i in range(n_nodes - 1):
                    seg_end = _upper_bound(t_arr, pos, right_start, t_nodes[i + 1])
                    if seg_end > pos:
                        for k in range(pos, seg_end):
                            ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                            out[k] = _eval_linear360_seg(t_arr[k], ts, i, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
                        pos = seg_end
                if ex_r == EXTRAP_FLAT:
                    for k in range(right_start, n):
                        out[k] = y_last
                else:
                    idx = n_nodes - 2
                    for k in range(right_start, n):
                        ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                        out[k] = _eval_linear360_seg(t_arr[k], ts, idx, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
            else:
                for k in range(n):
                    tv = t_arr[k]
                    ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                    if tv <= t0:
                        val = y0 if ex_l == EXTRAP_FLAT else _eval_linear360_seg(tv, ts, 0, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
                    elif tv >= t_last:
                        val = y_last if ex_r == EXTRAP_FLAT else _eval_linear360_seg(tv, ts, n_nodes - 2, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
                    else:
                        idx = _find_interval_branchless(tv, t_nodes, n_nodes - 1)
                        val = _eval_linear360_seg(tv, ts, idx, t_nodes, y_nodes, dc_nodes, f_nodes, inv_dt, inv_dc, has_sec_nodes)
                    out[k] = val
            if n_nodes > 64:
                free(f_nodes); free(inv_dt); free(inv_dc)
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return
        if n_nodes > 64:
            if f_nodes != NULL: free(f_nodes)
            if inv_dt != NULL: free(inv_dt)
            if inv_dc != NULL: free(inv_dc)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


cdef class PriceInterpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double t1 = t_nodes[i]
        cdef double t2 = t_nodes[i + 1]
        cdef double p1 = y_nodes[i]
        cdef double p2 = y_nodes[i + 1]
        if t1 == t2:
            return p1
        return p1 * pow(p2 / p1, (t - t1) / (t2 - t1))

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, pos, left_end, right_start, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double stack_ln[64]
        cdef double stack_a[64]
        cdef double stack_b[64]
        cdef double *ln_p = &stack_ln[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *a_seg = &stack_a[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *b_seg = &stack_b[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef int i, idx, cur_idx
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double t0, t_last, y0, y_last, dt_s, sl, tv, cur_t0, cur_t1, cur_a, cur_b
        cdef bint all_pos = True
        if ln_p != NULL and a_seg != NULL and b_seg != NULL:
            for i in range(n_nodes):
                if y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_p[i] = log(y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    dt_s = t_nodes[i + 1] - t_nodes[i]
                    if dt_s != 0.0:
                        sl = (ln_p[i + 1] - ln_p[i]) / dt_s
                        b_seg[i] = sl
                        a_seg[i] = ln_p[i] - sl * t_nodes[i]
                    else:
                        b_seg[i] = 0.0
                        a_seg[i] = ln_p[i]

                t0 = t_nodes[0]
                t_last = t_nodes[n_nodes - 1]
                y0 = y_nodes[0]
                y_last = y_nodes[n_nodes - 1]
                if _is_non_decreasing(t_arr, n):
                    left_end = _upper_bound(t_arr, 0, n, t0)
                    right_start = _lower_bound(t_arr, left_end, n, t_last)
                    if ex_l == EXTRAP_FLAT:
                        for k in range(left_end):
                            out[k] = y0
                    else:
                        cur_a = a_seg[0]
                        cur_b = b_seg[0]
                        for k in range(left_end):
                            out[k] = exp(cur_a + cur_b * t_arr[k])
                    pos = left_end
                    for i in range(n_nodes - 1):
                        seg_end = _upper_bound(t_arr, pos, right_start, t_nodes[i + 1])
                        if seg_end > pos:
                            if t_nodes[i] == t_nodes[i + 1]:
                                cur_a = y_nodes[i]
                                for k in range(pos, seg_end):
                                    out[k] = cur_a
                            else:
                                cur_a = a_seg[i]
                                cur_b = b_seg[i]
                                for k in range(pos, seg_end):
                                    out[k] = exp(cur_a + cur_b * t_arr[k])
                            pos = seg_end
                    if ex_r == EXTRAP_FLAT:
                        for k in range(right_start, n):
                            out[k] = y_last
                    else:
                        cur_a = a_seg[n_nodes - 2]
                        cur_b = b_seg[n_nodes - 2]
                        for k in range(right_start, n):
                            out[k] = exp(cur_a + cur_b * t_arr[k])
                else:
                    for k in range(n):
                        tv = t_arr[k]
                        if tv <= t0:
                            out[k] = y0 if ex_l == EXTRAP_FLAT else exp(a_seg[0] + b_seg[0] * tv)
                        elif tv >= t_last:
                            out[k] = y_last if ex_r == EXTRAP_FLAT else exp(a_seg[n_nodes - 2] + b_seg[n_nodes - 2] * tv)
                        else:
                            idx = _find_interval_branchless(tv, t_nodes, n_nodes - 1)
                            out[k] = y_nodes[idx] if t_nodes[idx] == t_nodes[idx + 1] else exp(a_seg[idx] + b_seg[idx] * tv)

                if n_nodes > 64:
                    free(ln_p); free(a_seg); free(b_seg)
                _apply_precision_batch_c(out, n, round_decimals, is_trunc)
                return
        if n_nodes > 64:
            if ln_p != NULL: free(ln_p)
            if a_seg != NULL: free(a_seg)
            if b_seg != NULL: free(b_seg)
        for k in range(n):
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


cdef class FlatForward252LogInterpolator(Interpolator):
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        cdef int i = _find_interval(t, t_nodes, n_nodes, self._extrap_left, self._extrap_right)
        if i == -1:
            return y_nodes[0]
        if i == -2:
            return y_nodes[n_nodes - 1]
        cdef double t1 = t_nodes[i]
        cdef double t2 = t_nodes[i + 1]
        cdef double y1 = y_nodes[i]
        cdef double y2 = y_nodes[i + 1]
        if t1 == t2 or fabs(t) < 1e-12:
            return y1
        cdef double ln_f1 = (t1 / 252.0) * log(1.0 + y1)
        cdef double ln_f2 = (t2 / 252.0) * log(1.0 + y2)
        cdef double ln_forward = ln_f1 + (ln_f2 - ln_f1) * ((t - t1) / (t2 - t1))
        return exp(ln_forward * 252.0 / t) - 1.0

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        if _eval_flat_forward_252_batch_c(
            t_arr, n, t_nodes, y_nodes, n_nodes, self._extrap_left, self._extrap_right, round_decimals, is_trunc, out,
        ):
            return
        cdef Py_ssize_t k
        for k in range(n):
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


cdef class LogLinearDiscountInterpolator(Interpolator):
    """Interpolação log-linear nos fatores de desconto (taxa a termo constante por partes)."""

    def __init__(
        self,
        int extrap_left=0,
        int extrap_right=0,
        double day_count_basis=365.0,
        object compounding="continuous",
        int freq=1,
    ):
        super().__init__(extrap_left, extrap_right)
        if day_count_basis <= 0.0:
            raise ValueError("day_count_basis deve ser positivo.")
        self._day_count_basis = day_count_basis
        self._compounding = _coerce_compounding(compounding)
        self._freq = max(1, freq)

    @property
    def day_count_basis(self):
        return self._day_count_basis

    @property
    def compounding(self):
        return compounding_name(self._compounding)

    @property
    def freq(self):
        return self._freq

    cdef void _eval_ln_df_and_fwd_c(
        self,
        double t,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        double *out_ln_df,
        double *out_fwd,
    ) noexcept nogil:
        if n_nodes <= 0:
            out_ln_df[0] = 0.0
            out_fwd[0] = 0.0
            return
        cdef double tau = t / self._day_count_basis
        cdef double t0 = t_nodes[0]
        cdef double tau0 = t0 / self._day_count_basis if t0 > 0.0 else 1.0
        cdef double ln0, f0, f_left, slope, t1, t2, ln1, ln2, ln_t, ta, tb, lna, lnb
        cdef int idx = 0
        cdef int lo, hi, mid

        if n_nodes == 1 or t <= 0.0:
            ln0 = rate_to_ln_df_inline_c(y_nodes[0], tau0, self._compounding, self._freq)
            f0 = -ln0 / tau0
            out_ln_df[0] = 0.0 if t <= 0.0 else -f0 * tau
            out_fwd[0] = f0
            return

        if t <= t0:
            if self._extrap_left == EXTRAP_FLAT:
                ln_t = rate_to_ln_df_inline_c(y_nodes[0], tau, self._compounding, self._freq)
                out_ln_df[0] = ln_t
                out_fwd[0] = -ln_t / tau if tau > 1e-12 else 0.0
                return
            ln0 = rate_to_ln_df_inline_c(y_nodes[0], tau0, self._compounding, self._freq) if t0 > 0.0 else 0.0
            f_left = (-ln0 / tau0) if tau0 > 1e-12 else y_nodes[0]
            out_ln_df[0] = -f_left * tau
            out_fwd[0] = f_left
            return

        if t >= t_nodes[n_nodes - 1]:
            if self._extrap_right == EXTRAP_FLAT:
                ln_t = rate_to_ln_df_inline_c(y_nodes[n_nodes - 1], tau, self._compounding, self._freq)
                out_ln_df[0] = ln_t
                out_fwd[0] = -ln_t / tau if tau > 1e-12 else 0.0
                return
            t1 = t_nodes[n_nodes - 2]
            t2 = t_nodes[n_nodes - 1]
            ln1 = rate_to_ln_df_inline_c(y_nodes[n_nodes - 2], t1 / self._day_count_basis, self._compounding, self._freq) if t1 > 0.0 else 0.0
            ln2 = rate_to_ln_df_inline_c(y_nodes[n_nodes - 1], t2 / self._day_count_basis, self._compounding, self._freq)
            slope = (ln2 - ln1) / ((t2 - t1) / self._day_count_basis) if t2 > t1 else (-ln2 / (t2 / self._day_count_basis))
            ln_t = ln2 + slope * ((t - t2) / self._day_count_basis)
            out_ln_df[0] = ln_t
            out_fwd[0] = -slope
            return

        lo = 0
        hi = n_nodes - 2
        while lo <= hi:
            mid = (lo + hi) >> 1
            if t < t_nodes[mid]:
                hi = mid - 1
            elif t > t_nodes[mid + 1]:
                lo = mid + 1
            else:
                idx = mid
                break

        ta = t_nodes[idx] / self._day_count_basis
        tb = t_nodes[idx + 1] / self._day_count_basis
        lna = rate_to_ln_df_inline_c(y_nodes[idx], ta, self._compounding, self._freq) if ta > 0.0 else 0.0
        lnb = rate_to_ln_df_inline_c(y_nodes[idx + 1], tb, self._compounding, self._freq)
        if tb == ta:
            out_ln_df[0] = lna
            out_fwd[0] = 0.0
            return
        slope = (lnb - lna) / (tb - ta)
        out_ln_df[0] = lna + slope * (tau - ta)
        out_fwd[0] = -slope

    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        if n_nodes <= 0:
            return 0.0
        if n_nodes == 1 or t <= 0.0:
            return y_nodes[0]
        if t <= t_nodes[0] and self._extrap_left == EXTRAP_FLAT and self._compounding == CONTINUOUS:
            return y_nodes[0]
        if t >= t_nodes[n_nodes - 1] and self._extrap_right == EXTRAP_FLAT:
            return y_nodes[n_nodes - 1]
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_ln_df_and_fwd_c(t, t_nodes, y_nodes, n_nodes, &ln_df, &fwd)
        return ln_df_to_rate_inline_c(ln_df, t / self._day_count_basis, self._compounding, self._freq)

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        return self.interpolate_c(t, t_nodes, y_nodes, n_nodes, t_sec, t_sec_nodes)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, zero_end, left_end, right_start, pos, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double basis = self._day_count_basis
        cdef double inv_basis = 1.0 / basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right

        cdef double stack_tau[64]
        cdef double stack_ln[64]
        cdef double stack_sl[64]
        cdef double stack_a[64]
        cdef double stack_b[64]
        cdef double *tau_nodes = &stack_tau[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *ln_nodes = &stack_ln[0] if n_nodes <= 64 else <double *>malloc(n_nodes * sizeof(double))
        cdef double *slopes = &stack_sl[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *a_seg = &stack_a[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *b_seg = &stack_b[0] if n_nodes <= 64 else <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx, cur_idx
        cdef double t0, t_last, y0, y_last, tau0, ln0, f_left, ln_last, tau_last, slope_right, a_r, b_r
        cdef double d_tau, sl, ci, ca, cb, tv, tau, ln_df, cur_t0, cur_t1
        if tau_nodes != NULL and ln_nodes != NULL and slopes != NULL and a_seg != NULL and b_seg != NULL:
            for i in range(n_nodes):
                tau_nodes[i] = t_nodes[i] * inv_basis
                ln_nodes[i] = rate_to_ln_df_inline_c(y_nodes[i], tau_nodes[i], comp, freq) if tau_nodes[i] > 0.0 else 0.0
            for i in range(n_nodes - 1):
                d_tau = tau_nodes[i + 1] - tau_nodes[i]
                if d_tau != 0.0:
                    sl = (ln_nodes[i + 1] - ln_nodes[i]) / d_tau
                    ci = ln_nodes[i] - sl * tau_nodes[i]
                else:
                    sl = 0.0
                    ci = ln_nodes[i]
                slopes[i] = sl
                if comp == CONTINUOUS:
                    a_seg[i] = -ci * basis
                    b_seg[i] = -sl
                else:
                    a_seg[i] = ci
                    b_seg[i] = sl

            t0 = t_nodes[0]
            t_last = t_nodes[n_nodes - 1]
            y0 = y_nodes[0]
            y_last = y_nodes[n_nodes - 1]
            tau0 = tau_nodes[0] if t0 > 0.0 else 1.0
            ln0 = rate_to_ln_df_inline_c(y0, tau0, comp, freq) if t0 > 0.0 else 0.0
            f_left = (-ln0 / tau0) if tau0 > 1e-12 else y0
            ln_last = ln_nodes[n_nodes - 1]
            tau_last = tau_nodes[n_nodes - 1]
            slope_right = slopes[n_nodes - 2] if tau_last > tau_nodes[n_nodes - 2] else (-ln_last / tau_last)
            a_r = -(ln_last - slope_right * tau_last) * basis
            b_r = -slope_right

            if _is_non_decreasing(t_arr, n):
                zero_end = _upper_bound(t_arr, 0, n, 0.0)
                for k in range(zero_end):
                    out[k] = y0
                left_end = _upper_bound(t_arr, zero_end, n, t0)
                right_start = _lower_bound(t_arr, left_end, n, t_last)
                if ex_l == EXTRAP_FLAT:
                    for k in range(zero_end, left_end):
                        out[k] = y0
                elif comp == CONTINUOUS:
                    for k in range(zero_end, left_end):
                        out[k] = f_left
                else:
                    for k in range(zero_end, left_end):
                        tau = t_arr[k] * inv_basis
                        out[k] = ln_df_to_rate_inline_c(-f_left * tau, tau, comp, freq)

                pos = left_end
                for i in range(n_nodes - 1):
                    seg_end = _upper_bound(t_arr, pos, right_start, t_nodes[i + 1])
                    if seg_end > pos:
                        ca = a_seg[i]
                        cb = b_seg[i]
                        if comp == CONTINUOUS:
                            if tau_nodes[i] == tau_nodes[i + 1]:
                                for k in range(pos, seg_end):
                                    out[k] = -ln_nodes[i] / (t_arr[k] * inv_basis)
                            else:
                                for k in range(pos, seg_end):
                                    out[k] = ca / t_arr[k] + cb
                        else:
                            for k in range(pos, seg_end):
                                tau = t_arr[k] * inv_basis
                                out[k] = ln_df_to_rate_inline_c(ca + cb * tau, tau, comp, freq)
                        pos = seg_end

                if ex_r == EXTRAP_FLAT:
                    for k in range(right_start, n):
                        out[k] = y_last
                elif comp == CONTINUOUS:
                    for k in range(right_start, n):
                        out[k] = a_r / t_arr[k] + b_r
                else:
                    for k in range(right_start, n):
                        tau = t_arr[k] * inv_basis
                        ln_df = ln_last + slope_right * (tau - tau_last)
                        out[k] = ln_df_to_rate_inline_c(ln_df, tau, comp, freq)
            else:
                for k in range(n):
                    tv = t_arr[k]
                    if tv <= 0.0:
                        out[k] = y0
                    elif tv <= t0:
                        if ex_l == EXTRAP_FLAT:
                            out[k] = y0
                        elif comp == CONTINUOUS:
                            out[k] = f_left
                        else:
                            tau = tv * inv_basis
                            out[k] = ln_df_to_rate_inline_c(-f_left * tau, tau, comp, freq)
                    elif tv >= t_last:
                        if ex_r == EXTRAP_FLAT:
                            out[k] = y_last
                        elif comp == CONTINUOUS:
                            out[k] = a_r / tv + b_r
                        else:
                            tau = tv * inv_basis
                            out[k] = ln_df_to_rate_inline_c(ln_last + slope_right * (tau - tau_last), tau, comp, freq)
                    else:
                        idx = _find_interval_branchless(tv, t_nodes, n_nodes - 1)
                        if comp == CONTINUOUS:
                            out[k] = (-ln_nodes[idx] / (tv * inv_basis)) if t_nodes[idx] == t_nodes[idx + 1] else (a_seg[idx] / tv + b_seg[idx])
                        else:
                            tau = tv * inv_basis
                            out[k] = ln_df_to_rate_inline_c(a_seg[idx] + b_seg[idx] * tau, tau, comp, freq)

            if n_nodes > 64:
                free(tau_nodes); free(ln_nodes); free(slopes); free(a_seg); free(b_seg)
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        if n_nodes > 64:
            if tau_nodes != NULL: free(tau_nodes)
            if ln_nodes != NULL: free(ln_nodes)
            if slopes != NULL: free(slopes)
            if a_seg != NULL: free(a_seg)
            if b_seg != NULL: free(b_seg)
        for k in range(n):
            out[k] = apply_precision_inline_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        if t_nodes.shape[0] <= 0:
            raise ValueError("Nós de interpolação vazios.")
        cdef const double[:] t_c = _as_contig_f64(t_nodes)
        cdef const double[:] y_c = _as_contig_f64(y_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_ln_df_and_fwd_c(t, &t_c[0], &y_c[0], t_nodes.shape[0], &ln_df, &fwd)
        return fwd


cdef class LogCubicDiscountInterpolator(Interpolator):
    """Interpolação cúbica monótona de Fritsch-Carlson sobre o logaritmo do fator de desconto."""

    def __cinit__(self):
        self._cached_n = 0
        self._cached_m = 0
        self._cached_t = NULL
        self._cached_y = NULL
        self._xs = NULL
        self._ys = NULL
        self._h = NULL
        self._d = NULL
        self._slopes = NULL

    def __dealloc__(self):
        if self._cached_t != NULL:
            free(self._cached_t)
            self._cached_t = NULL
        if self._cached_y != NULL:
            free(self._cached_y)
            self._cached_y = NULL
        if self._xs != NULL:
            free(self._xs)
            self._xs = NULL
        if self._ys != NULL:
            free(self._ys)
            self._ys = NULL
        if self._h != NULL:
            free(self._h)
            self._h = NULL
        if self._d != NULL:
            free(self._d)
            self._d = NULL
        if self._slopes != NULL:
            free(self._slopes)
            self._slopes = NULL

    def __init__(
        self,
        int extrap_left=0,
        int extrap_right=0,
        double day_count_basis=365.0,
        object compounding="continuous",
        int freq=1,
    ):
        super().__init__(extrap_left, extrap_right)
        if day_count_basis <= 0.0:
            raise ValueError("day_count_basis deve ser positivo.")
        self._day_count_basis = day_count_basis
        self._compounding = _coerce_compounding(compounding)
        self._freq = max(1, freq)

    @property
    def day_count_basis(self):
        return self._day_count_basis

    @property
    def compounding(self):
        return compounding_name(self._compounding)

    @property
    def freq(self):
        return self._freq

    cdef void _ensure_cache(self, const double *t_nodes, const double *y_nodes, int n_nodes) except *:
        cdef int i, m
        cdef bint match = (self._cached_n == n_nodes and self._cached_t != NULL and self._cached_y != NULL)
        if match:
            for i in range(n_nodes):
                if self._cached_t[i] != t_nodes[i] or self._cached_y[i] != y_nodes[i]:
                    match = False
                    break
        if match:
            return

        cdef bint prepend_zero = (t_nodes[0] > 0.0)
        m = n_nodes + (1 if prepend_zero else 0)
        if self._cached_n == n_nodes and self._cached_m == m and self._cached_t != NULL and self._cached_y != NULL:
            for i in range(n_nodes):
                self._cached_t[i] = t_nodes[i]
                self._cached_y[i] = y_nodes[i]
            _build_logcubic_arrays_c(
                t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq, m,
                self._xs, self._ys, self._h, self._d, self._slopes,
            )
            return

        if self._cached_t != NULL: free(self._cached_t); self._cached_t = NULL
        if self._cached_y != NULL: free(self._cached_y); self._cached_y = NULL
        if self._xs != NULL: free(self._xs); self._xs = NULL
        if self._ys != NULL: free(self._ys); self._ys = NULL
        if self._h != NULL: free(self._h); self._h = NULL
        if self._d != NULL: free(self._d); self._d = NULL
        if self._slopes != NULL: free(self._slopes); self._slopes = NULL
        self._cached_n = 0
        self._cached_m = 0

        cdef double *ct = <double *>malloc(n_nodes * sizeof(double))
        cdef double *cy = <double *>malloc(n_nodes * sizeof(double))
        cdef double *xs = <double *>malloc(m * sizeof(double))
        cdef double *ys = <double *>malloc(m * sizeof(double))
        cdef double *h = <double *>malloc(m * sizeof(double))
        cdef double *d = <double *>malloc(m * sizeof(double))
        cdef double *slopes = <double *>malloc(m * sizeof(double))
        if ct == NULL or cy == NULL or xs == NULL or ys == NULL or h == NULL or d == NULL or slopes == NULL:
            free(ct); free(cy); free(xs); free(ys); free(h); free(d); free(slopes)
            raise MemoryError()

        for i in range(n_nodes):
            ct[i] = t_nodes[i]
            cy[i] = y_nodes[i]

        _build_logcubic_arrays_c(
            t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq, m,
            xs, ys, h, d, slopes,
        )

        self._cached_t = ct
        self._cached_y = cy
        self._xs = xs
        self._ys = ys
        self._h = h
        self._d = d
        self._slopes = slopes
        self._cached_n = n_nodes
        self._cached_m = m

    cdef void _eval_cached_c(self, double t, const double *y_nodes, int n_nodes, double *out_ln_df, double *out_fwd) noexcept nogil:
        cdef int hint = 0
        _eval_logcubic_from_arrays_c(
            t, self._day_count_basis, self._compounding, self._freq, self._extrap_right,
            self._cached_m, y_nodes, n_nodes,
            self._xs, self._ys, self._h, self._d, self._slopes, &hint, out_ln_df, out_fwd,
        )

    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        if n_nodes <= 0:
            return 0.0
        if n_nodes == 1 or t <= 0.0:
            return y_nodes[0]
        if t >= t_nodes[n_nodes - 1] and self._extrap_right == EXTRAP_FLAT:
            return y_nodes[n_nodes - 1]
        cdef int m = n_nodes + (1 if t_nodes[0] > 0.0 else 0)
        cdef double s_xs[65]
        cdef double s_ys[65]
        cdef double s_h[65]
        cdef double s_d[65]
        cdef double s_slopes[65]
        cdef double *xs = &s_xs[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *ys = &s_ys[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *h = &s_h[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *d = &s_d[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *slopes = &s_slopes[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        if xs == NULL or ys == NULL or h == NULL or d == NULL or slopes == NULL:
            if m > 65:
                free(xs); free(ys); free(h); free(d); free(slopes)
            return y_nodes[0]
        _build_logcubic_arrays_c(
            t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq, m,
            xs, ys, h, d, slopes,
        )
        cdef int hint = 0
        cdef double ln_df = 0.0
        _eval_logcubic_from_arrays_c(
            t, self._day_count_basis, self._compounding, self._freq, self._extrap_right,
            m, y_nodes, n_nodes, xs, ys, h, d, slopes, &hint, &ln_df, NULL,
        )
        if m > 65:
            free(xs); free(ys); free(h); free(d); free(slopes)
        return ln_df_to_rate_inline_c(ln_df, t / self._day_count_basis, self._compounding, self._freq)

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        if n_nodes == 1 or t <= 0.0:
            return y_nodes[0]
        if t >= t_nodes[n_nodes - 1] and self._extrap_right == EXTRAP_FLAT:
            return y_nodes[n_nodes - 1]
        self._ensure_cache(t_nodes, y_nodes, n_nodes)
        cdef double ln_df = 0.0
        self._eval_cached_c(t, y_nodes, n_nodes, &ln_df, NULL)
        return ln_df_to_rate_inline_c(ln_df, t / self._day_count_basis, self._compounding, self._freq)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, zero_end, right_start, pos, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef int m = n_nodes + (1 if t_nodes[0] > 0.0 else 0)
        cdef double stack_xs[65]
        cdef double stack_ys[65]
        cdef double stack_h[65]
        cdef double stack_d[65]
        cdef double stack_sl[65]
        cdef double stack_te[65]
        cdef double stack_idt[65]
        cdef double stack_c0[65]
        cdef double stack_c1[65]
        cdef double stack_c2[65]
        cdef double stack_c3[65]
        cdef double *xs = &stack_xs[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *ys = &stack_ys[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *h = &stack_h[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *d = &stack_d[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *slopes = &stack_sl[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *t_ext = &stack_te[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *inv_dt = &stack_idt[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *c0 = &stack_c0[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *c1 = &stack_c1[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *c2 = &stack_c2[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *c3 = &stack_c3[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        if xs == NULL or ys == NULL or h == NULL or d == NULL or slopes == NULL or t_ext == NULL or inv_dt == NULL or c0 == NULL or c1 == NULL or c2 == NULL or c3 == NULL:
            if m > 65:
                free(xs); free(ys); free(h); free(d); free(slopes); free(t_ext); free(inv_dt); free(c0); free(c1); free(c2); free(c3)
            return

        cdef double basis = self._day_count_basis
        cdef double inv_basis = 1.0 / basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_r = self._extrap_right
        _build_logcubic_arrays_c(t_nodes, y_nodes, n_nodes, basis, comp, freq, m, xs, ys, h, d, slopes)

        cdef double t_last = t_nodes[n_nodes - 1]
        cdef double y0 = y_nodes[0]
        cdef double y_last = y_nodes[n_nodes - 1]
        cdef double dt_seg, hi, sl0, sl1, dy, p0, p1, p2, p3, cur_t0, cur_t1, cur_idt
        cdef double tv, u, ln_df, a_r, b_r, lin_c, lin_sl
        cdef int i, idx, cur_idx

        if m == 2:
            lin_c = ys[0] - d[0] * xs[0]
            lin_sl = d[0]
            a_r = -lin_c * basis
            b_r = -lin_sl
            for k in range(n):
                tv = t_arr[k]
                if tv <= 0.0:
                    out[k] = y0
                elif tv >= t_last and ex_r == EXTRAP_FLAT:
                    out[k] = y_last
                elif comp == CONTINUOUS:
                    out[k] = a_r / tv + b_r
                else:
                    u = tv * inv_basis
                    out[k] = ln_df_to_rate_inline_c(lin_c + lin_sl * u, u, comp, freq)
            if m > 65:
                free(xs); free(ys); free(h); free(d); free(slopes); free(t_ext); free(inv_dt); free(c0); free(c1); free(c2); free(c3)
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        for i in range(m):
            t_ext[i] = xs[i] * basis
        for i in range(m - 1):
            dt_seg = t_ext[i + 1] - t_ext[i]
            hi = h[i]
            inv_dt[i] = (1.0 / dt_seg) if hi > 1e-12 else 0.0
            dy = ys[i + 1] - ys[i]
            sl0 = slopes[i]
            sl1 = slopes[i + 1]
            p0 = ys[i]
            p1 = hi * sl0
            p2 = 3.0 * dy - hi * (2.0 * sl0 + sl1)
            p3 = -2.0 * dy + hi * (sl0 + sl1)
            if comp == CONTINUOUS:
                c0[i] = -basis * p0
                c1[i] = -basis * p1
                c2[i] = -basis * p2
                c3[i] = -basis * p3
            else:
                c0[i] = p0
                c1[i] = p1
                c2[i] = p2
                c3[i] = p3

        a_r = -(ys[m - 1] - slopes[m - 1] * xs[m - 1]) * basis
        b_r = -slopes[m - 1]

        if _is_non_decreasing(t_arr, n):
            zero_end = _upper_bound(t_arr, 0, n, 0.0)
            for k in range(zero_end):
                out[k] = y0
            right_start = _lower_bound(t_arr, zero_end, n, t_last)
            pos = _upper_bound(t_arr, zero_end, right_start, t_ext[0])
            for i in range(m - 1):
                seg_end = _upper_bound(t_arr, pos, right_start, t_ext[i + 1])
                if seg_end > pos:
                    cur_t0 = t_ext[i]
                    cur_idt = inv_dt[i]
                    p0 = c0[i]
                    p1 = c1[i]
                    p2 = c2[i]
                    p3 = c3[i]
                    if comp == CONTINUOUS:
                        for k in range(pos, seg_end):
                            tv = t_arr[k]
                            u = (tv - cur_t0) * cur_idt
                            out[k] = (p0 + u * (p1 + u * (p2 + u * p3))) / tv
                    else:
                        for k in range(pos, seg_end):
                            tv = t_arr[k]
                            u = (tv - cur_t0) * cur_idt
                            ln_df = p0 + u * (p1 + u * (p2 + u * p3))
                            out[k] = ln_df_to_rate_inline_c(ln_df, tv * inv_basis, comp, freq)
                    pos = seg_end
            if ex_r == EXTRAP_FLAT:
                for k in range(right_start, n):
                    out[k] = y_last
            elif comp == CONTINUOUS:
                for k in range(right_start, n):
                    tv = t_arr[k]
                    out[k] = a_r / tv + b_r
            else:
                for k in range(right_start, n):
                    tv = t_arr[k]
                    u = tv * inv_basis
                    ln_df = ys[m - 1] + slopes[m - 1] * (u - xs[m - 1])
                    out[k] = ln_df_to_rate_inline_c(ln_df, u, comp, freq)
        else:
            for k in range(n):
                tv = t_arr[k]
                if tv <= 0.0:
                    out[k] = y0
                elif tv >= t_last:
                    if ex_r == EXTRAP_FLAT:
                        out[k] = y_last
                    elif comp == CONTINUOUS:
                        out[k] = a_r / tv + b_r
                    else:
                        u = tv * inv_basis
                        out[k] = ln_df_to_rate_inline_c(ys[m - 1] + slopes[m - 1] * (u - xs[m - 1]), u, comp, freq)
                else:
                    idx = _find_interval_branchless(tv, t_ext, m - 1)
                    u = (tv - t_ext[idx]) * inv_dt[idx]
                    if comp == CONTINUOUS:
                        out[k] = (c0[idx] + u * (c1[idx] + u * (c2[idx] + u * c3[idx]))) / tv
                    else:
                        out[k] = ln_df_to_rate_inline_c(c0[idx] + u * (c1[idx] + u * (c2[idx] + u * c3[idx])), tv * inv_basis, comp, freq)

        if m > 65:
            free(xs); free(ys); free(h); free(d); free(slopes); free(t_ext); free(inv_dt); free(c0); free(c1); free(c2); free(c3)
        _apply_precision_batch_c(out, n, round_decimals, is_trunc)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        cdef int n_nodes = t_nodes.shape[0]
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        cdef const double[:] t_c = _as_contig_f64(t_nodes)
        cdef const double[:] y_c = _as_contig_f64(y_nodes)
        self._ensure_cache(&t_c[0], &y_c[0], n_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_cached_c(t, &y_c[0], n_nodes, &ln_df, &fwd)
        return fwd

    def __reduce__(self):
        return (
            type(self),
            (
                int(self._extrap_left),
                int(self._extrap_right),
                float(self._day_count_basis),
                compounding_name(self._compounding),
                int(self._freq),
            ),
        )


cdef class MonotoneConvexInterpolator(Interpolator):
    """Interpolação Monotone Convex de Hagan e West (2006) para taxas a termo e curvas soberanas/OIS."""

    def __cinit__(self):
        self._cached_n = 0
        self._cached_m = 0
        self._cached_t = NULL
        self._cached_y = NULL
        self._taus = NULL
        self._zcum = NULL
        self._fd = NULL
        self._fnodes = NULL

    def __dealloc__(self):
        if self._cached_t != NULL:
            free(self._cached_t)
            self._cached_t = NULL
        if self._cached_y != NULL:
            free(self._cached_y)
            self._cached_y = NULL
        if self._taus != NULL:
            free(self._taus)
            self._taus = NULL
        if self._zcum != NULL:
            free(self._zcum)
            self._zcum = NULL
        if self._fd != NULL:
            free(self._fd)
            self._fd = NULL
        if self._fnodes != NULL:
            free(self._fnodes)
            self._fnodes = NULL

    def __init__(
        self,
        int extrap_left=0,
        int extrap_right=0,
        double day_count_basis=365.0,
        object compounding="continuous",
        int freq=1,
        bint enforce_positivity=True,
    ):
        super().__init__(extrap_left, extrap_right)
        if day_count_basis <= 0.0:
            raise ValueError("day_count_basis deve ser positivo.")
        self._day_count_basis = day_count_basis
        self._compounding = _coerce_compounding(compounding)
        self._freq = max(1, freq)
        self._enforce_positivity = enforce_positivity

    @property
    def day_count_basis(self):
        return self._day_count_basis

    @property
    def compounding(self):
        return compounding_name(self._compounding)

    @property
    def freq(self):
        return self._freq

    cdef void _ensure_cache(self, const double *t_nodes, const double *y_nodes, int n_nodes) except *:
        cdef int i, start_idx, m
        cdef bint match = (self._cached_n == n_nodes and self._cached_t != NULL and self._cached_y != NULL)
        if match:
            for i in range(n_nodes):
                if self._cached_t[i] != t_nodes[i] or self._cached_y[i] != y_nodes[i]:
                    match = False
                    break
        if match:
            return

        start_idx = 1 if (n_nodes > 1 and t_nodes[0] <= 0.0) else 0
        m = (n_nodes - start_idx) + 1
        if self._cached_n == n_nodes and self._cached_m == m and self._cached_t != NULL and self._cached_y != NULL:
            for i in range(n_nodes):
                self._cached_t[i] = t_nodes[i]
                self._cached_y[i] = y_nodes[i]
            _build_monotone_convex_arrays_c(
                t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq,
                self._enforce_positivity, start_idx, m, self._taus, self._zcum, self._fd, self._fnodes,
            )
            return

        if self._cached_t != NULL: free(self._cached_t); self._cached_t = NULL
        if self._cached_y != NULL: free(self._cached_y); self._cached_y = NULL
        if self._taus != NULL: free(self._taus); self._taus = NULL
        if self._zcum != NULL: free(self._zcum); self._zcum = NULL
        if self._fd != NULL: free(self._fd); self._fd = NULL
        if self._fnodes != NULL: free(self._fnodes); self._fnodes = NULL
        self._cached_n = 0
        self._cached_m = 0

        cdef double *ct = <double *>malloc(n_nodes * sizeof(double))
        cdef double *cy = <double *>malloc(n_nodes * sizeof(double))
        cdef double *taus = <double *>malloc(m * sizeof(double))
        cdef double *zcum = <double *>malloc(m * sizeof(double))
        cdef double *fd = <double *>malloc(m * sizeof(double))
        cdef double *fnodes = <double *>malloc(m * sizeof(double))
        if ct == NULL or cy == NULL or taus == NULL or zcum == NULL or fd == NULL or fnodes == NULL:
            free(ct); free(cy); free(taus); free(zcum); free(fd); free(fnodes)
            raise MemoryError()

        for i in range(n_nodes):
            ct[i] = t_nodes[i]
            cy[i] = y_nodes[i]

        _build_monotone_convex_arrays_c(
            t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq,
            self._enforce_positivity, start_idx, m, taus, zcum, fd, fnodes,
        )

        self._cached_t = ct
        self._cached_y = cy
        self._taus = taus
        self._zcum = zcum
        self._fd = fd
        self._fnodes = fnodes
        self._cached_n = n_nodes
        self._cached_m = m

    cdef void _eval_cached_c(self, double t, const double *y_nodes, int n_nodes, double *out_ln_df, double *out_fwd) noexcept nogil:
        cdef int hint = 0
        _eval_monotone_convex_from_arrays_c(
            t, self._day_count_basis, self._compounding, self._freq, self._extrap_right,
            self._cached_m, y_nodes, n_nodes,
            self._taus, self._zcum, self._fd, self._fnodes, &hint, out_ln_df, out_fwd,
        )

    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) noexcept nogil:
        if n_nodes <= 0:
            return 0.0
        if n_nodes == 1 or t <= 0.0:
            return y_nodes[0]
        if t >= t_nodes[n_nodes - 1] and self._extrap_right == EXTRAP_FLAT:
            return y_nodes[n_nodes - 1]
        cdef int start_idx = 1 if (n_nodes > 1 and t_nodes[0] <= 0.0) else 0
        cdef int m = (n_nodes - start_idx) + 1
        cdef double s_taus[65]
        cdef double s_zcum[65]
        cdef double s_fd[65]
        cdef double s_fnodes[65]
        cdef double *taus = &s_taus[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *zcum = &s_zcum[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *fd = &s_fd[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *fnodes = &s_fnodes[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        if taus == NULL or zcum == NULL or fd == NULL or fnodes == NULL:
            if m > 65:
                free(taus); free(zcum); free(fd); free(fnodes)
            return y_nodes[0]
        _build_monotone_convex_arrays_c(
            t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq,
            self._enforce_positivity, start_idx, m, taus, zcum, fd, fnodes,
        )
        cdef int hint = 0
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        _eval_monotone_convex_from_arrays_c(
            t, self._day_count_basis, self._compounding, self._freq, self._extrap_right,
            m, y_nodes, n_nodes, taus, zcum, fd, fnodes, &hint, &ln_df, &fwd,
        )
        if m > 65:
            free(taus); free(zcum); free(fd); free(fnodes)
        return ln_df_to_rate_inline_c(ln_df, t / self._day_count_basis, self._compounding, self._freq)

    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=0.0, const double *t_sec_nodes=NULL) except *:
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        if n_nodes == 1 or t <= 0.0:
            return y_nodes[0]
        if t >= t_nodes[n_nodes - 1] and self._extrap_right == EXTRAP_FLAT:
            return y_nodes[n_nodes - 1]
        self._ensure_cache(t_nodes, y_nodes, n_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_cached_c(t, y_nodes, n_nodes, &ln_df, &fwd)
        return ln_df_to_rate_inline_c(ln_df, t / self._day_count_basis, self._compounding, self._freq)

    cdef void interpolate_batch_c(
        self,
        const double *t_arr,
        const double *t_sec_arr,
        Py_ssize_t n,
        const double *t_nodes,
        const double *y_nodes,
        int n_nodes,
        const double *t_sec_nodes,
        int round_decimals,
        bint is_trunc,
        double *out,
    ) noexcept nogil:
        cdef Py_ssize_t k, zero_end, right_start, pos, seg_end
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = y_nodes[0]
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef int start_idx = 1 if (n_nodes > 1 and t_nodes[0] <= 0.0) else 0
        cdef int m = (n_nodes - start_idx) + 1
        cdef int max_sub = 2 * (m - 1) if m > 1 else 2

        cdef double stack_taus[65]
        cdef double stack_zcum[65]
        cdef double stack_fd[65]
        cdef double stack_fn[65]
        cdef double stack_st0[130]
        cdef double stack_st1[130]
        cdef double stack_sidt[130]
        cdef double stack_c0[130]
        cdef double stack_c1[130]
        cdef double stack_c2[130]
        cdef double stack_c3[130]

        cdef double *taus = &stack_taus[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *zcum = &stack_zcum[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *fd = &stack_fd[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *fnodes = &stack_fn[0] if m <= 65 else <double *>malloc(m * sizeof(double))
        cdef double *sub_t0 = &stack_st0[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        cdef double *sub_t1 = &stack_st1[0] if max_sub <= 130 else <double *>malloc((max_sub + 1) * sizeof(double))
        cdef double *sub_idt = &stack_sidt[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        cdef double *c0 = &stack_c0[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        cdef double *c1 = &stack_c1[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        cdef double *c2 = &stack_c2[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        cdef double *c3 = &stack_c3[0] if max_sub <= 130 else <double *>malloc(max_sub * sizeof(double))
        if (taus == NULL or zcum == NULL or fd == NULL or fnodes == NULL or
                sub_t0 == NULL or sub_t1 == NULL or sub_idt == NULL or
                c0 == NULL or c1 == NULL or c2 == NULL or c3 == NULL):
            if m > 65:
                free(taus); free(zcum); free(fd); free(fnodes)
            if max_sub > 130:
                free(sub_t0); free(sub_t1); free(sub_idt); free(c0); free(c1); free(c2); free(c3)
            return

        cdef double basis = self._day_count_basis
        cdef double inv_basis = 1.0 / basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_r = self._extrap_right
        _build_monotone_convex_arrays_c(
            t_nodes, y_nodes, n_nodes, basis, comp, freq, self._enforce_positivity,
            start_idx, m, taus, zcum, fd, fnodes,
        )

        cdef double t_last = t_nodes[n_nodes - 1]
        cdef double y0 = y_nodes[0]
        cdef double y_last = y_nodes[n_nodes - 1]
        cdef double tv, tau, u, cum_int, a_r, b_r, cur_t0, cur_t1, cur_idt, p0, p1, p2, p3
        cdef int seg_s, n_sub = 0, j, cur_idx

        if m <= 2:
            if m <= 1:
                for k in range(n):
                    out[k] = y0 if t_arr[k] <= 0.0 else (y_last if (t_arr[k] >= t_last and ex_r == EXTRAP_FLAT) else 0.0)
            else:
                for k in range(n):
                    tv = t_arr[k]
                    if tv <= 0.0:
                        out[k] = y0
                    elif tv >= t_last and ex_r == EXTRAP_FLAT:
                        out[k] = y_last
                    elif comp == CONTINUOUS:
                        out[k] = fd[1]
                    else:
                        tau = tv * inv_basis
                        out[k] = ln_df_to_rate_inline_c(-fd[1] * tau, tau, comp, freq)
            if m > 65:
                free(taus); free(zcum); free(fd); free(fnodes)
            if max_sub > 130:
                free(sub_t0); free(sub_t1); free(sub_idt); free(c0); free(c1); free(c2); free(c3)
            _apply_precision_batch_c(out, n, round_decimals, is_trunc)
            return

        cdef double h_s, fd_s, z0, g0, g1, t0_s, t1_s, dt_s, eta, t_m, denom, A
        for seg_s in range(1, m):
            h_s = taus[seg_s] - taus[seg_s - 1]
            t0_s = taus[seg_s - 1] * basis
            t1_s = taus[seg_s] * basis
            dt_s = t1_s - t0_s
            z0 = zcum[seg_s - 1]
            fd_s = fd[seg_s]
            if h_s <= 1e-12 or dt_s <= 0.0:
                sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 0.0
                c0[n_sub] = zcum[seg_s]; c1[n_sub] = 0.0; c2[n_sub] = 0.0; c3[n_sub] = 0.0
                n_sub += 1
                continue
            g0 = fnodes[seg_s - 1] - fd_s
            g1 = fnodes[seg_s] - fd_s
            if fabs(g0) < 1e-15 and fabs(g1) < 1e-15:
                sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / dt_s
                c0[n_sub] = z0; c1[n_sub] = h_s * fd_s; c2[n_sub] = 0.0; c3[n_sub] = 0.0
                n_sub += 1
            elif (g0 > 0.0 and -2.0 * g0 <= g1 and g1 <= -0.5 * g0) or (g0 < 0.0 and -0.5 * g0 <= g1 and g1 <= -2.0 * g0):
                sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / dt_s
                c0[n_sub] = z0; c1[n_sub] = h_s * (fd_s + g0); c2[n_sub] = h_s * (-2.0 * g0 - g1); c3[n_sub] = h_s * (g0 + g1)
                n_sub += 1
            elif (g0 > 0.0 and -0.5 * g0 < g1 and g1 < 0.0) or (g0 < 0.0 and 0.0 < g1 and g1 < -0.5 * g0):
                eta = (3.0 * g1) / (g1 - g0)
                if eta < 1e-12:
                    sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / dt_s
                    c0[n_sub] = z0; c1[n_sub] = h_s * fd_s; c2[n_sub] = 0.0; c3[n_sub] = 0.0
                    n_sub += 1
                else:
                    t_m = t0_s + eta * dt_s
                    sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t_m; sub_idt[n_sub] = 1.0 / (t_m - t0_s)
                    c0[n_sub] = z0
                    c1[n_sub] = h_s * eta * (fd_s + g0)
                    c2[n_sub] = -h_s * eta * (g0 - g1)
                    c3[n_sub] = h_s * (eta / 3.0) * (g0 - g1)
                    n_sub += 1
                    sub_t0[n_sub] = t_m; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / (t1_s - t_m)
                    c0[n_sub] = z0 + h_s * (eta * (fd_s + g1) + (eta / 3.0) * (g0 - g1))
                    c1[n_sub] = h_s * (1.0 - eta) * (fd_s + g1)
                    c2[n_sub] = 0.0
                    c3[n_sub] = 0.0
                    n_sub += 1
            elif (g0 > 0.0 and g1 < -2.0 * g0) or (g0 < 0.0 and g1 > -2.0 * g0):
                eta = (g1 + 2.0 * g0) / (g1 - g0)
                if eta > 1.0 - 1e-12:
                    sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / dt_s
                    c0[n_sub] = z0; c1[n_sub] = h_s * fd_s; c2[n_sub] = 0.0; c3[n_sub] = 0.0
                    n_sub += 1
                else:
                    t_m = t0_s + eta * dt_s
                    sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t_m; sub_idt[n_sub] = 1.0 / (t_m - t0_s)
                    c0[n_sub] = z0; c1[n_sub] = h_s * eta * (fd_s + g0); c2[n_sub] = 0.0; c3[n_sub] = 0.0
                    n_sub += 1
                    sub_t0[n_sub] = t_m; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / (t1_s - t_m)
                    c0[n_sub] = z0 + h_s * eta * (fd_s + g0)
                    c1[n_sub] = h_s * (1.0 - eta) * (fd_s + g0)
                    c2[n_sub] = 0.0
                    c3[n_sub] = h_s * ((1.0 - eta) / 3.0) * (g1 - g0)
                    n_sub += 1
            else:
                denom = g0 + g1
                if fabs(g0) > 1e-15 and fabs(g1) > 1e-15 and fabs(denom) > 1e-15:
                    eta = g1 / denom
                else:
                    eta = 0.5
                if eta < 0.001:
                    eta = 0.001
                elif eta > 0.999:
                    eta = 0.999
                A = -0.5 * (eta * g0 + (1.0 - eta) * g1)
                t_m = t0_s + eta * dt_s
                sub_t0[n_sub] = t0_s; sub_t1[n_sub] = t_m; sub_idt[n_sub] = 1.0 / (t_m - t0_s)
                c0[n_sub] = z0
                c1[n_sub] = h_s * eta * (fd_s + g0)
                c2[n_sub] = -h_s * eta * (g0 - A)
                c3[n_sub] = h_s * (eta / 3.0) * (g0 - A)
                n_sub += 1
                sub_t0[n_sub] = t_m; sub_t1[n_sub] = t1_s; sub_idt[n_sub] = 1.0 / (t1_s - t_m)
                c0[n_sub] = z0 + h_s * (eta * (fd_s + A) + (eta / 3.0) * (g0 - A))
                c1[n_sub] = h_s * (1.0 - eta) * (fd_s + A)
                c2[n_sub] = 0.0
                c3[n_sub] = h_s * ((1.0 - eta) / 3.0) * (g1 - A)
                n_sub += 1

        if comp == CONTINUOUS:
            for j in range(n_sub):
                c0[j] *= basis
                c1[j] *= basis
                c2[j] *= basis
                c3[j] *= basis

        a_r = (zcum[m - 1] - fnodes[m - 1] * taus[m - 1]) * basis
        b_r = fnodes[m - 1]

        if _is_non_decreasing(t_arr, n):
            zero_end = _upper_bound(t_arr, 0, n, 0.0)
            for k in range(zero_end):
                out[k] = y0
            right_start = _lower_bound(t_arr, zero_end, n, t_last)
            pos = _upper_bound(t_arr, zero_end, right_start, sub_t0[0])
            for j in range(n_sub):
                seg_end = _upper_bound(t_arr, pos, right_start, sub_t1[j])
                if seg_end > pos:
                    cur_t0 = sub_t0[j]
                    cur_idt = sub_idt[j]
                    p0 = c0[j]; p1 = c1[j]; p2 = c2[j]; p3 = c3[j]
                    if comp == CONTINUOUS:
                        for k in range(pos, seg_end):
                            tv = t_arr[k]
                            u = (tv - cur_t0) * cur_idt
                            out[k] = (p0 + u * (p1 + u * (p2 + u * p3))) / tv
                    else:
                        for k in range(pos, seg_end):
                            tv = t_arr[k]
                            u = (tv - cur_t0) * cur_idt
                            cum_int = p0 + u * (p1 + u * (p2 + u * p3))
                            out[k] = ln_df_to_rate_inline_c(-cum_int, tv * inv_basis, comp, freq)
                    pos = seg_end
            if ex_r == EXTRAP_FLAT:
                for k in range(right_start, n):
                    out[k] = y_last
            elif comp == CONTINUOUS:
                for k in range(right_start, n):
                    tv = t_arr[k]
                    out[k] = a_r / tv + b_r
            else:
                for k in range(right_start, n):
                    tv = t_arr[k]
                    tau = tv * inv_basis
                    cum_int = zcum[m - 1] + fnodes[m - 1] * (tau - taus[m - 1])
                    out[k] = ln_df_to_rate_inline_c(-cum_int, tau, comp, freq)
        else:
            for k in range(n):
                tv = t_arr[k]
                if tv <= 0.0:
                    out[k] = y0
                elif tv >= t_last:
                    if ex_r == EXTRAP_FLAT:
                        out[k] = y_last
                    elif comp == CONTINUOUS:
                        out[k] = a_r / tv + b_r
                    else:
                        tau = tv * inv_basis
                        out[k] = ln_df_to_rate_inline_c(-(zcum[m - 1] + fnodes[m - 1] * (tau - taus[m - 1])), tau, comp, freq)
                else:
                    cur_idx = _find_interval_branchless(tv, sub_t0, n_sub)
                    u = (tv - sub_t0[cur_idx]) * sub_idt[cur_idx]
                    if comp == CONTINUOUS:
                        out[k] = (c0[cur_idx] + u * (c1[cur_idx] + u * (c2[cur_idx] + u * c3[cur_idx]))) / tv
                    else:
                        out[k] = ln_df_to_rate_inline_c(-(c0[cur_idx] + u * (c1[cur_idx] + u * (c2[cur_idx] + u * c3[cur_idx]))), tv * inv_basis, comp, freq)

        if m > 65:
            free(taus); free(zcum); free(fd); free(fnodes)
        if max_sub > 130:
            free(sub_t0); free(sub_t1); free(sub_idt); free(c0); free(c1); free(c2); free(c3)
        _apply_precision_batch_c(out, n, round_decimals, is_trunc)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        cdef int n_nodes = t_nodes.shape[0]
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        cdef const double[:] t_c = _as_contig_f64(t_nodes)
        cdef const double[:] y_c = _as_contig_f64(y_nodes)
        self._ensure_cache(&t_c[0], &y_c[0], n_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_cached_c(t, &y_c[0], n_nodes, &ln_df, &fwd)
        return fwd

    def __reduce__(self):
        return (
            type(self),
            (
                int(self._extrap_left),
                int(self._extrap_right),
                float(self._day_count_basis),
                compounding_name(self._compounding),
                int(self._freq),
                bool(self._enforce_positivity),
            ),
        )
