# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
from libc.math cimport pow, log, exp, fabs, sqrt
from libc.stdlib cimport malloc, free

from bz_pricing.core.conventions cimport (
    DayCountConvention,
    CompoundingType,
    EXPONENTIAL_B3,
    SIMPLE_LINEAR,
    COMPOUND_ANNUAL,
    CONTINUOUS,
)
from bz_pricing.core.discount cimport (
    apply_precision_c,
    coerce_compounding as _coerce_compounding,
    compounding_name,
    ln_df_to_rate_c as _ln_df_to_rate,
    rate_to_ln_df_c as _rate_to_ln_df,
)
from bz_pricing.core.interpolators cimport EXTRAP_FLAT, EXTRAP_FLAT_FORWARD, EXTRAP_LINEAR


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
        ys[i + offset] = _rate_to_ln_df(y_nodes[i], xs[i + offset], compounding, freq)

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
        out_fwd[0] = 0.0
        return
    cdef double tau = t / day_count_basis
    if m == 2:
        out_ln_df[0] = ys[0] + d[0] * (tau - xs[0])
        out_fwd[0] = -d[0]
        return
    if tau <= 0.0:
        out_ln_df[0] = 0.0
        out_fwd[0] = -slopes[0]
        return
    cdef double ln_v, dlndf
    if tau >= xs[m - 1]:
        if extrap_right == EXTRAP_FLAT:
            ln_v = _rate_to_ln_df(y_nodes[n_nodes - 1], tau, compounding, freq)
            out_ln_df[0] = ln_v
            out_fwd[0] = -ln_v / tau
            return
        out_ln_df[0] = ys[m - 1] + slopes[m - 1] * (tau - xs[m - 1])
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
    cdef double dh00 = (6.0 * u2 - 6.0 * u) / h_seg if h_seg > 1e-12 else 0.0
    cdef double dh10 = 3.0 * u2 - 4.0 * u + 1.0
    cdef double dh01 = (-6.0 * u2 + 6.0 * u) / h_seg if h_seg > 1e-12 else 0.0
    cdef double dh11 = 3.0 * u2 - 2.0 * u

    ln_v = ys[idx] * h00 + h_seg * slopes[idx] * h10 + ys[idx + 1] * h01 + h_seg * slopes[idx + 1] * h11
    dlndf = ys[idx] * dh00 + h_seg * slopes[idx] * dh10 + ys[idx + 1] * dh01 + h_seg * slopes[idx + 1] * dh11
    out_ln_df[0] = ln_v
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
        zcum[i] = -_rate_to_ln_df(y_nodes[start_idx + i - 1], taus[i], compounding, freq)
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
            cum_int = -_rate_to_ln_df(y_nodes[n_nodes - 1], tau, compounding, freq)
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
            out[k] = apply_precision_c(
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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_f = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, w, val
        cdef bint all_pos = True
        if ln_f != NULL and inv_dt != NULL:
            for i in range(n_nodes):
                if 1.0 + y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = log(1.0 + y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_nodes[idx] == t_nodes[idx + 1]:
                        val = y_nodes[idx]
                    else:
                        w = (tv - t_nodes[idx]) * inv_dt[idx]
                        val = exp(ln_f[idx] + (ln_f[idx + 1] - ln_f[idx]) * w) - 1.0
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_f)
                free(inv_dt)
                return
        if ln_f != NULL:
            free(ln_f)
        if inv_dt != NULL:
            free(inv_dt)
        for k in range(n):
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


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
        if t1 == t2 or fabs(t) < 1e-12:
            return y1
        cdef double f1 = pow(1.0 + y1, t1 / 252.0)
        cdef double f2 = pow(1.0 + y2, t2 / 252.0)
        cdef double forward = f1 * pow(f2 / f1, (t - t1) / (t2 - t1))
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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_f = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, w, ln_fwd, val
        cdef bint all_pos = True
        if ln_f != NULL and inv_dt != NULL:
            for i in range(n_nodes):
                if 1.0 + y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = (t_nodes[i] / 252.0) * log(1.0 + y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_nodes[idx] == t_nodes[idx + 1] or fabs(tv) < 1e-12:
                        val = y_nodes[idx]
                    else:
                        w = (tv - t_nodes[idx]) * inv_dt[idx]
                        ln_fwd = ln_f[idx] + (ln_f[idx + 1] - ln_f[idx]) * w
                        val = exp(ln_fwd * (252.0 / tv)) - 1.0
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_f)
                free(inv_dt)
                return
        if ln_f != NULL:
            free(ln_f)
        if inv_dt != NULL:
            free(inv_dt)
        for k in range(n):
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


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
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_f = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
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
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_f)
                free(inv_dt)
                return
        if ln_f != NULL:
            free(ln_f)
        if inv_dt != NULL:
            free(inv_dt)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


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
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_f = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *inv_dc = <double *>malloc((n_nodes - 1) * sizeof(double))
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
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_f)
                free(inv_dt)
                free(inv_dc)
                return
        if ln_f != NULL:
            free(ln_f)
        if inv_dt != NULL:
            free(inv_dt)
        if inv_dc != NULL:
            free(inv_dc)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef const double *dc_nodes = t_sec_nodes if t_sec_nodes != NULL else t_nodes
        cdef double *f_nodes = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef double *inv_dc = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef bint has_sec_nodes = (t_sec_nodes != NULL)
        cdef double tv, ts, dc1, dc2, fwd, val
        if f_nodes != NULL and inv_dt != NULL and inv_dc != NULL:
            for i in range(n_nodes):
                f_nodes[i] = (y_nodes[i] * dc_nodes[i]) / 360.0
            for i in range(n_nodes - 1):
                inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                inv_dc[i] = 1.0 / (dc_nodes[i + 1] - dc_nodes[i]) if dc_nodes[i + 1] != dc_nodes[i] else 0.0
            for k in range(n):
                tv = t_arr[k]
                ts = t_sec_arr[k] if t_sec_arr != NULL else 0.0
                idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                if idx == -1:
                    val = y_nodes[0]
                elif idx == -2:
                    val = y_nodes[n_nodes - 1]
                else:
                    dc1 = dc_nodes[idx]
                    dc2 = dc_nodes[idx + 1]
                    if ts == 0.0:
                        ts = (dc1 + (dc2 - dc1) * ((tv - t_nodes[idx]) * inv_dt[idx])) if has_sec_nodes else tv
                    if dc1 == dc2:
                        val = y_nodes[idx]
                    else:
                        if ts == 0.0:
                            ts = 1.0
                        fwd = f_nodes[idx] + (f_nodes[idx + 1] - f_nodes[idx]) * ((ts - dc1) * inv_dc[idx])
                        val = (fwd * 360.0) / ts
                out[k] = apply_precision_c(val, round_decimals, is_trunc)
            free(f_nodes)
            free(inv_dt)
            free(inv_dc)
            return
        if f_nodes != NULL:
            free(f_nodes)
        if inv_dt != NULL:
            free(inv_dt)
        if inv_dc != NULL:
            free(inv_dc)
        cdef double t_s
        for k in range(n):
            t_s = t_sec_arr[k] if t_sec_arr != NULL else 0.0
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, t_s, t_sec_nodes), round_decimals, is_trunc)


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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_p = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, w, val
        cdef bint all_pos = True
        if ln_p != NULL and inv_dt != NULL:
            for i in range(n_nodes):
                if y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_p[i] = log(y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_nodes[idx] == t_nodes[idx + 1]:
                        val = y_nodes[idx]
                    else:
                        w = (tv - t_nodes[idx]) * inv_dt[idx]
                        val = exp(ln_p[idx] + (ln_p[idx + 1] - ln_p[idx]) * w)
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_p)
                free(inv_dt)
                return
        if ln_p != NULL:
            free(ln_p)
        if inv_dt != NULL:
            free(inv_dt)
        for k in range(n):
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double *ln_f = <double *>malloc(n_nodes * sizeof(double))
        cdef double *inv_dt = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef int last_idx = 0
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right
        cdef double tv, w, ln_fwd, val
        cdef bint all_pos = True
        if ln_f != NULL and inv_dt != NULL:
            for i in range(n_nodes):
                if 1.0 + y_nodes[i] <= 0.0:
                    all_pos = False
                    break
                ln_f[i] = (t_nodes[i] / 252.0) * log(1.0 + y_nodes[i])
            if all_pos:
                for i in range(n_nodes - 1):
                    inv_dt[i] = 1.0 / (t_nodes[i + 1] - t_nodes[i]) if t_nodes[i + 1] != t_nodes[i] else 0.0
                for k in range(n):
                    tv = t_arr[k]
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx == -1:
                        val = y_nodes[0]
                    elif idx == -2:
                        val = y_nodes[n_nodes - 1]
                    elif t_nodes[idx] == t_nodes[idx + 1] or fabs(tv) < 1e-12:
                        val = y_nodes[idx]
                    else:
                        w = (tv - t_nodes[idx]) * inv_dt[idx]
                        ln_fwd = ln_f[idx] + (ln_f[idx + 1] - ln_f[idx]) * w
                        val = exp(ln_fwd * (252.0 / tv)) - 1.0
                    out[k] = apply_precision_c(val, round_decimals, is_trunc)
                free(ln_f)
                free(inv_dt)
                return
        if ln_f != NULL:
            free(ln_f)
        if inv_dt != NULL:
            free(inv_dt)
        for k in range(n):
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)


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
        cdef double ln0 = _rate_to_ln_df(y_nodes[0], tau0, self._compounding, self._freq) if t0 > 0.0 else 0.0
        cdef double f0, f_left, slope, t1, t2, ln1, ln2, ln_t, ta, tb, lna, lnb
        cdef int idx = 0
        cdef int lo, hi, mid

        if n_nodes == 1 or t <= 0.0:
            ln0 = _rate_to_ln_df(y_nodes[0], tau0, self._compounding, self._freq)
            f0 = -ln0 / tau0
            out_ln_df[0] = 0.0 if t <= 0.0 else -f0 * tau
            out_fwd[0] = f0
            return

        if t <= t0:
            if self._extrap_left == EXTRAP_FLAT:
                ln_t = _rate_to_ln_df(y_nodes[0], tau, self._compounding, self._freq)
                out_ln_df[0] = ln_t
                out_fwd[0] = -ln_t / tau if tau > 1e-12 else 0.0
                return
            f_left = (-ln0 / tau0) if tau0 > 1e-12 else y_nodes[0]
            out_ln_df[0] = -f_left * tau
            out_fwd[0] = f_left
            return

        if t >= t_nodes[n_nodes - 1]:
            if self._extrap_right == EXTRAP_FLAT:
                ln_t = _rate_to_ln_df(y_nodes[n_nodes - 1], tau, self._compounding, self._freq)
                out_ln_df[0] = ln_t
                out_fwd[0] = -ln_t / tau if tau > 1e-12 else 0.0
                return
            t1 = t_nodes[n_nodes - 2]
            t2 = t_nodes[n_nodes - 1]
            ln1 = _rate_to_ln_df(y_nodes[n_nodes - 2], t1 / self._day_count_basis, self._compounding, self._freq) if t1 > 0.0 else 0.0
            ln2 = _rate_to_ln_df(y_nodes[n_nodes - 1], t2 / self._day_count_basis, self._compounding, self._freq)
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
        lna = _rate_to_ln_df(y_nodes[idx], ta, self._compounding, self._freq) if ta > 0.0 else 0.0
        lnb = _rate_to_ln_df(y_nodes[idx + 1], tb, self._compounding, self._freq)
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
        return _ln_df_to_rate(ln_df, t / self._day_count_basis, self._compounding, self._freq)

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
        cdef Py_ssize_t k
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef double basis = self._day_count_basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_l = self._extrap_left
        cdef int ex_r = self._extrap_right

        cdef double *tau_nodes = <double *>malloc(n_nodes * sizeof(double))
        cdef double *ln_nodes = <double *>malloc(n_nodes * sizeof(double))
        cdef double *slopes = <double *>malloc((n_nodes - 1) * sizeof(double))
        cdef int i, idx
        cdef double t0, t_last, tau0, ln0, f_left, ln_last, tau_last, slope_right, inv_basis
        cdef int last_idx = 0
        cdef double tv, tau, ln_df, val
        if tau_nodes != NULL and ln_nodes != NULL and slopes != NULL:
            for i in range(n_nodes):
                tau_nodes[i] = t_nodes[i] / basis
                ln_nodes[i] = _rate_to_ln_df(y_nodes[i], tau_nodes[i], comp, freq) if tau_nodes[i] > 0.0 else 0.0
            for i in range(n_nodes - 1):
                if tau_nodes[i + 1] != tau_nodes[i]:
                    slopes[i] = (ln_nodes[i + 1] - ln_nodes[i]) / (tau_nodes[i + 1] - tau_nodes[i])
                else:
                    slopes[i] = 0.0

            t0 = t_nodes[0]
            t_last = t_nodes[n_nodes - 1]
            tau0 = t0 / basis if t0 > 0.0 else 1.0
            ln0 = _rate_to_ln_df(y_nodes[0], tau0, comp, freq) if t0 > 0.0 else 0.0
            f_left = (-ln0 / tau0) if tau0 > 1e-12 else y_nodes[0]
            ln_last = ln_nodes[n_nodes - 1]
            tau_last = tau_nodes[n_nodes - 1]
            slope_right = slopes[n_nodes - 2] if tau_last > tau_nodes[n_nodes - 2] else (-ln_last / tau_last)
            inv_basis = 1.0 / basis

            for k in range(n):
                tv = t_arr[k]
                if tv <= 0.0:
                    val = y_nodes[0]
                elif tv <= t0:
                    if ex_l == EXTRAP_FLAT:
                        val = y_nodes[0]
                    else:
                        tau = tv * inv_basis
                        ln_df = -f_left * tau
                        val = (-ln_df / tau) if comp == CONTINUOUS else _ln_df_to_rate(ln_df, tau, comp, freq)
                elif tv >= t_last:
                    if ex_r == EXTRAP_FLAT:
                        val = y_nodes[n_nodes - 1]
                    else:
                        tau = tv * inv_basis
                        ln_df = ln_last + slope_right * (tau - tau_last)
                        val = (-ln_df / tau) if comp == CONTINUOUS else _ln_df_to_rate(ln_df, tau, comp, freq)
                else:
                    idx = _find_interval_hinted(tv, t_nodes, n_nodes, ex_l, ex_r, &last_idx)
                    if idx < 0:
                        idx = 0
                    tau = tv * inv_basis
                    if tau_nodes[idx] == tau_nodes[idx + 1]:
                        ln_df = ln_nodes[idx]
                    else:
                        ln_df = ln_nodes[idx] + slopes[idx] * (tau - tau_nodes[idx])
                    val = (-ln_df / tau) if comp == CONTINUOUS else _ln_df_to_rate(ln_df, tau, comp, freq)
                out[k] = apply_precision_c(val, round_decimals, is_trunc)
            free(tau_nodes)
            free(ln_nodes)
            free(slopes)
            return

        if tau_nodes != NULL:
            free(tau_nodes)
        if ln_nodes != NULL:
            free(ln_nodes)
        if slopes != NULL:
            free(slopes)
        for k in range(n):
            out[k] = apply_precision_c(self.interpolate_c(t_arr[k], t_nodes, y_nodes, n_nodes, 0.0, t_sec_nodes), round_decimals, is_trunc)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        if t_nodes.shape[0] <= 0:
            raise ValueError("Nós de interpolação vazios.")
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_ln_df_and_fwd_c(t, &t_nodes[0], &y_nodes[0], t_nodes.shape[0], &ln_df, &fwd)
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

        if self._cached_t != NULL: free(self._cached_t); self._cached_t = NULL
        if self._cached_y != NULL: free(self._cached_y); self._cached_y = NULL
        if self._xs != NULL: free(self._xs); self._xs = NULL
        if self._ys != NULL: free(self._ys); self._ys = NULL
        if self._h != NULL: free(self._h); self._h = NULL
        if self._d != NULL: free(self._d); self._d = NULL
        if self._slopes != NULL: free(self._slopes); self._slopes = NULL
        self._cached_n = 0
        self._cached_m = 0

        cdef bint prepend_zero = (t_nodes[0] > 0.0)
        m = n_nodes + (1 if prepend_zero else 0)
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
        cdef double *xs = <double *>malloc(m * sizeof(double))
        cdef double *ys = <double *>malloc(m * sizeof(double))
        cdef double *h = <double *>malloc(m * sizeof(double))
        cdef double *d = <double *>malloc(m * sizeof(double))
        cdef double *slopes = <double *>malloc(m * sizeof(double))
        if xs == NULL or ys == NULL or h == NULL or d == NULL or slopes == NULL:
            free(xs); free(ys); free(h); free(d); free(slopes)
            return y_nodes[0]
        _build_logcubic_arrays_c(
            t_nodes, y_nodes, n_nodes, self._day_count_basis, self._compounding, self._freq, m,
            xs, ys, h, d, slopes,
        )
        cdef int hint = 0
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        _eval_logcubic_from_arrays_c(
            t, self._day_count_basis, self._compounding, self._freq, self._extrap_right,
            m, y_nodes, n_nodes, xs, ys, h, d, slopes, &hint, &ln_df, &fwd,
        )
        free(xs); free(ys); free(h); free(d); free(slopes)
        return _ln_df_to_rate(ln_df, t / self._day_count_basis, self._compounding, self._freq)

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
        return _ln_df_to_rate(ln_df, t / self._day_count_basis, self._compounding, self._freq)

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
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef int m = n_nodes + (1 if t_nodes[0] > 0.0 else 0)
        cdef double *xs = <double *>malloc(m * sizeof(double))
        cdef double *ys = <double *>malloc(m * sizeof(double))
        cdef double *h = <double *>malloc(m * sizeof(double))
        cdef double *d = <double *>malloc(m * sizeof(double))
        cdef double *slopes = <double *>malloc(m * sizeof(double))
        if xs == NULL or ys == NULL or h == NULL or d == NULL or slopes == NULL:
            free(xs); free(ys); free(h); free(d); free(slopes)
            return

        cdef double basis = self._day_count_basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_r = self._extrap_right
        _build_logcubic_arrays_c(t_nodes, y_nodes, n_nodes, basis, comp, freq, m, xs, ys, h, d, slopes)

        cdef int hint = 0
        cdef double tv, ln_df = 0.0, fwd = 0.0, val
        cdef double t_last = t_nodes[n_nodes - 1]
        cdef double inv_basis = 1.0 / basis
        for k in range(n):
            tv = t_arr[k]
            if tv <= 0.0:
                val = y_nodes[0]
            elif tv >= t_last and ex_r == EXTRAP_FLAT:
                val = y_nodes[n_nodes - 1]
            else:
                _eval_logcubic_from_arrays_c(
                    tv, basis, comp, freq, ex_r, m, y_nodes, n_nodes,
                    xs, ys, h, d, slopes, &hint, &ln_df, &fwd,
                )
                val = (-ln_df / (tv * inv_basis)) if comp == CONTINUOUS else _ln_df_to_rate(ln_df, tv * inv_basis, comp, freq)
            out[k] = apply_precision_c(val, round_decimals, is_trunc)

        free(xs); free(ys); free(h); free(d); free(slopes)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        cdef int n_nodes = t_nodes.shape[0]
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        self._ensure_cache(&t_nodes[0], &y_nodes[0], n_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_cached_c(t, &y_nodes[0], n_nodes, &ln_df, &fwd)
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

        if self._cached_t != NULL: free(self._cached_t); self._cached_t = NULL
        if self._cached_y != NULL: free(self._cached_y); self._cached_y = NULL
        if self._taus != NULL: free(self._taus); self._taus = NULL
        if self._zcum != NULL: free(self._zcum); self._zcum = NULL
        if self._fd != NULL: free(self._fd); self._fd = NULL
        if self._fnodes != NULL: free(self._fnodes); self._fnodes = NULL
        self._cached_n = 0
        self._cached_m = 0

        start_idx = 1 if (n_nodes > 1 and t_nodes[0] <= 0.0) else 0
        m = (n_nodes - start_idx) + 1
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
        cdef double *taus = <double *>malloc(m * sizeof(double))
        cdef double *zcum = <double *>malloc(m * sizeof(double))
        cdef double *fd = <double *>malloc(m * sizeof(double))
        cdef double *fnodes = <double *>malloc(m * sizeof(double))
        if taus == NULL or zcum == NULL or fd == NULL or fnodes == NULL:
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
        free(taus); free(zcum); free(fd); free(fnodes)
        return _ln_df_to_rate(ln_df, t / self._day_count_basis, self._compounding, self._freq)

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
        return _ln_df_to_rate(ln_df, t / self._day_count_basis, self._compounding, self._freq)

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
        if n <= 0 or n_nodes <= 0:
            return
        if n_nodes == 1:
            for k in range(n):
                out[k] = apply_precision_c(y_nodes[0], round_decimals, is_trunc)
            return

        cdef int start_idx = 1 if (n_nodes > 1 and t_nodes[0] <= 0.0) else 0
        cdef int m = (n_nodes - start_idx) + 1
        cdef double *taus = <double *>malloc(m * sizeof(double))
        cdef double *zcum = <double *>malloc(m * sizeof(double))
        cdef double *fd = <double *>malloc(m * sizeof(double))
        cdef double *fnodes = <double *>malloc(m * sizeof(double))
        if taus == NULL or zcum == NULL or fd == NULL or fnodes == NULL:
            free(taus); free(zcum); free(fd); free(fnodes)
            return

        cdef double basis = self._day_count_basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef int ex_r = self._extrap_right
        _build_monotone_convex_arrays_c(
            t_nodes, y_nodes, n_nodes, basis, comp, freq, self._enforce_positivity,
            start_idx, m, taus, zcum, fd, fnodes,
        )

        cdef int hint = 0
        cdef double tv, ln_df = 0.0, fwd = 0.0, val
        cdef double t_last = t_nodes[n_nodes - 1]
        cdef double inv_basis = 1.0 / basis
        for k in range(n):
            tv = t_arr[k]
            if tv <= 0.0:
                val = y_nodes[0]
            elif tv >= t_last and ex_r == EXTRAP_FLAT:
                val = y_nodes[n_nodes - 1]
            else:
                _eval_monotone_convex_from_arrays_c(
                    tv, basis, comp, freq, ex_r, m, y_nodes, n_nodes,
                    taus, zcum, fd, fnodes, &hint, &ln_df, &fwd,
                )
                val = (-ln_df / (tv * inv_basis)) if comp == CONTINUOUS else _ln_df_to_rate(ln_df, tv * inv_basis, comp, freq)
            out[k] = apply_precision_c(val, round_decimals, is_trunc)

        free(taus); free(zcum); free(fd); free(fnodes)

    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *:
        cdef int n_nodes = t_nodes.shape[0]
        if n_nodes <= 0:
            raise ValueError("Nós de interpolação vazios.")
        self._ensure_cache(&t_nodes[0], &y_nodes[0], n_nodes)
        cdef double ln_df = 0.0
        cdef double fwd = 0.0
        self._eval_cached_c(t, &y_nodes[0], n_nodes, &ln_df, &fwd)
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
