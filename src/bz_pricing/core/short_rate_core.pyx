# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport NAN, exp, fabs, fmax, fmin, llround, log, sqrt
from libc.stdlib cimport free, malloc
import numpy as np
cimport numpy as np


cdef struct _HWTree:
    int n_steps
    int max_width
    int* j_min
    int* j_max
    double* dx
    double* mu_mult
    double* alpha


cdef void _hw1f_free_tree_c(_HWTree* tree) noexcept nogil:
    if tree.j_min != NULL:
        free(tree.j_min)
        tree.j_min = NULL
    if tree.j_max != NULL:
        free(tree.j_max)
        tree.j_max = NULL
    if tree.dx != NULL:
        free(tree.dx)
        tree.dx = NULL
    if tree.mu_mult != NULL:
        free(tree.mu_mult)
        tree.mu_mult = NULL
    if tree.alpha != NULL:
        free(tree.alpha)
        tree.alpha = NULL


cdef inline double _ou_var_c(double dt, double mean_reversion, double sigma) noexcept nogil:
    if sigma <= 1e-12 or dt <= 0.0:
        return 0.0
    if fabs(mean_reversion) <= 1e-8:
        return sigma * sigma * dt
    return (sigma * sigma / (2.0 * mean_reversion)) * (1.0 - exp(-2.0 * mean_reversion * dt))


cdef inline void _branch_probs_c(
    double x_i,
    double mu_mult,
    double dx_next,
    int* out_k,
    double* out_pu,
    double* out_pm,
    double* out_pd,
) noexcept nogil:
    if dx_next <= 1e-15:
        out_k[0] = 0
        out_pu[0] = 0.0
        out_pm[0] = 1.0
        out_pd[0] = 0.0
        return
    cdef double mean_next = x_i * mu_mult
    cdef int k = <int>llround(mean_next / dx_next)
    cdef double u = (mean_next - k * dx_next) / dx_next
    cdef double u2 = u * u
    out_k[0] = k
    out_pu[0] = (1.0 / 6.0) + 0.5 * (u2 + u)
    out_pm[0] = (2.0 / 3.0) - u2
    out_pd[0] = (1.0 / 6.0) + 0.5 * (u2 - u)


cdef int _hw1f_build_tree_c(
    const double* t_grid,
    const double* dfs_grid,
    int n_pts,
    double mean_reversion,
    double sigma,
    _HWTree* tree,
) noexcept nogil:
    """
    Constrói e calibra a árvore trinomial de Hull-White 1-Fator (ou Ho-Lee quando a <= 1e-8)
    sobre a grade temporal heterogênea `t_grid`, ajustando `alpha[i]` exatamente aos fatores
    de desconto de mercado `dfs_grid`. Retorna 0 em sucesso e -1 em erro de memória.
    """
    cdef int n_steps = n_pts - 1
    tree.n_steps = n_steps
    tree.max_width = 1
    tree.j_min = NULL
    tree.j_max = NULL
    tree.dx = NULL
    tree.mu_mult = NULL
    tree.alpha = NULL
    if n_steps <= 0:
        return 0

    tree.j_min = <int*>malloc((n_steps + 1) * sizeof(int))
    tree.j_max = <int*>malloc((n_steps + 1) * sizeof(int))
    tree.dx = <double*>malloc((n_steps + 1) * sizeof(double))
    tree.mu_mult = <double*>malloc(n_steps * sizeof(double))
    tree.alpha = <double*>malloc(n_steps * sizeof(double))
    if (
        tree.j_min == NULL
        or tree.j_max == NULL
        or tree.dx == NULL
        or tree.mu_mult == NULL
        or tree.alpha == NULL
    ):
        _hw1f_free_tree_c(tree)
        return -1

    cdef int i, j, k, j_lo, j_hi, lo_next, hi_next, w, max_w = 1
    cdef double dt, var_i, dx_next, pu, pm, pd, x_ij
    cdef double sum_q, alpha_i, step_disc

    tree.j_min[0] = 0
    tree.j_max[0] = 0
    tree.dx[0] = 0.0

    for i in range(n_steps):
        dt = t_grid[i + 1] - t_grid[i]
        if dt < 1e-12:
            dt = 1e-12
        tree.mu_mult[i] = 1.0 if fabs(mean_reversion) <= 1e-8 else exp(-mean_reversion * dt)
        var_i = _ou_var_c(dt, mean_reversion, sigma)
        dx_next = sqrt(3.0 * var_i) if var_i > 1e-24 else 0.0
        tree.dx[i + 1] = dx_next

        j_lo = tree.j_min[i]
        j_hi = tree.j_max[i]
        if dx_next <= 1e-15:
            tree.j_min[i + 1] = 0
            tree.j_max[i + 1] = 0
        else:
            lo_next = 2147483647
            hi_next = -2147483647
            for j in range(j_lo, j_hi + 1):
                x_ij = j * tree.dx[i]
                k = <int>llround((x_ij * tree.mu_mult[i]) / dx_next)
                if k - 1 < lo_next:
                    lo_next = k - 1
                if k + 1 > hi_next:
                    hi_next = k + 1
            tree.j_min[i + 1] = lo_next
            tree.j_max[i + 1] = hi_next
            w = hi_next - lo_next + 1
            if w > max_w:
                max_w = w

    tree.max_width = max_w
    cdef double* q_curr = <double*>malloc(max_w * sizeof(double))
    cdef double* q_next = <double*>malloc(max_w * sizeof(double))
    if q_curr == NULL or q_next == NULL:
        if q_curr != NULL:
            free(q_curr)
        if q_next != NULL:
            free(q_next)
        _hw1f_free_tree_c(tree)
        return -1

    q_curr[0] = 1.0
    for i in range(n_steps):
        dt = t_grid[i + 1] - t_grid[i]
        if dt < 1e-12:
            dt = 1e-12
        j_lo = tree.j_min[i]
        j_hi = tree.j_max[i]
        lo_next = tree.j_min[i + 1]
        hi_next = tree.j_max[i + 1]
        dx_next = tree.dx[i + 1]

        sum_q = 0.0
        for j in range(j_lo, j_hi + 1):
            x_ij = j * tree.dx[i]
            sum_q += q_curr[j - j_lo] * exp(-x_ij * dt)

        alpha_i = log(fmax(1e-300, sum_q) / fmax(1e-300, dfs_grid[i + 1])) / dt
        tree.alpha[i] = alpha_i

        for j in range(hi_next - lo_next + 1):
            q_next[j] = 0.0

        for j in range(j_lo, j_hi + 1):
            x_ij = j * tree.dx[i]
            _branch_probs_c(x_ij, tree.mu_mult[i], dx_next, &k, &pu, &pm, &pd)
            step_disc = q_curr[j - j_lo] * exp(-(x_ij + alpha_i) * dt)
            if dx_next <= 1e-15:
                q_next[0] += step_disc
            else:
                q_next[(k + 1) - lo_next] += step_disc * pu
                q_next[k - lo_next] += step_disc * pm
                q_next[(k - 1) - lo_next] += step_disc * pd

        for j in range(hi_next - lo_next + 1):
            q_curr[j] = q_next[j]

    free(q_curr)
    free(q_next)
    return 0


cdef double _hw1f_backward_c(
    const _HWTree* tree,
    const double* t_grid,
    const double* cf_grid,
    const int* call_active,
    const double* call_dirty,
    const int* put_active,
    const double* put_dirty,
    double oas,
    double* v_curr,
    double* v_next,
) noexcept nogil:
    """Executa indução retroativa com aplicação de call/put embutidas e spread contínuo OAS."""
    cdef int n_steps = tree.n_steps
    if n_steps <= 0:
        return cf_grid[0]

    cdef int i, j, k, j_lo, j_hi, lo_next, width
    cdef double dt, dx_next, alpha_i, pu, pm, pd, x_ij, cont, c_val, p_val

    width = tree.j_max[n_steps] - tree.j_min[n_steps] + 1
    for j in range(width):
        v_next[j] = cf_grid[n_steps]

    for i in range(n_steps - 1, -1, -1):
        dt = t_grid[i + 1] - t_grid[i]
        if dt < 1e-12:
            dt = 1e-12
        j_lo = tree.j_min[i]
        j_hi = tree.j_max[i]
        lo_next = tree.j_min[i + 1]
        dx_next = tree.dx[i + 1]
        alpha_i = tree.alpha[i] + oas
        c_val = call_dirty[i]
        p_val = put_dirty[i]

        for j in range(j_lo, j_hi + 1):
            x_ij = j * tree.dx[i]
            if dx_next <= 1e-15:
                cont = v_next[0] * exp(-(x_ij + alpha_i) * dt)
            else:
                _branch_probs_c(x_ij, tree.mu_mult[i], dx_next, &k, &pu, &pm, &pd)
                cont = (
                    pu * v_next[(k + 1) - lo_next]
                    + pm * v_next[k - lo_next]
                    + pd * v_next[(k - 1) - lo_next]
                ) * exp(-(x_ij + alpha_i) * dt)

            if call_active[i] != 0:
                cont = fmin(cont, c_val)
            if put_active[i] != 0:
                cont = fmax(cont, p_val)
            v_curr[j - j_lo] = cont + cf_grid[i]

        width = j_hi - j_lo + 1
        for j in range(width):
            v_next[j] = v_curr[j]

    return v_next[0]


cdef inline double _straight_pv_c(
    const double* t_grid,
    const double* dfs_grid,
    const double* cf_grid,
    int n_pts,
    double oas,
) noexcept nogil:
    cdef int i
    cdef double acc = 0.0
    for i in range(n_pts):
        if cf_grid[i] != 0.0:
            acc += cf_grid[i] * dfs_grid[i] * exp(-oas * t_grid[i])
    return acc


cdef double _solve_oas_brent_c(
    const _HWTree* tree,
    const double* t_grid,
    const double* cf_grid,
    const int* call_active,
    const double* call_dirty,
    const int* put_active,
    const double* put_dirty,
    double target_dirty_price,
    double oas_low,
    double oas_high,
    double xtol,
    int max_iter,
    double* v_curr,
    double* v_next,
) noexcept nogil:
    cdef double a = oas_low
    cdef double b = oas_high
    cdef double fa = _hw1f_backward_c(tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, a, v_curr, v_next) - target_dirty_price
    cdef double fb = _hw1f_backward_c(tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
    if fabs(fa) <= 1e-13:
        return a
    if fabs(fb) <= 1e-13:
        return b

    cdef int exp_it = 0
    while fa * fb > 0.0 and exp_it < 8:
        a -= 0.5
        b += 0.5
        fa = _hw1f_backward_c(tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, a, v_curr, v_next) - target_dirty_price
        fb = _hw1f_backward_c(tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
        exp_it += 1
    if fa * fb > 0.0:
        return NAN

    cdef double c = a, fc = fa, d = b - a, e = d, tol_act, p, q, r, s, xm
    cdef int it
    for it in range(max_iter):
        if fb * fc > 0.0:
            c = a
            fc = fa
            d = b - a
            e = d
        if fabs(fc) < fabs(fb):
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        tol_act = 2.0 * 1e-15 * fabs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if fabs(xm) <= tol_act or fabs(fb) <= 1e-13:
            return b
        if fabs(e) >= tol_act and fabs(fa) > fabs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = fabs(p)
            if 2.0 * p < fmin(3.0 * xm * q - fabs(tol_act * q), fabs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a = b
        fa = fb
        if fabs(d) > tol_act:
            b += d
        else:
            b += tol_act if xm >= 0.0 else -tol_act
        fb = _hw1f_backward_c(tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
    return b


cdef int _price_single_tree_c(
    const double* t_grid,
    const double* dfs_grid,
    int n_pts,
    const double* cf_grid,
    const int* call_active,
    const double* call_dirty,
    const int* put_active,
    const double* put_dirty,
    double mean_reversion,
    double sigma,
    double oas,
    double* out_dirty,
) noexcept nogil:
    cdef _HWTree tree
    if _hw1f_build_tree_c(t_grid, dfs_grid, n_pts, mean_reversion, sigma, &tree) != 0:
        return -1
    cdef int mw = tree.max_width if tree.max_width > 0 else 1
    cdef double* v_curr = <double*>malloc(mw * sizeof(double))
    cdef double* v_next = <double*>malloc(mw * sizeof(double))
    if v_curr == NULL or v_next == NULL:
        if v_curr != NULL:
            free(v_curr)
        if v_next != NULL:
            free(v_next)
        _hw1f_free_tree_c(&tree)
        return -1
    out_dirty[0] = _hw1f_backward_c(&tree, t_grid, cf_grid, call_active, call_dirty, put_active, put_dirty, oas, v_curr, v_next)
    free(v_curr)
    free(v_next)
    _hw1f_free_tree_c(&tree)
    return 0


cpdef tuple hw1f_bond_price(
    const double[::1] t_grid,
    const double[::1] dfs_grid,
    const double[::1] cf_grid,
    const int[::1] call_active,
    const double[::1] call_dirty,
    const int[::1] put_active,
    const double[::1] put_dirty,
    double mean_reversion=0.03,
    double sigma=0.01,
    double oas=0.0,
):
    """
    Precifica um título de renda fixa com opções embutidas de call e/ou put pelo modelo
    trinomial de Hull-White 1-Fator em Cython (`nogil`). Retorna `(dirty_price, straight_price)`.
    """
    cdef int n_pts = <int>t_grid.shape[0]
    if n_pts <= 0:
        return (0.0, 0.0)
    cdef double dirty = 0.0
    cdef double straight = 0.0
    cdef int rc = 0
    with nogil:
        rc = _price_single_tree_c(
            &t_grid[0], &dfs_grid[0], n_pts, &cf_grid[0],
            &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0],
            mean_reversion, sigma, oas, &dirty,
        )
        straight = _straight_pv_c(&t_grid[0], &dfs_grid[0], &cf_grid[0], n_pts, oas)
    if rc != 0:
        raise MemoryError("Falha ao alocar buffers da árvore Hull-White.")
    return (dirty, straight)


cpdef double hw1f_bond_oas(
    double target_dirty_price,
    const double[::1] t_grid,
    const double[::1] dfs_grid,
    const double[::1] cf_grid,
    const int[::1] call_active,
    const double[::1] call_dirty,
    const int[::1] put_active,
    const double[::1] put_dirty,
    double mean_reversion=0.03,
    double sigma=0.01,
    double oas_low=-0.50,
    double oas_high=1.50,
    double xtol=1e-10,
    int max_iter=100,
):
    """Resolve o Option-Adjusted Spread (OAS) contínuo por método de Brent em Cython (`nogil`)."""
    cdef int n_pts = <int>t_grid.shape[0]
    if n_pts <= 1:
        return 0.0
    cdef _HWTree tree
    cdef double* v_curr = NULL
    cdef double* v_next = NULL
    cdef double res = NAN
    cdef int mw, rc = 0
    with nogil:
        rc = _hw1f_build_tree_c(&t_grid[0], &dfs_grid[0], n_pts, mean_reversion, sigma, &tree)
        if rc == 0:
            mw = tree.max_width if tree.max_width > 0 else 1
            v_curr = <double*>malloc(mw * sizeof(double))
            v_next = <double*>malloc(mw * sizeof(double))
            if v_curr == NULL or v_next == NULL:
                rc = -1
            else:
                res = _solve_oas_brent_c(
                    &tree, &t_grid[0], &cf_grid[0], &call_active[0], &call_dirty[0],
                    &put_active[0], &put_dirty[0], target_dirty_price,
                    oas_low, oas_high, xtol, max_iter, v_curr, v_next,
                )
            if v_curr != NULL:
                free(v_curr)
            if v_next != NULL:
                free(v_next)
            _hw1f_free_tree_c(&tree)
    if rc != 0:
        raise MemoryError("Falha ao alocar buffers para cálculo de OAS.")
    return res


cpdef tuple hw1f_bond_risk_metrics(
    const double[::1] t_grid,
    const double[::1] dfs_grid,
    const double[::1] dfs_up,
    const double[::1] dfs_dn,
    const double[::1] cf_grid,
    const int[::1] call_active,
    const double[::1] call_dirty,
    const int[::1] put_active,
    const double[::1] put_dirty,
    double mean_reversion=0.03,
    double sigma=0.01,
    double oas=0.0,
    double dy=1e-3,
    double ds=1e-4,
    double dvol=1e-4,
):
    """
    Calcula preço e gregas efetivas completas em Cython (`nogil`):
    `(dirty_price, straight_price, embedded_option_value, eff_duration, eff_dv01, eff_convexity, oas_dv01, spread_duration, vega)`.
    """
    cdef int n_pts = <int>t_grid.shape[0]
    if n_pts <= 1:
        return (cf_grid[0] if n_pts == 1 else 0.0, cf_grid[0] if n_pts == 1 else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    cdef _HWTree tree
    cdef double* v_curr = NULL
    cdef double* v_next = NULL
    cdef double dirty = 0.0, straight = 0.0, p_up = 0.0, p_dn = 0.0
    cdef double p_sp_up = 0.0, p_sp_dn = 0.0, p_vol_up = 0.0, p_vol_dn = 0.0
    cdef double sig_up = sigma + dvol, sig_dn = sigma - dvol
    cdef int mw, rc = 0

    with nogil:
        rc = _hw1f_build_tree_c(&t_grid[0], &dfs_grid[0], n_pts, mean_reversion, sigma, &tree)
        if rc == 0:
            mw = tree.max_width if tree.max_width > 0 else 1
            v_curr = <double*>malloc(mw * sizeof(double))
            v_next = <double*>malloc(mw * sizeof(double))
            if v_curr == NULL or v_next == NULL:
                rc = -1
            else:
                dirty = _hw1f_backward_c(&tree, &t_grid[0], &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas, v_curr, v_next)
                p_sp_up = _hw1f_backward_c(&tree, &t_grid[0], &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas + ds, v_curr, v_next)
                p_sp_dn = _hw1f_backward_c(&tree, &t_grid[0], &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas - ds, v_curr, v_next)
            if v_curr != NULL:
                free(v_curr)
            if v_next != NULL:
                free(v_next)
            _hw1f_free_tree_c(&tree)

        if rc == 0:
            rc = _price_single_tree_c(&t_grid[0], &dfs_up[0], n_pts, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], mean_reversion, sigma, oas, &p_up)
        if rc == 0:
            rc = _price_single_tree_c(&t_grid[0], &dfs_dn[0], n_pts, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], mean_reversion, sigma, oas, &p_dn)
        if rc == 0:
            rc = _price_single_tree_c(&t_grid[0], &dfs_grid[0], n_pts, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], mean_reversion, sig_up, oas, &p_vol_up)
        if rc == 0:
            if sig_dn >= 1e-8:
                rc = _price_single_tree_c(&t_grid[0], &dfs_grid[0], n_pts, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], mean_reversion, sig_dn, oas, &p_vol_dn)
            else:
                p_vol_dn = dirty
        straight = _straight_pv_c(&t_grid[0], &dfs_grid[0], &cf_grid[0], n_pts, oas)

    if rc != 0:
        raise MemoryError("Falha ao alocar buffers para métricas de risco em árvore Hull-White.")

    cdef double opt_val = dirty - straight
    cdef double p_ref = dirty if fabs(dirty) > 1e-12 else 1.0
    cdef double eff_dur = (p_dn - p_up) / (2.0 * dy * p_ref)
    cdef double eff_dv01 = (p_dn - p_up) / (2.0 * (dy / 1e-4))
    cdef double eff_conv = (p_up + p_dn - 2.0 * dirty) / (p_ref * dy * dy)
    cdef double spread_dur = (p_sp_dn - p_sp_up) / (2.0 * ds * p_ref)
    cdef double oas_dv01 = (p_sp_dn - p_sp_up) / (2.0 * (ds / 1e-4))
    cdef double vega = (p_vol_up - p_vol_dn) / (2.0 * dvol) if sig_dn >= 1e-8 else ((p_vol_up - dirty) / dvol)
    return (dirty, straight, opt_val, eff_dur, eff_dv01, eff_conv, oas_dv01, spread_dur, vega)


cpdef np.ndarray hw1f_bond_scenarios_batch(
    const double[::1] t_grid,
    const double[::1] dfs_base,
    const double[::1] cf_grid,
    const int[::1] call_active,
    const double[::1] call_dirty,
    const int[::1] put_active,
    const double[::1] put_dirty,
    double mean_reversion,
    double base_sigma,
    double base_oas,
    const double[::1] rate_shifts,
    const double[::1] spread_shifts,
    const double[::1] vol_shifts,
):
    """
    Reprecifica vetor de M cenários `(rate_shifts, spread_shifts, vol_shifts)` em Cython (`nogil`).
    Quando `vol_shifts[s] == 0.0`, reutiliza a árvore base calibrada pela propriedade exata de translação
    `alpha'_i = alpha_i + dr`, executando apenas uma passagem retroativa em C puro.
    """
    cdef Py_ssize_t m = rate_shifts.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_prices = np.empty(m, dtype=np.float64)
    if m == 0:
        return out_prices
    cdef Py_ssize_t s
    cdef int n_pts = <int>t_grid.shape[0]
    if n_pts <= 1:
        for s in range(m):
            out_prices[s] = cf_grid[0] if n_pts == 1 else 0.0
        return out_prices

    cdef _HWTree base_tree
    cdef double* v_curr = NULL
    cdef double* v_next = NULL
    cdef double sig_eff, sh_tot, val
    cdef int mw, rc = 0

    with nogil:
        rc = _hw1f_build_tree_c(&t_grid[0], &dfs_base[0], n_pts, mean_reversion, base_sigma, &base_tree)
        if rc == 0:
            mw = base_tree.max_width if base_tree.max_width > 0 else 1
            v_curr = <double*>malloc(mw * sizeof(double))
            v_next = <double*>malloc(mw * sizeof(double))
            if v_curr == NULL or v_next == NULL:
                rc = -1
            else:
                for s in range(m):
                    sh_tot = base_oas + rate_shifts[s] + spread_shifts[s]
                    if fabs(vol_shifts[s]) <= 1e-12:
                        out_prices[s] = _hw1f_backward_c(
                            &base_tree, &t_grid[0], &cf_grid[0],
                            &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0],
                            sh_tot, v_curr, v_next,
                        )
                    else:
                        sig_eff = fmax(1e-8, base_sigma + vol_shifts[s])
                        rc = _price_single_tree_c(
                            &t_grid[0], &dfs_base[0], n_pts, &cf_grid[0],
                            &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0],
                            mean_reversion, sig_eff, sh_tot, &val,
                        )
                        if rc != 0:
                            break
                        out_prices[s] = val
            if v_curr != NULL:
                free(v_curr)
            if v_next != NULL:
                free(v_next)
            _hw1f_free_tree_c(&base_tree)
    if rc != 0:
        raise MemoryError("Falha ao alocar buffers para cenários em árvore Hull-White.")
    return out_prices
