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
    int total_nodes
    int* j_min
    int* j_max
    int* node_offsets
    int* k_rel
    double* dt
    double* dx
    double* mu_mult
    double* alpha
    double* exp_x
    double* pu
    double* pm
    double* pd


cdef void _hw1f_init_empty_tree_c(_HWTree* tree) noexcept nogil:
    tree.n_steps = 0
    tree.max_width = 1
    tree.total_nodes = 0
    tree.j_min = NULL
    tree.j_max = NULL
    tree.node_offsets = NULL
    tree.k_rel = NULL
    tree.dt = NULL
    tree.dx = NULL
    tree.mu_mult = NULL
    tree.alpha = NULL
    tree.exp_x = NULL
    tree.pu = NULL
    tree.pm = NULL
    tree.pd = NULL


cdef void _hw1f_free_tree_c(_HWTree* tree) noexcept nogil:
    if tree.j_min != NULL: free(tree.j_min)
    if tree.j_max != NULL: free(tree.j_max)
    if tree.node_offsets != NULL: free(tree.node_offsets)
    if tree.k_rel != NULL: free(tree.k_rel)
    if tree.dt != NULL: free(tree.dt)
    if tree.dx != NULL: free(tree.dx)
    if tree.mu_mult != NULL: free(tree.mu_mult)
    if tree.alpha != NULL: free(tree.alpha)
    if tree.exp_x != NULL: free(tree.exp_x)
    if tree.pu != NULL: free(tree.pu)
    if tree.pm != NULL: free(tree.pm)
    if tree.pd != NULL: free(tree.pd)
    _hw1f_init_empty_tree_c(tree)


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


cdef int _hw1f_build_geometry_c(
    const double* t_grid,
    int n_pts,
    double mean_reversion,
    double sigma,
    _HWTree* tree,
) noexcept nogil:
    """
    Constrói a malha espacial, probabilidades de transição e fatores `exp(-x_ij * dt)`
    de uma árvore trinomial Hull-White 1F sem depender ainda de `dfs_grid`.
    """
    _hw1f_init_empty_tree_c(tree)
    cdef int n_steps = n_pts - 1
    tree.n_steps = n_steps
    if n_steps <= 0:
        return 0

    tree.j_min = <int*>malloc((n_steps + 1) * sizeof(int))
    tree.j_max = <int*>malloc((n_steps + 1) * sizeof(int))
    tree.node_offsets = <int*>malloc((n_steps + 1) * sizeof(int))
    tree.dt = <double*>malloc(n_steps * sizeof(double))
    tree.dx = <double*>malloc((n_steps + 1) * sizeof(double))
    tree.mu_mult = <double*>malloc(n_steps * sizeof(double))
    tree.alpha = <double*>malloc(n_steps * sizeof(double))
    if (
        tree.j_min == NULL
        or tree.j_max == NULL
        or tree.node_offsets == NULL
        or tree.dt == NULL
        or tree.dx == NULL
        or tree.mu_mult == NULL
        or tree.alpha == NULL
    ):
        _hw1f_free_tree_c(tree)
        return -1

    cdef int i, j, k, j_lo, j_hi, lo_next, hi_next, w, max_w = 1, tot_nodes = 0
    cdef double dt_i, var_i, dx_next, pu_v, pm_v, pd_v, x_ij
    cdef bint flat_mr = fabs(mean_reversion) <= 1e-8

    tree.j_min[0] = 0
    tree.j_max[0] = 0
    tree.dx[0] = 0.0
    tree.node_offsets[0] = 0

    for i in range(n_steps):
        dt_i = t_grid[i + 1] - t_grid[i]
        if dt_i < 1e-12:
            dt_i = 1e-12
        tree.dt[i] = dt_i
        tree.mu_mult[i] = 1.0 if flat_mr else exp(-mean_reversion * dt_i)
        var_i = _ou_var_c(dt_i, mean_reversion, sigma)
        dx_next = sqrt(3.0 * var_i) if var_i > 1e-24 else 0.0
        tree.dx[i + 1] = dx_next

        j_lo = tree.j_min[i]
        j_hi = tree.j_max[i]
        tot_nodes += (j_hi - j_lo + 1)
        tree.node_offsets[i + 1] = tot_nodes

        if dx_next <= 1e-15:
            tree.j_min[i + 1] = 0
            tree.j_max[i + 1] = 0
        else:
            if tree.mu_mult[i] >= 0.0:
                lo_next = <int>llround((j_lo * tree.dx[i] * tree.mu_mult[i]) / dx_next) - 1
                hi_next = <int>llround((j_hi * tree.dx[i] * tree.mu_mult[i]) / dx_next) + 1
            else:
                lo_next = <int>llround((j_hi * tree.dx[i] * tree.mu_mult[i]) / dx_next) - 1
                hi_next = <int>llround((j_lo * tree.dx[i] * tree.mu_mult[i]) / dx_next) + 1
            tree.j_min[i + 1] = lo_next
            tree.j_max[i + 1] = hi_next
            w = hi_next - lo_next + 1
            if w > max_w:
                max_w = w

    tree.max_width = max_w
    tree.total_nodes = tot_nodes
    cdef int alloc_n = tot_nodes if tot_nodes > 0 else 1
    tree.k_rel = <int*>malloc(alloc_n * sizeof(int))
    tree.exp_x = <double*>malloc(alloc_n * sizeof(double))
    tree.pu = <double*>malloc(alloc_n * sizeof(double))
    tree.pm = <double*>malloc(alloc_n * sizeof(double))
    tree.pd = <double*>malloc(alloc_n * sizeof(double))
    if (
        tree.k_rel == NULL
        or tree.exp_x == NULL
        or tree.pu == NULL
        or tree.pm == NULL
        or tree.pd == NULL
    ):
        _hw1f_free_tree_c(tree)
        return -1

    cdef int idx = 0
    for i in range(n_steps):
        dt_i = tree.dt[i]
        j_lo = tree.j_min[i]
        j_hi = tree.j_max[i]
        lo_next = tree.j_min[i + 1]
        dx_next = tree.dx[i + 1]
        for j in range(j_lo, j_hi + 1):
            x_ij = j * tree.dx[i]
            tree.exp_x[idx] = exp(-x_ij * dt_i)
            _branch_probs_c(x_ij, tree.mu_mult[i], dx_next, &k, &pu_v, &pm_v, &pd_v)
            tree.k_rel[idx] = k - lo_next
            tree.pu[idx] = pu_v
            tree.pm[idx] = pm_v
            tree.pd[idx] = pd_v
            idx += 1

    return 0


cdef void _hw1f_calibrate_alpha_c(
    _HWTree* tree,
    const double* dfs_grid,
    double* q_buf0,
    double* q_buf1,
) noexcept nogil:
    """Calibra `tree.alpha[i]` sobre `dfs_grid` usando a geometria pré-computada sem cópia de vetores."""
    cdef int n_steps = tree.n_steps
    if n_steps <= 0:
        return
    cdef double* q_curr = q_buf0
    cdef double* q_next = q_buf1
    cdef double* q_tmp
    cdef int i, j_idx, width, width_next, node_off, kr
    cdef double dt_i, dx_next, sum_q, alpha_i, exp_alpha, step_disc
    cdef const double* exp_x_ptr = tree.exp_x
    cdef const int* k_rel_ptr = tree.k_rel
    cdef const double* pu_ptr = tree.pu
    cdef const double* pm_ptr = tree.pm
    cdef const double* pd_ptr = tree.pd

    q_curr[0] = 1.0
    for i in range(n_steps):
        dt_i = tree.dt[i]
        width = tree.j_max[i] - tree.j_min[i] + 1
        width_next = tree.j_max[i + 1] - tree.j_min[i + 1] + 1
        dx_next = tree.dx[i + 1]
        node_off = tree.node_offsets[i]

        sum_q = 0.0
        for j_idx in range(width):
            sum_q += q_curr[j_idx] * exp_x_ptr[node_off + j_idx]

        tree.alpha[i] = log(fmax(1e-300, sum_q) / fmax(1e-300, dfs_grid[i + 1])) / dt_i
        exp_alpha = fmax(1e-300, dfs_grid[i + 1]) / fmax(1e-300, sum_q)

        for j_idx in range(width_next):
            q_next[j_idx] = 0.0

        if dx_next <= 1e-15:
            for j_idx in range(width):
                q_next[0] += q_curr[j_idx] * exp_x_ptr[node_off + j_idx] * exp_alpha
        else:
            for j_idx in range(width):
                step_disc = q_curr[j_idx] * (exp_x_ptr[node_off + j_idx] * exp_alpha)
                kr = k_rel_ptr[node_off + j_idx]
                q_next[kr + 1] += step_disc * pu_ptr[node_off + j_idx]
                q_next[kr] += step_disc * pm_ptr[node_off + j_idx]
                q_next[kr - 1] += step_disc * pd_ptr[node_off + j_idx]

        q_tmp = q_curr
        q_curr = q_next
        q_next = q_tmp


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
    if _hw1f_build_geometry_c(t_grid, n_pts, mean_reversion, sigma, tree) != 0:
        return -1
    if tree.n_steps <= 0:
        return 0
    cdef int mw = tree.max_width if tree.max_width > 0 else 1
    cdef double stack_q0[256]
    cdef double stack_q1[256]
    cdef double* q0 = &stack_q0[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
    cdef double* q1 = &stack_q1[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
    if q0 == NULL or q1 == NULL:
        if mw > 256:
            if q0 != NULL: free(q0)
            if q1 != NULL: free(q1)
        _hw1f_free_tree_c(tree)
        return -1
    _hw1f_calibrate_alpha_c(tree, dfs_grid, q0, q1)
    if mw > 256:
        free(q0)
        free(q1)
    return 0


cdef double _hw1f_backward_c(
    const _HWTree* tree,
    const double* cf_grid,
    const int* call_active,
    const double* call_dirty,
    const int* put_active,
    const double* put_dirty,
    double oas,
    double* v_curr,
    double* v_next,
) noexcept nogil:
    """Executa indução retroativa com fatores pré-computados e troca de ponteiros sem cópia de vetor."""
    cdef int n_steps = tree.n_steps
    if n_steps <= 0:
        return cf_grid[0]

    cdef int i, j_idx, width, node_off, kr
    cdef double dx_next, exp_alpha_oas, cont, c_val, p_val, cf_i, step_disc
    cdef bint c_act, p_act
    cdef double* v_c = v_curr
    cdef double* v_n = v_next
    cdef double* v_tmp
    cdef const double* exp_x_ptr = tree.exp_x
    cdef const int* k_rel_ptr = tree.k_rel
    cdef const double* pu_ptr = tree.pu
    cdef const double* pm_ptr = tree.pm
    cdef const double* pd_ptr = tree.pd

    width = tree.j_max[n_steps] - tree.j_min[n_steps] + 1
    for j_idx in range(width):
        v_n[j_idx] = cf_grid[n_steps]

    for i in range(n_steps - 1, -1, -1):
        width = tree.j_max[i] - tree.j_min[i] + 1
        node_off = tree.node_offsets[i]
        dx_next = tree.dx[i + 1]
        exp_alpha_oas = exp(-(tree.alpha[i] + oas) * tree.dt[i])
        c_act = (call_active[i] != 0)
        p_act = (put_active[i] != 0)
        c_val = call_dirty[i]
        p_val = put_dirty[i]
        cf_i = cf_grid[i]

        if dx_next <= 1e-15:
            if not c_act and not p_act:
                for j_idx in range(width):
                    v_c[j_idx] = v_n[0] * (exp_x_ptr[node_off + j_idx] * exp_alpha_oas) + cf_i
            else:
                for j_idx in range(width):
                    cont = v_n[0] * (exp_x_ptr[node_off + j_idx] * exp_alpha_oas)
                    if c_act and c_val < cont:
                        cont = c_val
                    if p_act and p_val > cont:
                        cont = p_val
                    v_c[j_idx] = cont + cf_i
        else:
            if not c_act and not p_act:
                for j_idx in range(width):
                    kr = k_rel_ptr[node_off + j_idx]
                    step_disc = exp_x_ptr[node_off + j_idx] * exp_alpha_oas
                    v_c[j_idx] = (
                        pu_ptr[node_off + j_idx] * v_n[kr + 1]
                        + pm_ptr[node_off + j_idx] * v_n[kr]
                        + pd_ptr[node_off + j_idx] * v_n[kr - 1]
                    ) * step_disc + cf_i
            else:
                for j_idx in range(width):
                    kr = k_rel_ptr[node_off + j_idx]
                    step_disc = exp_x_ptr[node_off + j_idx] * exp_alpha_oas
                    cont = (
                        pu_ptr[node_off + j_idx] * v_n[kr + 1]
                        + pm_ptr[node_off + j_idx] * v_n[kr]
                        + pd_ptr[node_off + j_idx] * v_n[kr - 1]
                    ) * step_disc
                    if c_act and c_val < cont:
                        cont = c_val
                    if p_act and p_val > cont:
                        cont = p_val
                    v_c[j_idx] = cont + cf_i

        v_tmp = v_n
        v_n = v_c
        v_c = v_tmp

    return v_n[0]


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
    cdef double fa = _hw1f_backward_c(tree, cf_grid, call_active, call_dirty, put_active, put_dirty, a, v_curr, v_next) - target_dirty_price
    cdef double fb = _hw1f_backward_c(tree, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
    if fabs(fa) <= 1e-13:
        return a
    if fabs(fb) <= 1e-13:
        return b

    cdef int exp_it = 0
    while fa * fb > 0.0 and exp_it < 8:
        a -= 0.5
        b += 0.5
        fa = _hw1f_backward_c(tree, cf_grid, call_active, call_dirty, put_active, put_dirty, a, v_curr, v_next) - target_dirty_price
        fb = _hw1f_backward_c(tree, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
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
        fb = _hw1f_backward_c(tree, cf_grid, call_active, call_dirty, put_active, put_dirty, b, v_curr, v_next) - target_dirty_price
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
    cdef double stack_vc[256]
    cdef double stack_vn[256]
    cdef double* v_curr = &stack_vc[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
    cdef double* v_next = &stack_vn[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
    if v_curr == NULL or v_next == NULL:
        if mw > 256:
            if v_curr != NULL: free(v_curr)
            if v_next != NULL: free(v_next)
        _hw1f_free_tree_c(&tree)
        return -1
    out_dirty[0] = _hw1f_backward_c(&tree, cf_grid, call_active, call_dirty, put_active, put_dirty, oas, v_curr, v_next)
    if mw > 256:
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
    cdef double stack_vc[256]
    cdef double stack_vn[256]
    cdef double* v_curr = NULL
    cdef double* v_next = NULL
    cdef double res = NAN
    cdef int mw, rc = 0
    with nogil:
        rc = _hw1f_build_tree_c(&t_grid[0], &dfs_grid[0], n_pts, mean_reversion, sigma, &tree)
        if rc == 0:
            mw = tree.max_width if tree.max_width > 0 else 1
            v_curr = &stack_vc[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
            v_next = &stack_vn[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
            if v_curr == NULL or v_next == NULL:
                rc = -1
            else:
                res = _solve_oas_brent_c(
                    &tree, &t_grid[0], &cf_grid[0], &call_active[0], &call_dirty[0],
                    &put_active[0], &put_dirty[0], target_dirty_price,
                    oas_low, oas_high, xtol, max_iter, v_curr, v_next,
                )
            if mw > 256:
                if v_curr != NULL: free(v_curr)
                if v_next != NULL: free(v_next)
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
    cdef double stack_vc[256]
    cdef double stack_vn[256]
    cdef double* v_curr = NULL
    cdef double* v_next = NULL
    cdef double dirty = 0.0, straight = 0.0, p_up = 0.0, p_dn = 0.0
    cdef double p_sp_up = 0.0, p_sp_dn = 0.0, p_vol_up = 0.0, p_vol_dn = 0.0
    cdef double sig_up = sigma + dvol, sig_dn = sigma - dvol
    cdef int mw = 0, rc = 0

    with nogil:
        rc = _hw1f_build_tree_c(&t_grid[0], &dfs_grid[0], n_pts, mean_reversion, sigma, &tree)
        if rc == 0:
            mw = tree.max_width if tree.max_width > 0 else 1
            v_curr = &stack_vc[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
            v_next = &stack_vn[0] if mw <= 256 else <double*>malloc(mw * sizeof(double))
            if v_curr == NULL or v_next == NULL:
                rc = -1
            else:
                dirty = _hw1f_backward_c(&tree, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas, v_curr, v_next)
                p_sp_up = _hw1f_backward_c(&tree, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas + ds, v_curr, v_next)
                p_sp_dn = _hw1f_backward_c(&tree, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas - ds, v_curr, v_next)

                # Reaproveita a geometria espacial e probabilidades de `tree` para `dfs_up` e `dfs_dn`
                _hw1f_calibrate_alpha_c(&tree, &dfs_up[0], v_curr, v_next)
                p_up = _hw1f_backward_c(&tree, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas, v_curr, v_next)
                _hw1f_calibrate_alpha_c(&tree, &dfs_dn[0], v_curr, v_next)
                p_dn = _hw1f_backward_c(&tree, &cf_grid[0], &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0], oas, v_curr, v_next)
            if mw > 256:
                if v_curr != NULL: free(v_curr)
                if v_next != NULL: free(v_next)
            _hw1f_free_tree_c(&tree)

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
    double qty=1.0,
    double[:, :] out_mat_buf=None,
    int col_idx=-1,
):
    """
    Reprecifica vetor de M cenários `(rate_shifts, spread_shifts, vol_shifts)` em Cython (`nogil`).
    Agrupa cenários com a mesma volatilidade efetiva para construir cada árvore apenas uma vez,
    e grava diretamente em `out_mat_buf[:, col_idx]` quando fornecido.
    """
    cdef Py_ssize_t m = rate_shifts.shape[0]
    cdef bint use_ext_buf = (out_mat_buf is not None) and (col_idx >= 0)
    cdef np.ndarray[np.float64_t, ndim=1] out_prices
    cdef double[:, :] out_mat_v
    cdef double[:] out_vec_v

    if use_ext_buf:
        if out_mat_buf.shape[0] < m or col_idx >= out_mat_buf.shape[1]:
            raise ValueError("Buffer de saída insuficiente em hw1f_bond_scenarios_batch.")
        out_mat_v = out_mat_buf
        if m == 0:
            return np.asarray(out_mat_buf)
    else:
        out_prices = np.empty(m, dtype=np.float64)
        if m == 0:
            return out_prices
        out_vec_v = out_prices

    cdef Py_ssize_t s, pos
    cdef int n_pts = <int>t_grid.shape[0]
    cdef double sig_cur, last_sig = -1.0, sh_tot, val
    if n_pts <= 1:
        val = (cf_grid[0] if n_pts == 1 else 0.0) * qty
        if use_ext_buf:
            for s in range(m):
                out_mat_v[s, col_idx] = val
            return np.asarray(out_mat_buf)
        for s in range(m):
            out_vec_v[s] = val
        return out_prices

    cdef bint has_vol_sh = False
    for s in range(m):
        if fabs(vol_shifts[s]) > 1e-12:
            has_vol_sh = True
            break

    cdef const double[::1] sig_v
    cdef const np.int32_t[::1] ord_v
    cdef const double* sig_ptr = NULL
    cdef const np.int32_t* ord_ptr = NULL
    if has_vol_sh:
        sig_v = np.ascontiguousarray(np.maximum(1e-8, base_sigma + np.asarray(vol_shifts, dtype=np.float64)), dtype=np.float64)
        ord_v = np.ascontiguousarray(np.argsort(np.asarray(sig_v), kind="mergesort"), dtype=np.int32)
        sig_ptr = &sig_v[0]
        ord_ptr = &ord_v[0]

    cdef _HWTree tree
    _hw1f_init_empty_tree_c(&tree)
    cdef double stack_vc[256]
    cdef double stack_vn[256]
    cdef double* v_curr = &stack_vc[0]
    cdef double* v_next = &stack_vn[0]
    cdef int cap_w = 256, mw, rc = 0
    cdef bint has_tree = False

    with nogil:
        if not has_vol_sh:
            rc = _hw1f_build_tree_c(&t_grid[0], &dfs_base[0], n_pts, mean_reversion, base_sigma, &tree)
            if rc == 0:
                mw = tree.max_width if tree.max_width > 0 else 1
                if mw > cap_w:
                    v_curr = <double*>malloc(mw * sizeof(double))
                    v_next = <double*>malloc(mw * sizeof(double))
                    cap_w = mw
                if v_curr == NULL or v_next == NULL:
                    rc = -1
                else:
                    for s in range(m):
                        sh_tot = base_oas + rate_shifts[s] + spread_shifts[s]
                        val = _hw1f_backward_c(
                            &tree, &cf_grid[0],
                            &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0],
                            sh_tot, v_curr, v_next,
                        )
                        if use_ext_buf:
                            out_mat_v[s, col_idx] = val * qty
                        else:
                            out_vec_v[s] = val * qty
        else:
            for pos in range(m):
                s = ord_ptr[pos]
                sig_cur = sig_ptr[s]
                if (not has_tree) or fabs(sig_cur - last_sig) > 1e-15:
                    if has_tree:
                        _hw1f_free_tree_c(&tree)
                        has_tree = False
                    rc = _hw1f_build_tree_c(&t_grid[0], &dfs_base[0], n_pts, mean_reversion, sig_cur, &tree)
                    if rc != 0:
                        break
                    has_tree = True
                    last_sig = sig_cur
                    mw = tree.max_width if tree.max_width > 0 else 1
                    if mw > cap_w:
                        if cap_w > 256:
                            if v_curr != NULL: free(v_curr)
                            if v_next != NULL: free(v_next)
                        v_curr = <double*>malloc(mw * sizeof(double))
                        v_next = <double*>malloc(mw * sizeof(double))
                        if v_curr == NULL or v_next == NULL:
                            rc = -1
                            break
                        cap_w = mw
                sh_tot = base_oas + rate_shifts[s] + spread_shifts[s]
                val = _hw1f_backward_c(
                    &tree, &cf_grid[0],
                    &call_active[0], &call_dirty[0], &put_active[0], &put_dirty[0],
                    sh_tot, v_curr, v_next,
                )
                if use_ext_buf:
                    out_mat_v[s, col_idx] = val * qty
                else:
                    out_vec_v[s] = val * qty

        if cap_w > 256:
            if v_curr != NULL: free(v_curr)
            if v_next != NULL: free(v_next)
        _hw1f_free_tree_c(&tree)

    if rc != 0:
        raise MemoryError("Falha ao alocar buffers para cenários em árvore Hull-White.")
    return np.asarray(out_mat_buf) if use_ext_buf else out_prices
