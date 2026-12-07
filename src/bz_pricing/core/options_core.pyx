# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport numpy as np
from libc.math cimport exp, log, sqrt, erf, erfc, fabs, pow, fmax, fmin, NAN, isnan
from libc.stdlib cimport malloc, free

from bz_pricing.core._batch_utils cimport (
    _as_contig_f64,
    _as_contig_i32,
    _prepare_dedup_views,
    _scatter_dedup_row_c,
    _validate_ext_buf_and_cols,
)

cdef double INV_SQRT_2PI = 0.3989422804014327
cdef double INV_SQRT_2 = 0.7071067811865475


cdef inline double _norm_pdf(double x) noexcept nogil:
    return INV_SQRT_2PI * exp(-0.5 * x * x)


cdef inline double _norm_cdf(double x) noexcept nogil:
    if x < 0.0:
        return 0.5 * erfc(-x * INV_SQRT_2)
    return 0.5 * (1.0 + erf(x * INV_SQRT_2))


cpdef double norm_cdf(double x) noexcept nogil:
    return _norm_cdf(x)


cpdef double norm_pdf(double x) noexcept nogil:
    return _norm_pdf(x)


cpdef double norm_ppf(double p) noexcept nogil:
    """Inversa da normal padrão (aproximação racional de Acklam, erro < 1.15e-9)."""
    if p <= 0.0:
        return -1e12
    if p >= 1.0:
        return 1e12

    cdef double a1 = -3.969683028665376e+01
    cdef double a2 =  2.209460984245205e+02
    cdef double a3 = -2.759285104469687e+02
    cdef double a4 =  1.383577518672690e+02
    cdef double a5 = -3.066479806614716e+01
    cdef double a6 =  2.506628277459239e+00

    cdef double b1 = -5.447609879822406e+01
    cdef double b2 =  1.615858368580409e+02
    cdef double b3 = -1.556989798598866e+02
    cdef double b4 =  6.680131188771972e+01
    cdef double b5 = -1.328068155288572e+01

    cdef double c1 = -7.784894002430293e-03
    cdef double c2 = -3.223964580411365e-01
    cdef double c3 = -2.400758277161838e+00
    cdef double c4 = -2.549732539343734e+00
    cdef double c5 =  4.374664141464968e+00
    cdef double c6 =  2.938163982698783e+00

    cdef double d1 =  7.784695709041462e-03
    cdef double d2 =  3.224671290700398e-01
    cdef double d3 =  2.445134137142996e+00
    cdef double d4 =  3.754408661907416e+00

    cdef double p_low = 0.02425
    cdef double p_high = 1.0 - p_low
    cdef double q, r, num, den

    if p < p_low:
        q = sqrt(-2.0 * log(p))
        num = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
        den = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
        return num / den
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q
        den = (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        return num / den
    else:
        q = sqrt(-2.0 * log(1.0 - p))
        num = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
        den = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
        return -num / den


cdef void _bsm_core(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    double* out_price,
    double* out_delta,
    double* out_gamma,
    double* out_vega,
    double* out_theta,
    double* out_rho,
    double* out_vanna,
    double* out_volga,
) noexcept nogil:
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        if is_call:
            out_price[0] = fmax(S - K, 0.0)
            out_delta[0] = 1.0 if S > K else 0.0
        else:
            out_price[0] = fmax(K - S, 0.0)
            out_delta[0] = -1.0 if K > S else 0.0
        out_gamma[0] = 0.0
        out_vega[0] = 0.0
        out_theta[0] = 0.0
        out_rho[0] = 0.0
        out_vanna[0] = 0.0
        out_volga[0] = 0.0
        return

    cdef double sqrt_T = sqrt(T)
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T

    cdef double df_q = exp(-q * T)
    cdef double df_r = exp(-r * T)
    cdef double pdf_d1 = _norm_pdf(d1)
    cdef double cdf_d1, cdf_d2, cdf_md1, cdf_md2

    if is_call:
        cdf_d1 = _norm_cdf(d1)
        cdf_d2 = _norm_cdf(d2)
        out_price[0] = S * df_q * cdf_d1 - K * df_r * cdf_d2
        out_delta[0] = df_q * cdf_d1
        out_theta[0] = (
            -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * df_r * cdf_d2
            + q * S * df_q * cdf_d1
        )
        out_rho[0] = K * T * df_r * cdf_d2
    else:
        cdf_md1 = _norm_cdf(-d1)
        cdf_md2 = _norm_cdf(-d2)
        out_price[0] = K * df_r * cdf_md2 - S * df_q * cdf_md1
        out_delta[0] = -df_q * cdf_md1
        out_theta[0] = (
            -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * df_r * cdf_md2
            - q * S * df_q * cdf_md1
        )
        out_rho[0] = -K * T * df_r * cdf_md2

    out_gamma[0] = (df_q * pdf_d1) / (S * sig_sqrt_T)
    out_vega[0] = S * df_q * pdf_d1 * sqrt_T
    out_vanna[0] = -df_q * pdf_d1 * d2 / sigma
    out_volga[0] = out_vega[0] * d1 * d2 / sigma


cdef inline double _bsm_price_only_c(
    double S,
    double K,
    double r,
    double T,
    double sqrt_T,
    double df_q,
    double sigma,
    bint is_call,
) noexcept nogil:
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        if is_call:
            return fmax(S - K, 0.0)
        return fmax(K - S, 0.0)
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double df_r = exp(-r * T)
    cdef double fwd_disc_q = S * df_q
    cdef double d1 = (log(fwd_disc_q / (K * df_r)) + 0.5 * sig_sqrt_T * sig_sqrt_T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T
    if is_call:
        return fwd_disc_q * _norm_cdf(d1) - K * df_r * _norm_cdf(d2)
    return K * df_r * _norm_cdf(-d2) - fwd_disc_q * _norm_cdf(-d1)


cdef inline double _black76_price_only_c(
    double F,
    double K,
    double df_r,
    double T,
    double sqrt_T,
    double sigma,
    bint is_call,
) noexcept nogil:
    if T <= 0.0 or sigma <= 0.0 or F <= 0.0 or K <= 0.0:
        if is_call:
            return fmax(F - K, 0.0)
        return fmax(K - F, 0.0)
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double d1 = (log(F / K) + 0.5 * sig_sqrt_T * sig_sqrt_T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T
    if is_call:
        return df_r * (F * _norm_cdf(d1) - K * _norm_cdf(d2))
    return df_r * (K * _norm_cdf(-d2) - F * _norm_cdf(-d1))


cdef inline void _bsm_price_vega_precomp_c(
    double S_dfq,
    double K_dfr,
    double log_sk,
    double drift_T,
    double T,
    double sqrt_T,
    double sigma,
    bint is_call,
    bint want_vega,
    double* out_price,
    double* out_vega,
) noexcept nogil:
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double d1 = (log_sk + drift_T + 0.5 * sigma * sigma * T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T
    if is_call:
        out_price[0] = S_dfq * _norm_cdf(d1) - K_dfr * _norm_cdf(d2)
    else:
        out_price[0] = K_dfr * _norm_cdf(-d2) - S_dfq * _norm_cdf(-d1)
    if want_vega:
        out_vega[0] = S_dfq * _norm_pdf(d1) * sqrt_T


cdef inline void _bsm_mix_price_delta_vega_c(
    double S,
    double K,
    double T,
    double sqrt_T,
    double df_r,
    double sigma,
    bint is_call,
    double* out_price,
    double* out_delta,
    double* out_vega,
) noexcept nogil:
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        if is_call:
            out_price[0] = fmax(S - K, 0.0)
            out_delta[0] = 1.0 if S > K else 0.0
        else:
            out_price[0] = fmax(K - S, 0.0)
            out_delta[0] = -1.0 if K > S else 0.0
        out_vega[0] = 0.0
        return
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double d1 = (log(S / K) + 0.5 * sigma * sigma * T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T
    cdef double s_df = S * df_r
    cdef double k_df = K * df_r
    cdef double cdf_d1, cdf_md1
    if is_call:
        cdf_d1 = _norm_cdf(d1)
        out_price[0] = s_df * cdf_d1 - k_df * _norm_cdf(d2)
        out_delta[0] = df_r * cdf_d1
    else:
        cdf_md1 = _norm_cdf(-d1)
        out_price[0] = k_df * _norm_cdf(-d2) - s_df * cdf_md1
        out_delta[0] = -df_r * cdf_md1
    out_vega[0] = s_df * _norm_pdf(d1) * sqrt_T


cpdef tuple bsm_price_greeks(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
):
    cdef double price, delta, gamma, vega, theta, rho, vanna, volga
    with nogil:
        _bsm_core(
            S, K, r, q, T, sigma, is_call,
            &price, &delta, &gamma, &vega, &theta, &rho, &vanna, &volga,
        )
    return (price, delta, gamma, vega, theta, rho, vanna, volga)


cpdef tuple black76_price_greeks(
    double F,
    double K,
    double r,
    double T,
    double sigma,
    bint is_call=True,
):
    """Black-76 sobre futuro F (equivalente a BSM com S=F e q=r)."""
    cdef double price, delta, gamma, vega, theta, rho, vanna, volga
    with nogil:
        _bsm_core(
            F, K, r, r, T, sigma, is_call,
            &price, &delta, &gamma, &vega, &theta, &rho, &vanna, &volga,
        )
    return (price, delta, gamma, vega, theta, rho, vanna, volga)


cpdef double black76_price(
    double F,
    double K,
    double r,
    double T,
    double sigma,
    bint is_call=True,
) noexcept nogil:
    """Preço escalar Black-76 sobre futuro F em C puro sem alocação de gregas."""
    cdef double df_r = exp(-r * T) if T > 0.0 else 1.0
    cdef double sqrt_T = sqrt(T) if T > 0.0 else 0.0
    return _black76_price_only_c(F, K, df_r, T, sqrt_T, sigma, is_call)


cdef double _crr_american_core(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    int steps,
    double* out_delta,
    double* out_gamma,
    double* out_theta,
) noexcept nogil:
    """Núcleo CRR em C puro: calcula preço americano e opcionalmente delta/gamma/theta da árvore."""
    cdef bint want_greeks = (out_delta != NULL) or (out_gamma != NULL) or (out_theta != NULL)
    if T <= 0.0 or sigma <= 0.0 or steps <= 0 or S <= 0.0 or K <= 0.0:
        if out_delta != NULL:
            out_delta[0] = (1.0 if S > K else 0.0) if is_call else (-1.0 if K > S else 0.0)
        if out_gamma != NULL:
            out_gamma[0] = 0.0
        if out_theta != NULL:
            out_theta[0] = 0.0
        return fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)

    cdef double dt = T / steps
    cdef double u = exp(sigma * sqrt(dt))
    cdef double d = 1.0 / u
    cdef double d_sq = d * d
    cdef double disc = exp(-r * dt)
    cdef double p = (exp((r - q) * dt) - d) / (u - d)
    if p < 0.0 or p > 1.0:
        if out_delta != NULL:
            out_delta[0] = NAN
        if out_gamma != NULL:
            out_gamma[0] = NAN
        if out_theta != NULL:
            out_theta[0] = NAN
        return NAN
    cdef double disc_p = disc * p
    cdef double disc_1mp = disc * (1.0 - p)
    cdef double sign = 1.0 if is_call else -1.0

    cdef double stack_v[513]
    cdef double* values = &stack_v[0] if steps <= 512 else <double*>malloc((steps + 1) * sizeof(double))
    if values == NULL:
        if out_delta != NULL:
            out_delta[0] = 0.0
        if out_gamma != NULL:
            out_gamma[0] = 0.0
        if out_theta != NULL:
            out_theta[0] = 0.0
        return 0.0

    cdef int i, j
    cdef double spot_i = S * pow(u, steps)
    cdef double ex_val
    for i in range(steps + 1):
        ex_val = sign * (spot_i - K)
        values[i] = ex_val if ex_val > 0.0 else 0.0
        spot_i *= d_sq

    cdef double v20 = 0.0, v21 = 0.0, v22 = 0.0
    cdef double v10 = 0.0, v11 = 0.0
    cdef double spot_row_start = S * pow(u, steps - 1)
    cdef double hold, exercise

    for j in range(steps - 1, -1, -1):
        spot_i = spot_row_start
        for i in range(j + 1):
            hold = disc_p * values[i] + disc_1mp * values[i + 1]
            exercise = sign * (spot_i - K)
            values[i] = hold if hold > exercise else exercise
            spot_i *= d_sq
        spot_row_start *= d
        if want_greeks:
            if j == 2:
                v20 = values[0]
                v21 = values[1]
                v22 = values[2]
            elif j == 1:
                v10 = values[0]
                v11 = values[1]

    cdef double val = values[0]
    if steps > 512:
        free(values)

    cdef double su, sd, suu, sdd, d1_u, d1_d
    if want_greeks:
        su = S * u
        sd = S * d
        if out_delta != NULL:
            if steps >= 1 and fabs(su - sd) > 1e-12:
                out_delta[0] = (v10 - v11) / (su - sd)
            else:
                out_delta[0] = (1.0 if S > K else 0.0) if is_call else (-1.0 if K > S else 0.0)

        if steps >= 2 and fabs(su - sd) > 1e-12:
            suu = S * u * u
            sdd = S * d * d
            if out_gamma != NULL:
                d1_u = (v20 - v21) / (suu - S)
                d1_d = (v21 - v22) / (S - sdd)
                out_gamma[0] = (d1_u - d1_d) / (0.5 * (suu - sdd))
            if out_theta != NULL:
                out_theta[0] = (v21 - val) / (2.0 * dt)
        else:
            if out_gamma != NULL:
                out_gamma[0] = 0.0
            if out_theta != NULL:
                out_theta[0] = 0.0

    return val


cdef inline double _crr_american_smoothed_price_c(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    int steps,
) noexcept nogil:
    """Preço americano CRR suavizado por média par-ímpar (N e N+1 passos) sem gregas."""
    cdef double v1 = _crr_american_core(S, K, r, q, T, sigma, is_call, steps, NULL, NULL, NULL)
    if steps >= 2:
        return 0.5 * (v1 + _crr_american_core(S, K, r, q, T, sigma, is_call, steps + 1, NULL, NULL, NULL))
    return v1


cpdef double crr_american_price(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    int steps=200,
):
    """Árvore binomial Cox-Ross-Rubinstein (CRR) em C puro para opções americanas (média par-ímpar N e N+1)."""
    cdef double price
    with nogil:
        price = _crr_american_smoothed_price_c(S, K, r, q, T, sigma, is_call, steps)
    return price


cpdef tuple crr_american_price_greeks(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    int steps=200,
):
    """Preço americano CRR com suavização par-ímpar e gregas consistentes."""
    cdef double price, delta, gamma, theta, vega, rho
    cdef double p1, d1_t, g1_t, t1_t, p2, d2_t, g2_t, t2_t
    cdef double dv = 1e-4
    cdef double dr = 1e-4
    cdef double p_v_up, p_v_dn, p_r_up, p_r_dn

    with nogil:
        p1 = _crr_american_core(S, K, r, q, T, sigma, is_call, steps, &d1_t, &g1_t, &t1_t)
        if steps >= 2:
            p2 = _crr_american_core(S, K, r, q, T, sigma, is_call, steps + 1, &d2_t, &g2_t, &t2_t)
            price = 0.5 * (p1 + p2)
            delta = 0.5 * (d1_t + d2_t)
            gamma = 0.5 * (g1_t + g2_t)
            theta = 0.5 * (t1_t + t2_t)
        else:
            price = p1
            delta = d1_t
            gamma = g1_t
            theta = t1_t

        if T > 0.0 and sigma > dv and S > 0.0 and K > 0.0:
            p_v_up = _crr_american_smoothed_price_c(S, K, r, q, T, sigma + dv, is_call, steps)
            p_v_dn = _crr_american_smoothed_price_c(S, K, r, q, T, sigma - dv, is_call, steps)
            vega = (p_v_up - p_v_dn) / (2.0 * dv)

            p_r_up = _crr_american_smoothed_price_c(S, K, r + dr, q, T, sigma, is_call, steps)
            p_r_dn = _crr_american_smoothed_price_c(S, K, r - dr, q, T, sigma, is_call, steps)
            rho = (p_r_up - p_r_dn) / (2.0 * dr)
        else:
            vega = 0.0
            rho = 0.0

    return (price, delta, gamma, vega, theta, rho)


cdef double _crr_american_discrete_core(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    int steps,
    const double *div_t,
    const double *div_a,
    int n_div,
    const double *prop_t,
    const double *prop_y,
    int n_prop,
) noexcept nogil:
    cdef int k, j, i
    if n_div == 0 and n_prop == 0:
        return _crr_american_core(S, K, r, q, T, sigma, is_call, steps, NULL, NULL, NULL)
    if T <= 0.0 or sigma <= 0.0 or steps <= 0 or S <= 0.0 or K <= 0.0:
        return fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)

    cdef double pv_div0 = 0.0
    for k in range(n_div):
        if 0.0 < div_t[k] <= T + 1e-12 and div_a[k] > 0.0:
            pv_div0 += div_a[k] * exp(-r * div_t[k])

    cdef double S_star = fmax(1e-8, S - pv_div0)
    cdef double dt = T / (<double>steps)
    cdef double u = exp(sigma * sqrt(dt))
    cdef double d = 1.0 / u
    cdef double d_sq = d * d
    cdef double growth = exp((r - q) * dt)
    cdef double disc = exp(-r * dt)
    cdef double p = (growth - d) / (u - d)
    if p < 0.0 or p > 1.0:
        return NAN
    cdef double disc_p = disc * p
    cdef double disc_1mp = disc * (1.0 - p)
    cdef double sign = 1.0 if is_call else -1.0

    cdef double stack_v[513]
    cdef double stack_pv[513]
    cdef double stack_prop[513]
    cdef double *values = &stack_v[0] if steps <= 512 else <double *>malloc((steps + 1) * sizeof(double))
    cdef double *step_pv = &stack_pv[0] if steps <= 512 else <double *>malloc((steps + 1) * sizeof(double))
    cdef double *step_prop = &stack_prop[0] if steps <= 512 else <double *>malloc((steps + 1) * sizeof(double))
    if values == NULL or step_pv == NULL or step_prop == NULL:
        if steps > 512:
            if values != NULL: free(values)
            if step_pv != NULL: free(step_pv)
            if step_prop != NULL: free(step_prop)
        return NAN

    cdef double stack_div_df[64]
    cdef double *div_df = &stack_div_df[0] if n_div <= 64 else <double *>malloc((n_div if n_div > 0 else 1) * sizeof(double))
    if div_df == NULL:
        if steps > 512:
            free(values); free(step_pv); free(step_prop)
        return NAN
    for k in range(n_div):
        div_df[k] = exp(-r * div_t[k])

    cdef double t_j, pv_j, pr_j, y_clip, exp_r_tj
    for j in range(steps + 1):
        t_j = (<double>j) * dt
        exp_r_tj = exp(r * t_j)
        pv_j = 0.0
        for k in range(n_div):
            if div_t[k] > t_j + 1e-12 and div_t[k] <= T + 1e-12 and div_a[k] > 0.0:
                pv_j += div_a[k] * div_df[k] * exp_r_tj
        pr_j = 1.0
        for k in range(n_prop):
            if 0.0 < prop_t[k] <= t_j + 1e-12 and prop_y[k] > 0.0:
                y_clip = prop_y[k] if prop_y[k] < 0.999 else 0.999
                pr_j *= (1.0 - y_clip)
        step_pv[j] = pv_j
        step_prop[j] = pr_j
    if n_div > 64:
        free(div_df)

    cdef double pow_u_steps = pow(u, steps)
    cdef double spot_i = S_star * step_prop[steps] * pow_u_steps
    cdef double s_node, ex_val
    for i in range(steps + 1):
        s_node = spot_i + step_pv[steps]
        ex_val = sign * (s_node - K)
        values[i] = ex_val if ex_val > 0.0 else 0.0
        spot_i *= d_sq

    cdef double spot_row_base = S_star * (pow_u_steps * d)
    cdef double hold, exercise
    for j in range(steps - 1, -1, -1):
        spot_i = spot_row_base * step_prop[j]
        for i in range(j + 1):
            hold = disc_p * values[i] + disc_1mp * values[i + 1]
            s_node = spot_i + step_pv[j]
            exercise = sign * (s_node - K)
            values[i] = hold if hold > exercise else exercise
            spot_i *= d_sq
        spot_row_base *= d

    cdef double val = values[0]
    if steps > 512:
        free(values)
        free(step_pv)
        free(step_prop)
    return val


cdef double _crr_disc_smoothed(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    int steps,
    const double *div_t,
    const double *div_a,
    int n_div,
    const double *prop_t,
    const double *prop_y,
    int n_prop,
) noexcept nogil:
    cdef double v1 = _crr_american_discrete_core(
        S, K, r, q, T, sigma, is_call, steps, div_t, div_a, n_div, prop_t, prop_y, n_prop
    )
    if steps >= 2:
        return 0.5 * (
            v1 + _crr_american_discrete_core(
                S, K, r, q, T, sigma, is_call, steps + 1, div_t, div_a, n_div, prop_t, prop_y, n_prop
            )
        )
    return v1


cpdef tuple crr_american_discrete_div_price_greeks(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call,
    int steps,
    const double[:] div_times,
    const double[:] div_amounts,
    const double[:] prop_div_times,
    const double[:] prop_div_yields,
):
    """Árvore CRR para opções americanas com dividendos discretos em dinheiro e/ou proporcionais."""
    cdef int n_div = <int>div_times.shape[0]
    cdef int n_prop = <int>prop_div_times.shape[0]
    cdef const double[:] dt_c = _as_contig_f64(div_times) if n_div > 0 else None
    cdef const double[:] da_c = _as_contig_f64(div_amounts) if n_div > 0 else None
    cdef const double[:] pt_c = _as_contig_f64(prop_div_times) if n_prop > 0 else None
    cdef const double[:] py_c = _as_contig_f64(prop_div_yields) if n_prop > 0 else None
    cdef const double *dt_ptr = &dt_c[0] if n_div > 0 else NULL
    cdef const double *da_ptr = &da_c[0] if n_div > 0 else NULL
    cdef const double *pt_ptr = &pt_c[0] if n_prop > 0 else NULL
    cdef const double *py_ptr = &py_c[0] if n_prop > 0 else NULL

    cdef double price = 0.0, delta = 0.0, gamma = 0.0, vega = 0.0, theta = 0.0, rho = 0.0
    cdef double p_s_up, p_s_dn, p_v_up, p_v_dn, p_r_up, p_r_dn, p_t_dn
    cdef double dS = fmax(1e-3, S * fmax(0.01, 0.5 * sigma * sqrt(fmax(1e-6, T) / fmax(4.0, <double>steps))))
    cdef double dv = 1e-4
    cdef double dr = 1e-4
    cdef double dt_th = fmin(1.0 / 252.0, 0.1 * T)
    cdef int k
    cdef double *dt_sh = NULL
    cdef double *pt_sh = NULL

    with nogil:
        price = _crr_disc_smoothed(S, K, r, q, T, sigma, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
        if T > 0.0 and sigma > dv and S > dS and K > 0.0:
            p_s_up = _crr_disc_smoothed(S + dS, K, r, q, T, sigma, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            p_s_dn = _crr_disc_smoothed(S - dS, K, r, q, T, sigma, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            delta = (p_s_up - p_s_dn) / (2.0 * dS)
            gamma = (p_s_up - 2.0 * price + p_s_dn) / (dS * dS)

            p_v_up = _crr_disc_smoothed(S, K, r, q, T, sigma + dv, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            p_v_dn = _crr_disc_smoothed(S, K, r, q, T, sigma - dv, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            vega = (p_v_up - p_v_dn) / (2.0 * dv)

            p_r_up = _crr_disc_smoothed(S, K, r + dr, q, T, sigma, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            p_r_dn = _crr_disc_smoothed(S, K, r - dr, q, T, sigma, is_call, steps, dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop)
            rho = (p_r_up - p_r_dn) / (2.0 * dr)

            if T > dt_th + 1e-8:
                if n_div > 0:
                    dt_sh = <double *>malloc(n_div * sizeof(double))
                    for k in range(n_div):
                        dt_sh[k] = dt_ptr[k] - dt_th
                if n_prop > 0:
                    pt_sh = <double *>malloc(n_prop * sizeof(double))
                    for k in range(n_prop):
                        pt_sh[k] = pt_ptr[k] - dt_th
                p_t_dn = _crr_disc_smoothed(
                    S, K, r, q, T - dt_th, sigma, is_call, steps, dt_sh, da_ptr, n_div, pt_sh, py_ptr, n_prop
                )
                theta = (p_t_dn - price) / dt_th
                if dt_sh != NULL:
                    free(dt_sh)
                if pt_sh != NULL:
                    free(pt_sh)
        else:
            delta = (1.0 if S > K else 0.0) if is_call else (-1.0 if K > S else 0.0)

    return (price, delta, gamma, vega, theta, rho)


cpdef double corrado_su_price(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    double kappa3,
    double kappa4,
    bint is_call=True,
) noexcept nogil:
    """Modelo de Corrado & Su (1996) com expansão de Gram-Charlier (assimetria e curtose)."""
    if T <= 0.0 or sigma <= 0.0:
        return fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)

    cdef double df_q = exp(-q * T)
    cdef double df_r = exp(-r * T)
    cdef double s_dfq = S * df_q
    cdef double k_dfr = K * df_r
    cdef double sig_sqrt_T = sigma * sqrt(T)
    cdef double sig2_T = sigma * sigma * T
    cdef double exc_kurt = kappa4 - 3.0
    cdef double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sig_sqrt_T
    cdef double d2 = d1 - sig_sqrt_T
    cdef double nd1 = _norm_pdf(d1)
    cdef double Nd1 = _norm_cdf(d1)
    cdef double price_bs = s_dfq * Nd1 - k_dfr * _norm_cdf(d2)

    cdef double q3 = (1.0 / 6.0) * s_dfq * sig_sqrt_T * ((2.0 * sig_sqrt_T - d1) * nd1 + sig2_T * Nd1)
    cdef double q4 = (1.0 / 24.0) * s_dfq * sig_sqrt_T * (
        (d1 * d1 - 1.0 - 3.0 * sig_sqrt_T * d2) * nd1 + (sig2_T * sig_sqrt_T) * Nd1
    )

    cdef double call_cs = price_bs + kappa3 * q3 + exc_kurt * q4
    if call_cs < 0.0:
        call_cs = 0.0
    if is_call:
        return call_cs

    cdef double put_cs = call_cs - s_dfq + k_dfr
    return put_cs if put_cs > 0.0 else 0.0


cpdef double implied_vol_bsm(
    double target_price,
    double S,
    double K,
    double r,
    double q,
    double T,
    bint is_call=True,
    double tol=1e-9,
    int max_iter=100,
) noexcept nogil:
    """Inversão de volatilidade implícita via Newton-Raphson com tolerância relativa e bisseção segura."""
    if T <= 0.0 or S <= 0.0 or K <= 0.0:
        return 0.0

    cdef double df_q = exp(-q * T)
    cdef double df_r = exp(-r * T)
    cdef double s_dfq = S * df_q
    cdef double k_dfr = K * df_r
    cdef double intrinsic = fmax(s_dfq - k_dfr, 0.0) if is_call else fmax(k_dfr - s_dfq, 0.0)
    cdef double upper_bound = s_dfq if is_call else k_dfr
    if intrinsic > 0.0:
        if target_price <= intrinsic + 1e-12 * fmax(1.0, intrinsic):
            return NAN
    else:
        if target_price <= 0.0:
            return NAN
    if target_price >= upper_bound - 1e-12 * fmax(1.0, upper_bound):
        return NAN

    cdef double sqrt_T = sqrt(T)
    cdef double log_sk = log(S / K)
    cdef double drift_T = (r - q) * T
    cdef double low = 1e-6
    cdef double high = 10.0
    cdef double price = 0.0, vega = 0.0, diff
    _bsm_price_vega_precomp_c(s_dfq, k_dfr, log_sk, drift_T, T, sqrt_T, low, is_call, False, &price, &vega)
    if target_price < price:
        return NAN
    _bsm_price_vega_precomp_c(s_dfq, k_dfr, log_sk, drift_T, T, sqrt_T, high, is_call, False, &price, &vega)
    if target_price > price:
        return NAN

    cdef double price_tol = fmax(1e-300, tol * fmin(1.0, target_price))
    cdef double sigma = 0.25
    cdef int it

    for it in range(max_iter):
        _bsm_price_vega_precomp_c(s_dfq, k_dfr, log_sk, drift_T, T, sqrt_T, sigma, is_call, True, &price, &vega)
        diff = price - target_price
        if fabs(diff) <= price_tol:
            return sigma
        if diff < 0.0 and sigma > low:
            low = sigma
        elif diff > 0.0 and sigma < high:
            high = sigma

        if vega > 1e-300:
            sigma = sigma - diff / vega
            if fabs(diff) <= tol * vega and fabs(diff) <= 1e-6 * fmax(target_price, 1e-300):
                return sigma if (low <= sigma <= high) else 0.5 * (low + high)
            if sigma <= low or sigma >= high:
                sigma = 0.5 * (low + high)
        else:
            sigma = 0.5 * (low + high)
        if (high - low) < tol * 0.1:
            return 0.5 * (low + high)

    for it in range(80):
        sigma = 0.5 * (low + high)
        _bsm_price_vega_precomp_c(s_dfq, k_dfr, log_sk, drift_T, T, sqrt_T, sigma, is_call, False, &price, &vega)
        diff = price - target_price
        if fabs(diff) <= price_tol or (high - low) < tol * 0.1:
            return sigma
        if diff < 0.0:
            low = sigma
        else:
            high = sigma
    return 0.5 * (low + high)


cpdef double implied_vol_black76(
    double target_price,
    double F,
    double K,
    double r,
    double T,
    bint is_call=True,
    double tol=1e-9,
    int max_iter=100,
) noexcept nogil:
    return implied_vol_bsm(target_price, F, K, r, r, T, is_call, tol, max_iter)


cpdef np.ndarray implied_vol_black76_batch(
    const double[:] prices,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] r_arr,
    const double[:] T_arr,
    const int[:] is_call_arr,
    double tol=1e-9,
    int max_iter=100,
):
    """Inverte volatilidade implícita Black-76 em lote em Cython (`nogil`)."""
    cdef Py_ssize_t n = prices.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    cdef double[::1] ov = out
    cdef Py_ssize_t i
    with nogil:
        for i in range(n):
            ov[i] = implied_vol_bsm(
                prices[i], F_arr[i], K_arr[i], r_arr[i], r_arr[i], T_arr[i],
                is_call_arr[i] != 0, tol, max_iter,
            )
    return out


cpdef np.ndarray implied_vol_bachelier_batch(
    const double[:] prices,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] df_arr,
    const double[:] T_arr,
    const int[:] is_call_arr,
    double tol=1e-9,
    int max_iter=100,
):
    """Inverte volatilidade implícita Normal (Bachelier) em lote em Cython (`nogil`)."""
    cdef Py_ssize_t n = prices.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    cdef double[::1] ov = out
    cdef Py_ssize_t i
    with nogil:
        for i in range(n):
            ov[i] = implied_vol_bachelier(
                prices[i], F_arr[i], K_arr[i], df_arr[i], T_arr[i],
                is_call_arr[i] != 0, tol, max_iter,
            )
    return out


cpdef double sabr_normal_implied_vol(
    double F,
    double K,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
) noexcept nogil:
    """Fórmula assintótica de Hagan et al. (2002) para volatilidade implícita Normal (Bachelier) no modelo SABR."""
    if T <= 0.0 or alpha <= 0.0:
        return 0.0
    if beta > 0.0 and (F <= 0.0 or K <= 0.0):
        return 0.0

    cdef double rho_clamped = rho
    if rho_clamped > 0.999999:
        rho_clamped = 0.999999
    elif rho_clamped < -0.999999:
        rho_clamped = -0.999999

    cdef double term1, term2, term3, fk_pow, pref, z, x_z, factor_b, arg_log
    cdef double one_minus_beta = 1.0 - beta
    cdef double f1b, k1b, int_inv_u, log_fk

    if fabs(F - K) < 1e-12:
        if fabs(beta) < 1e-12:
            return alpha * (1.0 + ((2.0 - 3.0 * rho_clamped * rho_clamped) * nu * nu / 24.0) * T)
        fk_pow = pow(F, one_minus_beta)
        term1 = (-beta * (2.0 - beta) * alpha * alpha) / (24.0 * fk_pow * fk_pow)
        term2 = (rho_clamped * beta * nu * alpha) / (4.0 * fk_pow)
        term3 = ((2.0 - 3.0 * rho_clamped * rho_clamped) * nu * nu) / 24.0
        return alpha * (F / fk_pow) * (1.0 + (term1 + term2 + term3) * T)

    if fabs(beta) < 1e-12:
        pref = alpha
        z = (nu / alpha) * (F - K)
        arg_log = fmax(1e-15, (sqrt(1.0 - 2.0 * rho_clamped * z + z * z) + z - rho_clamped) / (1.0 - rho_clamped))
        x_z = log(arg_log)
        factor_b = z / x_z if fabs(x_z) > 1e-12 else 1.0
        term3 = ((2.0 - 3.0 * rho_clamped * rho_clamped) * nu * nu) / 24.0
        return pref * factor_b * (1.0 + term3 * T)

    if fabs(one_minus_beta) < 1e-12:
        log_fk = log(F / K)
        pref = alpha * (F - K) / log_fk
        z = (nu / alpha) * log_fk
        fk_pow = 1.0
    else:
        f1b = pow(F, one_minus_beta)
        k1b = pow(K, one_minus_beta)
        int_inv_u = (f1b - k1b) / one_minus_beta
        pref = alpha * (F - K) / int_inv_u
        z = (nu / alpha) * int_inv_u
        fk_pow = sqrt(f1b * k1b)

    arg_log = fmax(1e-15, (sqrt(1.0 - 2.0 * rho_clamped * z + z * z) + z - rho_clamped) / (1.0 - rho_clamped))
    x_z = log(arg_log)
    factor_b = z / x_z if fabs(x_z) > 1e-12 else 1.0

    term1 = (-beta * (2.0 - beta) * alpha * alpha) / (24.0 * fk_pow * fk_pow)
    term2 = (rho_clamped * beta * nu * alpha) / (4.0 * fk_pow)
    term3 = ((2.0 - 3.0 * rho_clamped * rho_clamped) * nu * nu) / 24.0
    return pref * factor_b * (1.0 + (term1 + term2 + term3) * T)


cpdef double sabr_alpha_from_atm_vol(
    double F,
    double T,
    double sigma_atm,
    double beta,
    double rho,
    double nu,
    bint is_normal=False,
) noexcept nogil:
    """Resolve o parâmetro alpha de Hagan et al. (2002) tal que sigma_SABR(F, F) == sigma_atm."""
    if sigma_atm <= 0.0:
        return 1e-8
    cdef double rho_c = rho
    if rho_c > 0.999999:
        rho_c = 0.999999
    elif rho_c < -0.999999:
        rho_c = -0.999999

    cdef double one_minus_beta = 1.0 - beta
    cdef double fk_pow = 1.0 if fabs(one_minus_beta) < 1e-12 else pow(fmax(1e-12, F), one_minus_beta)
    cdef double f_scale = pow(fmax(1e-12, F), beta) if is_normal else (1.0 / fk_pow)
    cdef double term3 = ((2.0 - 3.0 * rho_c * rho_c) * nu * nu) / 24.0

    if is_normal and fabs(beta) < 1e-12:
        return sigma_atm / fmax(1e-12, 1.0 + term3 * T)

    if T <= 0.0:
        return sigma_atm / fmax(1e-12, f_scale)

    cdef double c1 = (
        (-beta * (2.0 - beta)) / (24.0 * fk_pow * fk_pow)
        if is_normal
        else (one_minus_beta * one_minus_beta) / (24.0 * fk_pow * fk_pow)
    )
    cdef double c2 = (rho_c * beta * nu) / (4.0 * fk_pow)
    cdef double alpha = sigma_atm / fmax(1e-12, f_scale)
    cdef double fx, dfx, step, corr
    cdef int it

    for it in range(25):
        corr = 1.0 + (c1 * alpha * alpha + c2 * alpha + term3) * T
        fx = f_scale * alpha * corr - sigma_atm
        if fabs(fx) < 1e-14 * fmax(1.0, sigma_atm):
            return alpha
        dfx = f_scale * (1.0 + (3.0 * c1 * alpha * alpha + 2.0 * c2 * alpha + term3) * T)
        if fabs(dfx) < 1e-15:
            break
        step = fx / dfx
        alpha = fmax(1e-12, alpha - step)
        if fabs(step) < 1e-14 * fmax(1.0, alpha):
            return alpha
    return alpha


cpdef double svi_total_variance(
    double k,
    double a,
    double b,
    double rho,
    double m,
    double sigma,
) noexcept nogil:
    """Parametrização SVI (Gatheral / Manual B3): w(k) = a + b * (rho*(k-m) + sqrt((k-m)^2 + sigma^2))."""
    cdef double dx = k - m
    return a + b * (rho * dx + sqrt(dx * dx + sigma * sigma))


cpdef np.ndarray[np.float64_t, ndim=1] svi_eval_vec(
    const double[:] k_arr,
    double a,
    double b,
    double rho,
    double m,
    double sigma,
):
    cdef Py_ssize_t n = k_arr.shape[0]
    cdef Py_ssize_t i
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    cdef double[:] out_v = out
    with nogil:
        for i in range(n):
            out_v[i] = svi_total_variance(k_arr[i], a, b, rho, m, sigma)
    return out


cpdef double sabr_implied_vol(
    double F,
    double K,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
) noexcept nogil:
    """Fórmula assintótica de Hagan et al. (2002) para volatilidade implícita SABR."""
    if F <= 0.0 or K <= 0.0 or T <= 0.0 or alpha <= 0.0:
        return 0.0

    cdef double one_minus_beta = 1.0 - beta
    cdef double fk_pow, log_fk, z, x_z, factor_a, factor_b, term1, term2, term3

    if fabs(F - K) < 1e-12:
        fk_pow = pow(F, one_minus_beta)
        term1 = (one_minus_beta * one_minus_beta * alpha * alpha) / (24.0 * fk_pow * fk_pow)
        term2 = (rho * beta * nu * alpha) / (4.0 * fk_pow)
        term3 = ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
        return (alpha / fk_pow) * (1.0 + (term1 + term2 + term3) * T)

    log_fk = log(F / K)
    fk_pow = pow(F * K, 0.5 * one_minus_beta)
    z = (nu / alpha) * fk_pow * log_fk
    cdef double rho_clamped = rho
    if rho_clamped > 0.999999:
        rho_clamped = 0.999999
    elif rho_clamped < -0.999999:
        rho_clamped = -0.999999
    cdef double arg_log = fmax(1e-15, (sqrt(1.0 - 2.0 * rho_clamped * z + z * z) + z - rho_clamped) / (1.0 - rho_clamped))
    x_z = log(arg_log)

    cdef double log2 = log_fk * log_fk
    cdef double log4 = log2 * log2
    cdef double omb2 = one_minus_beta * one_minus_beta
    cdef double denom_fk = fk_pow * (
        1.0 + (omb2 / 24.0) * log2
        + ((omb2 * omb2) / 1920.0) * log4
    )
    factor_a = alpha / denom_fk
    factor_b = z / x_z if fabs(x_z) > 1e-12 else 1.0

    term1 = (omb2 * alpha * alpha) / (24.0 * fk_pow * fk_pow)
    term2 = (rho * beta * nu * alpha) / (4.0 * fk_pow)
    term3 = ((2.0 - 3.0 * rho * rho) * nu * nu) / 24.0
    return factor_a * factor_b * (1.0 + (term1 + term2 + term3) * T)


cpdef np.ndarray[np.float64_t, ndim=1] sabr_eval_vec(
    double F,
    const double[:] K_arr,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
    bint is_normal=False,
):
    return sabr_shifted_eval_vec(F, K_arr, T, alpha, beta, rho, nu, 0.0, is_normal)


cpdef tuple price_options_batch(
    const int[:] is_call_arr,
    const int[:] is_american_arr,
    const double[:] S_arr,
    const double[:] K_arr,
    const double[:] r_arr,
    const double[:] q_arr,
    const double[:] T_arr,
    const double[:] sigma_arr,
    int crr_steps=150,
):
    """Precifica um lote de opções em Cython, retornando preços e gregas."""
    cdef Py_ssize_t n = S_arr.shape[0]
    cdef Py_ssize_t i

    cdef np.ndarray[np.float64_t, ndim=1] out_price = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_delta = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_gamma = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_vega = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_theta = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_rho = np.empty(n, dtype=np.float64)

    cdef double[:] pv = out_price
    cdef double[:] dv = out_delta
    cdef double[:] gv = out_gamma
    cdef double[:] vv = out_vega
    cdef double[:] tv = out_theta
    cdef double[:] rv = out_rho

    cdef double price, delta, gamma, vega, theta, rho, vanna, volga
    cdef double d_tmp, g_tmp, t_tmp, p_v_up, p_v_dn, p_r_up, p_r_dn
    cdef double p1_am, d1_am, g1_am, t1_am, p2_am, d2_am, g2_am, t2_am
    cdef double d_vol = 1e-4
    cdef double d_rate = 1e-4

    cdef bint call_flag
    with nogil:
        for i in range(n):
            call_flag = (is_call_arr[i] != 0)
            if is_american_arr[i]:
                if crr_steps >= 2:
                    p1_am = _crr_american_core(
                        S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i],
                        call_flag, crr_steps, &d1_am, &g1_am, &t1_am,
                    )
                    p2_am = _crr_american_core(
                        S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i],
                        call_flag, crr_steps + 1, &d2_am, &g2_am, &t2_am,
                    )
                    pv[i] = 0.5 * (p1_am + p2_am)
                    dv[i] = 0.5 * (d1_am + d2_am)
                    gv[i] = 0.5 * (g1_am + g2_am)
                    tv[i] = 0.5 * (t1_am + t2_am)
                else:
                    pv[i] = _crr_american_core(
                        S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i],
                        call_flag, crr_steps, &delta, &gamma, &theta,
                    )
                    dv[i] = delta
                    gv[i] = gamma
                    tv[i] = theta
                if T_arr[i] > 0.0 and sigma_arr[i] > d_vol and S_arr[i] > 0.0 and K_arr[i] > 0.0:
                    p_v_up = _crr_american_smoothed_price_c(S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i] + d_vol, call_flag, crr_steps)
                    p_v_dn = _crr_american_smoothed_price_c(S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i] - d_vol, call_flag, crr_steps)
                    vv[i] = (p_v_up - p_v_dn) / (2.0 * d_vol)
                    p_r_up = _crr_american_smoothed_price_c(S_arr[i], K_arr[i], r_arr[i] + d_rate, q_arr[i], T_arr[i], sigma_arr[i], call_flag, crr_steps)
                    p_r_dn = _crr_american_smoothed_price_c(S_arr[i], K_arr[i], r_arr[i] - d_rate, q_arr[i], T_arr[i], sigma_arr[i], call_flag, crr_steps)
                    rv[i] = (p_r_up - p_r_dn) / (2.0 * d_rate)
                else:
                    vv[i] = 0.0
                    rv[i] = 0.0
            else:
                _bsm_core(
                    S_arr[i], K_arr[i], r_arr[i], q_arr[i], T_arr[i], sigma_arr[i],
                    call_flag,
                    &price, &delta, &gamma, &vega, &theta, &rho, &vanna, &volga,
                )
                pv[i] = price
                dv[i] = delta
                gv[i] = gamma
                vv[i] = vega
                tv[i] = theta
                rv[i] = rho

    return (out_price, out_delta, out_gamma, out_vega, out_theta, out_rho)


cdef void _bachelier_core(
    double F,
    double K,
    double df_r,
    double T,
    double sigma_n,
    bint is_call,
    double* out_price,
    double* out_delta,
    double* out_gamma,
    double* out_vega,
    double* out_theta,
) noexcept nogil:
    if T <= 0.0 or sigma_n <= 0.0:
        if is_call:
            out_price[0] = df_r * fmax(F - K, 0.0)
            out_delta[0] = df_r if F > K else 0.0
        else:
            out_price[0] = df_r * fmax(K - F, 0.0)
            out_delta[0] = -df_r if K > F else 0.0
        out_gamma[0] = 0.0
        out_vega[0] = 0.0
        out_theta[0] = 0.0
        return

    cdef double sqrt_T = sqrt(T)
    cdef double std_dev = sigma_n * sqrt_T
    cdef double d = (F - K) / std_dev
    cdef double pdf_d = _norm_pdf(d)
    cdef double cdf_d = _norm_cdf(d)

    if is_call:
        out_price[0] = df_r * ((F - K) * cdf_d + std_dev * pdf_d)
        out_delta[0] = df_r * cdf_d
    else:
        out_price[0] = df_r * ((K - F) * (1.0 - cdf_d) + std_dev * pdf_d)
        out_delta[0] = -df_r * (1.0 - cdf_d)

    out_gamma[0] = df_r * pdf_d / std_dev
    out_vega[0] = df_r * sqrt_T * pdf_d
    out_theta[0] = -df_r * sigma_n * pdf_d / (2.0 * sqrt_T)


cdef inline double _bachelier_price_only_c(
    double F,
    double K,
    double T,
    double sqrt_T,
    double sigma_n,
    bint is_call,
) noexcept nogil:
    if T <= 0.0 or sigma_n <= 0.0:
        if is_call:
            return fmax(F - K, 0.0)
        return fmax(K - F, 0.0)
    cdef double std_dev = sigma_n * sqrt_T
    cdef double d = (F - K) / std_dev
    cdef double pdf_d = _norm_pdf(d)
    cdef double cdf_d = _norm_cdf(d)
    if is_call:
        return (F - K) * cdf_d + std_dev * pdf_d
    return (K - F) * (1.0 - cdf_d) + std_dev * pdf_d


cdef inline void _bachelier_price_vega_precomp_c(
    double F_minus_K,
    double df_r,
    double sqrt_T,
    double sigma_n,
    bint is_call,
    bint want_vega,
    double* out_price,
    double* out_vega,
) noexcept nogil:
    cdef double std_dev = sigma_n * sqrt_T
    cdef double d = F_minus_K / std_dev
    cdef double cdf_d = _norm_cdf(d)
    if is_call:
        out_price[0] = df_r * (F_minus_K * cdf_d + std_dev * _norm_pdf(d))
    else:
        out_price[0] = df_r * (-F_minus_K * (1.0 - cdf_d) + std_dev * _norm_pdf(d))
    if want_vega:
        out_vega[0] = df_r * sqrt_T * _norm_pdf(d)


cpdef tuple bachelier_price_greeks(
    double F,
    double K,
    double df_r,
    double T,
    double sigma_n,
    bint is_call=True,
):
    """Modelo Normal de Bachelier para taxas/swaptions/caplets."""
    cdef double price, delta, gamma, vega, theta
    with nogil:
        _bachelier_core(F, K, df_r, T, sigma_n, is_call, &price, &delta, &gamma, &vega, &theta)
    return (price, delta, gamma, vega, theta)


cpdef double bachelier_price(
    double F,
    double K,
    double df_r,
    double T,
    double sigma_n,
    bint is_call=True,
) noexcept nogil:
    """Preço escalar Normal de Bachelier sem cálculo de gregas."""
    cdef double sqrt_T = sqrt(T) if T > 0.0 else 0.0
    return df_r * _bachelier_price_only_c(F, K, T, sqrt_T, sigma_n, is_call)


cpdef double implied_vol_bachelier(
    double target_price,
    double F,
    double K,
    double df_r,
    double T,
    bint is_call=True,
    double tol=1e-9,
    int max_iter=100,
) noexcept nogil:
    """Inversão de volatilidade normal (Bachelier) via Newton-Raphson com fallback por bisseção."""
    if T <= 0.0 or df_r <= 0.0:
        return 0.0
    cdef double F_minus_K = F - K
    cdef double intrinsic = df_r * (fmax(F_minus_K, 0.0) if is_call else fmax(-F_minus_K, 0.0))
    if target_price < intrinsic - 1e-10:
        return NAN
    if target_price <= intrinsic + 1e-12:
        return 0.0

    cdef double sqrt_T = sqrt(T)
    cdef double time_val = fmax(1e-15, target_price - intrinsic)
    cdef double sigma_0 = fmax(
        1e-4,
        time_val / fmax(1e-15, df_r * sqrt_T * INV_SQRT_2PI) + 0.35 * fabs(F_minus_K) / sqrt_T,
    )
    cdef double low = 1e-10
    cdef double high = fmax(1.0, 2.0 * sigma_0)
    cdef double price = 0.0, vega = 0.0, diff
    cdef int it

    for it in range(60):
        _bachelier_price_vega_precomp_c(F_minus_K, df_r, sqrt_T, high, is_call, False, &price, &vega)
        if price >= target_price or high > 1e12:
            break
        high *= 2.0

    cdef double sigma_n = sigma_0
    if sigma_n <= low or sigma_n >= high:
        sigma_n = 0.5 * (low + high)
    cdef double eff_tol = fmin(tol, 1e-10 * fmax(1.0, target_price))

    for it in range(max_iter):
        _bachelier_price_vega_precomp_c(F_minus_K, df_r, sqrt_T, sigma_n, is_call, True, &price, &vega)
        diff = price - target_price
        if fabs(diff) < eff_tol:
            return sigma_n
        if diff < 0.0 and sigma_n > low:
            low = sigma_n
        elif diff > 0.0 and sigma_n < high:
            high = sigma_n
        if vega > 1e-15:
            sigma_n = sigma_n - diff / vega
            if sigma_n <= low or sigma_n >= high:
                sigma_n = 0.5 * (low + high)
        else:
            sigma_n = 0.5 * (low + high)

    for it in range(80):
        sigma_n = 0.5 * (low + high)
        _bachelier_price_vega_precomp_c(F_minus_K, df_r, sqrt_T, sigma_n, is_call, False, &price, &vega)
        diff = price - target_price
        if fabs(diff) < eff_tol or (high - low) < 1e-10 * fmax(1.0, sigma_n):
            return sigma_n
        if diff < 0.0:
            low = sigma_n
        else:
            high = sigma_n
    return 0.5 * (low + high)


cpdef double barrier_bsm_price(
    double S,
    double K,
    double H,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    bint is_up=False,
    bint is_out=True,
    double rebate=0.0,
) noexcept nogil:
    """
    Precificação analítica de opções europeias com barreira contínua (Reiner & Rubinstein, 1991).
    Suporta down-and-out, down-and-in, up-and-out e up-and-in (call e put) com rebate opcional.
    """
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0 or H <= 0.0:
        return 0.0

    cdef double df_r = exp(-r * T)
    cdef double df_q = exp(-q * T)
    cdef double sqrt_T = sqrt(T)

    # Verifica violação imediata da barreira na data-base
    if (is_up and S >= H) or ((not is_up) and S <= H):
        if is_out:
            return rebate
        return _bsm_price_only_c(S, K, r, T, sqrt_T, df_q, sigma, is_call)

    cdef double b = r - q
    cdef double sig2 = sigma * sigma
    cdef double sig_sqrt_T = sigma * sqrt_T
    cdef double mu = (b - 0.5 * sig2) / sig2
    cdef double lam = sqrt(mu * mu + 2.0 * r / sig2)

    cdef double log_sk = log(S / K)
    cdef double log_hs = log(H / S)
    cdef double inv_sst = 1.0 / sig_sqrt_T
    cdef double mu1_sst = (1.0 + mu) * sig_sqrt_T
    cdef double x1 = log_sk * inv_sst + mu1_sst
    cdef double x2 = -log_hs * inv_sst + mu1_sst
    cdef double y1 = (2.0 * log_hs + log_sk) * inv_sst + mu1_sst
    cdef double y2 = log_hs * inv_sst + mu1_sst
    cdef double z = log_hs * inv_sst + lam * sig_sqrt_T

    cdef double phi = 1.0 if is_call else -1.0
    cdef double eta = -1.0 if is_up else 1.0
    cdef double hs_2mu = exp(2.0 * mu * log_hs)
    cdef double hs_2mu1 = exp(2.0 * (mu + 1.0) * log_hs)

    cdef double A = phi * (S * df_q * _norm_cdf(phi * x1) - K * df_r * _norm_cdf(phi * (x1 - sig_sqrt_T)))
    cdef double B = phi * (S * df_q * _norm_cdf(phi * x2) - K * df_r * _norm_cdf(phi * (x2 - sig_sqrt_T)))
    cdef double C = phi * (
        S * df_q * hs_2mu1 * _norm_cdf(eta * y1)
        - K * df_r * hs_2mu * _norm_cdf(eta * (y1 - sig_sqrt_T))
    )
    cdef double D = phi * (
        S * df_q * hs_2mu1 * _norm_cdf(eta * y2)
        - K * df_r * hs_2mu * _norm_cdf(eta * (y2 - sig_sqrt_T))
    )
    cdef double E = 0.0
    cdef double F = 0.0
    if rebate != 0.0:
        E = rebate * df_r * (
            _norm_cdf(eta * (x2 - sig_sqrt_T)) - hs_2mu * _norm_cdf(eta * (y2 - sig_sqrt_T))
        )
        F = rebate * (
            exp((mu + lam) * log_hs) * _norm_cdf(eta * z)
            + exp((mu - lam) * log_hs) * _norm_cdf(eta * (z - 2.0 * lam * sig_sqrt_T))
        )

    cdef double val = 0.0
    if is_call and (not is_up):  # Down Call
        if is_out:
            val = (A - C + F) if K >= H else (B - D + F)
        else:
            val = (C + E) if K >= H else (A - B + D + E)
    elif is_call and is_up:  # Up Call
        if is_out:
            val = F if K >= H else (A - B + C - D + F)
        else:
            val = (A + E) if K >= H else (B - C + D + E)
    elif (not is_call) and (not is_up):  # Down Put
        if is_out:
            val = (A - B + C - D + F) if K >= H else F
        else:
            val = (B - C + D + E) if K >= H else (A + E)
    else:  # Up Put
        if is_out:
            val = (B - D + F) if K >= H else (A - C + F)
        else:
            val = (A - B + D + E) if K >= H else (C + E)

    return val if val > 0.0 else 0.0


cpdef double asian_geometric_price(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    int n_fixings=0,
) noexcept nogil:
    """
    Opção asiática de média geométrica (Kemna & Vorst, 1990).
    Quando `n_fixings > 0`, utiliza momentos exatos para fixings discretos em (0, T].
    """
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        return fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)
    cdef double b = r - q
    cdef double sig2 = sigma * sigma
    cdef double m_f, t_bar, var_sum, sig_g, b_g, q_g
    if n_fixings > 0:
        m_f = <double>n_fixings
        t_bar = T * (m_f + 1.0) / (2.0 * m_f)
        var_sum = sig2 * T * (m_f + 1.0) * (2.0 * m_f + 1.0) / (6.0 * m_f * m_f)
        sig_g = sqrt(var_sum / T)
        b_g = ((b - 0.5 * sig2) * t_bar + 0.5 * var_sum) / T
        q_g = r - b_g
    else:
        sig_g = sigma / sqrt(3.0)
        b_g = 0.5 * (b - sig2 / 6.0)
        q_g = r - b_g
    return _bsm_price_only_c(S, K, r, T, sqrt(T), exp(-q_g * T), sig_g, is_call)


cpdef double asian_arithmetic_tw_price(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    int n_fixings=0,
) noexcept nogil:
    """
    Opção asiática de média aritmética recém-iniciada via aproximação lognormal de dois momentos
    (Levy, 1992 / Turnbull & Wakeman, 1991). Quando `n_fixings > 0`, calcula M1 e M2 para
    observações discretas igualmente espaçadas em (0, T].
    """
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        return fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)

    cdef double b = r - q
    cdef double sig2 = sigma * sigma
    cdef double m1 = 0.0
    cdef double m2 = 0.0
    cdef double dt_fix, t_i, s_i, suffix_sum, sum_m1, sum_m2
    cdef int i

    if n_fixings > 0:
        dt_fix = T / (<double>n_fixings)
        suffix_sum = 0.0
        sum_m1 = 0.0
        sum_m2 = 0.0
        for i in range(n_fixings, 0, -1):
            t_i = (<double>i) * dt_fix
            s_i = exp(b * t_i)
            sum_m1 += s_i
            sum_m2 += exp((b + sig2) * t_i) * (s_i + 2.0 * suffix_sum)
            suffix_sum += s_i
        m1 = sum_m1 / (<double>n_fixings)
        m2 = sum_m2 / ((<double>n_fixings) * (<double>n_fixings))
    else:
        if fabs(b) < 1e-8:
            m1 = 1.0
            if sig2 * T > 1e-8:
                m2 = (2.0 * exp(sig2 * T) - 2.0 * (1.0 + sig2 * T)) / (sig2 * sig2 * T * T)
            else:
                m2 = 1.0
        elif fabs(b + sig2) < 1e-8:
            m1 = (exp(b * T) - 1.0) / (b * T)
            m2 = (2.0 * (exp(b * T) * (b * T - 1.0) + 1.0)) / (b * b * T * T)
        elif fabs(2.0 * b + sig2) < 1e-8:
            m1 = (exp(b * T) - 1.0) / (b * T)
            m2 = (2.0 / ((b + sig2) * T * T)) * (T - (exp(b * T) - 1.0) / b)
        else:
            m1 = (exp(b * T) - 1.0) / (b * T)
            m2 = (
                (2.0 * exp((2.0 * b + sig2) * T)) / ((b + sig2) * (2.0 * b + sig2) * T * T)
                + (2.0 / (b * T * T)) * ((1.0 / (2.0 * b + sig2)) - (exp(b * T) / (b + sig2)))
            )

    cdef double b_eff = log(fmax(1e-12, m1)) / T
    cdef double var_eff = log(fmax(1.0 + 1e-12, m2 / (m1 * m1)))
    cdef double sig_eff = sqrt(var_eff / T)
    cdef double q_eff = r - b_eff

    return _bsm_price_only_c(S, K, r, T, sqrt(T), exp(-q_eff * T), sig_eff, is_call)


cpdef tuple price_black76_batch(
    const int[:] is_call_arr,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] r_arr,
    const double[:] T_arr,
    const double[:] sigma_arr,
    const double[:] scale_arr,
):
    """Precifica em lote opções Black-76 (IDI, DI1, Swaptions) em Cython (`nogil`)."""
    cdef Py_ssize_t n = F_arr.shape[0]
    cdef Py_ssize_t i

    cdef np.ndarray[np.float64_t, ndim=1] out_price = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_delta = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_gamma = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_vega = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_theta = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_rho = np.empty(n, dtype=np.float64)

    cdef double[:] pv = out_price
    cdef double[:] dv = out_delta
    cdef double[:] gv = out_gamma
    cdef double[:] vv = out_vega
    cdef double[:] tv = out_theta
    cdef double[:] rv = out_rho

    cdef double price, delta, gamma, vega, theta, rho, vanna, volga, sc
    cdef bint call_flag

    with nogil:
        for i in range(n):
            call_flag = (is_call_arr[i] != 0)
            sc = scale_arr[i]
            _bsm_core(
                F_arr[i], K_arr[i], r_arr[i], r_arr[i], T_arr[i], sigma_arr[i],
                call_flag, &price, &delta, &gamma, &vega, &theta, &rho, &vanna, &volga,
            )
            pv[i] = price * sc
            dv[i] = delta * sc
            gv[i] = gamma * sc
            vv[i] = vega * sc
            tv[i] = theta * sc
            rv[i] = rho * sc

    return (out_price, out_delta, out_gamma, out_vega, out_theta, out_rho)


cpdef np.ndarray price_black76_only_batch(
    const int[:] is_call_arr,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] r_arr,
    const double[:] T_arr,
    const double[:] sigma_arr,
    const double[:] scale_arr,
):
    """Calcula apenas prêmios Black-76 em lote (`nogil`), evitando cálculo de gregas."""
    cdef Py_ssize_t n = F_arr.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    cdef double[::1] pv = out
    cdef Py_ssize_t i
    cdef double tv, df_r
    with nogil:
        for i in range(n):
            tv = T_arr[i]
            df_r = exp(-r_arr[i] * tv) if tv > 0.0 else 1.0
            pv[i] = _black76_price_only_c(
                F_arr[i], K_arr[i], df_r, tv, sqrt(tv) if tv > 0.0 else 0.0,
                sigma_arr[i], is_call_arr[i] != 0,
            ) * scale_arr[i]
    return out


cpdef tuple corrado_su_price_greeks(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    double kappa3,
    double kappa4,
    bint is_call=True,
):
    """Preço e gregas numéricas centrais de Corrado & Su (1996) em Cython (`nogil`)."""
    cdef double price = 0.0, delta = 0.0, gamma = 0.0, vega = 0.0, theta = 0.0, rho = 0.0
    cdef double dS = fmax(1e-5, 1e-4 * S)
    cdef double dv = 1e-4
    cdef double dr = 1e-4
    cdef double dT = fmin(1e-4, 0.1 * T)
    cdef double p_su, p_sd, p_vu, p_vd, p_ru, p_rd, p_td

    with nogil:
        price = corrado_su_price(S, K, r, q, T, sigma, kappa3, kappa4, is_call)
        if T > 0.0 and sigma > dv and S > dS and K > 0.0:
            p_su = corrado_su_price(S + dS, K, r, q, T, sigma, kappa3, kappa4, is_call)
            p_sd = corrado_su_price(S - dS, K, r, q, T, sigma, kappa3, kappa4, is_call)
            delta = (p_su - p_sd) / (2.0 * dS)
            gamma = (p_su - 2.0 * price + p_sd) / (dS * dS)

            p_vu = corrado_su_price(S, K, r, q, T, sigma + dv, kappa3, kappa4, is_call)
            p_vd = corrado_su_price(S, K, r, q, T, sigma - dv, kappa3, kappa4, is_call)
            vega = (p_vu - p_vd) / (2.0 * dv)

            p_ru = corrado_su_price(S, K, r + dr, q, T, sigma, kappa3, kappa4, is_call)
            p_rd = corrado_su_price(S, K, r - dr, q, T, sigma, kappa3, kappa4, is_call)
            rho = (p_ru - p_rd) / (2.0 * dr)

            if T > dT:
                p_td = corrado_su_price(S, K, r, q, T - dT, sigma, kappa3, kappa4, is_call)
                theta = (p_td - price) / dT
        else:
            delta = (1.0 if S > K else 0.0) if is_call else (-1.0 if K > S else 0.0)

    return (price, delta, gamma, vega, theta, rho)


cpdef tuple barrier_bsm_price_greeks(
    double S,
    double K,
    double H,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    bint is_up=False,
    bint is_out=True,
    double rebate=0.0,
):
    """Preço e gregas numéricas centrais de opções com barreira (Reiner-Rubinstein) em Cython."""
    cdef double price = 0.0, delta = 0.0, gamma = 0.0, vega = 0.0, theta = 0.0, rho = 0.0
    cdef double dist = fabs(S - H)
    cdef double dS = fmin(1e-4 * S, 0.25 * dist) if dist > 1e-6 else 1e-4 * S
    cdef double dv = 1e-4
    cdef double dr = 1e-4
    cdef double dT = fmin(1e-4, 0.1 * T)
    cdef double p_su, p_sd, p_vu, p_vd, p_ru, p_rd, p_td

    with nogil:
        price = barrier_bsm_price(S, K, H, r, q, T, sigma, is_call, is_up, is_out, rebate)
        if T > 0.0 and sigma > dv and S > dS and K > 0.0 and dist > 1e-6:
            p_su = barrier_bsm_price(S + dS, K, H, r, q, T, sigma, is_call, is_up, is_out, rebate)
            p_sd = barrier_bsm_price(S - dS, K, H, r, q, T, sigma, is_call, is_up, is_out, rebate)
            delta = (p_su - p_sd) / (2.0 * dS)
            gamma = (p_su - 2.0 * price + p_sd) / (dS * dS)

            p_vu = barrier_bsm_price(S, K, H, r, q, T, sigma + dv, is_call, is_up, is_out, rebate)
            p_vd = barrier_bsm_price(S, K, H, r, q, T, sigma - dv, is_call, is_up, is_out, rebate)
            vega = (p_vu - p_vd) / (2.0 * dv)

            p_ru = barrier_bsm_price(S, K, H, r + dr, q, T, sigma, is_call, is_up, is_out, rebate)
            p_rd = barrier_bsm_price(S, K, H, r - dr, q, T, sigma, is_call, is_up, is_out, rebate)
            rho = (p_ru - p_rd) / (2.0 * dr)

            if T > dT:
                p_td = barrier_bsm_price(S, K, H, r, q, T - dT, sigma, is_call, is_up, is_out, rebate)
                theta = (p_td - price) / dT

    return (price, delta, gamma, vega, theta, rho)


cpdef tuple asian_price_greeks(
    double S,
    double K,
    double r,
    double q,
    double T,
    double sigma,
    bint is_call=True,
    int n_fixings=0,
    bint is_geometric=False,
):
    """Preço e gregas centrais em Cython para opções asiáticas geométricas e aritméticas."""
    cdef double price = 0.0, delta = 0.0, gamma = 0.0, vega = 0.0, theta = 0.0, rho = 0.0
    cdef double dS = fmax(1e-5, 1e-4 * S)
    cdef double dv = 1e-4
    cdef double dr = 1e-4
    cdef double dT = fmin(1e-4, 0.1 * T)
    cdef double p_su, p_sd, p_vu, p_vd, p_ru, p_rd, p_td

    with nogil:
        if is_geometric:
            price = asian_geometric_price(S, K, r, q, T, sigma, is_call, n_fixings)
            if T > 0.0 and sigma > dv and S > dS and K > 0.0:
                p_su = asian_geometric_price(S + dS, K, r, q, T, sigma, is_call, n_fixings)
                p_sd = asian_geometric_price(S - dS, K, r, q, T, sigma, is_call, n_fixings)
                p_vu = asian_geometric_price(S, K, r, q, T, sigma + dv, is_call, n_fixings)
                p_vd = asian_geometric_price(S, K, r, q, T, sigma - dv, is_call, n_fixings)
                p_ru = asian_geometric_price(S, K, r + dr, q, T, sigma, is_call, n_fixings)
                p_rd = asian_geometric_price(S, K, r - dr, q, T, sigma, is_call, n_fixings)
                p_td = asian_geometric_price(S, K, r, q, T - dT, sigma, is_call, n_fixings) if T > dT else price
        else:
            price = asian_arithmetic_tw_price(S, K, r, q, T, sigma, is_call, n_fixings)
            if T > 0.0 and sigma > dv and S > dS and K > 0.0:
                p_su = asian_arithmetic_tw_price(S + dS, K, r, q, T, sigma, is_call, n_fixings)
                p_sd = asian_arithmetic_tw_price(S - dS, K, r, q, T, sigma, is_call, n_fixings)
                p_vu = asian_arithmetic_tw_price(S, K, r, q, T, sigma + dv, is_call, n_fixings)
                p_vd = asian_arithmetic_tw_price(S, K, r, q, T, sigma - dv, is_call, n_fixings)
                p_ru = asian_arithmetic_tw_price(S, K, r + dr, q, T, sigma, is_call, n_fixings)
                p_rd = asian_arithmetic_tw_price(S, K, r - dr, q, T, sigma, is_call, n_fixings)
                p_td = asian_arithmetic_tw_price(S, K, r, q, T - dT, sigma, is_call, n_fixings) if T > dT else price

        if T > 0.0 and sigma > dv and S > dS and K > 0.0:
            delta = (p_su - p_sd) / (2.0 * dS)
            gamma = (p_su - 2.0 * price + p_sd) / (dS * dS)
            vega = (p_vu - p_vd) / (2.0 * dv)
            rho = (p_ru - p_rd) / (2.0 * dr)
            if T > dT:
                theta = (p_td - price) / dT

    return (price, delta, gamma, vega, theta, rho)


cpdef double monotone_cubic_eval(
    const double[:] x_nodes,
    const double[:] y_nodes,
    double x_eval,
) noexcept nogil:
    """Interpolação por spline cúbico monótono de Fritsch-Carlson em C puro."""
    cdef int n = <int>x_nodes.shape[0]
    if n <= 0:
        return NAN
    if n == 1 or x_eval <= x_nodes[0]:
        return y_nodes[0]
    if x_eval >= x_nodes[n - 1]:
        return y_nodes[n - 1]

    cdef double stack_d[64]
    cdef double stack_m[64]
    cdef double *d = &stack_d[0] if n <= 64 else <double *>malloc((n - 1) * sizeof(double))
    cdef double *m = &stack_m[0] if n <= 64 else <double *>malloc(n * sizeof(double))
    if d == NULL or m == NULL:
        if n > 64:
            free(d); free(m)
        return NAN

    cdef int i
    cdef double dx, alpha, beta, tau, denom_fc
    for i in range(n - 1):
        dx = x_nodes[i + 1] - x_nodes[i]
        d[i] = (y_nodes[i + 1] - y_nodes[i]) / dx if fabs(dx) > 1e-15 else 0.0

    m[0] = d[0]
    m[n - 1] = d[n - 2]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            m[i] = 0.5 * (d[i - 1] + d[i])
        else:
            m[i] = 0.0

    for i in range(n - 1):
        if fabs(d[i]) < 1e-15:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            alpha = m[i] / d[i]
            beta = m[i + 1] / d[i]
            denom_fc = 3.0 * (alpha + beta - 2.0)
            if not (
                (alpha + beta - 2.0 <= 0.0)
                or (2.0 * alpha + beta - 3.0 <= 0.0)
                or (alpha + 2.0 * beta - 3.0 <= 0.0)
                or (fabs(denom_fc) > 1e-15 and alpha - ((2.0 * alpha + beta - 3.0) * (2.0 * alpha + beta - 3.0)) / denom_fc >= 0.0)
            ):
                tau = 3.0 / sqrt(alpha * alpha + beta * beta)
                m[i] = tau * alpha * d[i]
                m[i + 1] = tau * beta * d[i]

    cdef int lo = 0
    cdef int hi = n - 2
    cdef int mid
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if x_nodes[mid] <= x_eval:
            lo = mid
        else:
            hi = mid - 1

    cdef double h = x_nodes[lo + 1] - x_nodes[lo]
    cdef double t = (x_eval - x_nodes[lo]) / h if fabs(h) > 1e-15 else 0.0
    cdef double t2 = t * t
    cdef double t3 = t2 * t
    cdef double res = (
        y_nodes[lo] * (2.0 * t3 - 3.0 * t2 + 1.0)
        + h * m[lo] * (t3 - 2.0 * t2 + t)
        + y_nodes[lo + 1] * (-2.0 * t3 + 3.0 * t2)
        + h * m[lo + 1] * (t3 - t2)
    )
    if n > 64:
        free(d)
        free(m)
    return res


cpdef np.ndarray monotone_cubic_eval_vec(
    const double[:] x_nodes,
    const double[:] y_nodes,
    const double[:] x_eval_arr,
):
    """Avalia spline cúbico monótono de Fritsch-Carlson em lote pré-calculando tangentes uma única vez."""
    cdef int n = <int>x_nodes.shape[0]
    cdef Py_ssize_t m_eval = x_eval_arr.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(m_eval, dtype=np.float64)
    if m_eval == 0:
        return out
    cdef double[::1] ov = out
    cdef int i, lo, hi, mid
    cdef Py_ssize_t k
    if n <= 0:
        for k in range(m_eval):
            ov[k] = NAN
        return out
    if n == 1:
        for k in range(m_eval):
            ov[k] = y_nodes[0]
        return out

    cdef double stack_d[256]
    cdef double stack_m[256]
    cdef double *d = &stack_d[0] if n <= 256 else <double *>malloc((n - 1) * sizeof(double))
    cdef double *m = &stack_m[0] if n <= 256 else <double *>malloc(n * sizeof(double))
    if d == NULL or m == NULL:
        if n > 256:
            free(d); free(m)
        for k in range(m_eval):
            ov[k] = NAN
        return out

    cdef double dx, alpha, beta, tau, denom_fc, x_val, h, t, t2, t3
    with nogil:
        for i in range(n - 1):
            dx = x_nodes[i + 1] - x_nodes[i]
            d[i] = (y_nodes[i + 1] - y_nodes[i]) / dx if fabs(dx) > 1e-15 else 0.0
        m[0] = d[0]
        m[n - 1] = d[n - 2]
        for i in range(1, n - 1):
            m[i] = 0.5 * (d[i - 1] + d[i]) if d[i - 1] * d[i] > 0.0 else 0.0
        for i in range(n - 1):
            if fabs(d[i]) < 1e-15:
                m[i] = 0.0
                m[i + 1] = 0.0
            else:
                alpha = m[i] / d[i]
                beta = m[i + 1] / d[i]
                denom_fc = 3.0 * (alpha + beta - 2.0)
                if not (
                    (alpha + beta - 2.0 <= 0.0)
                    or (2.0 * alpha + beta - 3.0 <= 0.0)
                    or (alpha + 2.0 * beta - 3.0 <= 0.0)
                    or (fabs(denom_fc) > 1e-15 and alpha - ((2.0 * alpha + beta - 3.0) * (2.0 * alpha + beta - 3.0)) / denom_fc >= 0.0)
                ):
                    tau = 3.0 / sqrt(alpha * alpha + beta * beta)
                    m[i] = tau * alpha * d[i]
                    m[i + 1] = tau * beta * d[i]

        for k in range(m_eval):
            x_val = x_eval_arr[k]
            if x_val <= x_nodes[0]:
                ov[k] = y_nodes[0]
            elif x_val >= x_nodes[n - 1]:
                ov[k] = y_nodes[n - 1]
            else:
                lo = 0
                hi = n - 2
                while lo < hi:
                    mid = (lo + hi + 1) >> 1
                    if x_nodes[mid] <= x_val:
                        lo = mid
                    else:
                        hi = mid - 1
                h = x_nodes[lo + 1] - x_nodes[lo]
                t = (x_val - x_nodes[lo]) / h if fabs(h) > 1e-15 else 0.0
                t2 = t * t
                t3 = t2 * t
                ov[k] = (
                    y_nodes[lo] * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + h * m[lo] * (t3 - 2.0 * t2 + t)
                    + y_nodes[lo + 1] * (-2.0 * t3 + 3.0 * t2)
                    + h * m[lo + 1] * (t3 - t2)
                )
    if n > 256:
        free(d)
        free(m)
    return out


cpdef double exp_smile_eval(
    const double[:] x_nodes,
    const double[:] y_nodes,
    double x_eval,
) noexcept nogil:
    """Interpolação exponencial por partes com busca binária O(log n) em C puro."""
    cdef int n = <int>x_nodes.shape[0]
    if n <= 0:
        return NAN
    if n == 1 or x_eval <= x_nodes[0]:
        return y_nodes[0]
    if x_eval >= x_nodes[n - 1]:
        return y_nodes[n - 1]

    cdef int lo = 0
    cdef int hi = n - 2
    cdef int mid
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if x_nodes[mid] <= x_eval:
            lo = mid
        else:
            hi = mid - 1

    cdef double dx = x_nodes[lo + 1] - x_nodes[lo]
    cdef double w = (x_eval - x_nodes[lo]) / dx if fabs(dx) > 1e-15 else 0.0
    return y_nodes[lo] * pow(y_nodes[lo + 1] / y_nodes[lo], w)


cpdef np.ndarray[np.int64_t, ndim=1] longest_monotonic_subsequence(
    const double[:] values,
    bint non_increasing=True,
):
    """Retorna os índices da maior subsequência monótona em C puro preservando o desempate determinístico."""
    cdef int n = <int>values.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)

    cdef int* dp = <int *>malloc(n * sizeof(int))
    cdef int* parent = <int *>malloc(n * sizeof(int))
    if dp == NULL or parent == NULL:
        if dp != NULL:
            free(dp)
        if parent != NULL:
            free(parent)
        raise MemoryError("Falha ao alocar buffers em longest_monotonic_subsequence.")

    cdef int i, j
    cdef int best_len = 1
    cdef int best_idx = 0
    cdef double vi, vj
    cdef bint cond

    with nogil:
        for i in range(n):
            dp[i] = 1
            parent[i] = -1
            vi = values[i]
            for j in range(i):
                vj = values[j]
                if non_increasing:
                    cond = vi <= vj + 1e-12
                else:
                    cond = vi >= vj - 1e-12
                if cond and dp[j] + 1 > dp[i]:
                    dp[i] = dp[j] + 1
                    parent[i] = j
            if dp[i] >= best_len:
                best_len = dp[i]
                best_idx = i

    cdef np.ndarray[np.int64_t, ndim=1] out = np.empty(best_len, dtype=np.int64)
    cdef int cur = best_idx
    cdef int pos = best_len - 1
    while cur != -1 and pos >= 0:
        out[pos] = cur
        cur = parent[cur]
        pos -= 1

    free(dp)
    free(parent)
    return out


cpdef double implied_vol_american_crr(
    double target_price,
    double S,
    double K,
    double r,
    double q,
    double T,
    bint is_call,
    int steps=150,
    object div_times=None,
    object div_amounts=None,
    object prop_div_times=None,
    object prop_div_yields=None,
    double tol=1e-7,
    int max_iter=60,
):
    """Inversão de volatilidade implícita americana via árvore CRR suavizada em Cython."""
    if T <= 0.0 or S <= 0.0 or K <= 0.0 or target_price <= 0.0:
        return NAN

    cdef double intrinsic = fmax(S - K, 0.0) if is_call else fmax(K - S, 0.0)
    cdef double upper_bound = S if is_call else K
    if target_price <= intrinsic + 1e-12 * fmax(1.0, intrinsic):
        return NAN
    if target_price >= upper_bound - 1e-12 * fmax(1.0, upper_bound):
        return NAN

    cdef np.ndarray[np.float64_t, ndim=1] dt_arr
    cdef np.ndarray[np.float64_t, ndim=1] da_arr
    cdef np.ndarray[np.float64_t, ndim=1] pt_arr
    cdef np.ndarray[np.float64_t, ndim=1] py_arr
    cdef int n_div = 0
    cdef int n_prop = 0
    cdef double* dt_ptr = NULL
    cdef double* da_ptr = NULL
    cdef double* pt_ptr = NULL
    cdef double* py_ptr = NULL

    if div_times is not None and len(div_times) > 0:
        dt_arr = np.ascontiguousarray(div_times, dtype=np.float64)
        da_arr = np.ascontiguousarray(div_amounts, dtype=np.float64)
        n_div = <int>dt_arr.shape[0]
        if <int>da_arr.shape[0] != n_div:
            raise ValueError("div_times e div_amounts devem possuir o mesmo tamanho.")
        dt_ptr = &dt_arr[0]
        da_ptr = &da_arr[0]

    if prop_div_times is not None and len(prop_div_times) > 0:
        pt_arr = np.ascontiguousarray(prop_div_times, dtype=np.float64)
        py_arr = np.ascontiguousarray(prop_div_yields, dtype=np.float64)
        n_prop = <int>pt_arr.shape[0]
        if <int>py_arr.shape[0] != n_prop:
            raise ValueError("prop_div_times e prop_div_yields devem possuir o mesmo tamanho.")
        pt_ptr = &pt_arr[0]
        py_ptr = &py_arr[0]

    cdef int eff_steps = steps if steps >= 4 else 4
    cdef double dt_step = T / <double>eff_steps
    cdef double vol_floor = fmax(1e-3, fabs(r - q) * sqrt(dt_step) * 1.25)
    cdef double grid[9]
    grid[0] = vol_floor
    grid[1] = fmax(vol_floor * 2.0, 0.02)
    grid[2] = 0.05
    grid[3] = 0.15
    grid[4] = 0.35
    grid[5] = 0.75
    grid[6] = 1.5
    grid[7] = 3.0
    grid[8] = 6.0

    cdef int i, it
    cdef double v_prev = NAN
    cdef double p_prev = NAN
    cdef double v_cur, p_cur
    cdef double v_lo = NAN, v_hi = NAN
    cdef double p_lo_val = NAN, p_hi_val = NAN
    cdef bint first_valid = False
    cdef double first_p = NAN
    cdef double v_mid, p_mid, f_lo, f_hi, f_mid, v_sec

    with nogil:
        for i in range(9):
            v_cur = grid[i]
            if v_cur < vol_floor:
                continue
            if first_valid and v_cur <= v_prev + 1e-12:
                continue
            p_cur = _crr_disc_smoothed(
                S, K, r, q, T, v_cur, is_call, eff_steps,
                dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop,
            )
            if isnan(p_cur):
                continue
            if not first_valid:
                first_valid = True
                first_p = p_cur
                if target_price < first_p - 1e-12:
                    return NAN
                if fabs(p_cur - target_price) <= tol:
                    return v_cur
            else:
                if (p_prev - target_price) * (p_cur - target_price) <= 0.0:
                    v_lo = v_prev
                    p_lo_val = p_prev
                    v_hi = v_cur
                    p_hi_val = p_cur
                    break
            v_prev = v_cur
            p_prev = p_cur

        if isnan(v_lo) or isnan(v_hi):
            return NAN

        f_lo = p_lo_val - target_price
        f_hi = p_hi_val - target_price
        if fabs(f_lo) <= tol:
            return v_lo
        if fabs(f_hi) <= tol:
            return v_hi

        for it in range(max_iter):
            if fabs(f_hi - f_lo) > 1e-15:
                v_sec = v_hi - f_hi * (v_hi - v_lo) / (f_hi - f_lo)
            else:
                v_sec = 0.5 * (v_lo + v_hi)

            # Mantém passo estritamente interior para evitar estagnação de secante
            if v_sec <= v_lo + 0.05 * (v_hi - v_lo) or v_sec >= v_hi - 0.05 * (v_hi - v_lo):
                v_mid = 0.5 * (v_lo + v_hi)
            else:
                v_mid = v_sec

            p_mid = _crr_disc_smoothed(
                S, K, r, q, T, v_mid, is_call, eff_steps,
                dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop,
            )
            if isnan(p_mid):
                v_mid = 0.5 * (v_lo + v_hi)
                p_mid = _crr_disc_smoothed(
                    S, K, r, q, T, v_mid, is_call, eff_steps,
                    dt_ptr, da_ptr, n_div, pt_ptr, py_ptr, n_prop,
                )
                if isnan(p_mid):
                    return NAN

            f_mid = p_mid - target_price
            if fabs(f_mid) <= tol or (v_hi - v_lo) <= tol:
                return v_mid
            if (f_lo < 0.0 and f_mid < 0.0) or (f_lo > 0.0 and f_mid > 0.0):
                v_lo = v_mid
                f_lo = f_mid
            else:
                v_hi = v_mid
                f_hi = f_mid

        return 0.5 * (v_lo + v_hi)


cpdef np.ndarray[np.float64_t, ndim=1] bloomberg_mixture_prices_vec(
    const double[:] strikes,
    const np.uint8_t[:] is_call,
    double F,
    double r,
    double T,
    const double[:] p_weights,
    const double[:] xis,
    const double[:] sigmas_total,
    double q_default,
    double beta_sigma=1.0,
):
    """Avaliação vetorizada em C puro dos prêmios europeus sob a mistura de lognormais com default."""
    cdef int m = <int>strikes.shape[0]
    cdef int n = <int>p_weights.shape[0]
    if <int>is_call.shape[0] != m or <int>xis.shape[0] != n or <int>sigmas_total.shape[0] != n:
        raise ValueError("Dimensões incompatíveis em bloomberg_mixture_prices_vec.")

    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(m, dtype=np.float64)
    cdef double t_eff = T if T > 1e-8 else 1e-8
    cdef double sqrt_T = sqrt(t_eff)
    cdef double inv_sqrt_T = 1.0 / sqrt_T
    cdef double df_r = exp(-r * t_eff)
    cdef double stack_xi_f[32]
    cdef double stack_vl[32]
    cdef double *xi_f = &stack_xi_f[0] if n <= 32 else <double *>malloc((n if n > 0 else 1) * sizeof(double))
    cdef double *vl = &stack_vl[0] if n <= 32 else <double *>malloc((n if n > 0 else 1) * sizeof(double))
    if xi_f == NULL or vl == NULL:
        if n > 32:
            free(xi_f); free(vl)
        raise MemoryError("Falha ao alocar buffers em bloomberg_mixture_prices_vec.")
    cdef int i, l
    cdef bint ic
    cdef double kf, tot, vol_l

    with nogil:
        for l in range(n):
            xi_f[l] = xis[l] * F
            vol_l = (beta_sigma * sigmas_total[l]) * inv_sqrt_T
            vl[l] = vol_l if vol_l >= 1e-8 else 1e-8
        for i in range(m):
            kf = strikes[i]
            ic = is_call[i] != 0
            tot = 0.0
            for l in range(n):
                tot += p_weights[l] * _black76_price_only_c(xi_f[l], kf, df_r, t_eff, sqrt_T, vl[l], ic)
            if (not ic) and q_default > 0.0:
                tot += df_r * q_default * kf
            out[i] = tot
    if n > 32:
        free(xi_f); free(vl)
    return out


cpdef tuple bloomberg_mixture_prices_and_jac(
    const double[:] strikes,
    const np.uint8_t[:] is_call,
    double F,
    double r,
    double T,
    const double[:] vec,
    int n_components,
    bint allow_default,
    double fixed_q_default=0.0,
):
    """Avalia prêmios e Jacobiano analítico exato da mistura de lognormais em relação a (u, eta, Sigma, Q)."""
    cdef int n = n_components
    cdef int m = <int>strikes.shape[0]
    cdef int n_params = (3 * n - 1) if allow_default else (3 * n - 2)
    if n < 2 or <int>vec.shape[0] != n_params or <int>is_call.shape[0] != m:
        raise ValueError("Dimensões incompatíveis em bloomberg_mixture_prices_and_jac.")

    cdef np.ndarray[np.float64_t, ndim=1] prices_out = np.empty(m, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=2] jac_out = np.empty((m, n_params), dtype=np.float64)

    cdef double t_eff = T if T > 1e-8 else 1e-8
    cdef double sqrt_T = sqrt(t_eff)
    cdef double inv_sqrt_T = 1.0 / sqrt_T
    cdef double df_r = exp(-r * t_eff)

    cdef double stack_buf[352]  # 11 * 32
    cdef double *work = &stack_buf[0] if n <= 32 else <double *>malloc(11 * n * sizeof(double))
    if work == NULL:
        raise MemoryError("Falha ao alocar buffers da mistura lognormal.")
    cdef double* logits = work
    cdef double* s_w = work + n
    cdef double* p_w = work + 2 * n
    cdef double* rel_m = work + 3 * n
    cdef double* xis = work + 4 * n
    cdef double* vol_l_arr = work + 5 * n
    cdef double* xi_f_arr = work + 6 * n
    cdef double* px_i_arr = work + 7 * n
    cdef double* b_vals = work + 8 * n
    cdef double* delta_vals = work + 9 * n
    cdef double* vega_vals = work + 10 * n

    cdef int i, l, j, k
    cdef double q_def = vec[3 * n - 2] if allow_default else fixed_q_default
    if q_def < 0.0:
        q_def = 0.0
    if q_def > 0.999:
        q_def = 0.999
    cdef double p_surv = 1.0 - q_def
    cdef double p_surv_safe = p_surv if p_surv > 1e-12 else 1e-12
    cdef double max_l, sum_exp, denom_xi, cum_eta, d_inv
    cdef double kf, vol_l, pr, dl, vg
    cdef double sum_pB, A, tail_px, tail_w, pk, sk
    cdef bint ic

    with nogil:
        logits[0] = 0.0
        max_l = 0.0
        for l in range(1, n):
            logits[l] = vec[l - 1]
            if logits[l] > max_l:
                max_l = logits[l]
        sum_exp = 0.0
        for l in range(n):
            s_w[l] = exp(logits[l] - max_l)
            sum_exp += s_w[l]
        for l in range(n):
            s_w[l] /= sum_exp
            p_w[l] = p_surv * s_w[l]

        cum_eta = 0.0
        rel_m[0] = 1.0
        for l in range(1, n):
            cum_eta += vec[(n - 1) + (l - 1)]
            rel_m[l] = exp(cum_eta)

        denom_xi = 0.0
        for l in range(n):
            denom_xi += p_w[l] * rel_m[l]
        d_inv = 1.0 / (denom_xi if denom_xi > 1e-12 else 1e-12)
        for l in range(n):
            xis[l] = rel_m[l] * d_inv
            xi_f_arr[l] = xis[l] * F
            px_i_arr[l] = p_w[l] * xis[l]
            vol_l = vec[(2 * n - 2) + l] * inv_sqrt_T
            vol_l_arr[l] = vol_l if vol_l >= 1e-8 else 1e-8

        for i in range(m):
            kf = strikes[i]
            ic = is_call[i] != 0
            sum_pB = 0.0
            A = 0.0
            for l in range(n):
                _bsm_mix_price_delta_vega_c(
                    xi_f_arr[l], kf, t_eff, sqrt_T, df_r, vol_l_arr[l], ic,
                    &pr, &dl, &vg,
                )
                b_vals[l] = pr
                delta_vals[l] = dl
                vega_vals[l] = vg
                sum_pB += p_w[l] * pr
                A += px_i_arr[l] * F * dl

            prices_out[i] = sum_pB + (0.0 if ic else df_r * q_def * kf)

            for k in range(1, n):
                sk = s_w[k]
                pk = p_w[k]
                jac_out[i, k - 1] = pk * b_vals[k] - sk * sum_pB - (pk * xis[k] - sk) * A

            tail_px = 0.0
            tail_w = 0.0
            for j in range(n - 2, -1, -1):
                pk = px_i_arr[j + 1]
                tail_px += pk * F * delta_vals[j + 1]
                tail_w += pk
                jac_out[i, (n - 1) + j] = tail_px - tail_w * A

            for l in range(n):
                jac_out[i, (2 * n - 2) + l] = p_w[l] * vega_vals[l] * inv_sqrt_T

            if allow_default:
                jac_out[i, 3 * n - 2] = (A - sum_pB) / p_surv_safe + (0.0 if ic else df_r * kf)

    if n > 32:
        free(work)
    return (prices_out, jac_out)


cpdef double sabr_shifted_implied_vol(
    double F,
    double K,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
    double shift=0.0,
    bint is_normal=True,
) noexcept nogil:
    """Avalia volatilidade implícita SABR deslocada (Shifted-SABR) em convenção normal ou lognormal."""
    if is_normal:
        return sabr_normal_implied_vol(F + shift, K + shift, T, alpha, beta, rho, nu)
    return sabr_implied_vol(F + shift, K + shift, T, alpha, beta, rho, nu)


cpdef double sabr_shifted_alpha_from_atm_vol(
    double F,
    double T,
    double sigma_atm,
    double beta,
    double rho,
    double nu,
    double shift=0.0,
    bint is_normal=True,
) noexcept nogil:
    """Resolve o parâmetro alpha para Shifted-SABR com ancoragem na volatilidade ATM."""
    return sabr_alpha_from_atm_vol(F + shift, T, sigma_atm, beta, rho, nu, is_normal)


cpdef np.ndarray[np.float64_t, ndim=1] sabr_shifted_eval_vec(
    double F,
    const double[:] K_arr,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
    double shift=0.0,
    bint is_normal=True,
):
    """Avalia vetor de strikes sob Shifted-SABR em Cython (`nogil`)."""
    cdef Py_ssize_t n = K_arr.shape[0]
    cdef Py_ssize_t i
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    cdef double[:] out_v = out
    with nogil:
        for i in range(n):
            if is_normal:
                out_v[i] = sabr_normal_implied_vol(F + shift, K_arr[i] + shift, T, alpha, beta, rho, nu)
            else:
                out_v[i] = sabr_implied_vol(F + shift, K_arr[i] + shift, T, alpha, beta, rho, nu)
    return out


cpdef double sofr_caplet_effective_time(
    double t_start,
    double t_end,
    double mean_reversion=0.0,
) noexcept nogil:
    """
    Calcula o tempo efetivo de variância normal T_eff para caplet SOFR composto in-arrears
    sobre [t_start, t_end] sob Hull-White 1-Fator (reduz para t_start + delta/3 quando a -> 0).
    """
    if t_end <= 0.0:
        return 0.0
    cdef double t1 = t_start if t_start > 0.0 else 0.0
    cdef double delta = t_end - t1
    if delta <= 1e-12:
        return t1
    cdef double a = mean_reversion if mean_reversion > 0.0 else 0.0
    if a <= 1e-5:
        return t1 + (delta / 3.0) * (1.0 - 0.75 * a * delta + 0.35 * a * a * delta * delta)
    cdef double b_d = (1.0 - exp(-a * delta)) / a
    cdef double b2_t1 = (1.0 - exp(-2.0 * a * t1)) / (2.0 * a)
    cdef double b2_d = (1.0 - exp(-2.0 * a * delta)) / (2.0 * a)
    cdef double var_pre = b_d * b_d * b2_t1
    cdef double var_acc = (delta - 2.0 * b_d + b2_d) / (a * a)
    return (var_pre + var_acc) / (delta * delta)


cpdef tuple price_bachelier_batch(
    const int[:] is_call_arr,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] df_arr,
    const double[:] T_arr,
    const double[:] sigma_n_arr,
    const double[:] scale_arr,
):
    """Precifica em lote opções no modelo Normal de Bachelier (caplets e swaptions SOFR) em Cython (`nogil`)."""
    cdef Py_ssize_t n = F_arr.shape[0]
    cdef Py_ssize_t i

    cdef np.ndarray[np.float64_t, ndim=1] out_price = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_delta = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_gamma = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_vega = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_theta = np.empty(n, dtype=np.float64)

    cdef double[:] pv = out_price
    cdef double[:] dv = out_delta
    cdef double[:] gv = out_gamma
    cdef double[:] vv = out_vega
    cdef double[:] tv = out_theta

    cdef double price, delta, gamma, vega, theta, sc
    cdef bint call_flag

    with nogil:
        for i in range(n):
            call_flag = (is_call_arr[i] != 0)
            sc = scale_arr[i]
            _bachelier_core(
                F_arr[i], K_arr[i], df_arr[i], T_arr[i], sigma_n_arr[i],
                call_flag, &price, &delta, &gamma, &vega, &theta,
            )
            pv[i] = price * sc
            dv[i] = delta * sc
            gv[i] = gamma * sc
            vv[i] = vega * sc
            tv[i] = theta * sc

    return (out_price, out_delta, out_gamma, out_vega, out_theta)


cpdef np.ndarray price_bachelier_only_batch(
    const int[:] is_call_arr,
    const double[:] F_arr,
    const double[:] K_arr,
    const double[:] df_arr,
    const double[:] T_arr,
    const double[:] sigma_n_arr,
    const double[:] scale_arr,
):
    """Calcula apenas prêmios Normal de Bachelier em lote (`nogil`), sem calcular gregas."""
    cdef Py_ssize_t n = F_arr.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    cdef double[::1] pv = out
    cdef Py_ssize_t i
    cdef double tv
    with nogil:
        for i in range(n):
            tv = T_arr[i]
            pv[i] = df_arr[i] * _bachelier_price_only_c(
                F_arr[i], K_arr[i], tv, sqrt(tv) if tv > 0.0 else 0.0,
                sigma_n_arr[i], is_call_arr[i] != 0,
            ) * scale_arr[i]
    return out


cpdef np.ndarray price_options_scenarios_batch(
    const int[:] is_call_arr,
    const int[:] is_american_arr,
    const double[:] base_S,
    const double[:] K_arr,
    const double[:] base_r,
    const double[:] q_arr,
    const double[:] T_arr,
    const double[:] qty_arr,
    const double[:, :] spot_mult_mat,
    const double[:, :] rate_shift_mat,
    const double[:, :] vol_mat,
    int crr_steps=150,
    const int[:] r_col_idx=None,
    const int[:] sp_col_idx=None,
    const int[:] v_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """Avalia matriz (n_scen, n_opt) de prêmios BSM/CRR em `nogil` sem alocação `np.tile`."""
    cdef Py_ssize_t n_scen = spot_mult_mat.shape[0]
    cdef Py_ssize_t n_inst = base_S.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL

    if use_ext_buf:
        col_idx_c = _validate_ext_buf_and_cols(out_mat_buf, col_indices, n_scen, n_inst, "price_options_scenarios_batch")
        if use_col_idx and n_inst > 0:
            col_idx_ptr = &col_idx_c[0]
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef bint has_sp_idx = sp_col_idx is not None
    cdef bint has_v_idx = v_col_idx is not None
    cdef const int[:] r_idx_c = _as_contig_i32(r_col_idx) if has_r_idx else None
    cdef const int[:] sp_idx_c = _as_contig_i32(sp_col_idx) if has_sp_idx else None
    cdef const int[:] v_idx_c = _as_contig_i32(v_col_idx) if has_v_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL
    cdef const int *sp_idx_ptr = &sp_idx_c[0] if has_sp_idx else NULL
    cdef const int *v_idx_ptr = &v_idx_c[0] if has_v_idx else NULL
    cdef const double[:] qty_c = _as_contig_f64(qty_arr)
    cdef const double *qty_ptr = &qty_c[0]

    cdef bint use_dedup
    cdef Py_ssize_t n_ub, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    use_dedup, n_ub, ub_c, i2u_c = _prepare_dedup_views(uniq_inst_indices, inst_to_uniq, n_inst)
    cdef const int *ub_ptr = &ub_c[0] if use_dedup else NULL
    cdef const int *i2u_ptr = &i2u_c[0] if use_dedup else NULL

    cdef double stack_sq[256]
    cdef double stack_dfq[256]
    cdef double stack_upx[256]
    cdef double *sqrt_T_arr = &stack_sq[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *df_q_arr = &stack_dfq[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *uniq_px = &stack_upx[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    if sqrt_T_arr == NULL or df_q_arr == NULL or uniq_px == NULL:
        if n_inst > 256:
            free(sqrt_T_arr); free(df_q_arr); free(uniq_px)
        raise MemoryError("Falha ao alocar buffers em price_options_scenarios_batch.")

    cdef Py_ssize_t s, j
    cdef bint call_flag
    cdef double t_j, s_eff, r_eff, v_eff, px
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for j in range(n_inst):
            t_j = T_arr[j]
            sqrt_T_arr[j] = sqrt(t_j) if t_j > 0.0 else 0.0
            df_q_arr[j] = exp(-q_arr[j] * t_j) if t_j > 0.0 else 1.0

        for s in range(n_scen):
            for b_i in range(n_eval):
                j = ub_ptr[b_i] if use_dedup else b_i
                call_flag = (is_call_arr[j] != 0)
                s_eff = base_S[j] * spot_mult_mat[s, sp_idx_ptr[j] if has_sp_idx else j]
                r_eff = base_r[j] + rate_shift_mat[s, r_idx_ptr[j] if has_r_idx else j]
                v_eff = vol_mat[s, v_idx_ptr[j] if has_v_idx else j]
                if is_american_arr[j]:
                    px = _crr_american_smoothed_price_c(s_eff, K_arr[j], r_eff, q_arr[j], T_arr[j], v_eff, call_flag, crr_steps)
                else:
                    px = _bsm_price_only_c(s_eff, K_arr[j], r_eff, T_arr[j], sqrt_T_arr[j], df_q_arr[j], v_eff, call_flag)
                if use_dedup:
                    uniq_px[b_i] = px
                else:
                    out_v[s, col_idx_ptr[j] if use_col_idx else j] = px * qty_ptr[j]
            if use_dedup:
                _scatter_dedup_row_c(out_v, s, n_inst, uniq_px, i2u_ptr, qty_ptr, use_col_idx, col_idx_ptr)

    if n_inst > 256:
        free(sqrt_T_arr); free(df_q_arr); free(uniq_px)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat


cpdef np.ndarray price_black76_scenarios_batch(
    const int[:] is_call_arr,
    const double[:] base_F,
    const double[:] spot_idi,
    const int[:] is_idi,
    const double[:] K_arr,
    const double[:] base_r,
    const double[:] T_arr,
    const double[:] scale_arr,
    const double[:] qty_arr,
    const double[:, :] spot_mult_mat,
    const double[:, :] rate_shift_mat,
    const double[:, :] vol_mat,
    int f_mode=0,
    const int[:] r_col_idx=None,
    const int[:] sp_col_idx=None,
    const int[:] v_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """
    Avalia matriz (n_scen, n_inst) Black-76 em `nogil` sem alocação `np.tile`.
    `f_mode`: 0 = usa `is_idi` (`spot_idi * sp_mult * exp(r_eff * T)` ou `base_F`), 1 = `fmax(1e-8, base_F + r_shift)` com `r=0`.
    """
    cdef Py_ssize_t n_scen = rate_shift_mat.shape[0]
    cdef Py_ssize_t n_inst = K_arr.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL

    if use_ext_buf:
        col_idx_c = _validate_ext_buf_and_cols(out_mat_buf, col_indices, n_scen, n_inst, "price_black76_scenarios_batch")
        if use_col_idx and n_inst > 0:
            col_idx_ptr = &col_idx_c[0]
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef bint has_sp_idx = sp_col_idx is not None
    cdef bint has_v_idx = v_col_idx is not None
    cdef const int[:] r_idx_c = _as_contig_i32(r_col_idx) if has_r_idx else None
    cdef const int[:] sp_idx_c = _as_contig_i32(sp_col_idx) if has_sp_idx else None
    cdef const int[:] v_idx_c = _as_contig_i32(v_col_idx) if has_v_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL
    cdef const int *sp_idx_ptr = &sp_idx_c[0] if has_sp_idx else NULL
    cdef const int *v_idx_ptr = &v_idx_c[0] if has_v_idx else NULL

    cdef bint use_dedup
    cdef Py_ssize_t n_ub, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    use_dedup, n_ub, ub_c, i2u_c = _prepare_dedup_views(uniq_inst_indices, inst_to_uniq, n_inst)
    cdef const int *ub_ptr = &ub_c[0] if use_dedup else NULL
    cdef const int *i2u_ptr = &i2u_c[0] if use_dedup else NULL

    cdef double stack_sq[256]
    cdef double stack_mult[256]
    cdef double stack_upx[256]
    cdef double *sqrt_T_arr = &stack_sq[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *eff_mult = &stack_mult[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *uniq_px = &stack_upx[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    if sqrt_T_arr == NULL or eff_mult == NULL or uniq_px == NULL:
        if n_inst > 256:
            free(sqrt_T_arr); free(eff_mult); free(uniq_px)
        raise MemoryError("Falha ao alocar buffers em price_black76_scenarios_batch.")

    cdef Py_ssize_t s, j
    cdef bint call_flag
    cdef double t_j, f_eff, r_eff, df_q_val, px
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for j in range(n_inst):
            t_j = T_arr[j]
            sqrt_T_arr[j] = sqrt(t_j) if t_j > 0.0 else 0.0
            eff_mult[j] = scale_arr[j] * qty_arr[j]

        for s in range(n_scen):
            for b_i in range(n_eval):
                j = ub_ptr[b_i] if use_dedup else b_i
                call_flag = (is_call_arr[j] != 0)
                t_j = T_arr[j]
                r_eff = rate_shift_mat[s, r_idx_ptr[j] if has_r_idx else j]
                if f_mode == 1:
                    f_eff = fmax(1e-8, base_F[j] + r_eff)
                    r_eff = 0.0
                    df_q_val = 1.0
                else:
                    r_eff = base_r[j] + r_eff
                    df_q_val = exp(-r_eff * t_j) if t_j > 0.0 else 1.0
                    if is_idi[j] != 0:
                        f_eff = (spot_idi[j] * spot_mult_mat[s, sp_idx_ptr[j] if has_sp_idx else j]) / df_q_val
                    else:
                        f_eff = base_F[j]
                px = _black76_price_only_c(
                    f_eff, K_arr[j], df_q_val, t_j, sqrt_T_arr[j],
                    vol_mat[s, v_idx_ptr[j] if has_v_idx else j], call_flag,
                )
                if use_dedup:
                    uniq_px[b_i] = px
                else:
                    out_v[s, col_idx_ptr[j] if use_col_idx else j] = px * eff_mult[j]
            if use_dedup:
                _scatter_dedup_row_c(out_v, s, n_inst, uniq_px, i2u_ptr, eff_mult, use_col_idx, col_idx_ptr)

    if n_inst > 256:
        free(sqrt_T_arr); free(eff_mult); free(uniq_px)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat


cpdef np.ndarray price_bachelier_scenarios_batch(
    const int[:] is_call_arr,
    const double[:] base_F,
    const double[:] K_arr,
    const double[:] df_arr,
    const double[:] T_arr,
    const double[:] scale_arr,
    const double[:] qty_arr,
    const double[:, :] rate_shift_mat,
    const double[:, :] vol_mat,
    const int[:] r_col_idx=None,
    const int[:] v_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """Avalia matriz (n_scen, n_inst) Normal de Bachelier em `nogil` sem alocação `np.tile`."""
    cdef Py_ssize_t n_scen = rate_shift_mat.shape[0]
    cdef Py_ssize_t n_inst = K_arr.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL

    if use_ext_buf:
        col_idx_c = _validate_ext_buf_and_cols(out_mat_buf, col_indices, n_scen, n_inst, "price_bachelier_scenarios_batch")
        if use_col_idx and n_inst > 0:
            col_idx_ptr = &col_idx_c[0]
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef bint has_v_idx = v_col_idx is not None
    cdef const int[:] r_idx_c = _as_contig_i32(r_col_idx) if has_r_idx else None
    cdef const int[:] v_idx_c = _as_contig_i32(v_col_idx) if has_v_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL
    cdef const int *v_idx_ptr = &v_idx_c[0] if has_v_idx else NULL

    cdef bint use_dedup
    cdef Py_ssize_t n_ub, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    use_dedup, n_ub, ub_c, i2u_c = _prepare_dedup_views(uniq_inst_indices, inst_to_uniq, n_inst)
    cdef const int *ub_ptr = &ub_c[0] if use_dedup else NULL
    cdef const int *i2u_ptr = &i2u_c[0] if use_dedup else NULL

    cdef double stack_sq[256]
    cdef double stack_mult[256]
    cdef double stack_upx[256]
    cdef double *sqrt_T_arr = &stack_sq[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *eff_mult = &stack_mult[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *uniq_px = &stack_upx[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    if sqrt_T_arr == NULL or eff_mult == NULL or uniq_px == NULL:
        if n_inst > 256:
            free(sqrt_T_arr); free(eff_mult); free(uniq_px)
        raise MemoryError("Falha ao alocar buffers em price_bachelier_scenarios_batch.")

    cdef Py_ssize_t s, j
    cdef bint call_flag
    cdef double t_j, px
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for j in range(n_inst):
            t_j = T_arr[j]
            sqrt_T_arr[j] = sqrt(t_j) if t_j > 0.0 else 0.0
            eff_mult[j] = df_arr[j] * scale_arr[j] * qty_arr[j]

        for s in range(n_scen):
            for b_i in range(n_eval):
                j = ub_ptr[b_i] if use_dedup else b_i
                call_flag = (is_call_arr[j] != 0)
                px = _bachelier_price_only_c(
                    base_F[j] + rate_shift_mat[s, r_idx_ptr[j] if has_r_idx else j],
                    K_arr[j], T_arr[j], sqrt_T_arr[j],
                    vol_mat[s, v_idx_ptr[j] if has_v_idx else j], call_flag,
                )
                if use_dedup:
                    uniq_px[b_i] = px
                else:
                    out_v[s, col_idx_ptr[j] if use_col_idx else j] = px * eff_mult[j]
            if use_dedup:
                _scatter_dedup_row_c(out_v, s, n_inst, uniq_px, i2u_ptr, eff_mult, use_col_idx, col_idx_ptr)

    if n_inst > 256:
        free(sqrt_T_arr); free(eff_mult); free(uniq_px)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat


cpdef np.ndarray price_capfloor_scenarios_batch(
    const int[:] offsets,
    const int[:] is_call_arr,
    const double[:] base_F,
    const double[:] K_arr,
    const double[:] df_pay_arr,
    const double[:] t_fix_arr,
    const double[:] scale_arr,
    const double[:] base_vol_arr,
    const double[:] qty_arr,
    const double[:, :] rate_shift_mat,
    const double[:, :] vol_add_mat,
    const double[:] vol_rel_shift,
    bint is_bachelier=False,
    const int[:] r_col_idx=None,
    const int[:] v_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """
    Avalia e agrega cestas CSR de caplets/floorlets (Bachelier ou Black-76) diretamente por instrumento
    em Cython (`nogil`), sem expansões intermediárias `np.repeat` ou `np.add.reduceat`.
    """
    cdef Py_ssize_t n_scen = rate_shift_mat.shape[0]
    cdef Py_ssize_t n_inst = qty_arr.shape[0]
    cdef Py_ssize_t n_flows = K_arr.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL

    if use_ext_buf:
        col_idx_c = _validate_ext_buf_and_cols(out_mat_buf, col_indices, n_scen, n_inst, "price_capfloor_scenarios_batch")
        if use_col_idx and n_inst > 0:
            col_idx_ptr = &col_idx_c[0]
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef bint has_v_idx = v_col_idx is not None
    cdef const int[:] r_idx_c = _as_contig_i32(r_col_idx) if has_r_idx else None
    cdef const int[:] v_idx_c = _as_contig_i32(v_col_idx) if has_v_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL
    cdef const int *v_idx_ptr = &v_idx_c[0] if has_v_idx else NULL
    cdef const double[:] qty_c = _as_contig_f64(qty_arr)
    cdef const double *qty_ptr = &qty_c[0]

    cdef bint use_dedup
    cdef Py_ssize_t n_ub, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    use_dedup, n_ub, ub_c, i2u_c = _prepare_dedup_views(uniq_inst_indices, inst_to_uniq, n_inst)
    cdef const int *ub_ptr = &ub_c[0] if use_dedup else NULL
    cdef const int *i2u_ptr = &i2u_c[0] if use_dedup else NULL

    cdef double stack_sq[512]
    cdef double stack_sc[512]
    cdef double stack_upx[256]
    cdef double *sqrt_T_arr = &stack_sq[0] if n_flows <= 512 else <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    cdef double *eff_scale = &stack_sc[0] if n_flows <= 512 else <double *>malloc((n_flows if n_flows > 0 else 1) * sizeof(double))
    cdef double *uniq_pv = &stack_upx[0] if n_inst <= 256 else <double *>malloc((n_inst if n_inst > 0 else 1) * sizeof(double))
    if sqrt_T_arr == NULL or eff_scale == NULL or uniq_pv == NULL:
        if n_flows > 512:
            if sqrt_T_arr != NULL: free(sqrt_T_arr)
            if eff_scale != NULL: free(eff_scale)
        if n_inst > 256 and uniq_pv != NULL:
            free(uniq_pv)
        raise MemoryError("Falha ao alocar buffers em price_capfloor_scenarios_batch.")

    cdef Py_ssize_t s, p
    cdef int idx, start_i, end_i, r_col, v_col
    cdef bint call_flag
    cdef double t_i, r_sh, v_rel_mult, v_add, v_eff, f_eff, px, sum_pv
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for idx in range(n_flows):
            t_i = t_fix_arr[idx]
            sqrt_T_arr[idx] = sqrt(t_i) if t_i > 0.0 else 0.0
            eff_scale[idx] = scale_arr[idx] * df_pay_arr[idx]

        for s in range(n_scen):
            v_rel_mult = 1.0 + vol_rel_shift[s]
            for b_i in range(n_eval):
                p = ub_ptr[b_i] if use_dedup else b_i
                start_i = offsets[p]
                end_i = offsets[p + 1]
                r_col = r_idx_ptr[p] if has_r_idx else <int>p
                v_col = v_idx_ptr[p] if has_v_idx else <int>p
                r_sh = rate_shift_mat[s, r_col]
                v_add = vol_add_mat[s, v_col]
                sum_pv = 0.0
                if is_bachelier:
                    for idx in range(start_i, end_i):
                        v_eff = base_vol_arr[idx] * v_rel_mult + v_add
                        if v_eff < 1e-6:
                            v_eff = 1e-6
                        call_flag = (is_call_arr[idx] != 0)
                        px = _bachelier_price_only_c(
                            base_F[idx] + r_sh, K_arr[idx], t_fix_arr[idx], sqrt_T_arr[idx], v_eff, call_flag
                        )
                        sum_pv += px * eff_scale[idx]
                else:
                    for idx in range(start_i, end_i):
                        v_eff = base_vol_arr[idx] * v_rel_mult + v_add
                        if v_eff < 1e-6:
                            v_eff = 1e-6
                        f_eff = base_F[idx] + r_sh
                        if f_eff < 1e-8:
                            f_eff = 1e-8
                        call_flag = (is_call_arr[idx] != 0)
                        px = _black76_price_only_c(
                            f_eff, K_arr[idx], 1.0, t_fix_arr[idx], sqrt_T_arr[idx], v_eff, call_flag
                        )
                        sum_pv += px * eff_scale[idx]
                if use_dedup:
                    uniq_pv[b_i] = sum_pv
                else:
                    out_v[s, col_idx_ptr[p] if use_col_idx else p] = sum_pv * qty_ptr[p]

            if use_dedup:
                _scatter_dedup_row_c(out_v, s, n_inst, uniq_pv, i2u_ptr, qty_ptr, use_col_idx, col_idx_ptr)

    if n_flows > 512:
        free(sqrt_T_arr); free(eff_scale)
    if n_inst > 256:
        free(uniq_pv)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat


cpdef tuple strip_bachelier_caplet_vols_c(
    const double[:] mats_arr,
    const double[:] spreads_arr,
    const double[:, :] vols_mat,
    const double[:] t_end_arr,
    const double[:] fwd_arr,
    const double[:] scale_arr,
    const double[:] t_eff_arr,
    double tol=1e-11,
):
    """
    Executa stripping de caplets SOFR no modelo Normal (Bachelier) via Newton-Raphson
    analítico com salvaguarda por bisseção em Cython (`nogil`).
    """
    cdef Py_ssize_t n_mats = mats_arr.shape[0]
    cdef Py_ssize_t n_sp = spreads_arr.shape[0]
    cdef Py_ssize_t n_flows = t_end_arr.shape[0]

    cdef np.ndarray[np.float64_t, ndim=2] out_vols = np.empty((n_mats, n_sp), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] rep_t = np.empty(n_mats, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] rep_fwd = np.empty(n_mats, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] rep_teff = np.empty(n_mats, dtype=np.float64)

    cdef double[:, ::1] ov = out_vols
    cdef double[::1] rt = rep_t
    cdef double[::1] rf = rep_fwd
    cdef double[::1] rte = rep_teff

    cdef double stack_sqrt[512]
    cdef double * sqrt_te = &stack_sqrt[0] if n_flows <= 512 else <double *>malloc(n_flows * sizeof(double))
    cdef double stack_cum[256]
    cdef double * cum_pv = &stack_cum[0] if n_sp <= 256 else <double *>malloc(n_sp * sizeof(double))
    if sqrt_te == NULL or cum_pv == NULL:
        if n_flows > 512 and sqrt_te != NULL:
            free(sqrt_te)
        if n_sp > 256 and cum_pv != NULL:
            free(cum_pv)
        raise MemoryError("Falha ao alocar buffers temporários em strip_bachelier_caplet_vols_c.")

    cdef Py_ssize_t m_idx, s_idx, k, b_start = 0, b_end = 0
    cdef int err_m = -1, err_s = -1, it
    cdef double mat_t, sp, flat_v, cap_mkt, target_b, pv_s, vg_s, px, vg, fm_k, sc_k, sq_k
    cdef double lo_b, hi_b, flo, fhi, sig, diff, step, prev_lo, prev_hi, v_guess

    with nogil:
        for k in range(n_flows):
            sqrt_te[k] = sqrt(t_eff_arr[k]) if t_eff_arr[k] > 0.0 else 0.0
        for s_idx in range(n_sp):
            cum_pv[s_idx] = 0.0

        for m_idx in range(n_mats):
            mat_t = mats_arr[m_idx]
            b_start = b_end
            while b_end < n_flows and t_end_arr[b_end] <= mat_t + 1e-9:
                b_end += 1
            if b_end <= b_start:
                err_m = <int>m_idx
                err_s = -2
                break
            rt[m_idx] = t_end_arr[b_end - 1]
            rf[m_idx] = fwd_arr[b_end - 1]
            rte[m_idx] = t_eff_arr[b_end - 1]

            for s_idx in range(n_sp):
                sp = spreads_arr[s_idx]
                flat_v = vols_mat[m_idx, s_idx]
                cap_mkt = 0.0
                for k in range(b_end):
                    cap_mkt += _bachelier_price_only_c(
                        fwd_arr[k], fwd_arr[k] + sp, t_eff_arr[k], sqrt_te[k], flat_v, True
                    ) * scale_arr[k]
                target_b = cap_mkt - cum_pv[s_idx]
                if target_b <= 0.0:
                    err_m = <int>m_idx
                    err_s = <int>s_idx
                    break

                pv_s = 0.0
                for k in range(b_start, b_end):
                    pv_s += _bachelier_price_only_c(
                        fwd_arr[k], fwd_arr[k] + sp, t_eff_arr[k], sqrt_te[k], 1e-6, True
                    ) * scale_arr[k]
                if pv_s >= target_b:
                    err_m = <int>m_idx
                    err_s = <int>s_idx
                    break

                v_guess = fmax(2e-5, flat_v)
                lo_b = fmax(1e-6, 0.25 * v_guess)
                hi_b = fmin(0.50, fmax(v_guess * 2.5, v_guess + 0.02))
                flo = 0.0
                fhi = 0.0
                for k in range(b_start, b_end):
                    sc_k = scale_arr[k]
                    flo += _bachelier_price_only_c(fwd_arr[k], fwd_arr[k] + sp, t_eff_arr[k], sqrt_te[k], lo_b, True) * sc_k
                    fhi += _bachelier_price_only_c(fwd_arr[k], fwd_arr[k] + sp, t_eff_arr[k], sqrt_te[k], hi_b, True) * sc_k
                flo -= target_b
                fhi -= target_b
                if flo * fhi > 0.0:
                    lo_b = 1e-6
                    hi_b = 0.50
                    flo = pv_s - target_b
                    fhi = 0.0
                    for k in range(b_start, b_end):
                        fhi += _bachelier_price_only_c(fwd_arr[k], fwd_arr[k] + sp, t_eff_arr[k], sqrt_te[k], hi_b, True) * scale_arr[k]
                    fhi -= target_b

                sig = v_guess if (lo_b < v_guess and v_guess < hi_b) else 0.5 * (lo_b + hi_b)
                for it in range(60):
                    pv_s = 0.0
                    vg_s = 0.0
                    for k in range(b_start, b_end):
                        sc_k = scale_arr[k]
                        fm_k = -sp
                        sq_k = sqrt_te[k]
                        if t_eff_arr[k] <= 0.0 or sig <= 0.0:
                            px = fmax(-sp, 0.0)
                            vg = 0.0
                        else:
                            _bachelier_price_vega_precomp_c(fm_k, 1.0, sq_k, sig, True, True, &px, &vg)
                        pv_s += px * sc_k
                        vg_s += vg * sc_k
                    diff = pv_s - target_b
                    if diff < 0.0 and sig > lo_b:
                        lo_b = sig
                        flo = diff
                    elif diff > 0.0 and sig < hi_b:
                        hi_b = sig
                        fhi = diff
                    if (hi_b - lo_b) <= tol or fabs(diff) <= 1e-13 * fmax(1e-12, target_b):
                        break
                    if vg_s > 1e-18:
                        step = diff / vg_s
                        sig = sig - step
                        if fabs(step) <= 0.5 * tol:
                            break
                        if sig <= lo_b or sig >= hi_b:
                            sig = 0.5 * (lo_b + hi_b)
                    else:
                        sig = 0.5 * (lo_b + hi_b)

                ov[m_idx, s_idx] = sig
                cum_pv[s_idx] += target_b
            if err_m >= 0:
                break

    if n_flows > 512:
        free(sqrt_te)
    if n_sp > 256:
        free(cum_pv)
    return (out_vols, rep_t, rep_fwd, rep_teff, err_m, err_s)


cpdef np.ndarray svi_residuals_c(
    double a,
    double b,
    double rho,
    double m,
    double sig,
    const double[:] k_np,
    const double[:] k_chk,
    const double[:] w_target,
    const double[:] wt,
    double w_mean,
    bint is_lognormal,
):
    """Calcula resíduos ponderados SVI + penalidades Lee e borboleta em Cython."""
    cdef Py_ssize_t n_obs = k_np.shape[0]
    cdef Py_ssize_t n_chk = k_chk.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out = np.empty(n_obs + 3, dtype=np.float64)
    cdef double[::1] ov = out
    cdef Py_ssize_t i
    cdef double w_pred, min_w, pen_w, dk, sq, w_g, wp, wpp, t1, t2, g_k, neg_g, bfly_sq

    with nogil:
        for i in range(n_obs):
            w_pred = svi_total_variance(k_np[i], a, b, rho, m, sig)
            ov[i] = wt[i] * (w_pred - w_target[i]) / w_mean
        min_w = a + b * sig * sqrt(fmax(1e-8, 1.0 - rho * rho))
        pen_w = fmax(0.0, 1e-16 - min_w) / w_mean * 100.0
        ov[n_obs] = pen_w
        if is_lognormal:
            ov[n_obs + 1] = fmax(0.0, b * (1.0 + fabs(rho)) - (2.0 - 1e-6)) * 50.0
            bfly_sq = 0.0
            for i in range(n_chk):
                dk = k_chk[i] - m
                sq = sqrt(dk * dk + sig * sig)
                w_g = fmax(1e-16, a + b * (rho * dk + sq))
                wp = b * (rho + dk / sq)
                wpp = (b * sig * sig) / (sq * sq * sq)
                t1 = 1.0 - (k_chk[i] * wp) / (2.0 * w_g)
                t2 = 0.25 * (wp * wp) * (1.0 / w_g + 0.25)
                g_k = t1 * t1 - t2 + 0.5 * wpp
                if g_k < 0.0:
                    neg_g = -g_k
                    bfly_sq += neg_g * neg_g
            ov[n_obs + 2] = sqrt(bfly_sq) * 25.0
        else:
            ov[n_obs + 1] = 0.0
            ov[n_obs + 2] = 0.0
    return out


cdef inline double _sabr_eval_point_c(
    double F,
    double K,
    double T,
    double alpha,
    double beta,
    double rho,
    double nu,
    double shift,
    bint is_normal,
) noexcept nogil:
    if is_normal:
        return sabr_normal_implied_vol(F + shift, K + shift, T, alpha, beta, rho, nu)
    return sabr_implied_vol(F + shift, K + shift, T, alpha, beta, rho, nu)


cdef void _solve_small_spd(int n, double A[3][3], double b[3], double x[3]) noexcept nogil:
    cdef int i, j, k, piv
    cdef double M[3][4]
    cdef double max_v, tmp, fac
    for i in range(n):
        for j in range(n):
            M[i][j] = A[i][j]
        M[i][n] = b[i]
    for k in range(n):
        piv = k
        max_v = fabs(M[k][k])
        for i in range(k + 1, n):
            if fabs(M[i][k]) > max_v:
                max_v = fabs(M[i][k])
                piv = i
        if piv != k:
            for j in range(k, n + 1):
                tmp = M[k][j]
                M[k][j] = M[piv][j]
                M[piv][j] = tmp
        if fabs(M[k][k]) < 1e-24:
            x[k] = 0.0
            continue
        for i in range(k + 1, n):
            fac = M[i][k] / M[k][k]
            for j in range(k, n + 1):
                M[i][j] -= fac * M[k][j]
    for i in range(n - 1, -1, -1):
        if fabs(M[i][i]) < 1e-24:
            x[i] = 0.0
        else:
            tmp = M[i][n]
            for j in range(i + 1, n):
                tmp -= M[i][j] * x[j]
            x[i] = tmp / M[i][i]


cpdef tuple sabr_shifted_fit_c(
    double F,
    const double[:] K_arr,
    const double[:] vols,
    const double[:] weights,
    double T,
    double beta,
    double shift,
    bint is_normal,
    bint anchor_atm,
    double atm_target,
    double init_alpha,
    double init_rho,
    double init_nu,
    double lb_alpha,
    double ub_alpha,
    int max_iter=80,
):
    """Calibra Shifted-SABR / SABR via Levenberg-Marquardt amortecido em Cython (`nogil`)."""
    cdef Py_ssize_t n_obs = K_arr.shape[0]
    cdef int n_p = 2 if anchor_atm else 3
    cdef double p[3]
    cdef double lb[3]
    cdef double ub[3]
    cdef double p_try[3]
    cdef double JtJ[3][3]
    cdef double Jtr[3]
    cdef double step[3]
    cdef double diag_base[3]
    cdef double inv_vscale = 1.0, med_v = 1.0
    cdef Py_ssize_t i
    cdef int j, k, it, tri
    cdef double eps_j, p_orig, p_hi, p_lo, r_hi, r_lo, j_ij, cost, cost_new, lam_lm = 1e-3, max_step, grad_inf
    cdef double cur_al, cur_rh, cur_nu, pred, diff, v_s = 1.0

    # Escala estável pelo valor mediano/médio
    v_s = 0.0
    for i in range(n_obs):
        v_s += fabs(vols[i])
    v_s = fmax(1e-8, v_s / fmax(1, n_obs))
    inv_vscale = 1.0 / v_s

    if anchor_atm:
        lb[0] = -0.999; ub[0] = 0.999
        lb[1] = 1e-4;   ub[1] = 10.0
        p[0] = fmin(0.998, fmax(-0.998, init_rho))
        p[1] = fmin(9.99, fmax(1e-4, init_nu))
    else:
        lb[0] = lb_alpha; ub[0] = ub_alpha
        lb[1] = -0.999;   ub[1] = 0.999
        lb[2] = 1e-4;     ub[2] = 10.0
        p[0] = fmin(ub_alpha * 0.999, fmax(lb_alpha * 1.001, init_alpha))
        p[1] = fmin(0.998, fmax(-0.998, init_rho))
        p[2] = fmin(9.99, fmax(1e-4, init_nu))

    cdef double stack_r[256]
    cdef double stack_J[768]
    cdef double * r_buf = &stack_r[0] if n_obs <= 256 else <double *>malloc(n_obs * sizeof(double))
    cdef double * J_buf = &stack_J[0] if n_obs <= 256 else <double *>malloc((3 * n_obs) * sizeof(double))
    if r_buf == NULL or J_buf == NULL:
        if n_obs > 256 and r_buf != NULL: free(r_buf)
        if n_obs > 256 and J_buf != NULL: free(J_buf)
        return (init_alpha, init_rho, init_nu, 1e30, False)

    cdef bint converged = False
    with nogil:
        cost = 0.0
        if anchor_atm:
            cur_rh = p[0]; cur_nu = p[1]
            cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, cur_rh, cur_nu, shift, is_normal)
        else:
            cur_al = p[0]; cur_rh = p[1]; cur_nu = p[2]
        for i in range(n_obs):
            pred = _sabr_eval_point_c(F, K_arr[i], T, cur_al, beta, cur_rh, cur_nu, shift, is_normal)
            diff = weights[i] * (pred - vols[i]) * inv_vscale
            r_buf[i] = diff
            cost += 0.5 * diff * diff

        for it in range(max_iter):
            if cost < 1e-22:
                converged = True
                break
            for j in range(n_p):
                p_orig = p[j]
                eps_j = 1e-6 * fmax(1.0, fabs(p_orig))
                p_hi = fmin(ub[j], p_orig + eps_j)
                p_lo = fmax(lb[j], p_orig - eps_j)
                if p_hi - p_lo < 1e-12:
                    for i in range(n_obs):
                        J_buf[i * 3 + j] = 0.0
                    continue
                p[j] = p_hi
                if anchor_atm:
                    cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, p[0], p[1], shift, is_normal)
                    cur_rh = p[0]; cur_nu = p[1]
                else:
                    cur_al = p[0]; cur_rh = p[1]; cur_nu = p[2]
                for i in range(n_obs):
                    J_buf[i * 3 + j] = _sabr_eval_point_c(F, K_arr[i], T, cur_al, beta, cur_rh, cur_nu, shift, is_normal)
                p[j] = p_lo
                if anchor_atm:
                    cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, p[0], p[1], shift, is_normal)
                    cur_rh = p[0]; cur_nu = p[1]
                else:
                    cur_al = p[0]; cur_rh = p[1]; cur_nu = p[2]
                for i in range(n_obs):
                    r_lo = _sabr_eval_point_c(F, K_arr[i], T, cur_al, beta, cur_rh, cur_nu, shift, is_normal)
                    J_buf[i * 3 + j] = weights[i] * ((J_buf[i * 3 + j] - r_lo) / (p_hi - p_lo)) * inv_vscale
                p[j] = p_orig

            for j in range(n_p):
                Jtr[j] = 0.0
                for k in range(n_p):
                    JtJ[j][k] = 0.0
            for i in range(n_obs):
                for j in range(n_p):
                    j_ij = J_buf[i * 3 + j]
                    Jtr[j] -= j_ij * r_buf[i]
                    for k in range(j, n_p):
                        JtJ[j][k] += j_ij * J_buf[i * 3 + k]
            for j in range(n_p):
                for k in range(j):
                    JtJ[j][k] = JtJ[k][j]
            grad_inf = 0.0
            for j in range(n_p):
                if fabs(Jtr[j]) > grad_inf:
                    grad_inf = fabs(Jtr[j])
            if grad_inf < 1e-10:
                converged = True
                break

            for j in range(n_p):
                diag_base[j] = JtJ[j][j]
            for tri in range(12):
                for j in range(n_p):
                    JtJ[j][j] = diag_base[j] + lam_lm * fmax(1e-6, diag_base[j])
                _solve_small_spd(n_p, JtJ, Jtr, step)
                for j in range(n_p):
                    JtJ[j][j] = diag_base[j]

                max_step = 0.0
                for j in range(n_p):
                    p_try[j] = fmin(ub[j], fmax(lb[j], p[j] + step[j]))
                    if fabs(p_try[j] - p[j]) > max_step:
                        max_step = fabs(p_try[j] - p[j])

                if anchor_atm:
                    cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, p_try[0], p_try[1], shift, is_normal)
                    cur_rh = p_try[0]; cur_nu = p_try[1]
                else:
                    cur_al = p_try[0]; cur_rh = p_try[1]; cur_nu = p_try[2]
                cost_new = 0.0
                for i in range(n_obs):
                    pred = _sabr_eval_point_c(F, K_arr[i], T, cur_al, beta, cur_rh, cur_nu, shift, is_normal)
                    diff = weights[i] * (pred - vols[i]) * inv_vscale
                    cost_new += 0.5 * diff * diff
                if cost_new < cost:
                    for j in range(n_p):
                        p[j] = p_try[j]
                    if anchor_atm:
                        cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, p[0], p[1], shift, is_normal)
                        cur_rh = p[0]; cur_nu = p[1]
                    else:
                        cur_al = p[0]; cur_rh = p[1]; cur_nu = p[2]
                    for i in range(n_obs):
                        pred = _sabr_eval_point_c(F, K_arr[i], T, cur_al, beta, cur_rh, cur_nu, shift, is_normal)
                        r_buf[i] = weights[i] * (pred - vols[i]) * inv_vscale
                    if fabs(cost - cost_new) <= 1e-15 * fmax(1.0, cost) or max_step < 1e-11:
                        cost = cost_new
                        converged = True
                    else:
                        cost = cost_new
                        lam_lm = fmax(1e-7, lam_lm * 0.3)
                    break
                lam_lm = fmin(1e9, lam_lm * 5.0)
                if max_step < 1e-12:
                    converged = True
                    break
            if converged:
                break

        if anchor_atm:
            cur_rh = p[0]; cur_nu = p[1]
            cur_al = sabr_shifted_alpha_from_atm_vol(F, T, atm_target, beta, cur_rh, cur_nu, shift, is_normal)
        else:
            cur_al = p[0]; cur_rh = p[1]; cur_nu = p[2]

    if n_obs > 256:
        free(r_buf); free(J_buf)
    return (cur_al, cur_rh, cur_nu, cost, converged)

