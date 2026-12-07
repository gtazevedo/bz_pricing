# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport pow, trunc, round, exp, log, fabs, fmax
from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as np

from bz_pricing.core._batch_utils cimport (
    _as_contig_f64,
    _as_contig_i32,
    _prepare_dedup_views,
    _scatter_dedup_row_sum_c,
    _validate_ext_buf_and_cols,
)
from bz_pricing.core.conventions cimport EXPONENTIAL_B3, CONTINUOUS, SIMPLE_LINEAR
from bz_pricing.core.discount cimport (
    compounding_factor_inline_c,
    convexity_weight_inline_c,
    modified_duration_weight_inline_c,
)

cdef double LN_EPS_1E15 = -34.538776394910684


cdef inline double _min_d(double a, double b) noexcept nogil:
    return a if a < b else b


cpdef tuple compute_credit_cashflows(
    const int[:] du_desc,
    const double[:] yf_period,
    const double[:] perc,
    const int[:] event_code,
    const double[:] r_desc_arr,
    const double[:] r_di_arr,
    double vna,
    double fator_acruado_di,
    double coupon_rate,
    double multiplicador_di,
    double value_scale,
    bint is_cricra,
    bint is_di,
    bint is_pct_di,
    bint amortizacao_sobre_vne,
):
    """
    Núcleo Cython para projeção de fluxos, desconto T-14 e métricas de risco
    de Debêntures, CRI, CRA, FIDC e Letras Financeiras conforme normas ANBIMA/SND.

    event_code: 0 = Juros, 1 = Amortização, 2 = Vencimento.
    Retorna (taxa_cupom_arr, fluxo_arr, taxa_desc_arr, df_arr, pv_arr, metrics_tuple).
    """
    cdef Py_ssize_t n = du_desc.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_taxa_cupom = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_fluxo = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_taxa_desc = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_df = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_pv = np.zeros(n, dtype=np.float64)

    cdef Py_ssize_t i
    cdef int du, du_p, prev_du_di = 0, ev
    cdef double r_desc, r_di, f_di_acum, di_d, df_val, taxa_desc_eff
    cdef double prev_f_di = 1.0, saldo_vna = vna
    cdef double f_pct_acum, f_cupom, f_cupom_raw, r_cupom
    cdef double f_di_p, f_spr_rem, f_spr_p
    cdef double valor_fluxo, pv_val, base_amort, p_val
    cdef double total_pv = 0.0, sum_du_pv = 0.0, sum_t_pv = 0.0
    cdef double sum_dmod_pv = 0.0, sum_conv_pv = 0.0, t_ano
    cdef bint has_prev_di = False, has_prev_desc = False, has_prev_cup = False
    cdef double prev_r_di = 0.0, ln_r_di = 0.0, di_d_cached = 0.0
    cdef double prev_r_desc = 0.0, ln_r_desc = 0.0
    cdef double prev_r_cup = 0.0, ln_r_cup = 0.0
    cdef double inv_252 = 1.0 / 252.0

    cdef double ln_pct_des = 0.0, ln_pct_cup = 0.0, prev_r_pct_des = -1e300, prev_mul_cup = -1e300
    cdef bint has_prev_pct_des = False, has_prev_pct_cup = False
    cdef double inv_1pr

    with nogil:
        for i in range(n):
            du = du_desc[i]
            ev = event_code[i]
            p_val = perc[i]
            r_desc = r_desc_arr[i]

            if is_di:
                r_di = r_di_arr[i]
                if (not has_prev_di) or r_di != prev_r_di:
                    prev_r_di = r_di
                    ln_r_di = log(1.0 + r_di) if (1.0 + r_di) > 1e-12 else log(1e-12)
                    di_d_cached = exp(inv_252 * ln_r_di) - 1.0
                    has_prev_di = True
                    has_prev_pct_des = False
                    has_prev_pct_cup = False
                f_di_acum = exp((du * inv_252) * ln_r_di)
                di_d = di_d_cached
                if is_pct_di:
                    if (not has_prev_pct_des) or r_desc != prev_r_pct_des:
                        prev_r_pct_des = r_desc
                        ln_pct_des = log(fmax(1e-12, 1.0 + di_d * r_desc))
                        has_prev_pct_des = True
                    df_val = trunc(exp(du * ln_pct_des) * 1e14) / 1e14
                else:
                    if (not has_prev_desc) or r_desc != prev_r_desc:
                        prev_r_desc = r_desc
                        ln_r_desc = log(1.0 + r_desc) if (1.0 + r_desc) > 1e-12 else log(1e-12)
                        has_prev_desc = True
                    df_val = trunc((f_di_acum * exp((du * inv_252) * ln_r_desc)) * 1e14) / 1e14
                if du > 0:
                    taxa_desc_eff = exp((252.0 / du) * log(df_val if df_val > 1e-12 else 1e-12)) - 1.0
                else:
                    taxa_desc_eff = 0.0
            else:
                df_val = compounding_factor_inline_c(r_desc, du * inv_252, EXPONENTIAL_B3, 1, 14)
                taxa_desc_eff = r_desc

            if ev == 0:
                if is_di:
                    if is_pct_di:
                        if (not has_prev_pct_cup) or multiplicador_di != prev_mul_cup:
                            prev_mul_cup = multiplicador_di
                            ln_pct_cup = log(fmax(1e-12, 1.0 + di_d * multiplicador_di))
                            has_prev_pct_cup = True
                        f_pct_acum = exp(du * ln_pct_cup)
                        if prev_du_di == 0:
                            f_cupom = (fator_acruado_di * f_pct_acum) - 1.0
                        else:
                            f_cupom = (f_pct_acum / prev_f_di) - 1.0
                        r_cupom = multiplicador_di
                        prev_du_di = du
                        prev_f_di = f_pct_acum
                    else:
                        r_cupom = (p_val / 100.0) if p_val > 0.0 else coupon_rate
                        if (not has_prev_cup) or r_cupom != prev_r_cup:
                            prev_r_cup = r_cupom
                            ln_r_cup = log(1.0 + r_cupom) if (1.0 + r_cupom) > 1e-12 else log(1e-12)
                            has_prev_cup = True
                        if prev_du_di == 0:
                            f_spr_rem = exp((du * inv_252) * ln_r_cup)
                            f_cupom = (fator_acruado_di * f_di_acum * f_spr_rem) - 1.0
                        else:
                            du_p = du - prev_du_di
                            f_di_p = f_di_acum / prev_f_di
                            f_spr_p = exp((du_p * inv_252) * ln_r_cup)
                            f_cupom = (f_di_p * f_spr_p) - 1.0
                        prev_du_di = du
                        prev_f_di = f_di_acum
                else:
                    r_cupom = (p_val / 100.0) if p_val > 0.0 else coupon_rate
                    if (not has_prev_cup) or r_cupom != prev_r_cup:
                        prev_r_cup = r_cupom
                        ln_r_cup = log(1.0 + r_cupom) if (1.0 + r_cupom) > 1e-12 else log(1e-12)
                        has_prev_cup = True
                    f_cupom_raw = exp(yf_period[i] * ln_r_cup) - 1.0
                    if is_cricra:
                        f_cupom = round(f_cupom_raw * 1e9) / 1e9
                    else:
                        f_cupom = trunc(f_cupom_raw * 1e9) / 1e9

                valor_fluxo = trunc((saldo_vna * f_cupom) * value_scale) / value_scale
            else:
                r_cupom = 0.0
                if ev == 2 or p_val <= 0.0 or ((not amortizacao_sobre_vne) and p_val >= 100.0):
                    valor_fluxo = trunc(saldo_vna * value_scale) / value_scale
                    saldo_vna = 0.0
                else:
                    base_amort = vna if amortizacao_sobre_vne else saldo_vna
                    valor_fluxo = _min_d(saldo_vna, trunc((base_amort * (p_val / 100.0)) * value_scale) / value_scale)
                    saldo_vna -= valor_fluxo

            pv_val = valor_fluxo / df_val

            out_taxa_cupom[i] = r_cupom
            out_fluxo[i] = valor_fluxo
            out_taxa_desc[i] = taxa_desc_eff
            out_df[i] = df_val
            out_pv[i] = pv_val

            total_pv += pv_val
            t_ano = du * inv_252
            sum_du_pv += du * pv_val
            sum_t_pv += t_ano * pv_val
            inv_1pr = 1.0 / (1.0 + taxa_desc_eff)
            sum_dmod_pv += (t_ano * inv_1pr) * pv_val
            sum_conv_pv += (t_ano * (t_ano + 1.0) * inv_1pr * inv_1pr) * pv_val

    cdef double pu = vna if n == 0 else (trunc(total_pv * value_scale) / value_scale)
    cdef double dur_du = 0.0
    cdef double dur_anos = 0.0
    cdef double d_mod = 0.0
    cdef double dv01 = 0.0
    cdef double conv = 0.0

    if total_pv > 0.0:
        dur_du = trunc((sum_du_pv / total_pv) * 100.0) / 100.0
        dur_anos = sum_t_pv / total_pv
        d_mod = sum_dmod_pv / total_pv
        dv01 = pu * d_mod * 0.0001
        conv = sum_conv_pv / total_pv

    return (
        out_taxa_cupom,
        out_fluxo,
        out_taxa_desc,
        out_df,
        out_pv,
        (pu, dur_du, dur_anos, d_mod, dv01, conv),
    )


cpdef double evaluate_gross_up_pv(
    const int[:] du_arr,
    const double[:] flows_arr,
    double rate,
    double day_count_basis=252.0,
    int compounding=EXPONENTIAL_B3,
    int freq=1,
) noexcept nogil:
    """Avalia o valor presente de um fluxo ajustado com gross-up de IR em C puro."""
    cdef Py_ssize_t n = du_arr.shape[0]
    cdef Py_ssize_t i
    cdef double pv = 0.0
    cdef double comp_f, tau
    cdef double inv_basis = 1.0 / day_count_basis
    cdef double eff_k = <double>(freq if freq > 0 else 1)
    cdef double base_v = (1.0 + rate) if compounding == EXPONENTIAL_B3 else (1.0 + rate / eff_k)
    cdef double ln_base = log(base_v if base_v > 1e-12 else 1e-12) if (compounding != CONTINUOUS and compounding != SIMPLE_LINEAR) else 0.0
    for i in range(n):
        tau = du_arr[i] * inv_basis
        if tau <= 0.0:
            comp_f = 1.0
        elif compounding == EXPONENTIAL_B3:
            comp_f = exp(tau * ln_base)
        elif compounding == SIMPLE_LINEAR:
            comp_f = 1.0 + rate * tau
        elif compounding == CONTINUOUS:
            comp_f = exp(rate * tau)
        else:
            comp_f = exp((eff_k * tau) * ln_base)
        pv += flows_arr[i] / comp_f
    return pv


cpdef double survival_probability_piecewise(
    double t,
    const double[:] t_nodes,
    const double[:] lambda_nodes,
) noexcept nogil:
    """
    Probabilidade de sobrevivência Q(t) = exp(-integral_0^t lambda(u) du)
    sob intensidade de default constante por partes (piecewise-constant hazard rate).
    """
    if t <= 0.0:
        return 1.0
    cdef Py_ssize_t n = t_nodes.shape[0]
    if n == 0:
        return 1.0

    cdef double integral = 0.0
    cdef double t_prev = 0.0
    cdef double dt, lam
    cdef Py_ssize_t i

    for i in range(n):
        lam = lambda_nodes[i]
        if lam < 0.0:
            lam = 0.0
        if t <= t_nodes[i]:
            integral += lam * (t - t_prev)
            return exp(-integral)
        dt = t_nodes[i] - t_prev
        if dt > 0.0:
            integral += lam * dt
        t_prev = t_nodes[i]

    lam = lambda_nodes[n - 1]
    if lam < 0.0:
        lam = 0.0
    integral += lam * (t - t_prev)
    return exp(-integral)


cpdef tuple risky_bond_pv(
    const double[:] cf_vals,
    const double[:] df_rf,
    const double[:] q_cf,
    double recovery_rate=0.40,
    double principal=1000.0,
    const double[:] outstanding_notionals=None,
):
    """
    Calcula o Valor Presente com risco de crédito (Duffie-Singleton / Jarrow-Turnbull):
      PV_risky = sum(CF_i * DF_i * Q_i) + R * sum(Notional_i * 0.5*(DF_{i-1} + DF_i) * (Q_{i-1} - Q_i))
    Retorna (pv_risky, pv_risk_free, cva).
    """
    cdef Py_ssize_t n = cf_vals.shape[0]
    cdef Py_ssize_t i
    cdef double pv_rf = 0.0
    cdef double pv_surv = 0.0
    cdef double pv_rec = 0.0
    cdef double q_prev = 1.0
    cdef double df_prev = 1.0
    cdef double q_curr, df_curr, df_mid, d_prob, rec_base
    cdef bint has_notionals = (outstanding_notionals is not None)

    with nogil:
        for i in range(n):
            q_curr = q_cf[i]
            df_curr = df_rf[i]
            pv_rf += cf_vals[i] * df_curr
            pv_surv += cf_vals[i] * df_curr * q_curr
            d_prob = q_prev - q_curr
            if d_prob > 0.0:
                rec_base = outstanding_notionals[i] if has_notionals else principal
                df_mid = 0.5 * (df_prev + df_curr)
                pv_rec += recovery_rate * rec_base * df_mid * d_prob
            q_prev = q_curr
            df_prev = df_curr

    cdef double pv_r = pv_surv + pv_rec
    return (pv_r, pv_rf, pv_rf - pv_r)


cpdef tuple compute_custom_credit_flows(
    const int[:] du_arr,
    const double[:] fluxo_arr,
    const double[:] r_desc_arr,
    double value_scale,
    double day_count_basis=252.0,
    int compounding=EXPONENTIAL_B3,
    int freq=1,
    int df_trunc_decimals=14,
):
    """Calcula fatores de desconto, valor presente e métricas de risco para fluxos customizados."""
    cdef Py_ssize_t n = du_arr.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_df = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_pv = np.zeros(n, dtype=np.float64)

    cdef Py_ssize_t i
    cdef int du
    cdef double r_desc, fl, df_val, pv_val, t_ano
    cdef double total_pv = 0.0, sum_du_pv = 0.0, sum_t_pv = 0.0
    cdef double sum_dmod_pv = 0.0, sum_conv_pv = 0.0

    with nogil:
        for i in range(n):
            du = du_arr[i]
            fl = fluxo_arr[i]
            r_desc = r_desc_arr[i]
            t_ano = du / day_count_basis
            df_val = compounding_factor_inline_c(r_desc, t_ano, compounding, freq, df_trunc_decimals) if du > 0 else 1.0
            pv_val = fl / df_val
            out_df[i] = df_val
            out_pv[i] = pv_val

            total_pv += pv_val
            sum_du_pv += du * pv_val
            sum_t_pv += t_ano * pv_val
            sum_dmod_pv += modified_duration_weight_inline_c(t_ano, r_desc, compounding, freq) * pv_val
            sum_conv_pv += convexity_weight_inline_c(t_ano, r_desc, compounding, freq) * pv_val

    cdef double pu = 0.0 if n == 0 else (trunc(total_pv * value_scale) / value_scale)
    cdef double dur_du = 0.0, dur_anos = 0.0, d_mod = 0.0, dv01 = 0.0, conv = 0.0
    if total_pv > 0.0:
        dur_du = trunc((sum_du_pv / total_pv) * 100.0) / 100.0
        dur_anos = sum_t_pv / total_pv
        d_mod = sum_dmod_pv / total_pv
        dv01 = pu * d_mod * 0.0001
        conv = sum_conv_pv / total_pv

    return (out_df, out_pv, (pu, dur_du, dur_anos, d_mod, dv01, conv))


cdef inline void _fill_ln_df_c(const double* df_vals, double* ln_df_vals, Py_ssize_t n) noexcept nogil:
    """Pré-computa log(max(1e-15, DF)) dos nós da curva de desconto."""
    cdef Py_ssize_t i
    for i in range(n):
        ln_df_vals[i] = log(fmax(1e-15, df_vals[i]))


cdef inline double _interp_ln_df_c(
    double t,
    const double* t_grid,
    const double* ln_df_grid,
    int n_grid,
) noexcept nogil:
    """Interpola log(DF(t)) linearmente (equivalente exato a taxas contínuas a termo constantes)."""
    if t <= 0.0 or n_grid <= 0:
        return 0.0
    if n_grid == 1 or t <= t_grid[0]:
        if t_grid[0] <= 1e-12:
            return ln_df_grid[0]
        return ln_df_grid[0] * (t / t_grid[0])

    cdef double t0, t1, dt, l0, l1
    if t >= t_grid[n_grid - 1]:
        t0 = t_grid[n_grid - 2]
        t1 = t_grid[n_grid - 1]
        dt = t1 - t0
        if dt <= 1e-12:
            return ln_df_grid[n_grid - 1]
        l0 = ln_df_grid[n_grid - 2]
        l1 = ln_df_grid[n_grid - 1]
        return l1 + ((l1 - l0) / dt) * (t - t1)

    cdef int lo = 0
    cdef int hi = n_grid - 2
    cdef int mid
    while lo <= hi:
        mid = (lo + hi) >> 1
        if t < t_grid[mid]:
            hi = mid - 1
        elif t > t_grid[mid + 1]:
            lo = mid + 1
        else:
            t0 = t_grid[mid]
            t1 = t_grid[mid + 1]
            dt = t1 - t0
            if dt <= 1e-12:
                return ln_df_grid[mid]
            l0 = ln_df_grid[mid]
            l1 = ln_df_grid[mid + 1]
            return l0 + (l1 - l0) * ((t - t0) / dt)
    return ln_df_grid[n_grid - 1]



cdef inline double _ln_survival_pw_c(
    double t,
    const double* hz_t,
    const double* hz_lam,
    int n_hz,
) noexcept nogil:
    """Log-probabilidade de sobrevivência ln Q(t) sob intensidade de default constante por partes."""
    if t <= 0.0 or n_hz <= 0:
        return 0.0
    if n_hz == 1:
        return -(hz_lam[0] * t if hz_lam[0] > 0.0 else 0.0)
    cdef double integral = 0.0
    cdef double t_prev = 0.0
    cdef double dt, lam
    cdef int i
    for i in range(n_hz):
        lam = hz_lam[i] if hz_lam[i] > 0.0 else 0.0
        if t <= hz_t[i]:
            integral += lam * (t - t_prev)
            return -integral
        dt = hz_t[i] - t_prev
        if dt > 0.0:
            integral += lam * dt
        t_prev = hz_t[i]
    lam = hz_lam[n_hz - 1] if hz_lam[n_hz - 1] > 0.0 else 0.0
    integral += lam * (t - t_prev)
    return -integral


cdef inline void _isda_segment_integrals_log(
    double t0,
    double t1,
    double t_start_period,
    double period_len,
    double l_df0_s,
    double l_df1_s,
    double l_q0_s,
    double l_q1_s,
    double dq0,
    double dq1,
    double dt_bias,
    double* out_prot,
    double* out_acc,
) noexcept nogil:
    """
    Integração exata ISDA em sub-intervalo [t0, t1] operando diretamente em log(DF) e log(Q)
    sem chamadas redundantes de log() e exp() nos vértices intermediários.
    """
    cdef double dt = t1 - t0
    if dt <= 1e-14:
        out_prot[0] = 0.0
        out_acc[0] = 0.0
        return

    cdef double inv_dt = 1.0 / dt
    cdef double f = -(l_df1_s - l_df0_s) * inv_dt
    cdef double lam = fmax(0.0, -(l_q1_s - l_q0_s) * inv_dt)
    cdef double k = f + lam
    cdef double kdt = k * dt
    cdef double i0, i1_local, inv_k

    if fabs(kdt) > 1e-4:
        inv_k = 1.0 / k
        i0 = lam * inv_k * (dq0 - dq1)
        i1_local = lam * inv_k * ((dq0 - dq1) * inv_k - dt * dq1)
    else:
        # Série de Taylor para evitar cancelamento catastrófico quando f + lambda -> 0
        i0 = lam * dq0 * dt * (1.0 - 0.5 * kdt + (kdt * kdt) / 6.0 - (kdt * kdt * kdt) / 24.0)
        i1_local = lam * dq0 * dt * dt * (0.5 - kdt / 3.0 + (kdt * kdt) / 8.0 - (kdt * kdt * kdt) / 30.0)

    out_prot[0] = i0
    if period_len > 1e-12:
        out_acc[0] = ((t0 - t_start_period + dt_bias) * i0 + i1_local) / period_len
    else:
        out_acc[0] = 0.0


cdef inline double _next_event_time_cursor(
    double t_cur,
    double t_max,
    const double* df_t,
    int n_df,
    int* i_df,
    const double* hz_t,
    int n_hz,
    int* i_hz,
) noexcept nogil:
    """Retorna o menor ponto de quebra estritamente acima de t_cur avançando cursores O(1)."""
    cdef double thr = t_cur + 1e-13
    cdef int p = i_df[0]
    while p < n_df and df_t[p] <= thr:
        p += 1
    i_df[0] = p
    cdef int q = i_hz[0]
    while q < n_hz and hz_t[q] <= thr:
        q += 1
    i_hz[0] = q
    cdef double t_next = t_max
    if p < n_df and df_t[p] < t_next:
        t_next = df_t[p]
    if q < n_hz and hz_t[q] < t_next:
        t_next = hz_t[q]
    return t_next


cdef inline void _integrate_isda_span_c(
    double t_a,
    double t_b,
    const double* df_t_grid,
    const double* ln_df_vals,
    int n_df,
    const double* hz_t_nodes,
    const double* hz_lambdas,
    int n_hz,
    double rate_shift,
    double ln_eps,
    int* i_df,
    int* i_hz,
    double* cur_t,
    double* cur_l_df_raw,
    double* cur_l_q_raw,
    double* cur_l_df_s,
    double* cur_l_q_s,
    double* cur_dq,
    bint* cur_valid,
    bint add_prot,
    double t_start_period,
    double period_len,
    double dt_bias,
    double alpha_j,
    double* acc_prot,
    double* acc_accrual,
) noexcept nogil:
    """
    Integra proteção e/ou juro corrido no intervalo `[t_a, t_b]` reaproveitando o estado do
    vértice esquerdo quando contíguo ao trecho anterior.
    """
    if t_b <= t_a + 1e-13:
        return

    cdef double t_cur = t_a
    cdef double l_df_raw, l_q_raw, l_df0_s, l_q0_s, dq0
    if cur_valid[0] and fabs(cur_t[0] - t_cur) <= 1e-13:
        l_df0_s = cur_l_df_s[0]
        l_q0_s = cur_l_q_s[0]
        dq0 = cur_dq[0]
    else:
        i_df[0] = 0
        i_hz[0] = 0
        l_df_raw = _interp_ln_df_c(t_cur, df_t_grid, ln_df_vals, n_df) - rate_shift * t_cur
        l_q_raw = _ln_survival_pw_c(t_cur, hz_t_nodes, hz_lambdas, n_hz)
        l_df0_s = l_df_raw if l_df_raw > ln_eps else ln_eps
        l_q0_s = l_q_raw if l_q_raw > ln_eps else ln_eps
        dq0 = exp(l_df0_s + l_q0_s)

    cdef double t_nxt, l_df1_raw, l_q1_raw, l_df1_s, l_q1_s, dq1, seg_prot, seg_acc
    cdef double l_q0_raw = cur_l_q_raw[0] if (cur_valid[0] and fabs(cur_t[0] - t_cur) <= 1e-13) else l_q_raw
    cdef int seg_df, seg_hz
    cdef double df_t0, df_t1, df_dt, df_l0, df_l1, lam_seg
    while t_cur < t_b - 1e-13:
        t_nxt = _next_event_time_cursor(t_cur, t_b, df_t_grid, n_df, i_df, hz_t_nodes, n_hz, i_hz)
        seg_df = i_df[0] - 1
        if n_df <= 0 or t_nxt <= 0.0:
            l_df1_raw = 0.0
        elif n_df == 1 or t_nxt <= df_t_grid[0]:
            l_df1_raw = ln_df_vals[0] if df_t_grid[0] <= 1e-12 else (ln_df_vals[0] * (t_nxt / df_t_grid[0]))
        elif t_nxt >= df_t_grid[n_df - 1]:
            df_t0 = df_t_grid[n_df - 2]
            df_t1 = df_t_grid[n_df - 1]
            df_dt = df_t1 - df_t0
            l_df1_raw = ln_df_vals[n_df - 1] if df_dt <= 1e-12 else (ln_df_vals[n_df - 1] + ((ln_df_vals[n_df - 1] - ln_df_vals[n_df - 2]) / df_dt) * (t_nxt - df_t1))
        elif seg_df >= 0 and seg_df <= n_df - 2 and t_nxt >= df_t_grid[seg_df] and t_nxt <= df_t_grid[seg_df + 1]:
            df_t0 = df_t_grid[seg_df]
            df_t1 = df_t_grid[seg_df + 1]
            df_dt = df_t1 - df_t0
            df_l0 = ln_df_vals[seg_df]
            df_l1 = ln_df_vals[seg_df + 1]
            l_df1_raw = df_l0 if df_dt <= 1e-12 else (df_l0 + (df_l1 - df_l0) * ((t_nxt - df_t0) / df_dt))
        else:
            l_df1_raw = _interp_ln_df_c(t_nxt, df_t_grid, ln_df_vals, n_df)
        l_df1_raw -= rate_shift * t_nxt

        if n_hz <= 0:
            l_q1_raw = 0.0
        else:
            seg_hz = i_hz[0] if i_hz[0] < n_hz else (n_hz - 1)
            lam_seg = hz_lambdas[seg_hz] if hz_lambdas[seg_hz] > 0.0 else 0.0
            l_q1_raw = l_q0_raw - lam_seg * (t_nxt - t_cur)

        l_df1_s = l_df1_raw if l_df1_raw > ln_eps else ln_eps
        l_q1_s = l_q1_raw if l_q1_raw > ln_eps else ln_eps
        dq1 = exp(l_df1_s + l_q1_s)
        _isda_segment_integrals_log(
            t_cur, t_nxt, t_start_period, period_len,
            l_df0_s, l_df1_s, l_q0_s, l_q1_s, dq0, dq1, dt_bias,
            &seg_prot, &seg_acc,
        )
        if add_prot:
            acc_prot[0] += seg_prot
        if period_len > 1e-12:
            acc_accrual[0] += alpha_j * seg_acc
        t_cur = t_nxt
        l_df0_s = l_df1_s
        l_q0_s = l_q1_s
        l_q0_raw = l_q1_raw
        dq0 = dq1
        cur_l_df_raw[0] = l_df1_raw
        cur_l_q_raw[0] = l_q1_raw

    cur_t[0] = t_cur
    cur_l_df_s[0] = l_df0_s
    cur_l_q_s[0] = l_q0_s
    cur_dq[0] = dq0
    cur_valid[0] = True


cdef void _cds_legs_isda_c(
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* ln_df_vals,
    int n_df,
    const double* hz_t_nodes,
    const double* hz_lambdas,
    int n_hz,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double notional,
    double running_coupon,
    double recovery_rate,
    double acc_alpha,
    double rate_shift,
    bint accrued_on_default,
    bint half_day_bias,
    double* out_vals,
) noexcept nogil:
    """
    Calcula as pernas de proteção e prêmio de um CDS no modelo padrão ISDA em C puro.
    out_vals[0..7]: prot_leg, fee_dirty, fee_clean, accrued_pv, rpv01, par_spread, dirty_buyer, clean_buyer.
    """
    cdef double lgd = fmax(0.0, 1.0 - recovery_rate)
    cdef double dt_bias = (0.5 / 365.0) if half_day_bias else 0.0
    cdef double ln_eps = LN_EPS_1E15
    cdef double prot_int = 0.0
    cdef double fee_survival_sum = 0.0
    cdef double fee_accrual_sum = 0.0
    cdef double t_low, t_high, t_s, t_e, alpha_j, period_len
    cdef double l_df1, l_q1, prot_covered, prev_end, gap_end
    cdef double prot_start_eff = t_prot_start if t_prot_start > 0.0 else 0.0
    cdef double prot_end_eff = t_prot_end
    cdef double cur_t = 0.0, cur_l_df_raw = 0.0, cur_l_q_raw = 0.0
    cdef double cur_l_df_s = 0.0, cur_l_q_s = 0.0, cur_dq = 1.0
    cdef bint cur_valid = False
    cdef bint can_fuse = accrued_on_default and (prot_end_eff > prot_start_eff + 1e-13) and (n_periods > 0)
    cdef int j, i_df = 0, i_hz = 0

    if can_fuse:
        prev_end = prot_start_eff
        for j in range(n_periods):
            t_s = sched_t_start[j]
            t_e = sched_t_end[j]
            if t_e <= 1e-13:
                continue
            t_low = prot_start_eff if prot_start_eff > t_s else t_s
            t_high = prot_end_eff if prot_end_eff < t_e else t_e
            if j == n_periods - 1 and prot_end_eff > t_high:
                t_high = prot_end_eff
            period_len = (t_high - t_s) if j == n_periods - 1 else (t_e - t_s)
            if t_high > t_low + 1e-13 and period_len > 1e-12:
                if t_low < prev_end - 1e-13 or t_high > prot_end_eff + 1e-13:
                    can_fuse = False
                    break
                prev_end = t_high

    if can_fuse:
        prot_covered = prot_start_eff
        for j in range(n_periods):
            t_s = sched_t_start[j]
            t_e = sched_t_end[j]
            alpha_j = sched_alpha[j]
            if t_e <= 1e-13:
                continue
            t_low = prot_start_eff if prot_start_eff > t_s else t_s
            t_high = prot_end_eff if prot_end_eff < t_e else t_e
            if j == n_periods - 1 and prot_end_eff > t_high:
                t_high = prot_end_eff
            period_len = (t_high - t_s) if j == n_periods - 1 else (t_e - t_s)

            if t_high > t_low + 1e-13 and period_len > 1e-12:
                if t_low > prot_covered + 1e-13:
                    gap_end = t_low if t_low < prot_end_eff else prot_end_eff
                    _integrate_isda_span_c(
                        prot_covered, gap_end, df_t_grid, ln_df_vals, n_df,
                        hz_t_nodes, hz_lambdas, n_hz, rate_shift, ln_eps,
                        &i_df, &i_hz, &cur_t, &cur_l_df_raw, &cur_l_q_raw, &cur_l_df_s, &cur_l_q_s, &cur_dq, &cur_valid,
                        True, 0.0, 0.0, 0.0, 0.0, &prot_int, &fee_accrual_sum,
                    )
                    prot_covered = gap_end
                _integrate_isda_span_c(
                    t_low, t_high, df_t_grid, ln_df_vals, n_df,
                    hz_t_nodes, hz_lambdas, n_hz, rate_shift, ln_eps,
                    &i_df, &i_hz, &cur_t, &cur_l_df_raw, &cur_l_q_raw, &cur_l_df_s, &cur_l_q_s, &cur_dq, &cur_valid,
                    True, t_s, period_len, dt_bias, alpha_j, &prot_int, &fee_accrual_sum,
                )
                if t_high > prot_covered:
                    prot_covered = t_high
                if cur_valid and fabs(cur_t - t_e) <= 1e-13:
                    if cur_l_df_raw > ln_eps and cur_l_q_raw > ln_eps:
                        fee_survival_sum += alpha_j * cur_dq
                    else:
                        fee_survival_sum += alpha_j * exp(cur_l_df_raw + cur_l_q_raw)
                else:
                    l_df1 = _interp_ln_df_c(t_e, df_t_grid, ln_df_vals, n_df) - rate_shift * t_e
                    l_q1 = _ln_survival_pw_c(t_e, hz_t_nodes, hz_lambdas, n_hz)
                    fee_survival_sum += alpha_j * exp(l_df1 + l_q1)
            else:
                l_df1 = _interp_ln_df_c(t_e, df_t_grid, ln_df_vals, n_df) - rate_shift * t_e
                l_q1 = _ln_survival_pw_c(t_e, hz_t_nodes, hz_lambdas, n_hz)
                fee_survival_sum += alpha_j * exp(l_df1 + l_q1)

        if prot_end_eff > prot_covered + 1e-13:
            _integrate_isda_span_c(
                prot_covered, prot_end_eff, df_t_grid, ln_df_vals, n_df,
                hz_t_nodes, hz_lambdas, n_hz, rate_shift, ln_eps,
                &i_df, &i_hz, &cur_t, &cur_l_df_raw, &cur_l_q_raw, &cur_l_df_s, &cur_l_q_s, &cur_dq, &cur_valid,
                True, 0.0, 0.0, 0.0, 0.0, &prot_int, &fee_accrual_sum,
            )
    else:
        if prot_end_eff > prot_start_eff + 1e-13:
            _integrate_isda_span_c(
                prot_start_eff, prot_end_eff, df_t_grid, ln_df_vals, n_df,
                hz_t_nodes, hz_lambdas, n_hz, rate_shift, ln_eps,
                &i_df, &i_hz, &cur_t, &cur_l_df_raw, &cur_l_q_raw, &cur_l_df_s, &cur_l_q_s, &cur_dq, &cur_valid,
                True, 0.0, 0.0, 0.0, 0.0, &prot_int, &fee_accrual_sum,
            )

        for j in range(n_periods):
            t_s = sched_t_start[j]
            t_e = sched_t_end[j]
            alpha_j = sched_alpha[j]
            if t_e <= 1e-13:
                continue
            l_df1 = _interp_ln_df_c(t_e, df_t_grid, ln_df_vals, n_df) - rate_shift * t_e
            l_q1 = _ln_survival_pw_c(t_e, hz_t_nodes, hz_lambdas, n_hz)
            fee_survival_sum += alpha_j * exp(l_df1 + l_q1)

            if accrued_on_default:
                t_low = prot_start_eff if prot_start_eff > t_s else t_s
                t_high = prot_end_eff if prot_end_eff < t_e else t_e
                if j == n_periods - 1 and prot_end_eff > t_high:
                    t_high = prot_end_eff
                period_len = (t_high - t_s) if j == n_periods - 1 else (t_e - t_s)
                if t_high > t_low + 1e-13 and period_len > 1e-12:
                    cur_valid = False
                    _integrate_isda_span_c(
                        t_low, t_high, df_t_grid, ln_df_vals, n_df,
                        hz_t_nodes, hz_lambdas, n_hz, rate_shift, ln_eps,
                        &i_df, &i_hz, &cur_t, &cur_l_df_raw, &cur_l_q_raw, &cur_l_df_s, &cur_l_q_s, &cur_dq, &cur_valid,
                        False, t_s, period_len, dt_bias, alpha_j, &prot_int, &fee_accrual_sum,
                    )

    cdef double prot_leg_pv = lgd * notional * prot_int
    cdef double unit_dirty = fee_survival_sum + fee_accrual_sum
    cdef double df_stl_eff = exp(_interp_ln_df_c(t_settle, df_t_grid, ln_df_vals, n_df) - rate_shift * t_settle)
    cdef double acc_pv = notional * running_coupon * acc_alpha * df_stl_eff
    cdef double rpv01 = unit_dirty - acc_alpha * df_stl_eff
    cdef double fee_dirty_pv = notional * running_coupon * unit_dirty
    cdef double fee_clean_pv = fee_dirty_pv - acc_pv
    cdef double par_sp = (lgd * prot_int / rpv01) if rpv01 > 1e-14 else 0.0

    out_vals[0] = prot_leg_pv
    out_vals[1] = fee_dirty_pv
    out_vals[2] = fee_clean_pv
    out_vals[3] = acc_pv
    out_vals[4] = rpv01
    out_vals[5] = par_sp
    out_vals[6] = prot_leg_pv - fee_dirty_pv
    out_vals[7] = prot_leg_pv - fee_clean_pv


cdef double _cds_par_spread_flat_c(
    double lam,
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* ln_df_vals,
    int n_df,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double running_coupon,
    double recovery_rate,
    double acc_alpha,
    double rate_shift,
    bint accrued_on_default,
    bint half_day_bias,
) noexcept nogil:
    cdef double hz_t[1]
    cdef double hz_l[1]
    cdef double out_vals[8]
    hz_t[0] = t_prot_end if t_prot_end > 1.0 else 1.0
    hz_l[0] = lam if lam > 0.0 else 0.0
    _cds_legs_isda_c(
        sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, ln_df_vals, n_df,
        hz_t, hz_l, 1,
        t_prot_start, t_prot_end, t_settle,
        1.0, running_coupon, recovery_rate, acc_alpha, rate_shift,
        accrued_on_default, half_day_bias, out_vals,
    )
    return out_vals[5]


cdef inline double _safeguarded_secant_next(
    double lo,
    double hi,
    double cur,
    double f_cur,
    double prev,
    double f_prev,
) noexcept nogil:
    """Passo secante salvaguardado dentro de `(lo, hi)` com recuo para bisseção."""
    cdef double sec
    cdef double width = hi - lo
    if fabs(f_cur - f_prev) > 1e-15:
        sec = cur - f_cur * (cur - prev) / (f_cur - f_prev)
    else:
        return 0.5 * (lo + hi)
    if sec <= lo + 0.05 * width or sec >= hi - 0.05 * width:
        return 0.5 * (lo + hi)
    return sec


cdef double _solve_flat_hazard_c(
    double target_spread,
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* ln_df_vals,
    int n_df,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double running_coupon,
    double recovery_rate,
    double acc_alpha,
    double rate_shift,
    bint accrued_on_default,
    bint half_day_bias,
) noexcept nogil:
    """Resolve em C puro a taxa de hazard constante que reproduz o spread par cotado."""
    if target_spread <= 1e-14:
        return 0.0
    cdef double lgd = fmax(1e-6, 1.0 - recovery_rate)
    cdef double guess = target_spread / lgd
    cdef double cur = guess
    cdef double f_cur = _cds_par_spread_flat_c(
        cur, sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
        running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
    ) - target_spread
    if fabs(f_cur) <= 1e-13:
        return cur

    cdef double lo = 0.0
    cdef double hi, cand, f_cand, prev, f_prev, mid, f_mid
    cdef int it

    if f_cur < 0.0:
        lo = cur
        cand = fmax(cur * 1.08, cur + 1e-4)
        f_cand = _cds_par_spread_flat_c(
            cand, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        ) - target_spread
        if f_cand >= 0.0:
            hi = cand
            prev = cur
            f_prev = f_cur
            cur = cand
            f_cur = f_cand
        else:
            lo = cand
            hi = fmax(cand * 2.0, 0.05)
            f_mid = _cds_par_spread_flat_c(
                hi, sched_t_start, sched_t_end, sched_alpha, n_periods,
                df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
                running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
            ) - target_spread
            for it in range(16):
                if f_mid >= 0.0:
                    break
                lo = hi
                cand = hi
                f_cand = f_mid
                hi *= 2.0
                f_mid = _cds_par_spread_flat_c(
                    hi, sched_t_start, sched_t_end, sched_alpha, n_periods,
                    df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
                    running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
                ) - target_spread
            prev = cur
            f_prev = f_cur
            cur = cand
            f_cur = f_cand
    else:
        hi = cur
        cand = cur * 0.92
        f_cand = _cds_par_spread_flat_c(
            cand, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        ) - target_spread
        prev = cur
        f_prev = f_cur
        cur = cand
        f_cur = f_cand
        if f_cand <= 0.0:
            lo = cand
        else:
            hi = cand

    for it in range(60):
        if fabs(f_cur) <= 1e-13 or (hi - lo) <= 1e-13:
            return cur
        mid = _safeguarded_secant_next(lo, hi, cur, f_cur, prev, f_prev)
        f_mid = _cds_par_spread_flat_c(
            mid, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        ) - target_spread
        prev = cur
        f_prev = f_cur
        cur = mid
        f_cur = f_mid
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


cdef void _eval_cds_with_shocks_c(
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* ln_df_vals,
    int n_df,
    const double* hz_t_nodes,
    const double* hz_lambdas_base,
    int n_hz,
    double* tmp_lam,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double notional_eff,
    double running_coupon,
    double recovery_base,
    double acc_alpha,
    double base_par_spread,
    double rate_shift,
    double spread_shift,
    double recovery_shift,
    bint accrued_on_default,
    bint half_day_bias,
    double* out_vals,
) noexcept nogil:
    """
    Avalia um contrato CDS/CDX aplicando choques simultâneos de juros, spread e recuperação
    em C puro (`nogil`). Quando `n_hz <= 1`, resolve o hazard flat para `base_par_spread + spread_shift`;
    quando `n_hz > 1`, desloca a curva piecewise-flat preservando o deslocamento exato do par spread.
    """
    cdef double rec_eff = recovery_base + recovery_shift
    if rec_eff < 0.0:
        rec_eff = 0.0
    elif rec_eff > 0.9999:
        rec_eff = 0.9999

    cdef double target_sp = base_par_spread + spread_shift
    if target_sp < 0.0:
        target_sp = 0.0
    cdef double lgd = fmax(1e-6, 1.0 - rec_eff)
    cdef double lam_flat
    cdef double hz_t_single[1]
    cdef double hz_l_single[1]
    cdef int j, it
    cdef double delta_lam, base_sp_cur, lo_d, hi_d, mid_d, cand_d
    cdef double cur_f, prev_d, prev_f, cand_f

    if n_hz <= 1 and base_par_spread >= 0.0 and (hz_lambdas_base == NULL or spread_shift != 0.0):
        lam_flat = _solve_flat_hazard_c(
            target_sp, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, rec_eff, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        )
        hz_t_single[0] = t_prot_end if t_prot_end > 1.0 else 1.0
        hz_l_single[0] = lam_flat
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, hz_t_single, hz_l_single, 1,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        return

    if n_hz <= 1:
        hz_t_single[0] = hz_t_nodes[0] if (n_hz == 1 and hz_t_nodes != NULL) else (t_prot_end if t_prot_end > 1.0 else 1.0)
        hz_l_single[0] = fmax(0.0, hz_lambdas_base[0] + spread_shift / lgd) if hz_lambdas_base != NULL else 0.0
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, hz_t_single, hz_l_single, 1,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        return

    if fabs(spread_shift) <= 1e-15:
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, hz_t_nodes, hz_lambdas_base, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        return

    # Curva piecewise-flat multi-pilar: ajusta delta_lam via secante salvaguardada
    _cds_legs_isda_c(
        sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, ln_df_vals, n_df, hz_t_nodes, hz_lambdas_base, n_hz,
        t_prot_start, t_prot_end, t_settle,
        notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
        accrued_on_default, half_day_bias, out_vals,
    )
    base_sp_cur = out_vals[5]
    target_sp = fmax(0.0, base_sp_cur + spread_shift)
    delta_lam = spread_shift / lgd
    lo_d = delta_lam - fmax(0.02, 2.0 * fabs(delta_lam))
    hi_d = delta_lam + fmax(0.02, 2.0 * fabs(delta_lam))

    prev_d = 0.0
    prev_f = base_sp_cur - target_sp
    for j in range(n_hz):
        tmp_lam[j] = fmax(0.0, hz_lambdas_base[j] + delta_lam)
    _cds_legs_isda_c(
        sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, ln_df_vals, n_df, hz_t_nodes, tmp_lam, n_hz,
        t_prot_start, t_prot_end, t_settle,
        notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
        accrued_on_default, half_day_bias, out_vals,
    )
    cur_f = out_vals[5] - target_sp
    if fabs(cur_f) <= 1e-12:
        return

    if cur_f < 0.0:
        lo_d = delta_lam
    else:
        hi_d = delta_lam
    cand_d = delta_lam

    for it in range(30):
        mid_d = _safeguarded_secant_next(lo_d, hi_d, cand_d, cur_f, prev_d, prev_f)
        for j in range(n_hz):
            tmp_lam[j] = fmax(0.0, hz_lambdas_base[j] + mid_d)
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, ln_df_vals, n_df, hz_t_nodes, tmp_lam, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        cand_f = out_vals[5] - target_sp
        prev_d = cand_d
        prev_f = cur_f
        cand_d = mid_d
        cur_f = cand_f
        if fabs(cand_f) <= 1e-12 or (hi_d - lo_d) <= 1e-13:
            break
        if cand_f < 0.0:
            lo_d = mid_d
        else:
            hi_d = mid_d


cpdef tuple cds_legs_isda(
    const double[:] sched_t_start,
    const double[:] sched_t_end,
    const double[:] sched_alpha,
    const double[:] df_t_grid,
    const double[:] df_vals,
    const double[:] hz_t_nodes,
    const double[:] hz_lambdas,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double notional,
    double running_coupon,
    double recovery_rate=0.40,
    double acc_alpha=0.0,
    double rate_shift=0.0,
    bint accrued_on_default=True,
    bint half_day_bias=True,
    const double[:] initial_guess=None,
):
    """
    Calcula as pernas de proteção e prêmio de um CDS pelo modelo padrão ISDA em Cython (`nogil`).
    Retorna `(prot_leg_pv, fee_dirty_pv, fee_clean_pv, accrued_pv, rpv01, par_spread, dirty_npv_buyer, clean_npv_buyer)`.
    """
    cdef int n_periods = <int>sched_t_start.shape[0]
    cdef int n_df = <int>df_t_grid.shape[0]
    cdef int n_hz = <int>hz_t_nodes.shape[0]
    cdef const double[:] s_c = _as_contig_f64(sched_t_start) if n_periods > 0 else None
    cdef const double[:] e_c = _as_contig_f64(sched_t_end) if n_periods > 0 else None
    cdef const double[:] a_c = _as_contig_f64(sched_alpha) if n_periods > 0 else None
    cdef const double[:] dft_c = _as_contig_f64(df_t_grid) if n_df > 0 else None
    cdef const double[:] dfv_c = _as_contig_f64(df_vals) if n_df > 0 else None
    cdef const double[:] hzt_c = _as_contig_f64(hz_t_nodes) if n_hz > 0 else None
    cdef const double[:] hzl_c = _as_contig_f64(hz_lambdas) if n_hz > 0 else None
    cdef const double* p_s = &s_c[0] if n_periods > 0 else NULL
    cdef const double* p_e = &e_c[0] if n_periods > 0 else NULL
    cdef const double* p_a = &a_c[0] if n_periods > 0 else NULL
    cdef const double* p_dft = &dft_c[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &dfv_c[0] if n_df > 0 else NULL
    cdef const double* p_hzt = &hzt_c[0] if n_hz > 0 else NULL
    cdef const double* p_hzl = &hzl_c[0] if n_hz > 0 else NULL
    cdef double stack_lndf[256]
    cdef double* p_lndf = &stack_lndf[0] if n_df <= 256 else <double*>malloc(n_df * sizeof(double))
    if p_lndf == NULL:
        raise MemoryError("Falha ao alocar buffer ln_df em cds_legs_isda.")
    cdef double out_vals[8]

    with nogil:
        _fill_ln_df_c(p_dfv, p_lndf, n_df)
        _cds_legs_isda_c(
            p_s, p_e, p_a, n_periods,
            p_dft, p_lndf, n_df, p_hzt, p_hzl, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional, running_coupon, recovery_rate, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
    if n_df > 256:
        free(p_lndf)
    return (
        out_vals[0], out_vals[1], out_vals[2], out_vals[3],
        out_vals[4], out_vals[5], out_vals[6], out_vals[7],
    )


cpdef double cds_flat_hazard_from_spread(
    double target_spread,
    const double[:] sched_t_start,
    const double[:] sched_t_end,
    const double[:] sched_alpha,
    const double[:] df_t_grid,
    const double[:] df_vals,
    double t_prot_start,
    double t_prot_end,
    double t_settle,
    double running_coupon=0.01,
    double recovery_rate=0.40,
    double acc_alpha=0.0,
    double rate_shift=0.0,
    bint accrued_on_default=True,
    bint half_day_bias=True,
    const double[:] initial_guess=None,
):
    """Resolve a intensidade de default constante equivalente ao spread par cotado em Cython (`nogil`)."""
    cdef int n_periods = <int>sched_t_start.shape[0]
    cdef int n_df = <int>df_t_grid.shape[0]
    cdef const double[:] s_c = _as_contig_f64(sched_t_start) if n_periods > 0 else None
    cdef const double[:] e_c = _as_contig_f64(sched_t_end) if n_periods > 0 else None
    cdef const double[:] a_c = _as_contig_f64(sched_alpha) if n_periods > 0 else None
    cdef const double[:] dft_c = _as_contig_f64(df_t_grid) if n_df > 0 else None
    cdef const double[:] dfv_c = _as_contig_f64(df_vals) if n_df > 0 else None
    cdef const double* p_s = &s_c[0] if n_periods > 0 else NULL
    cdef const double* p_e = &e_c[0] if n_periods > 0 else NULL
    cdef const double* p_a = &a_c[0] if n_periods > 0 else NULL
    cdef const double* p_dft = &dft_c[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &dfv_c[0] if n_df > 0 else NULL
    cdef double stack_lndf[256]
    cdef double* p_lndf = &stack_lndf[0] if n_df <= 256 else <double*>malloc(n_df * sizeof(double))
    if p_lndf == NULL:
        raise MemoryError("Falha ao alocar buffer ln_df em cds_flat_hazard_from_spread.")
    cdef double lam
    with nogil:
        _fill_ln_df_c(p_dfv, p_lndf, n_df)
        lam = _solve_flat_hazard_c(
            target_spread, p_s, p_e, p_a, n_periods,
            p_dft, p_lndf, n_df,
            t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias,
        )
    if n_df > 256:
        free(p_lndf)
    return lam


cpdef np.ndarray[np.float64_t, ndim=1] cds_bootstrap_hazard_curve(
    const int[:] sched_offsets,
    const double[:] sched_t_start,
    const double[:] sched_t_end,
    const double[:] sched_alpha,
    const double[:] df_t_grid,
    const double[:] df_vals,
    const double[:] pillar_t_nodes,
    const double[:] t_prot_start_arr,
    const double[:] t_prot_end_arr,
    const double[:] t_settle_arr,
    const double[:] acc_alpha_arr,
    const double[:] quote_spreads,
    double running_coupon=0.01,
    double recovery_rate=0.40,
    bint accrued_on_default=True,
    bint half_day_bias=True,
    const double[:] initial_guess=None,
):
    """
    Executa o bootstrap sequencial ISDA da curva de hazard rate constante por partes
    a partir de pilares CDS cotados por spread par em Cython (`nogil`).
    """
    cdef Py_ssize_t n_pillars = pillar_t_nodes.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_lam = np.zeros(n_pillars, dtype=np.float64)
    if n_pillars == 0:
        return out_lam

    cdef int n_df = <int>df_t_grid.shape[0]
    cdef const double[:] dft_c = _as_contig_f64(df_t_grid) if n_df > 0 else None
    cdef const double[:] dfv_c = _as_contig_f64(df_vals) if n_df > 0 else None
    cdef const double[:] hzt_c = _as_contig_f64(pillar_t_nodes)
    cdef const double* p_dft = &dft_c[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &dfv_c[0] if n_df > 0 else NULL
    cdef double stack_lndf[256]
    cdef double* p_lndf = &stack_lndf[0] if n_df <= 256 else <double*>malloc(n_df * sizeof(double))
    if p_lndf == NULL:
        raise MemoryError("Falha ao alocar buffer ln_df em cds_bootstrap_hazard_curve.")
    cdef const double* hz_t_ptr = &hzt_c[0]
    cdef double[:] lam_v = out_lam
    cdef double* hz_l_ptr = &lam_v[0]

    cdef Py_ssize_t n_guess = initial_guess.shape[0] if initial_guess is not None else 0
    cdef const double[:] guess_c = _as_contig_f64(initial_guess) if n_guess > 0 else None
    cdef const double* p_guess = &guess_c[0] if n_guess > 0 else NULL
    cdef Py_ssize_t m
    cdef int s_i, e_i, n_per, it
    cdef double target_sp, lgd, lo, hi, mid, cur, prev, f_cur, f_prev, f_mid, lo_try, hi_try, f_try
    cdef bint bracketed = False
    cdef double t_ps, t_pe, t_st, a_alp
    cdef double out_vals[8]
    cdef const double[:] st_c = _as_contig_f64(sched_t_start) if sched_t_start.shape[0] > 0 else None
    cdef const double[:] en_c = _as_contig_f64(sched_t_end) if sched_t_end.shape[0] > 0 else None
    cdef const double[:] al_c = _as_contig_f64(sched_alpha) if sched_alpha.shape[0] > 0 else None
    cdef const double* p_st = &st_c[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &en_c[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &al_c[0] if sched_alpha.shape[0] > 0 else NULL

    lgd = fmax(1e-6, 1.0 - recovery_rate)
    with nogil:
        _fill_ln_df_c(p_dfv, p_lndf, n_df)
        for m in range(n_pillars):
            s_i = sched_offsets[m]
            e_i = sched_offsets[m + 1]
            n_per = e_i - s_i
            target_sp = quote_spreads[m]
            t_ps = t_prot_start_arr[m]
            t_pe = t_prot_end_arr[m]
            t_st = t_settle_arr[m]
            a_alp = acc_alpha_arr[m]
            if n_per <= 0 or target_sp <= 0.0:
                lam_v[m] = 0.0
                continue

            bracketed = False
            lo = 0.0
            cur = target_sp / lgd if m == 0 else lam_v[m - 1]
            if cur <= 1e-8:
                cur = target_sp / lgd
            if m < n_guess and p_guess != NULL and p_guess[m] > 1e-10:
                cur = p_guess[m]
                lam_v[m] = cur
                _cds_legs_isda_c(
                    p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                    p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                    t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                    accrued_on_default, half_day_bias, out_vals,
                )
                f_cur = out_vals[5] - target_sp
                if fabs(f_cur) <= 1e-13:
                    lam_v[m] = cur
                    continue
                if f_cur < 0.0:
                    hi_try = cur * 1.30 + 5e-4
                    lam_v[m] = hi_try
                    _cds_legs_isda_c(
                        p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                        p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                        t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                        accrued_on_default, half_day_bias, out_vals,
                    )
                    f_try = out_vals[5] - target_sp
                    if f_try >= 0.0:
                        lo = cur
                        hi = hi_try
                        prev = hi_try
                        f_prev = f_try
                        bracketed = True
                else:
                    lo_try = fmax(0.0, cur * 0.70 - 5e-4)
                    lam_v[m] = lo_try
                    _cds_legs_isda_c(
                        p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                        p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                        t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                        accrued_on_default, half_day_bias, out_vals,
                    )
                    f_try = out_vals[5] - target_sp
                    if f_try <= 0.0:
                        lo = lo_try
                        hi = cur
                        prev = lo_try
                        f_prev = f_try
                        bracketed = True

            if not bracketed:
                hi = fmax(0.10, 4.0 * fmax(cur, target_sp / lgd))
                lam_v[m] = hi
                _cds_legs_isda_c(
                    p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                    p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                    t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                    accrued_on_default, half_day_bias, out_vals,
                )
                f_prev = out_vals[5] - target_sp
                for it in range(16):
                    if f_prev >= 0.0:
                        break
                    hi *= 2.0
                    lam_v[m] = hi
                    _cds_legs_isda_c(
                        p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                        p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                        t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                        accrued_on_default, half_day_bias, out_vals,
                    )
                    f_prev = out_vals[5] - target_sp
                prev = hi

                lam_v[m] = cur
                _cds_legs_isda_c(
                    p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                    p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                    t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                    accrued_on_default, half_day_bias, out_vals,
                )
                f_cur = out_vals[5] - target_sp
                if f_cur < 0.0:
                    lo = cur
                else:
                    hi = cur

            for it in range(60):
                if fabs(f_cur) <= 1e-13 or (hi - lo) <= 1e-13:
                    break
                mid = _safeguarded_secant_next(lo, hi, cur, f_cur, prev, f_prev)
                lam_v[m] = mid
                _cds_legs_isda_c(
                    p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                    p_dft, p_lndf, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                    t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                    accrued_on_default, half_day_bias, out_vals,
                )
                f_mid = out_vals[5] - target_sp
                prev = cur
                f_prev = f_cur
                cur = mid
                f_cur = f_mid
                if f_mid < 0.0:
                    lo = mid
                else:
                    hi = mid
            lam_v[m] = cur

    if n_df > 256:
        free(p_lndf)
    return out_lam


cpdef tuple price_cds_batch(
    const double[:] notional_eff,
    const double[:] running_coupon,
    const double[:] recovery_rate,
    const double[:] side_sign,
    const double[:] t_prot_start,
    const double[:] t_prot_end,
    const double[:] t_settle,
    const double[:] acc_alpha,
    const double[:] base_par_spread,
    const int[:] accrued_on_default,
    const int[:] half_day_bias,
    const int[:] sched_offsets,
    const double[:] sched_t_start,
    const double[:] sched_t_end,
    const double[:] sched_alpha,
    const int[:] df_offsets,
    const double[:] df_t_grid,
    const double[:] df_vals,
    const int[:] hz_offsets,
    const double[:] hz_t_nodes,
    const double[:] hz_lambdas,
    const double[:] rate_shifts,
    const double[:] spread_shifts,
    const double[:] recovery_shifts,
    bint compute_sensitivities=True,
):
    """
    Precifica um lote SoA/CSR de contratos CDS/CDX sob choques de juros, spread e recuperação em Cython (`nogil`).
    Retorna `(clean_npv_signed, dirty_npv_signed, cs01_signed, ir_dv01_signed, rpv01_arr, par_spread_arr)`.
    """
    cdef Py_ssize_t n_cds = notional_eff.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_clean = np.zeros(n_cds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_dirty = np.zeros(n_cds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_cs01 = np.zeros(n_cds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_irdv01 = np.zeros(n_cds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_rpv01 = np.zeros(n_cds, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_par = np.zeros(n_cds, dtype=np.float64)
    if n_cds == 0:
        return (out_clean, out_dirty, out_cs01, out_irdv01, out_rpv01, out_par)

    cdef Py_ssize_t n_df_tot = df_vals.shape[0]
    cdef int max_hz = 1
    cdef Py_ssize_t k
    for k in range(n_cds):
        if hz_offsets[k + 1] - hz_offsets[k] > max_hz:
            max_hz = hz_offsets[k + 1] - hz_offsets[k]
    cdef double stack_lam[64]
    cdef double* tmp_lam = &stack_lam[0] if max_hz <= 64 else <double *>malloc(max_hz * sizeof(double))
    cdef double stack_lndf[256]
    cdef double* p_lndf = &stack_lndf[0] if n_df_tot <= 256 else <double *>malloc(n_df_tot * sizeof(double))
    if tmp_lam == NULL or p_lndf == NULL:
        if max_hz > 64 and tmp_lam != NULL: free(tmp_lam)
        if n_df_tot > 256 and p_lndf != NULL: free(p_lndf)
        raise MemoryError("Falha ao alocar buffer temporário em price_cds_batch.")

    cdef const double[:] st_c = _as_contig_f64(sched_t_start) if sched_t_start.shape[0] > 0 else None
    cdef const double[:] en_c = _as_contig_f64(sched_t_end) if sched_t_end.shape[0] > 0 else None
    cdef const double[:] al_c = _as_contig_f64(sched_alpha) if sched_alpha.shape[0] > 0 else None
    cdef const double[:] dft_c = _as_contig_f64(df_t_grid) if df_t_grid.shape[0] > 0 else None
    cdef const double[:] dfv_c = _as_contig_f64(df_vals) if n_df_tot > 0 else None
    cdef const double[:] hzt_c = _as_contig_f64(hz_t_nodes) if hz_t_nodes.shape[0] > 0 else None
    cdef const double[:] hzl_c = _as_contig_f64(hz_lambdas) if hz_lambdas.shape[0] > 0 else None
    cdef const double* p_st = &st_c[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &en_c[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &al_c[0] if sched_alpha.shape[0] > 0 else NULL
    cdef const double* p_dft = &dft_c[0] if df_t_grid.shape[0] > 0 else NULL
    cdef const double* p_dfv = &dfv_c[0] if n_df_tot > 0 else NULL
    cdef const double* p_hzt = &hzt_c[0] if hz_t_nodes.shape[0] > 0 else NULL
    cdef const double* p_hzl = &hzl_c[0] if hz_lambdas.shape[0] > 0 else NULL

    cdef int s0, s1, d0, d1, h0, h1
    cdef double sgn, sh_r, sh_s, sh_rec
    cdef double base_vals[8]
    cdef double bump_sp_vals[8]
    cdef double bump_r_vals[8]

    with nogil:
        _fill_ln_df_c(p_dfv, p_lndf, n_df_tot)
        for k in range(n_cds):
            s0, s1 = sched_offsets[k], sched_offsets[k + 1]
            d0, d1 = df_offsets[k], df_offsets[k + 1]
            h0, h1 = hz_offsets[k], hz_offsets[k + 1]
            sh_r = rate_shifts[k]
            sh_s = spread_shifts[k]
            sh_rec = recovery_shifts[k]
            sgn = side_sign[k]

            _eval_cds_with_shocks_c(
                p_st + s0, p_en + s0, p_al + s0, s1 - s0,
                p_dft + d0, p_lndf + d0, d1 - d0,
                (p_hzt + h0) if h1 > h0 else NULL,
                (p_hzl + h0) if h1 > h0 else NULL,
                h1 - h0,
                tmp_lam,
                t_prot_start[k], t_prot_end[k], t_settle[k],
                notional_eff[k], running_coupon[k], recovery_rate[k],
                acc_alpha[k], base_par_spread[k],
                sh_r, sh_s, sh_rec,
                accrued_on_default[k] != 0, half_day_bias[k] != 0,
                base_vals,
            )
            out_clean[k] = sgn * base_vals[7]
            out_dirty[k] = sgn * base_vals[6]
            out_rpv01[k] = base_vals[4]
            out_par[k] = base_vals[5]

            if compute_sensitivities:
                _eval_cds_with_shocks_c(
                    p_st + s0, p_en + s0, p_al + s0, s1 - s0,
                    p_dft + d0, p_lndf + d0, d1 - d0,
                    (p_hzt + h0) if h1 > h0 else NULL,
                    (p_hzl + h0) if h1 > h0 else NULL,
                    h1 - h0,
                    tmp_lam,
                    t_prot_start[k], t_prot_end[k], t_settle[k],
                    notional_eff[k], running_coupon[k], recovery_rate[k],
                    acc_alpha[k], base_par_spread[k],
                    sh_r, sh_s + 1e-4, sh_rec,
                    accrued_on_default[k] != 0, half_day_bias[k] != 0,
                    bump_sp_vals,
                )
                out_cs01[k] = sgn * (bump_sp_vals[7] - base_vals[7])

                _eval_cds_with_shocks_c(
                    p_st + s0, p_en + s0, p_al + s0, s1 - s0,
                    p_dft + d0, p_lndf + d0, d1 - d0,
                    (p_hzt + h0) if h1 > h0 else NULL,
                    (p_hzl + h0) if h1 > h0 else NULL,
                    h1 - h0,
                    tmp_lam,
                    t_prot_start[k], t_prot_end[k], t_settle[k],
                    notional_eff[k], running_coupon[k], recovery_rate[k],
                    acc_alpha[k], base_par_spread[k],
                    sh_r + 1e-4, sh_s, sh_rec,
                    accrued_on_default[k] != 0, half_day_bias[k] != 0,
                    bump_r_vals,
                )
                out_irdv01[k] = sgn * (bump_r_vals[7] - base_vals[7])

    if max_hz > 64:
        free(tmp_lam)
    if n_df_tot > 256:
        free(p_lndf)
    return (out_clean, out_dirty, out_cs01, out_irdv01, out_rpv01, out_par)


cpdef tuple price_cds_scenarios_batch(
    const double[:] notional_eff,
    const double[:] qty,
    const double[:] running_coupon,
    const double[:] recovery_rate,
    const double[:] side_sign,
    const double[:] t_prot_start,
    const double[:] t_prot_end,
    const double[:] t_settle,
    const double[:] acc_alpha,
    const double[:] base_par_spread,
    const int[:] accrued_on_default,
    const int[:] half_day_bias,
    const int[:] sched_offsets,
    const double[:] sched_t_start,
    const double[:] sched_t_end,
    const double[:] sched_alpha,
    const int[:] df_offsets,
    const double[:] df_t_grid,
    const double[:] df_vals,
    const int[:] hz_offsets,
    const double[:] hz_t_nodes,
    const double[:] hz_lambdas,
    const double[:, :] rate_shifts_mat,
    const double[:, :] spread_shifts_mat,
    const double[:, :] recovery_shifts_mat,
    const int[:] r_col_idx=None,
    const int[:] sp_col_idx=None,
    const int[:] rec_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """
    Reavalia uma carteira CDS/CDX sob matriz 2D de cenários de juros, spreads e recuperação
    em Cython (`nogil`), com mapeamento compacto de fatores, deduplicação de templates e
    escrita direta em buffer externo quando fornecido.
    """
    cdef Py_ssize_t n_scen = rate_shifts_mat.shape[0]
    cdef Py_ssize_t n_cds = notional_eff.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL

    if use_ext_buf:
        col_idx_c = _validate_ext_buf_and_cols(out_mat_buf, col_indices, n_scen, n_cds, "price_cds_scenarios_batch")
        if use_col_idx and n_cds > 0:
            col_idx_ptr = &col_idx_c[0]
        out_v = out_mat_buf
        if n_scen == 0 or n_cds == 0:
            return (np.asarray(out_mat_buf), out_tot)
    else:
        out_mat = np.zeros((n_scen, n_cds), dtype=np.float64)
        if n_scen == 0 or n_cds == 0:
            return (out_mat, out_tot)
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef bint has_sp_idx = sp_col_idx is not None
    cdef bint has_rec_idx = rec_col_idx is not None
    cdef const int[:] r_idx_c = _as_contig_i32(r_col_idx) if has_r_idx else None
    cdef const int[:] sp_idx_c = _as_contig_i32(sp_col_idx) if has_sp_idx else None
    cdef const int[:] rec_idx_c = _as_contig_i32(rec_col_idx) if has_rec_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL
    cdef const int *sp_idx_ptr = &sp_idx_c[0] if has_sp_idx else NULL
    cdef const int *rec_idx_ptr = &rec_idx_c[0] if has_rec_idx else NULL

    cdef bint use_dedup
    cdef Py_ssize_t n_ub, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    use_dedup, n_ub, ub_c, i2u_c = _prepare_dedup_views(uniq_inst_indices, inst_to_uniq, n_cds)
    cdef const int *ub_ptr = &ub_c[0] if use_dedup else NULL
    cdef const int *i2u_ptr = &i2u_c[0] if use_dedup else NULL

    cdef Py_ssize_t n_df_tot = df_vals.shape[0]
    cdef int max_hz = 1
    cdef Py_ssize_t k, s
    for k in range(n_cds):
        if hz_offsets[k + 1] - hz_offsets[k] > max_hz:
            max_hz = hz_offsets[k + 1] - hz_offsets[k]
    cdef double stack_lam[64]
    cdef double* tmp_lam = &stack_lam[0] if max_hz <= 64 else <double *>malloc(max_hz * sizeof(double))
    cdef double stack_lndf[256]
    cdef double stack_uclean[256]
    cdef double stack_mult[256]
    cdef double* p_lndf = &stack_lndf[0] if n_df_tot <= 256 else <double *>malloc(n_df_tot * sizeof(double))
    cdef double* uniq_clean = &stack_uclean[0] if n_cds <= 256 else <double *>malloc(n_cds * sizeof(double))
    cdef double* pos_mult = &stack_mult[0] if n_cds <= 256 else <double *>malloc(n_cds * sizeof(double))
    if tmp_lam == NULL or p_lndf == NULL or uniq_clean == NULL or pos_mult == NULL:
        if max_hz > 64 and tmp_lam != NULL: free(tmp_lam)
        if n_df_tot > 256 and p_lndf != NULL: free(p_lndf)
        if n_cds > 256 and uniq_clean != NULL: free(uniq_clean)
        if n_cds > 256 and pos_mult != NULL: free(pos_mult)
        raise MemoryError("Falha ao alocar buffer temporário em price_cds_scenarios_batch.")

    cdef const double[:] st_c = _as_contig_f64(sched_t_start) if sched_t_start.shape[0] > 0 else None
    cdef const double[:] en_c = _as_contig_f64(sched_t_end) if sched_t_end.shape[0] > 0 else None
    cdef const double[:] al_c = _as_contig_f64(sched_alpha) if sched_alpha.shape[0] > 0 else None
    cdef const double[:] dft_c = _as_contig_f64(df_t_grid) if df_t_grid.shape[0] > 0 else None
    cdef const double[:] dfv_c = _as_contig_f64(df_vals) if n_df_tot > 0 else None
    cdef const double[:] hzt_c = _as_contig_f64(hz_t_nodes) if hz_t_nodes.shape[0] > 0 else None
    cdef const double[:] hzl_c = _as_contig_f64(hz_lambdas) if hz_lambdas.shape[0] > 0 else None
    cdef const double* p_st = &st_c[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &en_c[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &al_c[0] if sched_alpha.shape[0] > 0 else NULL
    cdef const double* p_dft = &dft_c[0] if df_t_grid.shape[0] > 0 else NULL
    cdef const double* p_dfv = &dfv_c[0] if n_df_tot > 0 else NULL
    cdef const double* p_hzt = &hzt_c[0] if hz_t_nodes.shape[0] > 0 else NULL
    cdef const double* p_hzl = &hzl_c[0] if hz_lambdas.shape[0] > 0 else NULL

    cdef int s0, s1, d0, d1, h0, h1
    cdef double pv_pos, scen_sum
    cdef double out_vals[8]
    n_eval = n_ub if use_dedup else n_cds

    with nogil:
        _fill_ln_df_c(p_dfv, p_lndf, n_df_tot)
        for k in range(n_cds):
            pos_mult[k] = side_sign[k] * qty[k]

        for s in range(n_scen):
            scen_sum = 0.0
            for b_i in range(n_eval):
                k = ub_ptr[b_i] if use_dedup else b_i
                s0, s1 = sched_offsets[k], sched_offsets[k + 1]
                d0, d1 = df_offsets[k], df_offsets[k + 1]
                h0, h1 = hz_offsets[k], hz_offsets[k + 1]
                _eval_cds_with_shocks_c(
                    p_st + s0, p_en + s0, p_al + s0, s1 - s0,
                    p_dft + d0, p_lndf + d0, d1 - d0,
                    (p_hzt + h0) if h1 > h0 else NULL,
                    (p_hzl + h0) if h1 > h0 else NULL,
                    h1 - h0,
                    tmp_lam,
                    t_prot_start[k], t_prot_end[k], t_settle[k],
                    notional_eff[k], running_coupon[k], recovery_rate[k],
                    acc_alpha[k], base_par_spread[k],
                    rate_shifts_mat[s, r_idx_ptr[k] if has_r_idx else k],
                    spread_shifts_mat[s, sp_idx_ptr[k] if has_sp_idx else k],
                    recovery_shifts_mat[s, rec_idx_ptr[k] if has_rec_idx else k],
                    accrued_on_default[k] != 0, half_day_bias[k] != 0,
                    out_vals,
                )
                if use_dedup:
                    uniq_clean[b_i] = out_vals[7]
                else:
                    pv_pos = out_vals[7] * pos_mult[k]
                    out_v[s, col_idx_ptr[k] if use_col_idx else k] = pv_pos
                    scen_sum += pv_pos
            if use_dedup:
                scen_sum = _scatter_dedup_row_sum_c(out_v, s, n_cds, uniq_clean, i2u_ptr, pos_mult, use_col_idx, col_idx_ptr)
            out_tot[s] = scen_sum

    if max_hz > 64:
        free(tmp_lam)
    if n_df_tot > 256:
        free(p_lndf)
    if n_cds > 256:
        free(uniq_clean)
        free(pos_mult)
    return (np.asarray(out_mat_buf) if use_ext_buf else out_mat, out_tot)



