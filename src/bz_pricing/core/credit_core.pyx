# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport pow, trunc, round, exp, log, fabs, fmax
from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as np

from bz_pricing.core.conventions cimport EXPONENTIAL_B3
from bz_pricing.core.discount cimport (
    compounding_factor_c,
    convexity_weight_c,
    modified_duration_weight_c,
)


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
    cdef double di_d_rem, f_pct_acum, f_cupom, f_cupom_raw, r_cupom
    cdef double f_di_p, f_spr_rem, f_spr_p
    cdef double valor_fluxo, pv_val, base_amort, p_val
    cdef double total_pv = 0.0, sum_du_pv = 0.0, sum_t_pv = 0.0
    cdef double sum_dmod_pv = 0.0, sum_conv_pv = 0.0, t_ano

    with nogil:
        for i in range(n):
            du = du_desc[i]
            ev = event_code[i]
            p_val = perc[i]
            r_desc = r_desc_arr[i]

            if is_di:
                r_di = r_di_arr[i]
                f_di_acum = pow(1.0 + r_di, du / 252.0)
                if is_pct_di:
                    di_d = pow(1.0 + r_di, 1.0 / 252.0) - 1.0
                    df_val = trunc(pow(1.0 + di_d * r_desc, du) * 1e14) / 1e14
                else:
                    df_val = trunc((f_di_acum * pow(1.0 + r_desc, du / 252.0)) * 1e14) / 1e14
                if du > 0:
                    taxa_desc_eff = pow(df_val, 252.0 / du) - 1.0
                else:
                    taxa_desc_eff = 0.0
            else:
                df_val = compounding_factor_c(r_desc, du / 252.0, EXPONENTIAL_B3, 1, 14)
                taxa_desc_eff = r_desc

            if ev == 0:
                if is_di:
                    if is_pct_di:
                        f_pct_acum = pow(1.0 + di_d * multiplicador_di, du)
                        if prev_du_di == 0:
                            f_cupom = (fator_acruado_di * f_pct_acum) - 1.0
                        else:
                            f_cupom = (f_pct_acum / prev_f_di) - 1.0
                        r_cupom = multiplicador_di
                        prev_du_di = du
                        prev_f_di = f_pct_acum
                    else:
                        r_cupom = (p_val / 100.0) if p_val > 0.0 else coupon_rate
                        if prev_du_di == 0:
                            f_spr_rem = pow(1.0 + r_cupom, du / 252.0)
                            f_cupom = (fator_acruado_di * f_di_acum * f_spr_rem) - 1.0
                        else:
                            du_p = du - prev_du_di
                            f_di_p = f_di_acum / prev_f_di
                            f_spr_p = pow(1.0 + r_cupom, du_p / 252.0)
                            f_cupom = (f_di_p * f_spr_p) - 1.0
                        prev_du_di = du
                        prev_f_di = f_di_acum
                else:
                    r_cupom = (p_val / 100.0) if p_val > 0.0 else coupon_rate
                    f_cupom_raw = pow(1.0 + r_cupom, yf_period[i]) - 1.0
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
            t_ano = du / 252.0
            sum_du_pv += du * pv_val
            sum_t_pv += t_ano * pv_val
            sum_dmod_pv += (t_ano / (1.0 + taxa_desc_eff)) * pv_val
            sum_conv_pv += ((t_ano * (t_ano + 1.0)) / ((1.0 + taxa_desc_eff) * (1.0 + taxa_desc_eff))) * pv_val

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
    cdef double comp_f
    for i in range(n):
        comp_f = compounding_factor_c(rate, du_arr[i] / day_count_basis, compounding, freq, -1)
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
            df_val = compounding_factor_c(r_desc, t_ano, compounding, freq, df_trunc_decimals) if du > 0 else 1.0
            pv_val = fl / df_val
            out_df[i] = df_val
            out_pv[i] = pv_val

            total_pv += pv_val
            sum_du_pv += du * pv_val
            sum_t_pv += t_ano * pv_val
            sum_dmod_pv += modified_duration_weight_c(t_ano, r_desc, compounding, freq) * pv_val
            sum_conv_pv += convexity_weight_c(t_ano, r_desc, compounding, freq) * pv_val

    cdef double pu = 0.0 if n == 0 else (trunc(total_pv * value_scale) / value_scale)
    cdef double dur_du = 0.0, dur_anos = 0.0, d_mod = 0.0, dv01 = 0.0, conv = 0.0
    if total_pv > 0.0:
        dur_du = trunc((sum_du_pv / total_pv) * 100.0) / 100.0
        dur_anos = sum_t_pv / total_pv
        d_mod = sum_dmod_pv / total_pv
        dv01 = pu * d_mod * 0.0001
        conv = sum_conv_pv / total_pv

    return (out_df, out_pv, (pu, dur_du, dur_anos, d_mod, dv01, conv))


cdef inline double _interp_df_loglinear(
    double t,
    const double* t_grid,
    const double* df_grid,
    int n_grid,
) noexcept nogil:
    """Interpola o fator de desconto log-linearmente em taxas contínuas a termo constantes."""
    if t <= 0.0 or n_grid <= 0:
        return 1.0
    if n_grid == 1:
        if t_grid[0] <= 1e-12:
            return df_grid[0]
        return exp(log(fmax(1e-15, df_grid[0])) * (t / t_grid[0]))
    if t <= t_grid[0]:
        if t_grid[0] <= 1e-12:
            return df_grid[0]
        return exp(log(fmax(1e-15, df_grid[0])) * (t / t_grid[0]))

    cdef int lo = 0
    cdef int hi = n_grid - 2
    cdef int mid
    cdef double t0, t1, dt, l0, l1
    if t >= t_grid[n_grid - 1]:
        t0 = t_grid[n_grid - 2]
        t1 = t_grid[n_grid - 1]
        dt = t1 - t0
        if dt <= 1e-12:
            return df_grid[n_grid - 1]
        l0 = log(fmax(1e-15, df_grid[n_grid - 2]))
        l1 = log(fmax(1e-15, df_grid[n_grid - 1]))
        return exp(l1 + ((l1 - l0) / dt) * (t - t1))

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
                return df_grid[mid]
            l0 = log(fmax(1e-15, df_grid[mid]))
            l1 = log(fmax(1e-15, df_grid[mid + 1]))
            return exp(l0 + (l1 - l0) * ((t - t0) / dt))
    return df_grid[n_grid - 1]


cdef inline double _survival_pw_ptr(
    double t,
    const double* hz_t,
    const double* hz_lam,
    int n_hz,
) noexcept nogil:
    """Probabilidade de sobrevivência sob intensidade de default constante por partes."""
    if t <= 0.0 or n_hz <= 0:
        return 1.0
    cdef double integral = 0.0
    cdef double t_prev = 0.0
    cdef double dt, lam
    cdef int i
    for i in range(n_hz):
        lam = hz_lam[i] if hz_lam[i] > 0.0 else 0.0
        if t <= hz_t[i]:
            integral += lam * (t - t_prev)
            return exp(-integral)
        dt = hz_t[i] - t_prev
        if dt > 0.0:
            integral += lam * dt
        t_prev = hz_t[i]
    lam = hz_lam[n_hz - 1] if hz_lam[n_hz - 1] > 0.0 else 0.0
    integral += lam * (t - t_prev)
    return exp(-integral)


cdef inline void _isda_segment_integrals(
    double t0,
    double t1,
    double t_start_period,
    double period_len,
    double df0,
    double df1,
    double q0,
    double q1,
    double dt_bias,
    double* out_prot,
    double* out_acc,
) noexcept nogil:
    """
    Integração exata ISDA em sub-intervalo [t0, t1] onde taxa a termo e hazard rate são constantes.
    Calcula integral(DF(t)*(-dQ(t))) e integral(((t - t_start_period + dt_bias)/period_len)*DF(t)*(-dQ(t))).
    """
    cdef double dt = t1 - t0
    if dt <= 1e-14:
        out_prot[0] = 0.0
        out_acc[0] = 0.0
        return

    cdef double q0_s = fmax(1e-15, q0)
    cdef double q1_s = fmax(1e-15, q1)
    cdef double df0_s = fmax(1e-15, df0)
    cdef double df1_s = fmax(1e-15, df1)
    cdef double f = -log(df1_s / df0_s) / dt
    cdef double lam = fmax(0.0, -log(q1_s / q0_s) / dt)
    cdef double k = f + lam
    cdef double kdt = k * dt
    cdef double dq0 = df0_s * q0_s
    cdef double dq1 = df1_s * q1_s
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


cdef void _cds_legs_isda_c(
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* df_vals,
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
    cdef double prot_int = 0.0
    cdef double fee_survival_sum = 0.0
    cdef double fee_accrual_sum = 0.0
    cdef double t_low, t_high, t_cur, t_nxt
    cdef double t_s, t_e, alpha_j, period_len
    cdef double df0, df1, q0, q1, seg_prot, seg_acc
    cdef double prot_start_eff = t_prot_start if t_prot_start > 0.0 else 0.0
    cdef double prot_end_eff = t_prot_end
    cdef int j, i_df, i_hz

    if prot_end_eff > prot_start_eff + 1e-13:
        t_cur = prot_start_eff
        i_df = 0
        i_hz = 0
        df0 = _interp_df_loglinear(t_cur, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_cur)
        q0 = _survival_pw_ptr(t_cur, hz_t_nodes, hz_lambdas, n_hz)
        while t_cur < prot_end_eff - 1e-13:
            t_nxt = _next_event_time_cursor(t_cur, prot_end_eff, df_t_grid, n_df, &i_df, hz_t_nodes, n_hz, &i_hz)
            df1 = _interp_df_loglinear(t_nxt, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_nxt)
            q1 = _survival_pw_ptr(t_nxt, hz_t_nodes, hz_lambdas, n_hz)
            _isda_segment_integrals(t_cur, t_nxt, t_cur, 1.0, df0, df1, q0, q1, 0.0, &seg_prot, &seg_acc)
            prot_int += seg_prot
            t_cur = t_nxt
            df0 = df1
            q0 = q1

    for j in range(n_periods):
        t_s = sched_t_start[j]
        t_e = sched_t_end[j]
        alpha_j = sched_alpha[j]
        if t_e <= 1e-13:
            continue
        df1 = _interp_df_loglinear(t_e, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_e)
        q1 = _survival_pw_ptr(t_e, hz_t_nodes, hz_lambdas, n_hz)
        fee_survival_sum += alpha_j * df1 * q1

        if accrued_on_default:
            t_low = prot_start_eff if prot_start_eff > t_s else t_s
            t_high = prot_end_eff if prot_end_eff < t_e else t_e
            if j == n_periods - 1 and prot_end_eff > t_high:
                t_high = prot_end_eff
            period_len = (t_high - t_s) if j == n_periods - 1 else (t_e - t_s)
            if t_high > t_low + 1e-13 and period_len > 1e-12:
                t_cur = t_low
                i_df = 0
                i_hz = 0
                df0 = _interp_df_loglinear(t_cur, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_cur)
                q0 = _survival_pw_ptr(t_cur, hz_t_nodes, hz_lambdas, n_hz)
                while t_cur < t_high - 1e-13:
                    t_nxt = _next_event_time_cursor(t_cur, t_high, df_t_grid, n_df, &i_df, hz_t_nodes, n_hz, &i_hz)
                    df1 = _interp_df_loglinear(t_nxt, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_nxt)
                    q1 = _survival_pw_ptr(t_nxt, hz_t_nodes, hz_lambdas, n_hz)
                    _isda_segment_integrals(
                        t_cur, t_nxt, t_s, period_len, df0, df1, q0, q1, dt_bias, &seg_prot, &seg_acc
                    )
                    fee_accrual_sum += alpha_j * seg_acc
                    t_cur = t_nxt
                    df0 = df1
                    q0 = q1

    cdef double prot_leg_pv = lgd * notional * prot_int
    cdef double unit_dirty = fee_survival_sum + fee_accrual_sum
    cdef double df_stl_eff = _interp_df_loglinear(t_settle, df_t_grid, df_vals, n_df) * exp(-rate_shift * t_settle)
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
    const double* df_vals,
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
        df_t_grid, df_vals, n_df,
        hz_t, hz_l, 1,
        t_prot_start, t_prot_end, t_settle,
        1.0, running_coupon, recovery_rate, acc_alpha, rate_shift,
        accrued_on_default, half_day_bias, out_vals,
    )
    return out_vals[5]


cdef double _solve_flat_hazard_c(
    double target_spread,
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* df_vals,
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
    cdef double lo = 0.0
    cdef double hi = fmax(0.05, 3.0 * guess)
    cdef double f_lo = -target_spread
    cdef double f_hi = _cds_par_spread_flat_c(
        hi, sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, df_vals, n_df, t_prot_start, t_prot_end, t_settle,
        running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
    ) - target_spread
    cdef int it
    for it in range(16):
        if f_hi >= 0.0:
            break
        hi *= 2.0
        f_hi = _cds_par_spread_flat_c(
            hi, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        ) - target_spread

    cdef double mid, f_mid, sec
    cdef double prev = hi
    cdef double f_prev = f_hi
    cdef double cur = guess if (guess > lo and guess < hi) else 0.5 * (lo + hi)
    cdef double f_cur = _cds_par_spread_flat_c(
        cur, sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, df_vals, n_df, t_prot_start, t_prot_end, t_settle,
        running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
    ) - target_spread
    if f_cur < 0.0:
        lo = cur
        f_lo = f_cur
    else:
        hi = cur
        f_hi = f_cur

    for it in range(60):
        if fabs(f_cur) <= 1e-13 or (hi - lo) <= 1e-13:
            return cur
        if fabs(f_cur - f_prev) > 1e-15:
            sec = cur - f_cur * (cur - prev) / (f_cur - f_prev)
        else:
            sec = 0.5 * (lo + hi)
        if sec <= lo + 0.05 * (hi - lo) or sec >= hi - 0.05 * (hi - lo):
            mid = 0.5 * (lo + hi)
        else:
            mid = sec
        f_mid = _cds_par_spread_flat_c(
            mid, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        ) - target_spread
        prev = cur
        f_prev = f_cur
        cur = mid
        f_cur = f_mid
        if f_mid < 0.0:
            lo = mid
            f_lo = f_mid
        else:
            hi = mid
            f_hi = f_mid
    return 0.5 * (lo + hi)


cdef void _eval_cds_with_shocks_c(
    const double* sched_t_start,
    const double* sched_t_end,
    const double* sched_alpha,
    int n_periods,
    const double* df_t_grid,
    const double* df_vals,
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
    cdef double delta_lam, base_sp_cur, sp_try, lo_d, hi_d, mid_d

    if n_hz <= 1 and base_par_spread >= 0.0 and (hz_lambdas_base == NULL or spread_shift != 0.0):
        lam_flat = _solve_flat_hazard_c(
            target_sp, sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, t_prot_start, t_prot_end, t_settle,
            running_coupon, rec_eff, acc_alpha, rate_shift, accrued_on_default, half_day_bias,
        )
        hz_t_single[0] = t_prot_end if t_prot_end > 1.0 else 1.0
        hz_l_single[0] = lam_flat
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, hz_t_single, hz_l_single, 1,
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
            df_t_grid, df_vals, n_df, hz_t_single, hz_l_single, 1,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        return

    if fabs(spread_shift) <= 1e-15:
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, hz_t_nodes, hz_lambdas_base, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        return

    # Curva piecewise-flat multi-pilar: ajusta delta_lam para deslocar o par spread exatamente em spread_shift
    _cds_legs_isda_c(
        sched_t_start, sched_t_end, sched_alpha, n_periods,
        df_t_grid, df_vals, n_df, hz_t_nodes, hz_lambdas_base, n_hz,
        t_prot_start, t_prot_end, t_settle,
        notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
        accrued_on_default, half_day_bias, out_vals,
    )
    base_sp_cur = out_vals[5]
    target_sp = fmax(0.0, base_sp_cur + spread_shift)
    delta_lam = spread_shift / lgd
    lo_d = delta_lam - fmax(0.02, 2.0 * fabs(delta_lam))
    hi_d = delta_lam + fmax(0.02, 2.0 * fabs(delta_lam))

    for it in range(25):
        mid_d = delta_lam if it == 0 else 0.5 * (lo_d + hi_d)
        for j in range(n_hz):
            tmp_lam[j] = fmax(0.0, hz_lambdas_base[j] + mid_d)
        _cds_legs_isda_c(
            sched_t_start, sched_t_end, sched_alpha, n_periods,
            df_t_grid, df_vals, n_df, hz_t_nodes, tmp_lam, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional_eff, running_coupon, rec_eff, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
        sp_try = out_vals[5]
        if fabs(sp_try - target_sp) <= 1e-12:
            break
        if it == 0:
            if sp_try < target_sp:
                lo_d = mid_d
            else:
                hi_d = mid_d
        else:
            if sp_try < target_sp:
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
):
    """
    Calcula as pernas de proteção e prêmio de um CDS pelo modelo padrão ISDA em Cython (`nogil`).
    Retorna `(prot_leg_pv, fee_dirty_pv, fee_clean_pv, accrued_pv, rpv01, par_spread, dirty_npv_buyer, clean_npv_buyer)`.
    """
    cdef int n_periods = <int>sched_t_start.shape[0]
    cdef int n_df = <int>df_t_grid.shape[0]
    cdef int n_hz = <int>hz_t_nodes.shape[0]
    cdef const double* p_s = &sched_t_start[0] if n_periods > 0 else NULL
    cdef const double* p_e = &sched_t_end[0] if n_periods > 0 else NULL
    cdef const double* p_a = &sched_alpha[0] if n_periods > 0 else NULL
    cdef const double* p_dft = &df_t_grid[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &df_vals[0] if n_df > 0 else NULL
    cdef const double* p_hzt = &hz_t_nodes[0] if n_hz > 0 else NULL
    cdef const double* p_hzl = &hz_lambdas[0] if n_hz > 0 else NULL
    cdef double out_vals[8]

    with nogil:
        _cds_legs_isda_c(
            p_s, p_e, p_a, n_periods,
            p_dft, p_dfv, n_df, p_hzt, p_hzl, n_hz,
            t_prot_start, t_prot_end, t_settle,
            notional, running_coupon, recovery_rate, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias, out_vals,
        )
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
):
    """Resolve a intensidade de default constante equivalente ao spread par cotado em Cython (`nogil`)."""
    cdef int n_periods = <int>sched_t_start.shape[0]
    cdef int n_df = <int>df_t_grid.shape[0]
    cdef const double* p_s = &sched_t_start[0] if n_periods > 0 else NULL
    cdef const double* p_e = &sched_t_end[0] if n_periods > 0 else NULL
    cdef const double* p_a = &sched_alpha[0] if n_periods > 0 else NULL
    cdef const double* p_dft = &df_t_grid[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &df_vals[0] if n_df > 0 else NULL
    cdef double lam
    with nogil:
        lam = _solve_flat_hazard_c(
            target_spread, p_s, p_e, p_a, n_periods,
            p_dft, p_dfv, n_df,
            t_prot_start, t_prot_end, t_settle,
            running_coupon, recovery_rate, acc_alpha, rate_shift,
            accrued_on_default, half_day_bias,
        )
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
    cdef const double* p_dft = &df_t_grid[0] if n_df > 0 else NULL
    cdef const double* p_dfv = &df_vals[0] if n_df > 0 else NULL
    cdef const double* hz_t_ptr = &pillar_t_nodes[0]
    cdef double[:] lam_v = out_lam
    cdef double* hz_l_ptr = &lam_v[0]

    cdef Py_ssize_t m
    cdef int s_i, e_i, n_per, it
    cdef double target_sp, lgd, lo, hi, mid, cur, prev, f_cur, f_prev, f_mid, sec
    cdef double t_ps, t_pe, t_st, a_alp
    cdef double out_vals[8]
    cdef const double* p_st = &sched_t_start[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &sched_t_end[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &sched_alpha[0] if sched_alpha.shape[0] > 0 else NULL

    lgd = fmax(1e-6, 1.0 - recovery_rate)
    with nogil:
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

            lo = 0.0
            cur = target_sp / lgd if m == 0 else lam_v[m - 1]
            if cur <= 1e-8:
                cur = target_sp / lgd
            hi = fmax(0.10, 4.0 * fmax(cur, target_sp / lgd))

            lam_v[m] = hi
            _cds_legs_isda_c(
                p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                p_dft, p_dfv, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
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
                    p_dft, p_dfv, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
                    t_ps, t_pe, t_st, 1.0, running_coupon, recovery_rate, a_alp, 0.0,
                    accrued_on_default, half_day_bias, out_vals,
                )
                f_prev = out_vals[5] - target_sp
            prev = hi

            lam_v[m] = cur
            _cds_legs_isda_c(
                p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                p_dft, p_dfv, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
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
                if fabs(f_cur - f_prev) > 1e-15:
                    sec = cur - f_cur * (cur - prev) / (f_cur - f_prev)
                else:
                    sec = 0.5 * (lo + hi)
                if sec <= lo + 0.05 * (hi - lo) or sec >= hi - 0.05 * (hi - lo):
                    mid = 0.5 * (lo + hi)
                else:
                    mid = sec
                lam_v[m] = mid
                _cds_legs_isda_c(
                    p_st + s_i, p_en + s_i, p_al + s_i, n_per,
                    p_dft, p_dfv, n_df, hz_t_ptr, hz_l_ptr, <int>(m + 1),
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

    cdef int max_hz = 1
    cdef Py_ssize_t k
    for k in range(n_cds):
        if hz_offsets[k + 1] - hz_offsets[k] > max_hz:
            max_hz = hz_offsets[k + 1] - hz_offsets[k]
    cdef double* tmp_lam = <double *>malloc(max_hz * sizeof(double))
    if tmp_lam == NULL:
        raise MemoryError("Falha ao alocar buffer temporário em price_cds_batch.")

    cdef const double* p_st = &sched_t_start[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &sched_t_end[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &sched_alpha[0] if sched_alpha.shape[0] > 0 else NULL
    cdef const double* p_dft = &df_t_grid[0] if df_t_grid.shape[0] > 0 else NULL
    cdef const double* p_dfv = &df_vals[0] if df_vals.shape[0] > 0 else NULL
    cdef const double* p_hzt = &hz_t_nodes[0] if hz_t_nodes.shape[0] > 0 else NULL
    cdef const double* p_hzl = &hz_lambdas[0] if hz_lambdas.shape[0] > 0 else NULL

    cdef int s0, s1, d0, d1, h0, h1
    cdef double sgn, sh_r, sh_s, sh_rec
    cdef double base_vals[8]
    cdef double bump_sp_vals[8]
    cdef double bump_r_vals[8]

    with nogil:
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
                p_dft + d0, p_dfv + d0, d1 - d0,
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
                    p_dft + d0, p_dfv + d0, d1 - d0,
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
                    p_dft + d0, p_dfv + d0, d1 - d0,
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

    free(tmp_lam)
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
):
    """
    Reavalia uma carteira CDS/CDX sob matriz 2D de cenários de juros, spreads e recuperação
    em Cython (`nogil`), retornando `(pv_matrix, total_by_scenario)`.
    """
    cdef Py_ssize_t n_scen = rate_shifts_mat.shape[0]
    cdef Py_ssize_t n_cds = notional_eff.shape[0]
    cdef np.ndarray[np.float64_t, ndim=2] out_mat = np.zeros((n_scen, n_cds), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_tot = np.zeros(n_scen, dtype=np.float64)
    if n_scen == 0 or n_cds == 0:
        return (out_mat, out_tot)

    cdef int max_hz = 1
    cdef Py_ssize_t k, s
    for k in range(n_cds):
        if hz_offsets[k + 1] - hz_offsets[k] > max_hz:
            max_hz = hz_offsets[k + 1] - hz_offsets[k]
    cdef double* tmp_lam = <double *>malloc(max_hz * sizeof(double))
    if tmp_lam == NULL:
        raise MemoryError("Falha ao alocar buffer temporário em price_cds_scenarios_batch.")

    cdef const double* p_st = &sched_t_start[0] if sched_t_start.shape[0] > 0 else NULL
    cdef const double* p_en = &sched_t_end[0] if sched_t_end.shape[0] > 0 else NULL
    cdef const double* p_al = &sched_alpha[0] if sched_alpha.shape[0] > 0 else NULL
    cdef const double* p_dft = &df_t_grid[0] if df_t_grid.shape[0] > 0 else NULL
    cdef const double* p_dfv = &df_vals[0] if df_vals.shape[0] > 0 else NULL
    cdef const double* p_hzt = &hz_t_nodes[0] if hz_t_nodes.shape[0] > 0 else NULL
    cdef const double* p_hzl = &hz_lambdas[0] if hz_lambdas.shape[0] > 0 else NULL

    cdef int s0, s1, d0, d1, h0, h1
    cdef double pv_pos, scen_sum
    cdef double out_vals[8]

    with nogil:
        for s in range(n_scen):
            scen_sum = 0.0
            for k in range(n_cds):
                s0, s1 = sched_offsets[k], sched_offsets[k + 1]
                d0, d1 = df_offsets[k], df_offsets[k + 1]
                h0, h1 = hz_offsets[k], hz_offsets[k + 1]
                _eval_cds_with_shocks_c(
                    p_st + s0, p_en + s0, p_al + s0, s1 - s0,
                    p_dft + d0, p_dfv + d0, d1 - d0,
                    (p_hzt + h0) if h1 > h0 else NULL,
                    (p_hzl + h0) if h1 > h0 else NULL,
                    h1 - h0,
                    tmp_lam,
                    t_prot_start[k], t_prot_end[k], t_settle[k],
                    notional_eff[k], running_coupon[k], recovery_rate[k],
                    acc_alpha[k], base_par_spread[k],
                    rate_shifts_mat[s, k], spread_shifts_mat[s, k], recovery_shifts_mat[s, k],
                    accrued_on_default[k] != 0, half_day_bias[k] != 0,
                    out_vals,
                )
                pv_pos = side_sign[k] * out_vals[7] * qty[k]
                out_mat[s, k] = pv_pos
                scen_sum += pv_pos
            out_tot[s] = scen_sum

    free(tmp_lam)
    return (out_mat, out_tot)



