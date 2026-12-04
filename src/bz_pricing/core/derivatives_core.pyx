# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport exp, log, pow, round
from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as np


cpdef double pu_di1(double rate, int du, bint round_2=True) noexcept nogil:
    """PU teórico do contrato futuro de DI1 (base 252 DU, face R$ 100.000)."""
    if du <= 0:
        return 100000.0
    cdef double pu = 100000.0 / pow(1.0 + rate, du / 252.0)
    if round_2:
        return round(pu * 100.0) / 100.0
    return pu


cpdef double rate_from_pu_di1(double pu, int du) noexcept nogil:
    """Taxa implícita (decimal a.a., 252 DU) a partir do PU do DI1."""
    if du <= 0 or pu <= 0.0:
        return 0.0
    return pow(100000.0 / pu, 252.0 / du) - 1.0


cpdef double dv01_di1(double rate, int du) noexcept nogil:
    """DV01 unitário por contrato de DI1 (variação do PU para +1 bp na taxa)."""
    if du <= 0:
        return 0.0
    return pu_di1(rate, du, False) - pu_di1(rate + 0.0001, du, False)


cpdef double pu_ddi(double rate, int dc, bint round_2=True) noexcept nogil:
    """PU teórico do futuro de Cupom Cambial DDI (base linear ACT/360, face USD 100.000)."""
    if dc <= 0:
        return 100000.0
    cdef double pu = 100000.0 / (1.0 + rate * (dc / 360.0))
    if round_2:
        return round(pu * 100.0) / 100.0
    return pu


cpdef double dv01_ddi(double rate, int dc) noexcept nogil:
    """DV01 unitário em USD do contrato DDI para +1 bp na taxa de cupom."""
    if dc <= 0:
        return 0.0
    return pu_ddi(rate, dc, False) - pu_ddi(rate + 0.0001, dc, False)


cpdef double pu_dap(double rate, int du, bint round_2=True) noexcept nogil:
    """PU teórico do futuro de Cupom de IPCA DAP (base 252 DU exponencial, face 100.000)."""
    if du <= 0:
        return 100000.0
    cdef double pu = 100000.0 / pow(1.0 + rate, du / 252.0)
    if round_2:
        return round(pu * 100.0) / 100.0
    return pu


cpdef double dv01_dap(double rate, int du) noexcept nogil:
    """DV01 unitário (em pontos de VNA) do contrato DAP para +1 bp."""
    if du <= 0:
        return 0.0
    return pu_dap(rate, du, False) - pu_dap(rate + 0.0001, du, False)


cpdef double fair_dol(
    double spot_ptax,
    double r_pre,
    int du_pre,
    double r_cupom,
    int dc_cupom,
) noexcept nogil:
    """Preço teórico do futuro de dólar (DOL/WDO) por paridade de juros (pontos/USD 1.000)."""
    cdef double f_pre = pow(1.0 + r_pre, du_pre / 252.0) if du_pre > 0 else 1.0
    cdef double f_cup = (1.0 + r_cupom * (dc_cupom / 360.0)) if dc_cupom > 0 else 1.0
    return spot_ptax * (f_pre / f_cup)


cpdef double fair_ind(
    double spot_ibov,
    double r_pre,
    int du_pre,
    double div_yield=0.0,
) noexcept nogil:
    """Preço teórico do futuro de Ibovespa (IND/WIN) por custo de carregamento 252 DU."""
    if du_pre <= 0:
        return spot_ibov
    return spot_ibov * pow((1.0 + r_pre) / (1.0 + div_yield), du_pre / 252.0)


cpdef double future_daily_settlement(
    double pu_atual,
    double pu_anterior,
    double multiplier,
    double contracts,
    double direction=1.0,
) noexcept nogil:
    """Ajuste diário B3 de contratos futuros."""
    return (pu_atual - pu_anterior) * multiplier * contracts * direction


cpdef tuple swap_pre_di_mtm(
    double notional,
    double fixed_rate,
    double market_pre_rate,
    int du,
    double di_accrued_factor=1.0,
    double fixed_direction=1.0,
    int du_rem=-1,
):
    """
    Marcação a mercado de Swap DI x Pré (B3).
    `du`: prazo total em DU entre início e vencimento do swap.
    `du_rem`: prazo remanescente em DU da data-base até o vencimento (padrão = `du`).
    `fixed_direction = 1.0` -> ativo na ponta Pré (recebe Pré, paga DI).
    `fixed_direction = -1.0` -> ativo na ponta DI (recebe DI, paga Pré).
    Retorna (mtm, pv_pre, pv_di, dv01_pre).
    """
    cdef int eff_du_rem = du if du_rem < 0 else du_rem
    cdef double df = pow(1.0 + market_pre_rate, eff_du_rem / 252.0) if eff_du_rem > 0 else 1.0
    cdef double fv_pre = notional * pow(1.0 + fixed_rate, du / 252.0) if du > 0 else notional
    cdef double pv_pre = fv_pre / df
    cdef double pv_di = notional * di_accrued_factor
    cdef double mtm = fixed_direction * (pv_pre - pv_di)

    cdef double df_up = pow(1.0 + market_pre_rate + 0.0001, eff_du_rem / 252.0) if eff_du_rem > 0 else 1.0
    cdef double pv_pre_up = fv_pre / df_up
    cdef double dv01_pre = fixed_direction * (pv_pre_up - pv_pre)
    return (mtm, pv_pre, pv_di, dv01_pre)


cpdef double ndf_mtm(
    double notional_usd,
    double strike_brl,
    double spot_ptax,
    double r_pre,
    int du_pre,
    double r_cupom,
    int dc_cupom,
    double direction=1.0,
) noexcept nogil:
    """
    Marcação a mercado de NDF (USD/BRL).
    `direction = 1.0` -> comprado em USD (recebe PTAX - Strike).
    """
    cdef double fwd = fair_dol(spot_ptax, r_pre, du_pre, r_cupom, dc_cupom)
    cdef double df = pow(1.0 + r_pre, du_pre / 252.0) if du_pre > 0 else 1.0
    return direction * notional_usd * (fwd - strike_brl) / df


cpdef tuple price_di1_batch(
    const double[:] rates,
    const int[:] dus,
    const double[:] contracts,
) :
    """Precifica em lote um vetor de contratos DI1 em Cython puro."""
    cdef Py_ssize_t n = rates.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] pus = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] dv01s = np.zeros(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double p, d
    with nogil:
        for i in range(n):
            p = pu_di1(rates[i], dus[i], True)
            d = dv01_di1(rates[i], dus[i])
            pus[i] = p
            dv01s[i] = d * contracts[i]
    return pus, dv01s


cdef inline double _hw_B(double u, double a) noexcept nogil:
    if u <= 0.0:
        return 0.0
    if a > 1e-7:
        return (1.0 - exp(-a * u)) / a
    return u * (1.0 - 0.5 * a * u + (a * a * u * u) / 6.0)


cdef inline double _hw_int_B2(double t, double a) noexcept nogil:
    """Integral de 0 a t de B(u, t)^2 du sob Hull-White 1F."""
    if t <= 0.0:
        return 0.0
    if a > 1e-5:
        return (t - 2.0 * _hw_B(t, a) + _hw_B(t, 2.0 * a)) / (a * a)
    return (t * t * t / 3.0) * (1.0 - 0.75 * a * t + 0.35 * a * a * t * t)


cpdef double sofr_convexity_z_hw(
    double t1,
    double t2,
    double sigma_n,
    double mean_reversion=0.0,
    bint is_in_arrears=True,
) noexcept nogil:
    """
    Expoente de convexidade Z(t1, t2) sob Hull-White 1-Fator (ou Ho-Lee quando mean_reversion -> 0)
    entre o início do período de acúmulo t1 e o vencimento t2 (em anos).
    """
    if sigma_n <= 0.0 or t2 <= 0.0 or t2 <= t1:
        return 0.0
    cdef double t1_eff = t1 if t1 > 0.0 else 0.0
    cdef double delta = t2 - t1_eff
    cdef double a = mean_reversion if mean_reversion > 0.0 else 0.0
    cdef double s2 = sigma_n * sigma_n
    cdef double b_d = _hw_B(delta, a)
    cdef double b_t1 = _hw_B(t1_eff, a)
    cdef double b2_t1 = _hw_B(t1_eff, 2.0 * a)
    cdef double z_fwd = 0.5 * s2 * b_d * b_t1 * b_t1 + s2 * b_d * b_d * b2_t1
    if not is_in_arrears:
        return z_fwd
    cdef double v_acc = s2 * _hw_int_B2(delta, a)
    return z_fwd + v_acc


cpdef double sofr_convexity_adjustment_hw(
    double t1,
    double t2,
    double sigma_n,
    double mean_reversion=0.0,
    double rate_ref=0.0,
    bint is_in_arrears=True,
    bint from_futures_rate=True,
) noexcept nogil:
    """
    Ajuste de convexidade em taxa (F_fut - F_fwd) sob Hull-White 1-Fator para futuros de taxa
    (forward-looking ou composto in-arrears como CME SR3).
    """
    cdef double t1_eff = t1 if t1 > 0.0 else 0.0
    cdef double delta = t2 - t1_eff
    if delta <= 0.0 or sigma_n <= 0.0:
        return 0.0
    cdef double z = sofr_convexity_z_hw(t1_eff, t2, sigma_n, mean_reversion, is_in_arrears)
    cdef double base_term = rate_ref + (1.0 / delta)
    if from_futures_rate:
        return base_term * (1.0 - exp(-z))
    return base_term * (exp(z) - 1.0)


cpdef double sr1_arithmetic_convexity_adj(
    double t1,
    double t2,
    double sigma_n,
    double mean_reversion=0.0,
) noexcept nogil:
    """
    Ajuste de convexidade para o futuro CME SR1 (média aritmética mensal de SOFR),
    correspondente a (sigma^2 / (2 * delta)) * (I(t2, a) - I(t1, a)).
    """
    cdef double t1_eff = t1 if t1 > 0.0 else 0.0
    cdef double delta = t2 - t1_eff
    if delta <= 0.0 or sigma_n <= 0.0:
        return 0.0
    cdef double a = mean_reversion if mean_reversion > 0.0 else 0.0
    cdef double s2 = sigma_n * sigma_n
    return (0.5 * s2 / delta) * (_hw_int_B2(t2, a) - _hw_int_B2(t1_eff, a))


cpdef tuple price_sofr_futures_batch(
    const double[:] t1_arr,
    const double[:] t2_arr,
    const double[:] df_start_arr,
    const double[:] df_end_arr,
    const double[:] accrued_arr,
    const double[:] sigma_n_arr,
    const int[:] is_sr1_arr,
    const double[:] multipliers,
    const double[:] contracts,
    double mean_reversion=0.0,
    const double[:] tau_arr=None,
):
    """Precifica em lote futuros SOFR (SR3 composto e SR1 aritmético) com ajuste de convexidade HW1F."""
    cdef Py_ssize_t n = t1_arr.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_rates = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_prices = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_ca = np.zeros(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_dv01 = np.zeros(n, dtype=np.float64)

    cdef Py_ssize_t i
    cdef bint has_tau = tau_arr is not None
    cdef double t1, t2, tau, df_s, df_e, ratio, base_r, ca, r_fut
    with nogil:
        for i in range(n):
            t1 = t1_arr[i]
            t2 = t2_arr[i]
            tau = tau_arr[i] if has_tau else (t2 - t1)
            if tau <= 1e-12:
                tau = 1e-12
            df_s = df_start_arr[i] if t1 > 0.0 else accrued_arr[i]
            df_e = df_end_arr[i] if df_end_arr[i] > 1e-15 else 1e-15
            ratio = df_s / df_e
            if is_sr1_arr[i]:
                base_r = log(ratio if ratio > 1e-12 else 1e-12) / tau
                ca = sr1_arithmetic_convexity_adj(t1, t2, sigma_n_arr[i], mean_reversion)
            else:
                base_r = (ratio - 1.0) / tau
                ca = sofr_convexity_adjustment_hw(t1, t2, sigma_n_arr[i], mean_reversion, base_r, True, False)
            r_fut = base_r + ca
            out_rates[i] = r_fut
            out_prices[i] = 100.0 * (1.0 - r_fut)
            out_ca[i] = ca
            out_dv01[i] = multipliers[i] * 0.01 * contracts[i]

    return (out_rates, out_prices, out_ca, out_dv01)


cpdef double cme_conversion_factor(
    double coupon_rate,
    int months_to_maturity,
    bint round_to_quarter=True,
    bint round_4=True,
) noexcept nogil:
    """
    Calcula o Fator de Conversão oficial da CME/CBOT (cupom nocional de 6,00% a.a. semestral)
    a partir da taxa de cupom e do prazo remanescente em meses inteiros na data de entrega.
    """
    if months_to_maturity <= 0:
        return 1.0
    cdef int m_round = (months_to_maturity // 3) * 3 if round_to_quarter else months_to_maturity
    cdef int n = m_round // 12
    cdef int z = m_round % 12
    cdef int v = z if z < 7 else (z - 6)
    cdef double a = 1.0 / pow(1.03, (<double>v) / 6.0)
    cdef double b = (coupon_rate * 0.5) * ((6.0 - <double>v) / 6.0)
    cdef int exp_c = (2 * n) if z < 7 else (2 * n + 1)
    cdef double c_term = 1.0 / pow(1.03, <double>exp_c)
    cdef double d = (coupon_rate / 0.06) * (1.0 - c_term)
    cdef double cf = a * (coupon_rate * 0.5 + c_term + d) - b
    if round_4:
        return round(cf * 10000.0) / 10000.0
    return cf


cpdef tuple evaluate_ust_basket_batch(
    double futures_price,
    const double[:] clean_prices,
    const double[:] accrued_settle,
    const double[:] accrued_delivery,
    const double[:] interim_coupon_fv,
    const double[:] conversion_factors,
    const double[:] repo_rates,
    double dc_to_delivery,
):
    """
    Avalia em lote toda a cesta elegível de entrega de um futuro de US Treasury,
    retornando invoice_price, gross_basis, carry, net_basis e implied_repo_rate.
    """
    cdef Py_ssize_t n = clean_prices.shape[0]
    cdef np.ndarray[np.float64_t, ndim=1] out_inv = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_gb = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_carry = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_nb = np.empty(n, dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=1] out_irr = np.empty(n, dtype=np.float64)

    cdef Py_ssize_t i
    cdef double tau_repo = dc_to_delivery / 360.0 if dc_to_delivery > 0.0 else 0.0
    cdef double dirty_s, inv_p, gb, fin_cost, carry, nb, irr

    with nogil:
        for i in range(n):
            dirty_s = clean_prices[i] + accrued_settle[i]
            inv_p = futures_price * conversion_factors[i] + accrued_delivery[i]
            gb = clean_prices[i] - futures_price * conversion_factors[i]
            fin_cost = dirty_s * repo_rates[i] * tau_repo
            carry = (accrued_delivery[i] - accrued_settle[i] + interim_coupon_fv[i]) - fin_cost
            nb = gb - carry
            if dc_to_delivery > 0.0 and dirty_s > 1e-12:
                irr = ((inv_p + interim_coupon_fv[i] - dirty_s) / dirty_s) * (360.0 / dc_to_delivery)
            else:
                irr = 0.0
            out_inv[i] = inv_p
            out_gb[i] = gb
            out_carry[i] = carry
            out_nb[i] = nb
            out_irr[i] = irr

    return (out_inv, out_gb, out_carry, out_nb, out_irr)


cpdef np.ndarray price_di1_scenarios_batch(
    const double[:] base_rates,
    const int[:] dus,
    const double[:] qty,
    const double[:, :] rate_shifts,
    const int[:] r_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """Avalia matriz (n_scen, n_di1) de cenários de DI1 em `nogil` sem alocação `np.tile`."""
    cdef Py_ssize_t n_scen = rate_shifts.shape[0]
    cdef Py_ssize_t n_inst = base_rates.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL
    cdef Py_ssize_t ci, n_cols_out

    if use_ext_buf:
        n_cols_out = out_mat_buf.shape[1]
        if out_mat_buf.shape[0] < n_scen:
            raise ValueError("Buffer de saída insuficiente em price_di1_scenarios_batch.")
        if use_col_idx:
            if col_indices.shape[0] != n_inst:
                raise ValueError("col_indices deve ter tamanho igual a n_inst.")
            col_idx_c = col_indices if col_indices.is_c_contig() else np.ascontiguousarray(col_indices, dtype=np.int32)
            for ci in range(n_inst):
                if col_idx_c[ci] < 0 or col_idx_c[ci] >= n_cols_out:
                    raise IndexError("col_indices fora dos limites do buffer de saída.")
            col_idx_ptr = &col_idx_c[0] if n_inst > 0 else NULL
        elif n_cols_out < n_inst:
            raise ValueError("Buffer de saída insuficiente em price_di1_scenarios_batch.")
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef const int[:] r_idx_c = (r_col_idx if r_col_idx.is_c_contig() else np.ascontiguousarray(r_col_idx, dtype=np.int32)) if has_r_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL

    cdef bint use_dedup = False
    cdef Py_ssize_t n_ub = 0, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    cdef const int *ub_ptr = NULL
    cdef const int *i2u_ptr = NULL
    if uniq_inst_indices is not None and inst_to_uniq is not None:
        n_ub = uniq_inst_indices.shape[0]
        if 0 < n_ub < n_inst and inst_to_uniq.shape[0] == n_inst:
            ub_c = uniq_inst_indices if uniq_inst_indices.is_c_contig() else np.ascontiguousarray(uniq_inst_indices, dtype=np.int32)
            i2u_c = inst_to_uniq if inst_to_uniq.is_c_contig() else np.ascontiguousarray(inst_to_uniq, dtype=np.int32)
            ub_ptr = &ub_c[0]
            i2u_ptr = &i2u_c[0]
            use_dedup = True

    cdef double stack_tau[256]
    cdef double stack_upx[256]
    cdef double *tau_arr = &stack_tau[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *uniq_px = &stack_upx[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    if tau_arr == NULL or uniq_px == NULL:
        if n_inst > 256:
            free(tau_arr); free(uniq_px)
        raise MemoryError("Falha ao alocar tau_arr em price_di1_scenarios_batch.")

    cdef Py_ssize_t s, j
    cdef double r_eff, r_p1, pu, inv_252 = 1.0 / 252.0
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for j in range(n_inst):
            tau_arr[j] = dus[j] * inv_252 if dus[j] > 0 else 0.0
        for s in range(n_scen):
            for b_i in range(n_eval):
                j = ub_ptr[b_i] if use_dedup else b_i
                if dus[j] <= 0:
                    pu = 100000.0
                else:
                    r_eff = base_rates[j] + rate_shifts[s, r_idx_ptr[j] if has_r_idx else j]
                    r_p1 = 1.0 + r_eff
                    if r_p1 > 1e-12:
                        pu = round((100000.0 * exp(-tau_arr[j] * log(r_p1))) * 100.0) / 100.0
                    else:
                        pu = pu_di1(r_eff, dus[j], True)
                if use_dedup:
                    uniq_px[b_i] = pu
                else:
                    out_v[s, col_idx_ptr[j] if use_col_idx else j] = pu * qty[j]
            if use_dedup:
                if use_col_idx:
                    for j in range(n_inst):
                        out_v[s, col_idx_ptr[j]] = uniq_px[i2u_ptr[j]] * qty[j]
                else:
                    for j in range(n_inst):
                        out_v[s, j] = uniq_px[i2u_ptr[j]] * qty[j]
    if n_inst > 256:
        free(tau_arr); free(uniq_px)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat


cpdef np.ndarray price_sofr_futures_scenarios_batch(
    const double[:] t1_arr,
    const double[:] t2_arr,
    const double[:] df_start_arr,
    const double[:] df_end_arr,
    const double[:] accrued_arr,
    const double[:] sigma_n_arr,
    const int[:] is_sr1_arr,
    const double[:] multipliers,
    const double[:] qty_arr,
    const double[:] tau_arr,
    const double[:, :] rate_shifts,
    double mean_reversion=0.0,
    const int[:] r_col_idx=None,
    const int[:] uniq_inst_indices=None,
    const int[:] inst_to_uniq=None,
    const int[:] col_indices=None,
    double[:, :] out_mat_buf=None,
):
    """Avalia matriz (n_scen, n_sofr) de cenários SOFR em `nogil` sem alocação `np.tile`."""
    cdef Py_ssize_t n_scen = rate_shifts.shape[0]
    cdef Py_ssize_t n_inst = t1_arr.shape[0]
    cdef bint use_ext_buf = out_mat_buf is not None
    cdef bint use_col_idx = use_ext_buf and (col_indices is not None)
    cdef np.ndarray[np.float64_t, ndim=2] out_mat
    cdef double[:, :] out_v
    cdef const int[:] col_idx_c
    cdef const int *col_idx_ptr = NULL
    cdef Py_ssize_t ci, n_cols_out

    if use_ext_buf:
        n_cols_out = out_mat_buf.shape[1]
        if out_mat_buf.shape[0] < n_scen:
            raise ValueError("Buffer de saída insuficiente em price_sofr_futures_scenarios_batch.")
        if use_col_idx:
            if col_indices.shape[0] != n_inst:
                raise ValueError("col_indices deve ter tamanho igual a n_inst.")
            col_idx_c = col_indices if col_indices.is_c_contig() else np.ascontiguousarray(col_indices, dtype=np.int32)
            for ci in range(n_inst):
                if col_idx_c[ci] < 0 or col_idx_c[ci] >= n_cols_out:
                    raise IndexError("col_indices fora dos limites do buffer de saída.")
            col_idx_ptr = &col_idx_c[0] if n_inst > 0 else NULL
        elif n_cols_out < n_inst:
            raise ValueError("Buffer de saída insuficiente em price_sofr_futures_scenarios_batch.")
        out_v = out_mat_buf
        if n_scen == 0 or n_inst == 0:
            return np.asarray(out_mat_buf)
    else:
        out_mat = np.empty((n_scen, n_inst), dtype=np.float64)
        if n_scen == 0 or n_inst == 0:
            return out_mat
        out_v = out_mat

    cdef bint has_r_idx = r_col_idx is not None
    cdef const int[:] r_idx_c = (r_col_idx if r_col_idx.is_c_contig() else np.ascontiguousarray(r_col_idx, dtype=np.int32)) if has_r_idx else None
    cdef const int *r_idx_ptr = &r_idx_c[0] if has_r_idx else NULL

    cdef bint use_dedup = False
    cdef Py_ssize_t n_ub = 0, b_i, n_eval
    cdef const int[:] ub_c
    cdef const int[:] i2u_c
    cdef const int *ub_ptr = NULL
    cdef const int *i2u_ptr = NULL
    if uniq_inst_indices is not None and inst_to_uniq is not None:
        n_ub = uniq_inst_indices.shape[0]
        if 0 < n_ub < n_inst and inst_to_uniq.shape[0] == n_inst:
            ub_c = uniq_inst_indices if uniq_inst_indices.is_c_contig() else np.ascontiguousarray(uniq_inst_indices, dtype=np.int32)
            i2u_c = inst_to_uniq if inst_to_uniq.is_c_contig() else np.ascontiguousarray(inst_to_uniq, dtype=np.int32)
            ub_ptr = &ub_c[0]
            i2u_ptr = &i2u_c[0]
            use_dedup = True

    cdef double stack_tau[256]
    cdef double stack_inv_tau[256]
    cdef double stack_br[256]
    cdef double stack_ca[256]
    cdef double stack_inv_d[256]
    cdef double stack_scale[256]
    cdef double stack_upx[256]
    cdef double *tau_eff_arr = &stack_tau[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *inv_tau_arr = &stack_inv_tau[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *base_ratio_arr = &stack_br[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *ca_const_arr = &stack_ca[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *inv_delta_arr = &stack_inv_d[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *scale_arr = &stack_scale[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    cdef double *uniq_px = &stack_upx[0] if n_inst <= 256 else <double *>malloc(n_inst * sizeof(double))
    if (tau_eff_arr == NULL or inv_tau_arr == NULL or base_ratio_arr == NULL or
            ca_const_arr == NULL or inv_delta_arr == NULL or scale_arr == NULL or uniq_px == NULL):
        if n_inst > 256:
            free(tau_eff_arr); free(inv_tau_arr); free(base_ratio_arr)
            free(ca_const_arr); free(inv_delta_arr); free(scale_arr); free(uniq_px)
        raise MemoryError("Falha ao alocar buffers em price_sofr_futures_scenarios_batch.")

    cdef Py_ssize_t s, j
    cdef double t1, t2, t1_p, delta, tau, df_s_raw, df_e_base, denom, df_e, ratio, base_r, ca, z_j, fut_px
    n_eval = n_ub if use_dedup else n_inst

    with nogil:
        for j in range(n_inst):
            t1 = t1_arr[j]
            t2 = t2_arr[j]
            tau = tau_arr[j]
            if tau <= 1e-12:
                tau = 1e-12
            tau_eff_arr[j] = tau
            inv_tau_arr[j] = 1.0 / tau
            df_s_raw = df_start_arr[j]
            df_e_base = df_end_arr[j] if df_end_arr[j] > 1e-15 else 1e-15
            base_ratio_arr[j] = df_s_raw / df_e_base
            scale_arr[j] = multipliers[j] * qty_arr[j]
            if is_sr1_arr[j]:
                ca_const_arr[j] = sr1_arithmetic_convexity_adj(t1, t2, sigma_n_arr[j], mean_reversion)
                inv_delta_arr[j] = 0.0
            else:
                t1_p = t1 if t1 > 0.0 else 0.0
                delta = t2 - t1_p
                if delta > 0.0 and sigma_n_arr[j] > 0.0:
                    z_j = sofr_convexity_z_hw(t1_p, t2, sigma_n_arr[j], mean_reversion, True)
                    ca_const_arr[j] = exp(z_j) - 1.0
                    inv_delta_arr[j] = 1.0 / delta
                else:
                    ca_const_arr[j] = 0.0
                    inv_delta_arr[j] = 0.0

        for s in range(n_scen):
            for b_i in range(n_eval):
                j = ub_ptr[b_i] if use_dedup else b_i
                tau = tau_eff_arr[j]
                df_s_raw = df_start_arr[j]
                denom = base_ratio_arr[j] + rate_shifts[s, r_idx_ptr[j] if has_r_idx else j] * tau
                if denom < 1e-12:
                    denom = 1e-12
                df_e = df_s_raw / denom
                if df_e < 1e-15:
                    df_e = 1e-15
                if t1_arr[j] > 0.0:
                    ratio = df_s_raw / df_e
                else:
                    ratio = accrued_arr[j] / df_e
                if is_sr1_arr[j]:
                    base_r = log(ratio if ratio > 1e-12 else 1e-12) * inv_tau_arr[j]
                    ca = ca_const_arr[j]
                else:
                    base_r = (ratio - 1.0) * inv_tau_arr[j]
                    ca = (base_r + inv_delta_arr[j]) * ca_const_arr[j]
                fut_px = 100.0 * (1.0 - (base_r + ca))
                if use_dedup:
                    uniq_px[b_i] = fut_px
                else:
                    out_v[s, col_idx_ptr[j] if use_col_idx else j] = fut_px * scale_arr[j]
            if use_dedup:
                if use_col_idx:
                    for j in range(n_inst):
                        out_v[s, col_idx_ptr[j]] = uniq_px[i2u_ptr[j]] * scale_arr[j]
                else:
                    for j in range(n_inst):
                        out_v[s, j] = uniq_px[i2u_ptr[j]] * scale_arr[j]

    if n_inst > 256:
        free(tau_eff_arr); free(inv_tau_arr); free(base_ratio_arr)
        free(ca_const_arr); free(inv_delta_arr); free(scale_arr); free(uniq_px)
    return np.asarray(out_mat_buf) if use_ext_buf else out_mat
