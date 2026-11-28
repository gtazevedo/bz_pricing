# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from enum import IntEnum
from libc.math cimport exp, fabs, log, pow, round, trunc

from bz_pricing.core.conventions cimport (
    ACT_360,
    ACT_365,
    ACT_ACT,
    BUS_252,
    BUS_252_COLOMBIA,
    BUS_252_MEXICO,
    COMPOUND_ANNUAL,
    CONTINUOUS,
    CompoundingType,
    DayCountConvention,
    EXPONENTIAL_B3,
    SIMPLE_LINEAR,
    THIRTY_360,
)


DayCount = IntEnum(
    "DayCount",
    {
        "BUS_252": BUS_252,
        "ACT_360": ACT_360,
        "ACT_365": ACT_365,
        "THIRTY_360": THIRTY_360,
        "ACT_ACT": ACT_ACT,
        "BUS_252_COLOMBIA": BUS_252_COLOMBIA,
        "BUS_252_MEXICO": BUS_252_MEXICO,
    },
)
DayCount.__doc__ = "Convenções de contagem de dias espelhando o enum nativo DayCountConvention."

Compounding = IntEnum(
    "Compounding",
    {
        "EXPONENTIAL_B3": EXPONENTIAL_B3,
        "SIMPLE_LINEAR": SIMPLE_LINEAR,
        "COMPOUND_ANNUAL": COMPOUND_ANNUAL,
        "CONTINUOUS": CONTINUOUS,
    },
)
Compounding.__doc__ = "Regimes de capitalização espelhando o enum nativo CompoundingType."


cpdef int coerce_compounding(object compounding) except -1:
    """Converte nome textual ou enum de regime de capitalização para o inteiro CompoundingType."""
    cdef int val
    if isinstance(compounding, bool):
        raise ValueError(f"Regime de capitalização inválido: {compounding}")
    if isinstance(compounding, int):
        val = <int>compounding
        if 0 <= val <= 3:
            return val
        raise ValueError(f"Código numérico inválido para regime de capitalização: {compounding}")
    if compounding is None:
        raise ValueError("Regime de capitalização não pode ser None.")
    cdef str c = str(compounding).strip().lower()
    if c in ("continuous", "cont"):
        return CONTINUOUS
    if c in ("simple", "simple_linear", "linear"):
        return SIMPLE_LINEAR
    if c in ("exponential", "exponential_b3", "exponential_252", "exp_252", "b3"):
        return EXPONENTIAL_B3
    if c in ("compounded", "compound", "compound_annual", "annual", "semiannual"):
        return COMPOUND_ANNUAL
    raise ValueError(f"Regime de capitalização inválido: {compounding}")


cpdef str compounding_name(int compounding):
    """Retorna o identificador textual canônico associado ao código CompoundingType."""
    if compounding == EXPONENTIAL_B3:
        return "exponential"
    if compounding == SIMPLE_LINEAR:
        return "simple"
    if compounding == COMPOUND_ANNUAL:
        return "compound"
    if compounding == CONTINUOUS:
        return "continuous"
    raise ValueError(f"Código de capitalização inválido: {compounding}")


cpdef int coerce_day_count(object convention) except -1:
    """Converte convenção textual, numérica ou enum para DayCountConvention."""
    cdef int val
    cdef double fval
    if isinstance(convention, bool):
        raise ValueError(f"Convenção de contagem de dias inválida: {convention}")
    if isinstance(convention, DayCount) or (isinstance(convention, int) and 0 <= <int>convention <= 6):
        return <int>convention
    if isinstance(convention, str):
        c = str(convention).strip().upper().replace(" ", "_")
        if c in ("BUS/252", "DU/252", "BUS_252"):
            return BUS_252
        if c in ("ACT/360", "DC/360", "MONEY_MARKET_360", "ACT_360"):
            return ACT_360
        if c in ("ACT/365", "ACT/365F", "ACT/365_FIXED", "DC/365", "ACT_365"):
            return ACT_365
        if c in ("30/360", "30/360_US", "THIRTY_360"):
            return THIRTY_360
        if c in ("ACT/ACT", "ACT/ACT_ISDA", "ACT/ACT_ICMA", "ACT/ACT_ISMA", "ACT_ACT", "ICMA", "ISMA"):
            return ACT_ACT
        if c in ("BUS_252_COLOMBIA", "BUS/252_COLOMBIA"):
            return BUS_252_COLOMBIA
        if c in ("BUS_252_MEXICO", "BUS/252_MEXICO"):
            return BUS_252_MEXICO
        raise ValueError(f"Convenção de contagem de dias não suportada: {convention}")
    if isinstance(convention, (int, float)):
        fval = float(convention)
        if fabs(fval - 252.0) < 1e-6:
            return BUS_252
        if fabs(fval - 360.0) < 1e-6:
            return ACT_360
        if fabs(fval - 365.0) < 1e-6:
            return ACT_365
        if fabs(fval - 365.25) < 1e-6:
            return ACT_ACT
    raise ValueError(f"Convenção de contagem de dias não suportada: {convention}")


cpdef double day_count_basis_from_enum(int dc) except -1.0:
    """Retorna a base numérica anual correspondente ao código DayCountConvention."""
    if dc == BUS_252 or dc == BUS_252_COLOMBIA or dc == BUS_252_MEXICO:
        return 252.0
    if dc == ACT_360 or dc == THIRTY_360:
        return 360.0
    if dc == ACT_365:
        return 365.0
    if dc == ACT_ACT:
        return 365.25
    raise ValueError(f"Código DayCountConvention inválido: {dc}")


cpdef double resolve_day_count_basis(object convention) except -1.0:
    """Resolve a base numérica anual a partir de string, enum DayCount ou divisor positivo."""
    cdef double val
    cdef str conv
    if isinstance(convention, bool):
        raise ValueError("day_count_basis não pode ser booleano.")
    if isinstance(convention, str):
        conv = str(convention).strip().upper().replace(" ", "_")
        if conv in ("BUS/252", "DU/252", "BUS_252", "BUS_252_COLOMBIA", "BUS/252_COLOMBIA", "BUS_252_MEXICO", "BUS/252_MEXICO"):
            return 252.0
        if conv in ("ACT/360", "DC/360", "MONEY_MARKET_360", "ACT_360", "30/360", "30/360_US", "THIRTY_360"):
            return 360.0
        if conv in ("ACT/365", "ACT/365F", "ACT/365_FIXED", "DC/365", "ACT_365"):
            return 365.0
        if conv in ("ACT/ACT", "ACT/ACT_ISDA", "ACT/ACT_ICMA", "ACT/ACT_ISMA", "ACT_ACT", "ICMA", "ISMA"):
            return 365.25
        raise ValueError(f"Convenção de contagem de dias não suportada: {convention}")
    if isinstance(convention, DayCount) or (isinstance(convention, int) and 0 <= <int>convention <= 6):
        return day_count_basis_from_enum(<int>convention)
    if isinstance(convention, (int, float)):
        val = float(convention)
        if val <= 0.0:
            raise ValueError("day_count_basis deve ser positivo.")
        return val
    raise ValueError(f"Convenção de contagem de dias não suportada: {convention}")


cdef double apply_precision_c(double val, int decimals, bint is_trunc) noexcept nogil:
    """Aplica truncamento ou arredondamento decimal quando decimals >= 0."""
    if decimals < 0:
        return val
    cdef double scale = pow(10.0, decimals)
    if is_trunc:
        return trunc(val * scale) / scale
    return round(val * scale) / scale


cdef double compounding_factor_c(
    double rate,
    double tau,
    int compounding,
    int freq,
    int trunc_decimals,
) noexcept nogil:
    """Calcula o fator de capitalização bruto para a fração de ano tau no regime especificado."""
    if tau <= 0.0:
        return 1.0
    cdef double f, k, base
    if compounding == EXPONENTIAL_B3:
        base = 1.0 + rate
        f = pow(base if base > 1e-12 else 1e-12, tau)
    elif compounding == SIMPLE_LINEAR:
        f = 1.0 + rate * tau
    elif compounding == CONTINUOUS:
        f = exp(rate * tau)
    else:
        k = <double>(freq if freq > 0 else 1)
        base = 1.0 + rate / k
        f = pow(base if base > 1e-12 else 1e-12, k * tau)
    if trunc_decimals >= 0:
        f = apply_precision_c(f, trunc_decimals, True)
    return f


cdef double discount_factor_c(
    double rate,
    double tau,
    int compounding,
    int freq,
    int trunc_decimals,
) noexcept nogil:
    """Calcula o fator de desconto P/F = 1 / F(r, tau) para a fração de ano tau."""
    if tau <= 0.0:
        return 1.0
    if trunc_decimals < 0 and compounding == CONTINUOUS:
        return exp(-rate * tau)
    cdef double f = compounding_factor_c(rate, tau, compounding, freq, trunc_decimals)
    return 1.0 / (f if f > 1e-15 else 1e-15)


cdef double rate_to_ln_df_c(double rate, double tau, int compounding, int freq) noexcept nogil:
    """Converte a taxa anualizada para o logaritmo natural do fator de desconto."""
    if tau <= 0.0:
        return 0.0
    cdef double k
    if compounding == CONTINUOUS:
        return -rate * tau
    if compounding == SIMPLE_LINEAR:
        if 1.0 + rate * tau <= 1e-12:
            return -rate * tau
        return -log(1.0 + rate * tau)
    if compounding == EXPONENTIAL_B3:
        if 1.0 + rate <= 1e-12:
            return -rate * tau
        return -tau * log(1.0 + rate)
    k = <double>(freq if freq > 0 else 1)
    if 1.0 + rate / k <= 1e-12:
        return -rate * tau
    return -(k * tau) * log(1.0 + rate / k)


cdef double ln_df_to_rate_c(double ln_df, double tau, int compounding, int freq) noexcept nogil:
    """Converte o logaritmo natural do fator de desconto para a taxa anualizada no regime alvo."""
    if tau <= 1e-12:
        return 0.0
    cdef double df, k
    if compounding == CONTINUOUS:
        return -ln_df / tau
    if compounding == SIMPLE_LINEAR:
        df = exp(ln_df)
        return (1.0 / df - 1.0) / tau
    if compounding == EXPONENTIAL_B3:
        return exp(-ln_df / tau) - 1.0
    k = <double>(freq if freq > 0 else 1)
    return k * (exp(-ln_df / (k * tau)) - 1.0)


cdef double modified_duration_weight_c(double tau, double rate, int compounding, int freq) noexcept nogil:
    """Retorna -d(DF)/dr / DF para o cálculo de duration modificada em anos no regime informado."""
    cdef double k, denom
    if tau <= 0.0:
        return 0.0
    if compounding == CONTINUOUS:
        return tau
    if compounding == SIMPLE_LINEAR:
        denom = 1.0 + rate * tau
        return tau / (denom if denom > 1e-12 else 1e-12)
    if compounding == EXPONENTIAL_B3:
        denom = 1.0 + rate
        return tau / (denom if denom > 1e-12 else 1e-12)
    k = <double>(freq if freq > 0 else 1)
    denom = 1.0 + rate / k
    return tau / (denom if denom > 1e-12 else 1e-12)


cdef double convexity_weight_c(double tau, double rate, int compounding, int freq) noexcept nogil:
    """Retorna d2(DF)/dr2 / DF para o cálculo de convexidade analítica em anos^2 no regime informado."""
    cdef double k, denom
    if tau <= 0.0:
        return 0.0
    if compounding == CONTINUOUS:
        return tau * tau
    if compounding == SIMPLE_LINEAR:
        denom = 1.0 + rate * tau
        if denom <= 1e-12:
            denom = 1e-12
        return (2.0 * tau * tau) / (denom * denom)
    if compounding == EXPONENTIAL_B3:
        denom = 1.0 + rate
        if denom <= 1e-12:
            denom = 1e-12
        return (tau * (tau + 1.0)) / (denom * denom)
    k = <double>(freq if freq > 0 else 1)
    denom = 1.0 + rate / k
    if denom <= 1e-12:
        denom = 1e-12
    return (tau * (tau + 1.0 / k)) / (denom * denom)


cpdef double compounding_factor(
    double rate,
    double tau,
    object compounding=EXPONENTIAL_B3,
    int freq=1,
    int trunc_decimals=-1,
) except *:
    """Calcula o fator de capitalização bruto para a fração de ano tau."""
    cdef int comp = coerce_compounding(compounding)
    return compounding_factor_c(rate, tau, comp, freq, trunc_decimals)


cpdef double discount_factor(
    double rate,
    double tau,
    object compounding=EXPONENTIAL_B3,
    int freq=1,
    int trunc_decimals=-1,
) except *:
    """Calcula o fator de desconto P/F para a fração de ano tau."""
    cdef int comp = coerce_compounding(compounding)
    return discount_factor_c(rate, tau, comp, freq, trunc_decimals)


cpdef double df_from_zero_rate(
    double rate,
    double t,
    double basis,
    object compounding="continuous",
    int freq=1,
) except *:
    """Calcula o fator de desconto a partir de taxa zero anualizada, prazo t e base anual."""
    if basis <= 0.0:
        raise ValueError("day_count_basis deve ser estritamente positivo.")
    cdef double tau = t / basis
    if tau <= 0.0:
        return 1.0
    cdef int comp = coerce_compounding(compounding)
    return discount_factor_c(rate, tau, comp, freq, -1)


cpdef double zero_rate_from_df(
    double df,
    double t,
    double basis,
    object compounding="continuous",
    int freq=1,
) except *:
    """Converte fator de desconto em taxa zero anualizada no regime e base especificados."""
    if df <= 0.0:
        raise ValueError("Fator de desconto deve ser estritamente positivo.")
    if basis <= 0.0:
        raise ValueError("day_count_basis deve ser estritamente positivo.")
    cdef double tau = t / basis
    if tau <= 1e-12:
        return 0.0
    cdef int comp = coerce_compounding(compounding)
    return ln_df_to_rate_c(log(df), tau, comp, freq)


cpdef tuple evaluate_cashflows_rates(
    const double[:] times,
    const double[:] cashflows,
    const double[:] rates,
    double day_count_basis=252.0,
    int compounding=EXPONENTIAL_B3,
    int freq=1,
    int df_trunc_decimals=-1,
    int flow_precision_decimals=-1,
    bint flow_is_trunc=True,
    int pv_precision_decimals=-1,
    bint pv_is_trunc=True,
    bint collect_details=False,
):
    """
    Avalia em passagem única valor presente, durations, DV01 e convexidade de um vetor de fluxos
    com taxas por vértice na convenção e precisão informadas.
    """
    cdef Py_ssize_t n = times.shape[0]
    if cashflows.shape[0] != n or rates.shape[0] != n:
        raise ValueError("Arrays times, cashflows e rates devem possuir a mesma dimensão.")
    if day_count_basis <= 0.0:
        raise ValueError("day_count_basis deve ser estritamente positivo.")

    cdef Py_ssize_t i
    cdef double t, cf, r, tau, comp_f, pv_i
    cdef double total_pv = 0.0
    cdef double sum_t_pv = 0.0
    cdef double sum_mod_pv = 0.0
    cdef double sum_conv_pv = 0.0
    cdef list details = [] if collect_details else None

    if collect_details:
        for i in range(n):
            t = times[i]
            if t <= 0.0:
                continue
            cf = cashflows[i]
            r = rates[i]
            tau = t / day_count_basis
            comp_f = compounding_factor_c(r, tau, compounding, freq, df_trunc_decimals)
            pv_i = apply_precision_c(cf / comp_f, flow_precision_decimals, flow_is_trunc)
            total_pv += pv_i
            sum_t_pv += t * pv_i
            sum_mod_pv += modified_duration_weight_c(tau, r, compounding, freq) * pv_i
            sum_conv_pv += convexity_weight_c(tau, r, compounding, freq) * pv_i
            details.append((t, cf, r, comp_f, pv_i))
    else:
        with nogil:
            for i in range(n):
                t = times[i]
                if t <= 0.0:
                    continue
                cf = cashflows[i]
                r = rates[i]
                tau = t / day_count_basis
                comp_f = compounding_factor_c(r, tau, compounding, freq, df_trunc_decimals)
                pv_i = apply_precision_c(cf / comp_f, flow_precision_decimals, flow_is_trunc)
                total_pv += pv_i
                sum_t_pv += t * pv_i
                sum_mod_pv += modified_duration_weight_c(tau, r, compounding, freq) * pv_i
                sum_conv_pv += convexity_weight_c(tau, r, compounding, freq) * pv_i

    cdef double pv_out = apply_precision_c(total_pv, pv_precision_decimals, pv_is_trunc)
    cdef double dur_periods = 0.0
    cdef double mac_dur = 0.0
    cdef double mod_dur = 0.0
    cdef double dv01 = 0.0
    cdef double convexity = 0.0
    if total_pv > 0.0:
        dur_periods = sum_t_pv / total_pv
        mac_dur = dur_periods / day_count_basis
        mod_dur = sum_mod_pv / total_pv
        dv01 = pv_out * mod_dur * 1e-4
        convexity = sum_conv_pv / total_pv

    return (pv_out, dur_periods, mac_dur, mod_dur, dv01, convexity, details)


cpdef tuple evaluate_cashflows_flat_rate(
    const double[:] times,
    const double[:] cashflows,
    double rate,
    double day_count_basis=252.0,
    int compounding=EXPONENTIAL_B3,
    int freq=1,
    int df_trunc_decimals=-1,
    int flow_precision_decimals=-1,
    bint flow_is_trunc=True,
    int pv_precision_decimals=-1,
    bint pv_is_trunc=True,
):
    """
    Avalia em passagem única valor presente, durations, DV01 e convexidade de um vetor de fluxos
    sob taxa escalar única na convenção e precisão informadas.
    """
    cdef Py_ssize_t n = times.shape[0]
    if cashflows.shape[0] != n:
        raise ValueError("Arrays times e cashflows devem possuir a mesma dimensão.")
    if day_count_basis <= 0.0:
        raise ValueError("day_count_basis deve ser estritamente positivo.")

    cdef int eff_freq = freq if freq > 0 else 1
    if compounding == COMPOUND_ANNUAL and (1.0 + rate / <double>eff_freq) <= 0.0:
        raise ValueError("Taxa inválida: 1 + rate/freq deve ser positivo.")
    if compounding == EXPONENTIAL_B3 and (1.0 + rate) <= 0.0:
        raise ValueError("Taxa inválida: 1 + rate deve ser positivo.")

    cdef Py_ssize_t i
    cdef int err_code = 0
    cdef double t, cf, tau, comp_f, pv_i
    cdef double total_pv = 0.0
    cdef double sum_t_pv = 0.0
    cdef double sum_mod_pv = 0.0
    cdef double sum_conv_pv = 0.0

    with nogil:
        for i in range(n):
            t = times[i]
            if t <= 0.0:
                continue
            cf = cashflows[i]
            tau = t / day_count_basis
            if compounding == SIMPLE_LINEAR and (1.0 + rate * tau) <= 0.0:
                err_code = 1
                break
            comp_f = compounding_factor_c(rate, tau, compounding, eff_freq, df_trunc_decimals)
            pv_i = apply_precision_c(cf / comp_f, flow_precision_decimals, flow_is_trunc)
            total_pv += pv_i
            sum_t_pv += t * pv_i
            sum_mod_pv += modified_duration_weight_c(tau, rate, compounding, eff_freq) * pv_i
            sum_conv_pv += convexity_weight_c(tau, rate, compounding, eff_freq) * pv_i

    if err_code == 1:
        raise ValueError("Taxa inválida: 1 + rate * tau deve ser positivo.")

    cdef double pv_out = apply_precision_c(total_pv, pv_precision_decimals, pv_is_trunc)
    cdef double dur_periods = 0.0
    cdef double mac_dur = 0.0
    cdef double mod_dur = 0.0
    cdef double dv01 = 0.0
    cdef double convexity = 0.0
    if total_pv > 0.0:
        dur_periods = sum_t_pv / total_pv
        mac_dur = dur_periods / day_count_basis
        mod_dur = sum_mod_pv / total_pv
        dv01 = pv_out * mod_dur * 1e-4
        convexity = sum_conv_pv / total_pv

    return (pv_out, dur_periods, mac_dur, mod_dur, dv01, convexity)
