# cython: language_level=3

from libc.math cimport (
    exp as _libm_exp,
    log as _libm_log,
    pow as _libm_pow,
    round as _libm_round,
    trunc as _libm_trunc,
)

from bz_pricing.core.conventions cimport (
    DayCountConvention,
    CompoundingType,
    BUS_252,
    ACT_360,
    ACT_365,
    THIRTY_360,
    ACT_ACT,
    BUS_252_COLOMBIA,
    BUS_252_MEXICO,
    EXPONENTIAL_B3,
    SIMPLE_LINEAR,
    COMPOUND_ANNUAL,
    CONTINUOUS,
)

cpdef int coerce_compounding(object compounding) except -1
cpdef str compounding_name(int compounding)
cpdef int coerce_day_count(object convention) except -1
cpdef double day_count_basis_from_enum(int dc) except -1.0
cpdef double resolve_day_count_basis(object convention) except -1.0

cdef double apply_precision_c(double val, int decimals, bint is_trunc) noexcept nogil
cdef double compounding_factor_c(double rate, double tau, int compounding, int freq, int trunc_decimals) noexcept nogil
cdef double discount_factor_c(double rate, double tau, int compounding, int freq, int trunc_decimals) noexcept nogil
cdef double rate_to_ln_df_c(double rate, double tau, int compounding, int freq) noexcept nogil
cdef double ln_df_to_rate_c(double ln_df, double tau, int compounding, int freq) noexcept nogil
cdef double modified_duration_weight_c(double tau, double rate, int compounding, int freq) noexcept nogil
cdef double convexity_weight_c(double tau, double rate, int compounding, int freq) noexcept nogil

cdef extern from *:
    """
    static const double BZ_POW10_TABLE[16] = {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
        1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15
    };
    """
    const double BZ_POW10_TABLE[16]


cdef inline double _pow10_c(int d) noexcept nogil:
    if 0 <= d < 16:
        return BZ_POW10_TABLE[d]
    return _libm_pow(10.0, d)


cdef inline double apply_precision_inline_c(double val, int decimals, bint is_trunc) noexcept nogil:
    if decimals < 0:
        return val
    cdef double scale = _pow10_c(decimals)
    if is_trunc:
        return _libm_trunc(val * scale) / scale
    return _libm_round(val * scale) / scale


cdef inline double compounding_factor_inline_c(
    double rate,
    double tau,
    int compounding,
    int freq,
    int trunc_decimals,
) noexcept nogil:
    if tau <= 0.0:
        return 1.0
    cdef double f, k, base
    if compounding == EXPONENTIAL_B3:
        base = 1.0 + rate
        f = _libm_exp(tau * _libm_log(base if base > 1e-12 else 1e-12))
    elif compounding == SIMPLE_LINEAR:
        f = 1.0 + rate * tau
    elif compounding == CONTINUOUS:
        f = _libm_exp(rate * tau)
    else:
        k = <double>(freq if freq > 0 else 1)
        base = 1.0 + rate / k
        f = _libm_exp((k * tau) * _libm_log(base if base > 1e-12 else 1e-12))
    if trunc_decimals >= 0:
        f = apply_precision_inline_c(f, trunc_decimals, True)
    return f


cdef inline double discount_factor_inline_c(
    double rate,
    double tau,
    int compounding,
    int freq,
    int trunc_decimals,
) noexcept nogil:
    if tau <= 0.0:
        return 1.0
    if trunc_decimals < 0 and compounding == CONTINUOUS:
        return _libm_exp(-rate * tau)
    cdef double f = compounding_factor_inline_c(rate, tau, compounding, freq, trunc_decimals)
    return 1.0 / (f if f > 1e-15 else 1e-15)


cdef inline double rate_to_ln_df_inline_c(double rate, double tau, int compounding, int freq) noexcept nogil:
    if tau <= 0.0:
        return 0.0
    cdef double k
    if compounding == CONTINUOUS:
        return -rate * tau
    if compounding == SIMPLE_LINEAR:
        if 1.0 + rate * tau <= 1e-12:
            return -rate * tau
        return -_libm_log(1.0 + rate * tau)
    if compounding == EXPONENTIAL_B3:
        if 1.0 + rate <= 1e-12:
            return -rate * tau
        return -tau * _libm_log(1.0 + rate)
    k = <double>(freq if freq > 0 else 1)
    if 1.0 + rate / k <= 1e-12:
        return -rate * tau
    return -(k * tau) * _libm_log(1.0 + rate / k)


cdef inline double ln_df_to_rate_inline_c(double ln_df, double tau, int compounding, int freq) noexcept nogil:
    if tau <= 1e-12:
        return 0.0
    cdef double df, k
    if compounding == CONTINUOUS:
        return -ln_df / tau
    if compounding == SIMPLE_LINEAR:
        df = _libm_exp(ln_df)
        return (1.0 / df - 1.0) / tau
    if compounding == EXPONENTIAL_B3:
        return _libm_exp(-ln_df / tau) - 1.0
    k = <double>(freq if freq > 0 else 1)
    return k * (_libm_exp(-ln_df / (k * tau)) - 1.0)


cdef inline double modified_duration_weight_inline_c(double tau, double rate, int compounding, int freq) noexcept nogil:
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


cdef inline double convexity_weight_inline_c(double tau, double rate, int compounding, int freq) noexcept nogil:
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
    object compounding=*,
    int freq=*,
    int trunc_decimals=*,
) except *

cpdef double discount_factor(
    double rate,
    double tau,
    object compounding=*,
    int freq=*,
    int trunc_decimals=*,
) except *

cpdef double df_from_zero_rate(
    double rate,
    double t,
    double basis,
    object compounding=*,
    int freq=*,
) except *

cpdef double zero_rate_from_df(
    double df,
    double t,
    double basis,
    object compounding=*,
    int freq=*,
) except *

cpdef tuple evaluate_cashflows_rates(
    const double[:] times,
    const double[:] cashflows,
    const double[:] rates,
    double day_count_basis=*,
    int compounding=*,
    int freq=*,
    int df_trunc_decimals=*,
    int flow_precision_decimals=*,
    bint flow_is_trunc=*,
    int pv_precision_decimals=*,
    bint pv_is_trunc=*,
    bint collect_details=*,
)

cpdef tuple evaluate_cashflows_flat_rate(
    const double[:] times,
    const double[:] cashflows,
    double rate,
    double day_count_basis=*,
    int compounding=*,
    int freq=*,
    int df_trunc_decimals=*,
    int flow_precision_decimals=*,
    bint flow_is_trunc=*,
    int pv_precision_decimals=*,
    bint pv_is_trunc=*,
)
