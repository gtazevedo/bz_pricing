# cython: language_level=3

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
