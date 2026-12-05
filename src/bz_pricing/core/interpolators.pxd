# cython: language_level=3
from bz_pricing.core.conventions cimport DayCountConvention, CompoundingType

cdef enum ExtrapolationType:
    EXTRAP_FLAT = 0
    EXTRAP_FLAT_FORWARD = 1
    EXTRAP_LINEAR = 2

cdef class Interpolator:
    cdef int _extrap_left
    cdef int _extrap_right
    cdef double interpolate(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=*, const double *t_sec_nodes=*) except *
    cdef double interpolate_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double t_sec=*, const double *t_sec_nodes=*) noexcept nogil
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
    ) noexcept nogil


cdef class LogLinearDiscountInterpolator(Interpolator):
    cdef double _day_count_basis
    cdef int _compounding
    cdef int _freq
    cdef void _eval_ln_df_and_fwd_c(self, double t, const double *t_nodes, const double *y_nodes, int n_nodes, double *out_ln_df, double *out_fwd) noexcept nogil
    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *


cdef class LogCubicDiscountInterpolator(Interpolator):
    cdef double _day_count_basis
    cdef int _compounding
    cdef int _freq
    cdef int _cached_n
    cdef int _cached_m
    cdef double *_cached_t
    cdef double *_cached_y
    cdef double *_xs
    cdef double *_ys
    cdef double *_h
    cdef double *_d
    cdef double *_slopes
    cdef void _ensure_cache(self, const double *t_nodes, const double *y_nodes, int n_nodes) except *
    cdef void _eval_cached_c(self, double t, const double *y_nodes, int n_nodes, double *out_ln_df, double *out_fwd) noexcept nogil
    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *


cdef class MonotoneConvexInterpolator(Interpolator):
    cdef double _day_count_basis
    cdef int _compounding
    cdef int _freq
    cdef bint _enforce_positivity
    cdef int _cached_n
    cdef int _cached_m
    cdef double *_cached_t
    cdef double *_cached_y
    cdef double *_taus
    cdef double *_zcum
    cdef double *_fd
    cdef double *_fnodes
    cdef void _ensure_cache(self, const double *t_nodes, const double *y_nodes, int n_nodes) except *
    cdef void _eval_cached_c(self, double t, const double *y_nodes, int n_nodes, double *out_ln_df, double *out_fwd) noexcept nogil
    cpdef double forward_rate(self, double t, const double[:] t_nodes, const double[:] y_nodes) except *
