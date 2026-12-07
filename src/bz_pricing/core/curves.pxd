# cython: language_level=3

from bz_pricing.core.interpolators cimport Interpolator

cdef class Curve:
    cdef int _round_decimals
    cdef bint _is_trunc
    cdef double _day_count_basis
    cdef int _compounding
    cdef int _freq
    cdef bint _has_convention
    cpdef double get_rate(self, double t, double t_sec=*) except *
    cpdef double discount_factor(self, double t, double t_sec=*) except *
    cpdef get_rates(self, const double[:] t_arr, const double[:] t_sec_arr=*)
    cpdef discount_factors(self, const double[:] t_arr, const double[:] t_sec_arr=*)

cdef class FlatCurve(Curve):
    cdef double _rate
    
cdef class AdditiveCurve(Curve):
    cdef list _curves
    
cdef class MultiplicativeCurve(Curve):
    cdef Curve _curve
    cdef double _scalar
    
cdef class SimpleCurve(Curve):
    cdef const double[::1] _t_nodes
    cdef const double[::1] _y_nodes
    cdef const double[::1] _t_sec_nodes
    cdef int _n_nodes
    cdef Interpolator _interpolator
    cdef bint _requires_t_sec
    
cdef class ComplexCurve(Curve):
    cdef const double[::1] _t_nodes
    cdef const double[::1] _y_nodes
    cdef const double[::1] _t_sec_nodes
    cdef int _n_nodes
    cdef list _interpolators # Lista de objetos Interpolator para cada tranche

cdef class InflationCurve(Curve):
    cdef Curve _nominal_curve
    cdef Curve _real_curve

cdef class ConvenienceYieldCurve(Curve):
    cdef double _spot_price
    cdef Curve _futures_curve
    cdef Curve _pre_curve
    cdef SimpleCurve _interp_curve

cdef class SpreadCurve(Curve):
    cdef Curve _curve_a
    cdef Curve _curve_b

cdef class NelsonSiegelCurve(Curve):
    cdef double _beta0
    cdef double _beta1
    cdef double _beta2
    cdef double _lambda1
    cpdef double instantaneous_forward(self, double t) except *
    cpdef double discount_factor(self, double t, double t_sec=*) except *

cdef class SvenssonCurve(Curve):
    cdef double _beta0
    cdef double _beta1
    cdef double _beta2
    cdef double _beta3
    cdef double _lambda1
    cdef double _lambda2
    cpdef double instantaneous_forward(self, double t) except *
    cpdef double discount_factor(self, double t, double t_sec=*) except *

cdef class BloombergConvenienceYieldCurve(Curve):
    cdef double _spot_price
    cdef Curve _pre_curve
    cdef const double[::1] _t_nodes
    cdef const double[::1] _fwd_nodes
    cdef const double[::1] _r_cont_nodes
    cdef const double[::1] _d_pv_nodes
    cdef const double[::1] _y_cont_nodes
    cdef const double[::1] _season_weights
    cdef const double[::1] _ex_div_times
    cdef const double[::1] _ex_div_weights
    cdef const double[::1] _ex_div_r_cont
    cdef const double[::1] _ex_div_pv_weights
    cdef const double[::1] _decl_div_times
    cdef const double[::1] _decl_div_amounts
    cdef const double[::1] _decl_div_r_cont
    cdef const double[::1] _decl_div_pv
    cdef int _n_nodes
    cdef int _n_bins
    cdef int _n_ex
    cdef int _n_decl
    cdef bint _is_index
    cdef double _start_bin_frac
    cdef int _pre_compounding
    cdef double _long_fwd_yield
    cdef dict _diagnostics
    cdef double _get_pre_cont(self, double t, double t_sec, double tau) except *
    cdef double _fwd_at_with_pre(self, double t, double tau, double r_c) noexcept nogil
    cpdef double forward_price(self, double t, double t_sec=*) except *
    cpdef double cumulative_dividend_yield(self, double t, double t_sec=*) except *
    cpdef cumulative_dividend_yields(self, const double[:] t_arr, const double[:] t_sec_arr=*)
    cpdef double cash_dividend_pv(self, double t, double t_sec=*) except *
    cpdef double cash_dividend_fv(self, double t, double t_sec=*) except *
    cpdef double borrow_cost_rate(self, double t, double t_sec=*) except *

cpdef double cum_seasonality_exact(const double[:] weights, double t_a, double t_b, double start_bin_frac=*)

cpdef list extract_linear360_knot_indices(const double[:] dcs, const double[:] rates, double tolerance=*)
