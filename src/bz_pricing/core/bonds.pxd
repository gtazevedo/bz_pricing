# cython: language_level=3

from bz_pricing.core.curves cimport Curve

cdef class Bond:
    cpdef double present_value(self, Curve curve) except *
    cpdef list cashflow_details(self, Curve curve)

cdef class GenericCashflowBond(Bond):
    cdef const double[::1] _times
    cdef const double[::1] _cashflows
    cdef int _n_flows
    cdef double _day_count_basis
    cdef int _compounding
    cdef int _freq
    cdef int _df_trunc_decimals
    cdef int _flow_trunc_decimals
    cdef int _pv_trunc_decimals
    cdef bint _use_curve_conventions
    cdef tuple _evaluate(self, Curve curve, bint collect_details=*)
    cpdef double present_value(self, Curve curve) except *
    cpdef double duration(self, Curve curve) except *
    cpdef double macaulay_duration(self, Curve curve) except *
    cpdef double modified_duration(self, Curve curve) except *
    cpdef double dv01(self, Curve curve) except *
    cpdef double convexity(self, Curve curve) except *
    cpdef dict risk_metrics(self, Curve curve)
    cpdef list cashflow_details(self, Curve curve)

cdef class LTN(Bond):
    cdef int _du
    cdef double _face_value
    cpdef double present_value(self, Curve curve) except *
    cpdef double duration(self, Curve curve) except *
    cpdef double dv01(self, Curve curve) except *
    cpdef list cashflow_details(self, Curve curve)

cdef class NTNF(Bond):
    cdef const int[:] _coupon_dus
    cdef int _n_coupons
    cdef double _coupon_rate
    cdef double _face_value
    cdef double _rounded_coupon
    cdef tuple _evaluate(self, Curve curve, bint collect_details=*)
    cpdef double present_value(self, Curve curve) except *
    cpdef double duration(self, Curve curve) except *
    cpdef double modified_duration(self, Curve curve) except *
    cpdef double dv01(self, Curve curve) except *
    cpdef list cashflow_details(self, Curve curve)

cdef class LFT(Bond):
    cdef int _du
    cpdef double cotacao(self, Curve agio_curve) except *
    cpdef double present_value(self, Curve agio_curve, double vna=*, Curve selic_curve=*) except *
    cpdef double duration(self, Curve agio_curve) except *
    cpdef double dv01(self, Curve agio_curve, double vna) except *
    cpdef list cashflow_details(self, Curve agio_curve, double vna=*)

cdef class _IndexedCouponBond(Bond):
    cdef const int[:] _coupon_dus
    cdef int _n_coupons
    cdef double _coupon_rate
    cdef double _coupon_factor
    cdef tuple _evaluate(self, Curve real_curve, double vna=*, bint collect_details=*)
    cpdef double cotacao(self, Curve real_curve) except *
    cpdef double present_value(self, Curve real_curve, double vna=*, Curve inflation_curve=*, double base_vna=*, int du_inflation=*) except *
    cpdef double duration(self, Curve real_curve) except *
    cpdef double modified_duration(self, Curve real_curve) except *
    cpdef double dv01(self, Curve real_curve, double vna=*) except *
    cpdef list cashflow_details(self, Curve real_curve, double vna=*)

cdef class NTNB(_IndexedCouponBond):
    pass

cdef class NTNBP(Bond):
    cdef int _du
    cpdef double cotacao(self, Curve real_curve) except *
    cpdef double present_value(self, Curve real_curve, double vna=*, Curve inflation_curve=*, double base_vna=*, int du_inflation=*) except *
    cpdef double duration(self, Curve real_curve) except *
    cpdef double modified_duration(self, Curve real_curve) except *
    cpdef double dv01(self, Curve real_curve, double vna=*) except *
    cpdef list cashflow_details(self, Curve real_curve, double vna=*)

cdef class NTNC(_IndexedCouponBond):
    pass
