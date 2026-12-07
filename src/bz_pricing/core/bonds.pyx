# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
from libc.math cimport pow, round

from bz_pricing.core.conventions cimport EXPONENTIAL_B3
from bz_pricing.core.curves cimport Curve
from bz_pricing.core.discount cimport (
    apply_precision_inline_c,
    coerce_compounding,
    compounding_factor_inline_c,
    compounding_name,
    convexity_weight_inline_c,
    modified_duration_weight_inline_c,
    resolve_day_count_basis,
)


cdef class Bond:
    """Classe base para instrumentos de renda fixa e títulos públicos."""

    cpdef double present_value(self, Curve curve) except *:
        raise NotImplementedError("Método base present_value não implementado")

    cpdef list cashflow_details(self, Curve curve):
        raise NotImplementedError("Método base cashflow_details não implementado")


cdef class GenericCashflowBond(Bond):
    """
    Título baseado em fluxo de caixa parametrizável por convenção de contagem de dias,
    regime de capitalização, frequência anual e regras de truncamento.
    """

    def __init__(
        self,
        object dus,
        object cashflows,
        object day_count="BUS/252",
        object compounding="exponential",
        int freq=1,
        object truncate=None,
        object df_trunc_decimals=None,
        object flow_trunc_decimals=None,
        object pv_trunc_decimals=None,
        bint use_curve_conventions=False,
    ):
        t_arr = np.ascontiguousarray(dus, dtype=np.float64).ravel()
        cf_arr = np.ascontiguousarray(cashflows, dtype=np.float64).ravel()
        if t_arr.shape[0] != cf_arr.shape[0]:
            raise ValueError("Arrays dus e cashflows devem possuir a mesma dimensão")

        self._times = t_arr
        self._cashflows = cf_arr
        self._n_flows = <int>t_arr.shape[0]
        self._day_count_basis = resolve_day_count_basis(day_count)
        self._compounding = coerce_compounding(compounding)
        self._freq = freq if freq > 0 else 1
        self._use_curve_conventions = use_curve_conventions

        cdef bint is_b3_onshore = (
            abs(self._day_count_basis - 252.0) < 1e-9
            and self._compounding == EXPONENTIAL_B3
        )
        cdef bint use_trunc = is_b3_onshore if truncate is None else bool(truncate)
        cdef int default_df = 14 if use_trunc else -1
        cdef int default_flow = 8 if use_trunc else -1
        cdef int default_pv = 6 if use_trunc else -1

        self._df_trunc_decimals = default_df if df_trunc_decimals is None else int(df_trunc_decimals)
        self._flow_trunc_decimals = default_flow if flow_trunc_decimals is None else int(flow_trunc_decimals)
        self._pv_trunc_decimals = default_pv if pv_trunc_decimals is None else int(pv_trunc_decimals)

    @property
    def day_count_basis(self):
        return self._day_count_basis

    @property
    def compounding(self):
        return compounding_name(self._compounding)

    @property
    def freq(self):
        return self._freq

    @property
    def df_trunc_decimals(self):
        return self._df_trunc_decimals

    @property
    def flow_trunc_decimals(self):
        return self._flow_trunc_decimals

    @property
    def pv_trunc_decimals(self):
        return self._pv_trunc_decimals

    @property
    def use_curve_conventions(self):
        return bool(self._use_curve_conventions)

    def __reduce__(self):
        return (
            type(self),
            (
                np.array(self._times, dtype=np.float64),
                np.array(self._cashflows, dtype=np.float64),
                float(self._day_count_basis),
                compounding_name(self._compounding),
                int(self._freq),
                None,
                int(self._df_trunc_decimals),
                int(self._flow_trunc_decimals),
                int(self._pv_trunc_decimals),
                bool(self._use_curve_conventions),
            ),
        )

    cdef tuple _evaluate(self, Curve curve, bint collect_details=False):
        cdef double basis = self._day_count_basis
        cdef int comp = self._compounding
        cdef int freq = self._freq
        cdef bint use_curve_df = False
        if self._use_curve_conventions and curve._has_convention:
            basis = curve._day_count_basis
            comp = curve._compounding
            freq = curve._freq if curve._freq > 0 else 1
            use_curve_df = (self._df_trunc_decimals < 0)

        cdef int i
        cdef double t, cf, rate, tau, comp_f, df_mult, pv_fluxo
        cdef double total_pv = 0.0
        cdef double sum_t_pv = 0.0
        cdef double sum_mod_pv = 0.0
        cdef double sum_conv_pv = 0.0
        cdef list flows = [] if collect_details else None

        for i in range(self._n_flows):
            t = self._times[i]
            if t <= 0.0:
                continue

            cf = self._cashflows[i]
            rate = curve.get_rate(t)
            tau = t / basis
            if use_curve_df:
                df_mult = curve.discount_factor(t)
                comp_f = 1.0 / (df_mult if df_mult > 1e-15 else 1e-15)
                pv_fluxo = apply_precision_inline_c(cf * df_mult, self._flow_trunc_decimals, True)
            else:
                comp_f = compounding_factor_inline_c(rate, tau, comp, freq, self._df_trunc_decimals)
                pv_fluxo = apply_precision_inline_c(cf / comp_f, self._flow_trunc_decimals, True)

            total_pv += pv_fluxo
            sum_t_pv += t * pv_fluxo
            sum_mod_pv += modified_duration_weight_inline_c(tau, rate, comp, freq) * pv_fluxo
            sum_conv_pv += convexity_weight_inline_c(tau, rate, comp, freq) * pv_fluxo
            if collect_details:
                flows.append((t, cf, rate, comp_f, pv_fluxo))

        cdef double pv_out = apply_precision_inline_c(total_pv, self._pv_trunc_decimals, True)
        cdef double dur = 0.0
        cdef double mac_dur = 0.0
        cdef double mod_dur = 0.0
        cdef double conv = 0.0
        cdef double dv01 = 0.0
        if total_pv > 0.0:
            dur = sum_t_pv / total_pv
            mac_dur = dur / basis
            mod_dur = sum_mod_pv / total_pv
            conv = sum_conv_pv / total_pv
            dv01 = pv_out * mod_dur * 1e-4

        return (pv_out, dur, mac_dur, mod_dur, dv01, conv, flows)

    cpdef double present_value(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[0]

    cpdef double duration(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[1]

    cpdef double macaulay_duration(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[2]

    cpdef double modified_duration(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[3]

    cpdef double dv01(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[4]

    cpdef double convexity(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[5]

    cpdef dict risk_metrics(self, Curve curve):
        cdef tuple res = self._evaluate(curve, False)
        return {
            "present_value": <double>res[0],
            "duration": <double>res[1],
            "macaulay_duration": <double>res[2],
            "modified_duration": <double>res[3],
            "dv01": <double>res[4],
            "convexity": <double>res[5],
        }

    cpdef list cashflow_details(self, Curve curve):
        return <list>self._evaluate(curve, True)[6]


cdef class LTN(Bond):
    """
    Letra do Tesouro Nacional (título prefixado zero-cupom).
    Valor nominal de resgate no vencimento de R$ 1.000,00.
    """

    def __init__(self, int du, double face_value=1000.0):
        self._du = du
        self._face_value = face_value

    cpdef double present_value(self, Curve curve) except *:
        if self._du == 0:
            return self._face_value
        cdef double rate = curve.get_rate(self._du)
        cdef double df = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        return apply_precision_inline_c(self._face_value / df, 6, True)

    cpdef double duration(self, Curve curve) except *:
        return <double>self._du

    cpdef double dv01(self, Curve curve) except *:
        if self._du == 0:
            return 0.0
        cdef double tau = self._du / 252.0
        cdef double rate = curve.get_rate(self._du)
        cdef double df = compounding_factor_inline_c(rate, tau, EXPONENTIAL_B3, 1, 14)
        cdef double pu = apply_precision_inline_c(self._face_value / df, 6, True)
        cdef double mod_dur = modified_duration_weight_inline_c(tau, rate, EXPONENTIAL_B3, 1)
        return mod_dur * pu * 0.0001

    cpdef list cashflow_details(self, Curve curve):
        cdef double rate = curve.get_rate(self._du)
        cdef double df = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        cdef double pu = apply_precision_inline_c(self._face_value / df, 6, True)
        return [(self._du, self._face_value, rate, df, pu)]

    def __reduce__(self):
        return (type(self), (int(self._du), float(self._face_value)))


cdef class NTNF(Bond):
    """
    Nota do Tesouro Nacional - Série F (título prefixado com cupons semestrais).
    Taxa de cupom editalícia de 10,00% a.a. e valor nominal no vencimento de R$ 1.000,00.
    """

    def __init__(self, const int[:] coupon_dus, double coupon_rate=0.10, double face_value=1000.0):
        self._coupon_dus = coupon_dus
        self._n_coupons = coupon_dus.shape[0]
        self._coupon_rate = coupon_rate
        self._face_value = face_value
        cdef double coupon_amount = face_value * (pow(1.0 + coupon_rate, 0.5) - 1.0)
        self._rounded_coupon = round(coupon_amount * 100000.0) / 100000.0

    cdef tuple _evaluate(self, Curve curve, bint collect_details=False):
        cdef double total_pv = 0.0
        cdef double sum_du_pv = 0.0
        cdef double sum_mod_pv = 0.0
        cdef int i, du
        cdef double rate, discount_factor, fluxo, pv_fluxo, tau
        cdef double rounded_coupon = self._rounded_coupon
        cdef list flows = [] if collect_details else None

        for i in range(self._n_coupons):
            du = self._coupon_dus[i]
            if du <= 0:
                continue

            rate = curve.get_rate(du)
            tau = du / 252.0
            discount_factor = compounding_factor_inline_c(rate, tau, EXPONENTIAL_B3, 1, 14)
            fluxo = (rounded_coupon + self._face_value) if (i == self._n_coupons - 1) else rounded_coupon
            pv_fluxo = apply_precision_inline_c(fluxo / discount_factor, 9, False)

            total_pv += pv_fluxo
            sum_du_pv += du * pv_fluxo
            sum_mod_pv += modified_duration_weight_inline_c(tau, rate, EXPONENTIAL_B3, 1) * pv_fluxo
            if collect_details:
                flows.append((du, fluxo, rate, discount_factor, pv_fluxo))

        cdef double pu = apply_precision_inline_c(total_pv, 6, True)
        cdef double dur = (sum_du_pv / total_pv) if total_pv > 0.0 else 0.0
        cdef double mod_dur = (sum_mod_pv / total_pv) if total_pv > 0.0 else 0.0
        cdef double dv01 = mod_dur * pu * 0.0001
        return (pu, dur, mod_dur, dv01, flows)

    cpdef double present_value(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[0]

    cpdef double duration(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[1]

    cpdef double modified_duration(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[2]

    cpdef double dv01(self, Curve curve) except *:
        return <double>self._evaluate(curve, False)[3]

    cpdef list cashflow_details(self, Curve curve):
        return <list>self._evaluate(curve, True)[4]

    def __reduce__(self):
        return (
            type(self),
            (
                np.array(self._coupon_dus, dtype=np.int32),
                float(self._coupon_rate),
                float(self._face_value),
            ),
        )


cdef class LFT(Bond):
    """
    Letra Financeira do Tesouro (título pós-fixado atrelado à taxa Selic).
    Precificada a partir da cotação de ágio/deságio aplicada sobre o VNA.
    """

    def __init__(self, int du):
        self._du = du

    cpdef double cotacao(self, Curve agio_curve) except *:
        if self._du <= 0:
            return 100.0
        cdef double rate = agio_curve.get_rate(self._du)
        cdef double discount_factor = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        return apply_precision_inline_c(100.0 / discount_factor, 4, True)

    cpdef double present_value(self, Curve agio_curve, double vna=0.0, Curve selic_curve=None) except *:
        cdef double cot = self.cotacao(agio_curve)
        cdef double selic_rate = 0.0
        cdef double selic_factor = 1.0

        if vna <= 0.0 and selic_curve is not None:
            selic_rate = selic_curve.get_rate(self._du)
            selic_factor = compounding_factor_inline_c(selic_rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
            vna = apply_precision_inline_c(1000.0 * selic_factor, 6, True)

        return apply_precision_inline_c(vna * (cot / 100.0), 6, True)

    cpdef double duration(self, Curve agio_curve) except *:
        return <double>self._du

    cpdef double dv01(self, Curve agio_curve, double vna) except *:
        if self._du <= 0:
            return 0.0
        cdef double tau = self._du / 252.0
        cdef double rate = agio_curve.get_rate(self._du)
        cdef double df = compounding_factor_inline_c(rate, tau, EXPONENTIAL_B3, 1, 14)
        cdef double cot = apply_precision_inline_c(100.0 / df, 4, True)
        cdef double pu = apply_precision_inline_c(vna * (cot / 100.0), 6, True)
        cdef double mod_dur = modified_duration_weight_inline_c(tau, rate, EXPONENTIAL_B3, 1)
        return mod_dur * pu * 0.0001

    cpdef list cashflow_details(self, Curve agio_curve, double vna=0.0):
        cdef double rate = agio_curve.get_rate(self._du)
        cdef double discount_factor = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        cdef double cot = apply_precision_inline_c(100.0 / discount_factor, 4, True)
        cdef double pu = apply_precision_inline_c(vna * (cot / 100.0), 6, True) if vna > 0.0 else 0.0
        return [(self._du, 100.0, rate, discount_factor, cot, vna, pu)]

    def __reduce__(self):
        return (type(self), (int(self._du),))


cdef class _IndexedCouponBond(Bond):
    """Base comum para títulos públicos pós-fixados em índice de preços com cupons semestrais (NTN-B e NTN-C)."""

    def __init__(self, const int[:] coupon_dus, double coupon_rate=0.06):
        self._coupon_dus = coupon_dus
        self._n_coupons = coupon_dus.shape[0]
        self._coupon_rate = coupon_rate
        self._coupon_factor = round((pow(1.0 + coupon_rate, 0.5) - 1.0) * 100.0 * 1000000.0) / 1000000.0

    cdef tuple _evaluate(self, Curve real_curve, double vna=0.0, bint collect_details=False):
        cdef double total_cot = 0.0
        cdef double sum_du_cot = 0.0
        cdef double sum_mod_cot = 0.0
        cdef int i, du
        cdef double rate, discount_factor, fluxo_cot, pv_cot, pv_fin, tau
        cdef double coupon_factor = self._coupon_factor
        cdef list flows = [] if collect_details else None

        for i in range(self._n_coupons):
            du = self._coupon_dus[i]
            if du <= 0:
                continue

            rate = real_curve.get_rate(du)
            tau = du / 252.0
            discount_factor = compounding_factor_inline_c(rate, tau, EXPONENTIAL_B3, 1, 14)
            fluxo_cot = (100.0 + coupon_factor) if (i == self._n_coupons - 1) else coupon_factor
            pv_cot = apply_precision_inline_c(fluxo_cot / discount_factor, 10, False)

            total_cot += pv_cot
            sum_du_cot += du * pv_cot
            sum_mod_cot += modified_duration_weight_inline_c(tau, rate, EXPONENTIAL_B3, 1) * pv_cot
            if collect_details:
                pv_fin = apply_precision_inline_c(vna * (pv_cot / 100.0), 6, True) if vna > 0.0 else 0.0
                flows.append((du, fluxo_cot, rate, discount_factor, pv_cot, pv_fin))

        cdef double cot = apply_precision_inline_c(total_cot, 4, True)
        cdef double dur = (sum_du_cot / total_cot) if total_cot > 0.0 else 0.0
        cdef double mod_dur = (sum_mod_cot / total_cot) if total_cot > 0.0 else 0.0
        return (cot, dur, mod_dur, flows)

    cpdef double cotacao(self, Curve real_curve) except *:
        return <double>self._evaluate(real_curve, 0.0, False)[0]

    cpdef double present_value(
        self,
        Curve real_curve,
        double vna=0.0,
        Curve inflation_curve=None,
        double base_vna=0.0,
        int du_inflation=0,
    ) except *:
        cdef double cot = self.cotacao(real_curve)
        cdef double inf_rate = 0.0
        cdef double inf_factor = 1.0

        if vna <= 0.0 and inflation_curve is not None and base_vna > 0.0 and du_inflation > 0:
            inf_rate = inflation_curve.get_rate(du_inflation)
            inf_factor = compounding_factor_inline_c(inf_rate, du_inflation / 252.0, EXPONENTIAL_B3, 1, 14)
            vna = apply_precision_inline_c(base_vna * inf_factor, 6, True)

        return apply_precision_inline_c(vna * (cot / 100.0), 6, True)

    cpdef double duration(self, Curve real_curve) except *:
        return <double>self._evaluate(real_curve, 0.0, False)[1]

    cpdef double modified_duration(self, Curve real_curve) except *:
        return <double>self._evaluate(real_curve, 0.0, False)[2]

    cpdef double dv01(self, Curve real_curve, double vna=0.0) except *:
        cdef tuple res = self._evaluate(real_curve, 0.0, False)
        cdef double cot = <double>res[0]
        cdef double mod_dur = <double>res[2]
        cdef double pu = apply_precision_inline_c(vna * (cot / 100.0), 6, True)
        return mod_dur * pu * 0.0001

    cpdef list cashflow_details(self, Curve real_curve, double vna=0.0):
        return <list>self._evaluate(real_curve, vna, True)[3]

    def __reduce__(self):
        return (
            type(self),
            (
                np.array(self._coupon_dus, dtype=np.int32),
                float(self._coupon_rate),
            ),
        )


cdef class NTNB(_IndexedCouponBond):
    """
    Nota do Tesouro Nacional - Série B (título indexado ao IPCA com cupons semestrais).
    Taxa de cupom editalícia de 6,00% a.a. aplicada sobre o Valor Nominal Atualizado (VNA).
    """

    def __init__(self, const int[:] coupon_dus, double coupon_rate=0.06):
        super().__init__(coupon_dus, coupon_rate)


cdef class NTNBP(Bond):
    """
    Nota do Tesouro Nacional - Série B Principal (título indexado ao IPCA sem cupons intermediários).
    """

    def __init__(self, int du):
        self._du = du

    cpdef double cotacao(self, Curve real_curve) except *:
        if self._du <= 0:
            return 100.0
        cdef double rate = real_curve.get_rate(self._du)
        cdef double discount_factor = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        return apply_precision_inline_c(100.0 / discount_factor, 4, True)

    cpdef double present_value(self, Curve real_curve, double vna=0.0, Curve inflation_curve=None, double base_vna=0.0, int du_inflation=0) except *:
        cdef double cot = self.cotacao(real_curve)
        cdef double ipca_rate = 0.0
        cdef double ipca_factor = 1.0

        if vna <= 0.0 and inflation_curve is not None and base_vna > 0.0 and du_inflation > 0:
            ipca_rate = inflation_curve.get_rate(du_inflation)
            ipca_factor = compounding_factor_inline_c(ipca_rate, du_inflation / 252.0, EXPONENTIAL_B3, 1, 14)
            vna = apply_precision_inline_c(base_vna * ipca_factor, 6, True)

        return apply_precision_inline_c(vna * (cot / 100.0), 6, True)

    cpdef double duration(self, Curve real_curve) except *:
        return <double>self._du

    cpdef double modified_duration(self, Curve real_curve) except *:
        cdef double rate = real_curve.get_rate(self._du)
        return modified_duration_weight_inline_c(self._du / 252.0, rate, EXPONENTIAL_B3, 1)

    cpdef double dv01(self, Curve real_curve, double vna=0.0) except *:
        if self._du <= 0:
            return 0.0
        cdef double tau = self._du / 252.0
        cdef double rate = real_curve.get_rate(self._du)
        cdef double df = compounding_factor_inline_c(rate, tau, EXPONENTIAL_B3, 1, 14)
        cdef double cot = apply_precision_inline_c(100.0 / df, 4, True)
        cdef double pu = apply_precision_inline_c(vna * (cot / 100.0), 6, True)
        cdef double mod_dur = modified_duration_weight_inline_c(tau, rate, EXPONENTIAL_B3, 1)
        return mod_dur * pu * 0.0001

    cpdef list cashflow_details(self, Curve real_curve, double vna=0.0):
        cdef double rate = real_curve.get_rate(self._du)
        cdef double discount_factor = compounding_factor_inline_c(rate, self._du / 252.0, EXPONENTIAL_B3, 1, 14)
        cdef double cot = apply_precision_inline_c(100.0 / discount_factor, 4, True)
        cdef double pu = apply_precision_inline_c(vna * (cot / 100.0), 6, True) if vna > 0.0 else 0.0
        return [(self._du, 100.0, rate, discount_factor, cot, vna, pu)]

    def __reduce__(self):
        return (type(self), (int(self._du),))


cdef class NTNC(_IndexedCouponBond):
    """
    Nota do Tesouro Nacional - Série C (título indexado ao IGP-M com cupons semestrais).
    Taxa de cupom editalícia de 6,00% ou 12,00% a.a. aplicada sobre o VNA do IGP-M.
    """

    def __init__(self, const int[:] coupon_dus, double coupon_rate=0.06):
        super().__init__(coupon_dus, coupon_rate)
