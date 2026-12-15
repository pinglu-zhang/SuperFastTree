#ifndef VERYFASTTREE_DETERMINISTICEXP20_H
#define VERYFASTTREE_DETERMINISTICEXP20_H

#include "DeterministicMath.h"
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace veryfasttree {
template<typename T>
inline void deterministic_exp20(double scale, const T *eigen, T *out) {
    for (int j = 0; j < 20; ++j) out[j] = deterministic_exp(scale * eigen[j]);
}

#ifdef __AVX512F__
// Same range reduction and Remez polynomial as deterministic_exp. The biased
// integer's bottom six bits index the scale pair, the next bits give k.
inline void deterministic_exp20(double scale, const double *eigen, double *out) {
    const __m512d bias = _mm512_set1_pd(6755399441055744.0);
    const __m512d zero = _mm512_setzero_pd();
    const auto *table = math_detail::expScale;
    for (int j = 0; j < 20; j += 8) {
        const __mmask8 lanes = j == 16 ? 0x0f : 0xff;
        const __m512d x = _mm512_mul_pd(_mm512_set1_pd(scale), _mm512_maskz_loadu_pd(lanes, eigen + j));
        if (_mm512_cmp_pd_mask(_mm512_abs_pd(x), _mm512_set1_pd(700.0), _CMP_NLE_UQ)) {
            for (int k = j; k < 20 && k < j + 8; ++k) out[k] = deterministic_exp(scale * eigen[k]);
            continue;
        }
        const __m512d z = _mm512_add_pd(_mm512_mul_pd(x, _mm512_set1_pd(92.33248261689366)), bias);
        const __m512i bits = _mm512_castpd_si512(z);
        const __m512i index = _mm512_slli_epi64(_mm512_and_si512(bits, _mm512_set1_epi64(63)), 1);
        const __m512d hi = _mm512_mask_i64gather_pd(zero, lanes, index, &table->hi, 8);
        const __m512d tail = _mm512_mask_i64gather_pd(zero, lanes, index, &table->tail, 8);
        const __m512d dn = _mm512_sub_pd(z, bias);
        const __m512d r = _mm512_sub_pd(
            _mm512_sub_pd(x, _mm512_mul_pd(dn, _mm512_set1_pd(0.010830424696223417))),
            _mm512_mul_pd(dn, _mm512_set1_pd(2.572804622327669e-14)));
        const __m512d r2 = _mm512_mul_pd(r, r);
        const __m512d a = _mm512_add_pd(_mm512_set1_pd(0.5), _mm512_mul_pd(r, _mm512_set1_pd(0.16666666666661317)));
        const __m512d b = _mm512_add_pd(_mm512_set1_pd(0.041666666666649275),
                                        _mm512_mul_pd(r, _mm512_set1_pd(0.008333340619149927)));
        const __m512d c = _mm512_mul_pd(r2, _mm512_set1_pd(0.0013888901639068014));
        const __m512d p = _mm512_add_pd(a, _mm512_mul_pd(r2, _mm512_add_pd(b, c)));
        const __m512d correction = _mm512_mul_pd(hi, _mm512_add_pd(r, _mm512_add_pd(tail, _mm512_mul_pd(r2, p))));
        const __m512i exponent = _mm512_slli_epi64(_mm512_add_epi64(bits, _mm512_set1_epi64(1023 * 64)), 46);
        const __m512d power = _mm512_castsi512_pd(_mm512_and_si512(exponent, _mm512_set1_epi64(0x7ff0000000000000LL)));
        _mm512_mask_storeu_pd(out + j, lanes, _mm512_mul_pd(_mm512_add_pd(hi, correction), power));
    }
}
#endif
}
#endif
