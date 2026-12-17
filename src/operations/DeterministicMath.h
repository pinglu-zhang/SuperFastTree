#ifndef VERYFASTTREE_DETERMINISTICMATH_H
#define VERYFASTTREE_DETERMINISTICMATH_H

#include <cstdint>
#include <cstring>
#if !defined(__CUDACC__) && (defined(__AVX512F__) || defined(__AVX2__))
#include <immintrin.h>
#endif

// Binary64, round-to-nearest-even. Both compilation passes must disable
// contraction. The reconstruction formulas depend on separate roundings.
#ifdef __CUDACC__
#define SFT_MATH_INLINE __host__ __device__ inline
#else
#define SFT_MATH_INLINE inline
#endif
#ifdef __CUDA_ARCH__
#define SFT_MATH_TABLE static __device__ __constant__
#else
#define SFT_MATH_TABLE static constexpr
#endif

namespace veryfasttree {
namespace math_detail {
SFT_MATH_INLINE uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

SFT_MATH_INLINE double value(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

struct ExpScale { double hi, tail; };
// 2^(j/64) = hi * (1 + tail), with hi rounded to binary64.
SFT_MATH_TABLE ExpScale expScale[64] = {
    {1.0, 0.0},
    {1.0108892860517005, -1.507066976926039e-17},
    {1.0218971486541166, 4.9997448722726326e-17},
    {1.0330248790212284, 7.357846871247418e-18},
    {1.0442737824274138, 8.189317638195515e-17},
    {1.0556451783605572, 1.6665881442326747e-18},
    {1.0671404006768237, -7.402825309426177e-17},
    {1.0787607977571199, -6.170654745608695e-17},
    {1.0905077326652577, -2.7939114859515733e-17},
    {1.102382583307841, 4.776959425256223e-17},
    {1.1143867425958924, 9.341710609905046e-17},
    {1.1265216186082418, 4.585670326662351e-17},
    {1.1387886347566916, 7.826573258636076e-17},
    {1.1511892299529827, 2.823784425951061e-17},
    {1.1637248587775775, 3.2904726646008416e-17},
    {1.1763969916502812, 4.721368121170128e-17},
    {1.189207115002721, 3.3484623336251524e-17},
    {1.202156731452703, 5.527550048505249e-17},
    {1.215247359980469, -6.346552106729483e-17},
    {1.22848053610687, -1.5456342819397733e-17},
    {1.241857812073484, 3.750854201303127e-17},
    {1.255380757024691, -5.346099009198751e-18},
    {1.2690509571917332, 2.1023049675215714e-18},
    {1.2828700160787783, 1.3357510088834541e-17},
    {1.2968395546510096, 1.9572585293112036e-17},
    {1.3109612115247644, -5.478069123926778e-17},
    {1.3252366431597413, -2.1571477251208752e-17},
    {1.339667524053303, 6.663804589232195e-17},
    {1.3542555469368927, 5.68648095791174e-17},
    {1.3690024229745905, 7.007875046906994e-17},
    {1.383909881963832, -4.8923067513522756e-17},
    {1.3989796725383112, -6.872303720902018e-17},
    {1.4142135623730951, -6.835808657661922e-17},
    {1.42961333839197, -8.416011634717156e-18},
    {1.4451808069770467, -2.092304381843353e-17},
    {1.460917794180647, -3.833464968654295e-17},
    {1.4768261459394993, -2.3591094770850053e-17},
    {1.4929077282912648, 9.50689710108796e-18},
    {1.5091644275934228, -6.735219232374683e-17},
    {1.5255981507445384, -7.226635472101257e-17},
    {1.5422108254079407, 5.1548301170786783e-17},
    {1.559004400237837, 2.4253985766689806e-17},
    {1.5759808451078865, -6.432131775424189e-18},
    {1.593142151342267, -6.336161863401293e-17},
    {1.6104903319492543, 1.5341410053603723e-17},
    {1.6280274218573478, -4.123367330661149e-17},
    {1.645755478153965, -6.152602891550265e-17},
    {1.6636765803267364, 3.540948262646183e-17},
    {1.681792830507429, 4.875160526227062e-17},
    {1.7001063537185235, -4.719539664590972e-18},
    {1.718619298122478, -1.0772487078934056e-17},
    {1.7373338352737062, 1.821405440362259e-17},
    {1.7562521603732995, 1.685487290628973e-17},
    {1.7753764925265212, 3.621615935336894e-17},
    {1.7947090750031072, 1.01562190116415e-17},
    {1.8142521755003989, -5.495118966122005e-17},
    {1.8340080864093424, 1.790126907604513e-17},
    {1.8539791250833855, 5.265370768556274e-17},
    {1.8741676341103, -3.266924100901318e-17},
    {1.8945759815869656, 1.7963932659833022e-17},
    {1.9152065613971474, -5.545065618639427e-17},
    {1.9360617934922943, 5.336805878514151e-17},
    {1.9571441241754002, 4.5784915277060095e-17},
    {1.978456026387951, 2.0414278897578303e-17},
};

struct LogScale { double reciprocal, hi, lo; };
// c = round(64 / bin_midpoint) / 64. -log(c) = hi + lo, hi on a 2^-42 grid.
SFT_MATH_TABLE LogScale logScale[64] = {
    {1.328125, -0.28376817313073843, 9.3834172236637e-14},
    {1.3125, -0.2719337154835557, -8.604306772808733e-14},
    {1.296875, -0.25995752443691345, -1.2621729398885316e-14},
    {1.28125, -0.2478361639045943, 1.3029797173308663e-14},
    {1.28125, -0.2478361639045943, 1.3029797173308663e-14},
    {1.265625, -0.23556607131286, 9.30945949519689e-14},
    {1.25, -0.22314355131425145, 4.169796584527195e-14},
    {1.234375, -0.21056476910735, 3.6507188831790577e-16},
    {1.21875, -0.19782574332998593, 6.604544877082384e-14},
    {1.21875, -0.19782574332998593, 6.604544877082384e-14},
    {1.203125, -0.18492233849406148, 4.9485167661250996e-14},
    {1.1875, -0.17185025692674571, 8.649239607212071e-14},
    {1.1875, -0.17185025692674571, 8.649239607212071e-14},
    {1.171875, -0.15860503017665906, 2.0472357800461955e-14},
    {1.15625, -0.14518200984457508, 7.718001336828099e-14},
    {1.140625, -0.13157635778861732, -1.0195735223708473e-13},
    {1.140625, -0.13157635778861732, -1.0195735223708473e-13},
    {1.125, -0.11778303565643, 4.654729747598445e-14},
    {1.125, -0.11778303565643, 4.654729747598445e-14},
    {1.109375, -0.10379679368156758, -7.598636597194141e-14},
    {1.09375, -0.08961215868976069, 7.355770219435029e-14},
    {1.09375, -0.08961215868976069, 7.355770219435029e-14},
    {1.078125, -0.07522342123752424, -6.329065958724544e-14},
    {1.078125, -0.07522342123752424, -6.329065958724544e-14},
    {1.0625, -0.06062462181648698, 5.213620639136504e-14},
    {1.046875, -0.0458095360313564, 6.219834199475792e-14},
    {1.046875, -0.0458095360313564, 6.219834199475792e-14},
    {1.03125, -0.03077165866670839, -4.529814257790929e-14},
    {1.03125, -0.03077165866670839, -4.529814257790929e-14},
    {1.015625, -0.015504186535963527, -1.7274567499706107e-15},
    {1.015625, -0.015504186535963527, -1.7274567499706107e-15},
    {1.0, 0.0, 0.0},
    {1.0, 0.0, 0.0},
    {0.984375, 0.01574835696806076, 7.840703382506278e-14},
    {0.96875, 0.03174869831468641, -1.0610652735224087e-13},
    {0.953125, 0.04800921918626955, 9.106054379130929e-14},
    {0.9375, 0.0645385211375924, -2.1225608044809997e-14},
    {0.921875, 0.08134563945395712, -4.713370778300984e-15},
    {0.90625, 0.09844007281321865, 3.3871241029241416e-14},
    {0.890625, 0.11583181552509814, 2.3568822182038756e-14},
    {0.875, 0.13353139262449076, 3.1859736349078334e-14},
    {0.875, 0.13353139262449076, 3.1859736349078334e-14},
    {0.859375, 0.151549898127314, -1.1307104809870373e-13},
    {0.84375, 0.16989903679541385, -1.6376276414097503e-14},
    {0.84375, 0.16989903679541385, -1.6376276414097503e-14},
    {0.828125, 0.18859116980752333, 2.6693431578015818e-14},
    {0.8125, 0.20763936477828793, -4.3425422595242564e-14},
    {0.8125, 0.20763936477828793, -4.3425422595242564e-14},
    {0.796875, 0.22705745063535687, -1.078736749871691e-14},
    {0.78125, 0.2468600779316148, -8.899851356560444e-14},
    {0.78125, 0.2468600779316148, -8.899851356560444e-14},
    {0.765625, 0.2670627852489815, 6.371947269815667e-14},
    {0.75, 0.28768207245184385, -6.292357389008195e-14},
    {0.75, 0.28768207245184385, -6.292357389008195e-14},
    {0.734375, 0.30873548164959175, 2.1522127491642888e-14},
    {0.734375, 0.30873548164959175, 2.1522127491642888e-14},
    {0.71875, 0.33024168687052224, 5.4612144489920215e-14},
    {0.71875, 0.33024168687052224, 5.4612144489920215e-14},
    {0.703125, 0.35222059358943625, -8.414918193489195e-14},
    {0.703125, 0.35222059358943625, -8.414918193489195e-14},
    {0.6875, 0.3746934494413381, 7.260466149925637e-14},
    {0.6875, 0.3746934494413381, 7.260466149925637e-14},
    {0.671875, 0.3976829676660145, 9.491339403096215e-14},
    {0.671875, 0.3976829676660145, 9.491339403096215e-14},
};
}

SFT_MATH_INLINE double deterministic_exp(double x) {
    using namespace math_detail;
    if (!(x > -746.0 && x < 710.0)) {
        if (x != x) return x + x;
        return x < 0.0 ? 0.0 : value(0x7ff0000000000000ULL);
    }

    // Round x * 64/ln(2) to the nearest integer n = 64*k+j. The leading
    // ln(2)/64 has 36 significant bits, so n times that part is exact.
    const double bias = 6755399441055744.0;
    const double dn = (x * 92.33248261689366 + bias) - bias;
    const int n = static_cast<int>(dn);
    const int j = static_cast<unsigned>(n) & 63;
    const int k = (n - j) / 64;
    const double r = (x - dn * 0.010830424696223417) - dn * 2.572804622327669e-14;
    const ExpScale t = expScale[j];

    // Remez degree 4 for (exp(r)-1-r)/r^2 on [-0.00542, 0.00542].
    const double r2 = r * r;
    const double p = (0.5 + r * 0.16666666666661317)
                   + r2 * ((0.041666666666649275 + r * 0.008333340619149927)
                           + r2 * 0.0013888901639068014);
    const double correction = t.hi * (r + (t.tail + r2 * p));

    if (k < -1022 || (k == -1022 && j == 0 && r < 0.0)) {
        // Round once to the subnormal grid by adding 1 at scale 2^-1022.
        // Recover the low part of 1 + hi before applying the correction.
        const double scale = value(uint64_t(k + 2045) << 52);
        const double hi = scale * t.hi;
        const double s = 1.0 + hi;
        const double err = (1.0 - s) + hi;
        return ((s + (err + scale * correction)) - 1.0) * value(1ULL << 52);
    }
    if (k == 1024) return ((t.hi + correction) * 2.0) * value(2046ULL << 52);
    return (t.hi + correction) * value(uint64_t(k + 1023) << 52);
}

SFT_MATH_INLINE double deterministic_log(double x) {
    using namespace math_detail;
    uint64_t u = bits(x);
    int adjust = 0;
    if ((u >> 52) - 1 >= 2046) {
        if (x == 0.0) return value(0xfff0000000000000ULL);
        if (x < 0.0) return value(0x7ff8000000000000ULL);
        if (u >> 52) return x + x; // +inf or NaN
        u = bits(x * 4503599627370496.0);
        adjust = -52;
    }
    // x = 2^k * m, m in [3/4,3/2). The high mantissa bit picks the
    // normalization interval. Split m for an exact m*c - 1 without FMA.
    const int e = static_cast<int>(u >> 52) - 1023 + int((u >> 51) & 1);
    const int k = e + adjust;
    const uint64_t m = u - (uint64_t(e) << 52);
    const LogScale t = logScale[(m - 0x3fe8000000000000ULL) >> 46];
    const double hi = value(m & 0xffffffff00000000ULL);
    const double r = (hi * t.reciprocal - 1.0) + (value(m) - hi) * t.reciprocal;

    // Remez degree 7 for (log(1+r)-r)/r^2 on [-0.02, 0.02].
    const double r2 = r * r;
    const double a = (-0.5 + r * 0.3333333333333332)
                   + r2 * (-0.2500000000016011 + r * 0.20000000000400342);
    const double b = (-0.16666664665415665 + r * 0.14285711192465878)
                   + r2 * (-0.12508003752261598 + r * 0.11120207176029165);
    const double tail = r2 * (a + (r2 * r2) * b);

    // The two leading constants share a grid, so their sum is exact.
    // |lead| >= |r| except when lead is zero, where no bits are lost.
    const double lead = k * 0.6931471805598903 + t.hi;
    const double low = k * 5.497923018708371e-14 + t.lo;
    const double s = lead + r;
    const double err = (lead - s) + r;
    return s + (err + (low + tail));
}

#if !defined(__CUDACC__)
inline void deterministic_log_batch(const double *in, double *out, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512i minNorm = _mm512_set1_epi64(0x0010000000000000LL);
    const __m512i maxNorm = _mm512_set1_epi64(0x7ff0000000000000LL);
    const __m512i c1023 = _mm512_set1_epi64(1023);
    const __m512i c1 = _mm512_set1_epi64(1);
    const __m512i intBiasBits = _mm512_set1_epi64(0x4338000000000000LL);
    const __m512d intBiasVal = _mm512_set1_pd(6755399441055744.0);
    const __m512i mBase = _mm512_set1_epi64(0x3fe8000000000000LL);
    const __m512i hiMask = _mm512_set1_epi64(int64_t(0xffffffff00000000ULL));
    const auto *table = math_detail::logScale;
    for (; i + 8 <= n; i += 8) {
        const __m512d vx = _mm512_loadu_pd(in + i);
        const __m512i u = _mm512_castpd_si512(vx);
        if (_mm512_cmplt_epi64_mask(u, minNorm) | _mm512_cmpge_epi64_mask(u, maxNorm)) {
            for (int j = 0; j < 8; ++j) out[i + j] = deterministic_log(in[i + j]);
            continue;
        }
        const __m512i e = _mm512_add_epi64(_mm512_sub_epi64(_mm512_srli_epi64(u, 52), c1023),
                                           _mm512_and_si512(_mm512_srli_epi64(u, 51), c1));
        const __m512d kd = _mm512_sub_pd(_mm512_castsi512_pd(_mm512_add_epi64(e, intBiasBits)), intBiasVal);
        const __m512i m = _mm512_sub_epi64(u, _mm512_slli_epi64(e, 52));
        const __m512i idx = _mm512_srli_epi64(_mm512_sub_epi64(m, mBase), 46);
        const __m512i idx3 = _mm512_add_epi64(_mm512_slli_epi64(idx, 1), idx);
        const __m512d recip = _mm512_i64gather_pd(idx3, &table->reciprocal, 8);
        const __m512d thi = _mm512_i64gather_pd(idx3, &table->hi, 8);
        const __m512d tlo = _mm512_i64gather_pd(idx3, &table->lo, 8);
        const __m512d hi = _mm512_castsi512_pd(_mm512_and_si512(m, hiMask));
        const __m512d vm = _mm512_castsi512_pd(m);
        const __m512d r = _mm512_add_pd(_mm512_sub_pd(_mm512_mul_pd(hi, recip), _mm512_set1_pd(1.0)),
                                        _mm512_mul_pd(_mm512_sub_pd(vm, hi), recip));
        const __m512d r2 = _mm512_mul_pd(r, r);
        const __m512d a = _mm512_add_pd(
            _mm512_add_pd(_mm512_set1_pd(-0.5), _mm512_mul_pd(r, _mm512_set1_pd(0.3333333333333332))),
            _mm512_mul_pd(r2, _mm512_add_pd(_mm512_set1_pd(-0.2500000000016011),
                                            _mm512_mul_pd(r, _mm512_set1_pd(0.20000000000400342)))));
        const __m512d b = _mm512_add_pd(
            _mm512_add_pd(_mm512_set1_pd(-0.16666664665415665), _mm512_mul_pd(r, _mm512_set1_pd(0.14285711192465878))),
            _mm512_mul_pd(r2, _mm512_add_pd(_mm512_set1_pd(-0.12508003752261598),
                                            _mm512_mul_pd(r, _mm512_set1_pd(0.11120207176029165)))));
        const __m512d tail = _mm512_mul_pd(r2, _mm512_add_pd(a, _mm512_mul_pd(_mm512_mul_pd(r2, r2), b)));
        const __m512d lead = _mm512_add_pd(_mm512_mul_pd(kd, _mm512_set1_pd(0.6931471805598903)), thi);
        const __m512d low = _mm512_add_pd(_mm512_mul_pd(kd, _mm512_set1_pd(5.497923018708371e-14)), tlo);
        const __m512d s = _mm512_add_pd(lead, r);
        const __m512d err = _mm512_add_pd(_mm512_sub_pd(lead, s), r);
        _mm512_storeu_pd(out + i, _mm512_add_pd(s, _mm512_add_pd(err, _mm512_add_pd(low, tail))));
    }
#elif defined(__AVX2__)
    const __m256i minNorm = _mm256_set1_epi64x(0x0010000000000000LL);
    const __m256i maxNormM1 = _mm256_set1_epi64x(0x7fefffffffffffffLL);
    const __m256i c1023 = _mm256_set1_epi64x(1023);
    const __m256i c1 = _mm256_set1_epi64x(1);
    const __m256i intBiasBits = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d intBiasVal = _mm256_set1_pd(6755399441055744.0);
    const __m256i mBase = _mm256_set1_epi64x(0x3fe8000000000000LL);
    const __m256i hiMask = _mm256_set1_epi64x(int64_t(0xffffffff00000000ULL));
    const auto *table = math_detail::logScale;
    for (; i + 4 <= n; i += 4) {
        const __m256d vx = _mm256_loadu_pd(in + i);
        const __m256i u = _mm256_castpd_si256(vx);
        const __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi64(minNorm, u), _mm256_cmpgt_epi64(u, maxNormM1));
        if (!_mm256_testz_si256(bad, bad)) {
            for (int j = 0; j < 4; ++j) out[i + j] = deterministic_log(in[i + j]);
            continue;
        }
        const __m256i e = _mm256_add_epi64(_mm256_sub_epi64(_mm256_srli_epi64(u, 52), c1023),
                                           _mm256_and_si256(_mm256_srli_epi64(u, 51), c1));
        const __m256d kd = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(e, intBiasBits)), intBiasVal);
        const __m256i m = _mm256_sub_epi64(u, _mm256_slli_epi64(e, 52));
        const __m256i idx = _mm256_srli_epi64(_mm256_sub_epi64(m, mBase), 46);
        const __m256i idx3 = _mm256_add_epi64(_mm256_slli_epi64(idx, 1), idx);
        const __m256d recip = _mm256_i64gather_pd(&table->reciprocal, idx3, 8);
        const __m256d thi = _mm256_i64gather_pd(&table->hi, idx3, 8);
        const __m256d tlo = _mm256_i64gather_pd(&table->lo, idx3, 8);
        const __m256d hi = _mm256_castsi256_pd(_mm256_and_si256(m, hiMask));
        const __m256d vm = _mm256_castsi256_pd(m);
        const __m256d r = _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(hi, recip), _mm256_set1_pd(1.0)),
                                        _mm256_mul_pd(_mm256_sub_pd(vm, hi), recip));
        const __m256d r2 = _mm256_mul_pd(r, r);
        const __m256d a = _mm256_add_pd(
            _mm256_add_pd(_mm256_set1_pd(-0.5), _mm256_mul_pd(r, _mm256_set1_pd(0.3333333333333332))),
            _mm256_mul_pd(r2, _mm256_add_pd(_mm256_set1_pd(-0.2500000000016011),
                                            _mm256_mul_pd(r, _mm256_set1_pd(0.20000000000400342)))));
        const __m256d b = _mm256_add_pd(
            _mm256_add_pd(_mm256_set1_pd(-0.16666664665415665), _mm256_mul_pd(r, _mm256_set1_pd(0.14285711192465878))),
            _mm256_mul_pd(r2, _mm256_add_pd(_mm256_set1_pd(-0.12508003752261598),
                                            _mm256_mul_pd(r, _mm256_set1_pd(0.11120207176029165)))));
        const __m256d tail = _mm256_mul_pd(r2, _mm256_add_pd(a, _mm256_mul_pd(_mm256_mul_pd(r2, r2), b)));
        const __m256d lead = _mm256_add_pd(_mm256_mul_pd(kd, _mm256_set1_pd(0.6931471805598903)), thi);
        const __m256d low = _mm256_add_pd(_mm256_mul_pd(kd, _mm256_set1_pd(5.497923018708371e-14)), tlo);
        const __m256d s = _mm256_add_pd(lead, r);
        const __m256d err = _mm256_add_pd(_mm256_sub_pd(lead, s), r);
        _mm256_storeu_pd(out + i, _mm256_add_pd(s, _mm256_add_pd(err, _mm256_add_pd(low, tail))));
    }
#endif
    const int64_t rem = n - i;
    for (int64_t r = 0; r < rem; ++r) out[i + r] = deterministic_log(in[i + r]);
}
#endif
}

#undef SFT_MATH_INLINE
#undef SFT_MATH_TABLE
#endif
