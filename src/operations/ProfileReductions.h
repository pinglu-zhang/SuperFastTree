#ifndef VERYFASTTREE_PROFILEREDUCTIONS_H
#define VERYFASTTREE_PROFILEREDUCTIONS_H

#include <cstdint>
#if defined(__SSE2__) || defined(__AVX__)
#include <immintrin.h>
#endif

namespace veryfasttree {
namespace detail {

    // Fold the two halves of each 16-element block, then the halves of the
    // resulting eight. The last four amino acids (or all four nucleotides)
    // go into those same four lanes. SIMD width only changes the loads.
    template<typename T, int Alignment>
    struct ProfileBlock {
        static T term(const T *a) { return *a; }
        static T term(const T *a, const T *b) { return *a * *b; }
        static T term(const T *a, const T *b, const T *c) { return (*a * *b) * *c; }

        template<typename... Inputs>
        static void add4(T *lanes, Inputs... p) {
            for (int i = 0; i < 4; ++i) {
                lanes[i] += term((p + i)...);
            }
        }
        static T sum(const T *lanes) {
            return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
        }

        template<typename... Inputs>
        static void add16(T *lanes, Inputs... p) {
            for (int i = 0; i < 4; ++i) {
                lanes[i] += (term((p + i)...) + term((p + i + 8)...))
                          + (term((p + i + 4)...) + term((p + i + 12)...));
            }
        }
    };

#if defined(__SSE2__) || defined(__AVX__)
    template<>
    struct ProfileBlock<float, 16> {
        static __m128 term(const float *a) { return _mm_loadu_ps(a); }
        static __m128 term(const float *a, const float *b) { return _mm_mul_ps(term(a), term(b)); }
        static __m128 term(const float *a, const float *b, const float *c) { return _mm_mul_ps(term(a, b), term(c)); }

        template<typename... Inputs>
        static void add4(float *lanes, Inputs... p) {
            _mm_store_ps(lanes, _mm_add_ps(_mm_load_ps(lanes), term(p...)));
        }
        static float sum(const float *lanes) {
            auto x = _mm_load_ps(lanes);
            auto pair = _mm_add_ps(x, _mm_movehl_ps(x, x));
            return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
        }

        template<typename... Inputs>
        static void add16(float *lanes, Inputs... p) {
            auto a = _mm_add_ps(term(p...), term((p + 8)...));
            auto b = _mm_add_ps(term((p + 4)...), term((p + 12)...));
            _mm_store_ps(lanes, _mm_add_ps(_mm_load_ps(lanes), _mm_add_ps(a, b)));
        }
    };

    template<>
    struct ProfileBlock<double, 16> {
        static __m128d term(const double *a) { return _mm_loadu_pd(a); }
        static __m128d term(const double *a, const double *b) { return _mm_mul_pd(term(a), term(b)); }
        static __m128d term(const double *a, const double *b, const double *c) { return _mm_mul_pd(term(a, b), term(c)); }

        template<typename... Inputs>
        static void add4(double *lanes, Inputs... p) {
            _mm_store_pd(lanes, _mm_add_pd(_mm_load_pd(lanes), term(p...)));
            _mm_store_pd(lanes + 2, _mm_add_pd(_mm_load_pd(lanes + 2), term((p + 2)...)));
        }
        static double sum(const double *lanes) {
            auto pair = _mm_add_pd(_mm_load_pd(lanes), _mm_load_pd(lanes + 2));
            return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        }

        template<typename... Inputs>
        static void add16(double *lanes, Inputs... p) {
            for (int i = 0; i < 4; i += 2) {
                auto a = _mm_add_pd(term((p + i)...), term((p + i + 8)...));
                auto b = _mm_add_pd(term((p + i + 4)...), term((p + i + 12)...));
                _mm_store_pd(lanes + i, _mm_add_pd(_mm_load_pd(lanes + i), _mm_add_pd(a, b)));
            }
        }
    };
#endif

#ifdef __AVX__
    template<>
    struct ProfileBlock<float, 32> : ProfileBlock<float, 16> {
        static __m256 term(const float *a) { return _mm256_loadu_ps(a); }
        static __m256 term(const float *a, const float *b) { return _mm256_mul_ps(term(a), term(b)); }
        static __m256 term(const float *a, const float *b, const float *c) { return _mm256_mul_ps(term(a, b), term(c)); }

        static void add8(float *lanes, __m256 x) {
            auto sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
            _mm_store_ps(lanes, _mm_add_ps(_mm_load_ps(lanes), sum));
        }

        template<typename... Inputs>
        static void add16(float *lanes, Inputs... p) {
            add8(lanes, _mm256_add_ps(term(p...), term((p + 8)...)));
        }
    };

    template<>
    struct ProfileBlock<double, 32> : ProfileBlock<double, 16> {
        static __m256d term(const double *a) { return _mm256_loadu_pd(a); }
        static __m256d term(const double *a, const double *b) { return _mm256_mul_pd(term(a), term(b)); }
        static __m256d term(const double *a, const double *b, const double *c) { return _mm256_mul_pd(term(a, b), term(c)); }

        template<typename... Inputs>
        static void add4(double *lanes, Inputs... p) {
            _mm256_store_pd(lanes, _mm256_add_pd(_mm256_load_pd(lanes), term(p...)));
        }

        static double sum(const double *lanes) {
            auto x = _mm256_load_pd(lanes);
            auto pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
            return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        }

        template<typename... Inputs>
        static void add16(double *lanes, Inputs... p) {
            auto a = _mm256_add_pd(term(p...), term((p + 8)...));
            auto b = _mm256_add_pd(term((p + 4)...), term((p + 12)...));
            _mm256_store_pd(lanes, _mm256_add_pd(_mm256_load_pd(lanes), _mm256_add_pd(a, b)));
        }
    };
#endif

#ifdef __AVX512F__
    template<>
    struct ProfileBlock<float, 64> : ProfileBlock<float, 32> {
        static __m512 term(const float *a) { return _mm512_loadu_ps(a); }
        static __m512 term(const float *a, const float *b) { return _mm512_mul_ps(term(a), term(b)); }
        static __m512 term(const float *a, const float *b, const float *c) { return _mm512_mul_ps(term(a, b), term(c)); }

        template<typename... Inputs>
        static void add16(float *lanes, Inputs... p) {
            auto x = term(p...);
            auto lo = _mm512_castps512_ps256(x);
            auto hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1));
            ProfileBlock<float, 32>::add8(lanes, _mm256_add_ps(lo, hi));
        }
    };

    template<>
    struct ProfileBlock<double, 64> : ProfileBlock<double, 32> {
        static __m512d term(const double *a) { return _mm512_loadu_pd(a); }
        static __m512d term(const double *a, const double *b) { return _mm512_mul_pd(term(a), term(b)); }
        static __m512d term(const double *a, const double *b, const double *c) { return _mm512_mul_pd(term(a, b), term(c)); }

        template<typename... Inputs>
        static void add16(double *lanes, Inputs... p) {
            auto x = _mm512_add_pd(term(p...), term((p + 8)...));
            auto sum = _mm256_add_pd(_mm512_castpd512_pd256(x), _mm512_extractf64x4_pd(x, 1));
            _mm256_store_pd(lanes, _mm256_add_pd(_mm256_load_pd(lanes), sum));
        }
    };
#endif

    template<typename T, int Alignment>
    class ProfileReductions {
        template<typename... Inputs>
        static T reduce(int64_t n, Inputs... p) {
            using Block = ProfileBlock<T, Alignment>;
            alignas(Alignment) T lanes[4] = {};
            // Keep both alphabet sizes unrolled when n comes from Options.
            if (n == 20) {
                Block::add16(lanes, p...);
                Block::add4(lanes, (p + 16)...);
            } else if (n == 4) {
                Block::add4(lanes, p...);
            } else {
                int64_t i = 0;
                for (; i + 16 <= n; i += 16) {
                    Block::add16(lanes, (p + i)...);
                }
                for (; i + 4 <= n; i += 4) {
                    Block::add4(lanes, (p + i)...);
                }
                for (int j = 0; i < n; ++i, ++j) {
                    lanes[j] += ProfileBlock<T, sizeof(T)>::term((p + i)...);
                }
            }
            return Block::sum(lanes);
        }

    public:
        T vector_sum(T *a, int64_t n) { return reduce(n, a); }
        T vector_multiply_sum(T *a, T *b, int64_t n) { return reduce(n, a, b); }
        T vector_multiply3_sum(T *a, T *b, T *c, int64_t n) { return reduce(n, a, b, c); }
        T vector_dot_product_rot(T *a, T *b, T *rot, int64_t n) {
            return reduce(n, a, rot) * reduce(n, b, rot);
        }
    };
}
}
#endif
