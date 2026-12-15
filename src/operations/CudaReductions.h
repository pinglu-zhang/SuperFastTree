#ifndef VERYFASTTREE_CUDAREDUCTIONS_H
#define VERYFASTTREE_CUDAREDUCTIONS_H

#ifdef __CUDACC__
#define SFT_DOT_INLINE __host__ __device__ __forceinline__
#else
#define SFT_DOT_INLINE inline
#endif

namespace veryfasttree {
namespace detail {
    SFT_DOT_INLINE double dotTerm(int i, const double *a) {
        return a[i];
    }

    SFT_DOT_INLINE double dotTerm(int i, const double *a, const double *b) {
        return a[i] * b[i];
    }

    SFT_DOT_INLINE double dotTerm(int i, const double *a, const double *b, const double *c) {
        return (a[i] * b[i]) * c[i];
    }
}

// Match ProfileBlock::add16, add4 and sum, including the initial +0.
// Splitting a site among threads would change this reduction order.
template<typename... Inputs>
SFT_DOT_INLINE double dot20(Inputs... p) {
    double lane[4];
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < 4; ++i) {
        const double a = detail::dotTerm(i, p...) + detail::dotTerm(i + 8, p...);
        const double b = detail::dotTerm(i + 4, p...) + detail::dotTerm(i + 12, p...);
        lane[i] = (0.0 + (a + b)) + detail::dotTerm(i + 16, p...);
    }
    return (lane[0] + lane[2]) + (lane[1] + lane[3]);
}
}

#undef SFT_DOT_INLINE
#endif
