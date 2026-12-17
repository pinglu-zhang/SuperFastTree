#ifndef VERYFASTTREE_CUDAPOSTERIOR_H
#define VERYFASTTREE_CUDAPOSTERIOR_H

#include "../Constants.h"
#include "CudaReductions.h"
#include <cstddef>

#ifdef __CUDACC__
#define SFT_POSTERIOR_INLINE __host__ __device__ __forceinline__
#define SFT_UNROLL_SITES _Pragma("unroll")
#else
#define SFT_POSTERIOR_INLINE inline
#define SFT_UNROLL_SITES
#endif

namespace veryfasttree {
    struct alignas(32) CudaModel {
        double freq[21][20]; // Last row is the gap code.
        double statinv[20], eigen[20];
        double inverse[20][20]; // inverse[j][k] = eigeninvT[k][j]
        double nearP[20][20], nearFreq[20][20];
        bool exact;
    };

#ifdef __CUDACC__
    __device__ inline void loadCudaModel(CudaModel &dst, const CudaModel &src) {
        constexpr int n = int(offsetof(CudaModel, exact) / sizeof(double));
        const double *s = reinterpret_cast<const double *>(&src);
        double *d = reinterpret_cast<double *>(&dst);
        for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
        if (threadIdx.x == 0) dst.exact = src.exact;
    }
#endif

    // One independent site. Keep the small temporary vectors statically
    // indexed so that nvcc can scalarize them into registers.
    SFT_POSTERIOR_INLINE void posterior20(const CudaModel &m, const double *a, const double *b,
                                          const double *expA, const double *expB, double *out) {
        double left[20], right[20], post[20];
        SFT_UNROLL_SITES
        for (int i = 0; i < 20; ++i) {
            left[i] = a[i] * expA[i];
            right[i] = b[i] * expB[i];
        }
        SFT_UNROLL_SITES
        for (int i = 0; i < 20; ++i) {
            const double v = (dot20(left, m.freq[i]) * dot20(right, m.freq[i])) * m.statinv[i];
            post[i] = v >= 0.0 ? v : 0.0;
        }

        const double invTotal = 1.0 / dot20(post);
        int ch = -1;
        double dominant = 0.0;
        SFT_UNROLL_SITES
        for (int i = 0; i < 20; ++i) {
            post[i] *= invTotal;
            if (post[i] >= Constants::approxMLminf) {
                ch = i;
                dominant = post[i];
            }
        }
        if (!m.exact && ch >= 0) {
            const double w = (dominant - m.nearP[ch][ch]) / (1.0 - m.nearP[ch][ch]);
            const double other = 1.0 - w;
            bool rough = true;
            SFT_UNROLL_SITES
            for (int i = 0; i < 20; ++i) {
                if (i != ch && other * m.nearP[ch][i] < post[i] * Constants::approxMLminratio)
                    rough = false;
            }
            if (rough) {
                const double weighted = w * m.statinv[ch];
                SFT_UNROLL_SITES
                for (int i = 0; i < 20; ++i)
                    out[i] = weighted * m.freq[ch][i] + other * m.nearFreq[ch][i];
                return;
            }
        }
        for (int i = 0; i < 20; ++i)
            out[i] = dot20(post, m.inverse[i]);
    }
}

#undef SFT_POSTERIOR_INLINE
#undef SFT_UNROLL_SITES
#endif
