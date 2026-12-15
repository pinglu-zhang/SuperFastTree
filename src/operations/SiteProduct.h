#pragma once
#include "DeterministicMath.h"

#ifdef __CUDACC__
#define SFT_PRODUCT_INLINE __host__ __device__ __forceinline__
#else
#define SFT_PRODUCT_INLINE inline
#endif

namespace veryfasttree {
// Brent evaluations use 128 independent products. Extracting a power of
// two from a normal likelihood changes no significand bits. All partials
// lie in [1,2), so the final balanced tree fits in binary64 without scaling.
SFT_PRODUCT_INLINE double normalizedProduct(double value, int &power) {
    const auto word = math_detail::bits(value);
    power += int(word >> 52) - 1023;
    return math_detail::value((word & ((1ULL << 52) - 1)) | (1023ULL << 52));
}

SFT_PRODUCT_INLINE double logProduct(double mantissa, int power) {
    return deterministic_log(mantissa) + power * 0.69314718055994530942;
}

struct SiteProduct {
    double lanes[128];
    int power = 0;
    SiteProduct() {
        for (double &lane : lanes) lane = 1.0;
    }
    void multiply(int64_t site, double term) {
        auto &lane = lanes[site % 128];
        lane = normalizedProduct(lane * term, power);
    }
    double logLikelihood() {
        for (int i = 0; i < 128; i += 32) {
            for (int d = 16; d; d >>= 1)
                for (int j = i; j < i + d; ++j) lanes[j] *= lanes[j + d];
        }
        return logProduct((lanes[0] * lanes[64]) * (lanes[32] * lanes[96]), power);
    }
};
}
#undef SFT_PRODUCT_INLINE
