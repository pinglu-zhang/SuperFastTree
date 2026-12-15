#pragma once

#include "CudaJoining.h"
#include "CudaReductions.h"
#include "../Constants.h"

namespace veryfasttree {

// Match averageProfile's code packing, including at lambda = 0 or 1.
// A lone mixed site must still be renormalized after weighting.
__device__ inline void weightedJoin(CudaSite &out, const CudaDistanceMatrix &matrix,
                                    int ca, double wa, const double *fa,
                                    int cb, double wb, const double *fb, double lambda) {
    constexpr int gap = 127;
    const double a = lambda * wa, b = (1.0 - lambda) * wb;
    out.weight = a + b;
    int code = gap;
    if (out.weight > 0) {
        if (wa > 0 && ca != gap && (wb <= 0 || ca == cb)) code = ca;
        else if (wa <= 0 && wb > 0 && cb != gap) code = cb;
    }
    out.code = code;
    if (out.weight <= 0 || code != gap) return;
    double f[20];
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        if (wa > 0) {
            f[i] = fa[i] * a;
            if (wb > 0) f[i] += fb[i] * b;
        } else f[i] = fb[i] * b;
    }
    const double total = dot20(f, matrix.total);
    const double scale = 1.0 / total;
    #pragma unroll
    for (int i = 0; i < 20; ++i)
        out.freq[i] = total > Constants::fPostTotalToleranceDouble ? f[i] * scale : matrix.freq[0][i];
}
}
