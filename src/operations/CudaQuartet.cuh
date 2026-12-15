#pragma once

#include "Brent.h"
#include "CudaQuartets.h"
#include "DeterministicMath.h"
#include <math_constants.h>

namespace veryfasttree {
namespace quartet {

// All lanes execute the same scalar search. The rate table and site terms
// are cooperative, with a single ordered fold to retain underflow boundaries.
struct Block {
    CudaTree tree;
    int categories, accuracy, upCapacity;
    const double *rates;
    const int64_t *ratecat;
    double *workspace;

    __device__ int temporary(int index) const {
        return -(upCapacity + 3 * (int) blockIdx.x + index + 1);
    }

    __device__ double *vectors(int node, int pos) const {
        const size_t index = node < 0 ? -node - 1 : node - tree.leaves;
        return (node < 0 ? workspace : tree.vectors) + (index * tree.sites + pos) * 20;
    }

    __device__ const double *read(int node, int pos) const {
        if (node >= 0 && node < tree.leaves) {
            return tree.model->freq[tree.codes[(size_t) node * tree.sites + pos]];
        }
        const double *v = vectors(node, pos);
        return isnan(v[0]) ? tree.model->freq[20] : v;
    }

    __device__ void exponentials(double *table, double length) const {
        for (int i = threadIdx.x; i < categories * 20; i += blockDim.x) {
            const double rel = fmax(length * rates[i / 20], Constants::MLMinRelBranchLengthDouble);
            table[i] = deterministic_exp(rel * tree.model->eigen[i % 20]);
        }
    }

    __device__ __noinline__ void posterior(int dest, int a, int b, double lenA, double lenB) const {
        extern __shared__ double scratch[];
        double *expA = scratch, *expB = expA + categories * 20;
        exponentials(expA, fmax(lenA, Constants::MLMinBranchLengthDouble));
        exponentials(expB, fmax(lenB, Constants::MLMinBranchLengthDouble));
        __syncthreads();
        for (int p = threadIdx.x; p < tree.sites; p += blockDim.x) {
            const double *left = read(a, p), *right = read(b, p);
            double *out = vectors(dest, p);
            if (left == tree.model->freq[20] && right == tree.model->freq[20]) {
                out[0] = CUDART_NAN;
            } else {
                const int offset = 20 * ratecat[p];
                posterior20(*tree.model, left, right, expA + offset, expB + offset, out);
            }
        }
        __syncthreads();
    }

    __device__ __noinline__ double pair(int a, int b, double length, double *sites = nullptr,
                                        bool first = false) const {
        extern __shared__ double scratch[];
        double *terms = scratch + categories * 20;
        exponentials(scratch, length);
        __syncthreads();
        for (int p = threadIdx.x; p < tree.sites; p += blockDim.x) {
            const double *left = read(a, p), *right = read(b, p);
            const bool gap = left == tree.model->freq[20] && right == tree.model->freq[20];
            const double value = gap ? 1.0 : dot20(scratch + 20 * ratecat[p], left, right);
            terms[p] = value;
            if (sites) {
                sites[p] = first ? value : sites[p] * value;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            double lk = 1.0, loglk = 0.0;
            int p = 0;
            while (p < tree.sites) {
                // Evaluate consecutive prefixes in the original order. Commit
                // only through the first threshold crossing, then rescale and
                // restart at the next site. The lookahead removes two loop
                // branches per site when the running product stays in range.
                if (p + 8 <= tree.sites) {
                    double prefix[8], value = lk;
                    unsigned crossings = 0;
                    const uint64_t low = math_detail::bits(Constants::LkUnderflow);
                    const uint64_t high = math_detail::bits(Constants::LkUnderflowInv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        value *= terms[p + j];
                        prefix[j] = value;
                        // Positive binary64 bit patterns are ordered as integers.
                        if (math_detail::bits(value) - low > high - low) crossings |= 1u << j;
                    }
                    if (!crossings) {
                        lk = value;
                        p += 8;
                        continue;
                    }
                    const int first = __ffs(crossings);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (first == j + 1) lk = prefix[j];
                    }
                    p += first;
                } else {
                    lk *= terms[p++];
                }
                while (lk < Constants::LkUnderflow) {
                    lk *= Constants::LkUnderflowInv;
                    loglk -= Constants::LogLkUnderflow;
                }
                while (lk > Constants::LkUnderflowInv) {
                    lk *= Constants::LkUnderflow;
                    loglk += Constants::LogLkUnderflow;
                }
            }
            terms[tree.sites] = loglk + deterministic_log(lk);
        }
        __syncthreads();
        const double result = terms[tree.sites];
        __syncthreads();
        return result;
    }

    struct Objective {
        int a, b;
        __device__ double operator()(double length, const Block &block) const {
            return -block.pair(a, b, length);
        }
    };

    __device__ __noinline__ double optimize(int a, int b, double &length) const {
        const double xmin = Constants::MLMinBranchLengthDouble;
        const branch_search::Bracket bracket(xmin, fmax(length, xmin), 6.0);
        double value, second;
        length = branch_search::minimize(xmin, bracket, 6.0, Objective{a, b}, *this,
                                         Constants::MLFTolBranchLengthDouble,
                                         Constants::MLMinBranchLengthToleranceDouble, value, second);
        return -value;
    }

    __device__ double score(int a, int b, int c, int d, const double *len, double *sites) const {
        const int ab = temporary(0), cd = temporary(1);
        posterior(ab, a, b, len[0], len[1]);
        posterior(cd, c, d, len[2], len[3]);
        const double left = pair(a, b, len[0] + len[1], sites, true);
        const double right = pair(c, d, len[2] + len[3], sites);
        return (left + right) + pair(ab, cd, len[4], sites);
    }

    __device__ __noinline__ double optimizeQuartet(int a, int b, int c, int d, double *len,
                                                   double *sites, bool *star = nullptr) const {
        const double xmin = Constants::MLMinBranchLengthDouble;
        for (int i = 0; i < 5; ++i) {
            len[i] = fmax(len[i], xmin);
        }
        const int ab = temporary(0), cd = temporary(1), triple = temporary(2);
        posterior(ab, a, b, len[0], len[1]);
        posterior(cd, c, d, len[2], len[3]);
        const double center = optimize(ab, cd, len[4]);
        if (star) {
            *star = pair(ab, cd, xmin) < center - Constants::closeLogLkLimit;
            if (*star) {
                const double left = pair(a, b, len[0] + len[1]);
                const double right = pair(c, d, len[2] + len[3]);
                return center + (left + right);
            }
        }
        posterior(triple, b, cd, len[1], len[4]);
        optimize(a, triple, len[0]);
        posterior(triple, a, cd, len[0], len[4]);
        optimize(b, triple, len[1]);
        posterior(ab, a, b, len[0], len[1]);
        posterior(triple, ab, d, len[4], len[3]);
        optimize(c, triple, len[2]);
        posterior(triple, ab, c, len[4], len[2]);
        const double right = optimize(d, triple, len[3]);
        if (sites) {
            pair(triple, d, len[3], sites, true);
        }
        const double middle = pair(ab, c, len[4] + len[2], sites);
        return (right + middle) + pair(a, b, len[0] + len[1], sites);
    }
};

__global__ void prepareUp(Block block, const CudaQuartet *jobs) {
    const CudaQuartet &q = jobs[blockIdx.x];
    block.posterior(q.node[0], q.node[2], q.node[3], q.length[2], q.length[3]);
}

__global__ void optimizeLengths(Block block, CudaQuartet *jobs) {
    CudaQuartet &q = jobs[blockIdx.x];
    double len[3] = {q.length[0], q.length[1], q.length[2]};
    const int other = block.temporary(0);
    for (int round = 0; round < 2; ++round) {
        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            block.posterior(other, q.node[b], q.node[c], len[b], len[c]);
            block.optimize(q.node[a], other, len[a]);
        }
    }
    if (q.node[3] >= 0) {
        block.posterior(q.node[3], q.node[0], q.node[1], len[0], len[1]);
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < 3; ++i) {
            q.length[i] = len[i];
        }
    }
}

__global__ void testSplits(Block block, CudaQuartet *jobs, double *rows) {
    CudaQuartet &q = jobs[blockIdx.x];
    const int a = q.node[0], b = q.node[1], c = q.node[2], d = q.node[3];
    const double *len = q.length;
    double ac[5] = {len[0], len[2], len[1], len[3], len[4]};
    double ad[5] = {len[0], len[3], len[2], len[1], len[4]};
    const int sites = block.tree.sites;
    double *row = rows + blockIdx.x * (3 + 3 * sites);
    const double x = block.score(a, b, c, d, len, row + 3);
    double y = block.optimizeQuartet(a, c, b, d, ac, row + 3 + sites);
    double z = block.optimizeQuartet(a, d, c, b, ad, row + 3 + 2 * sites);
    if (y > z) {
        if (block.accuracy > 1 || y > x - Constants::closeLogLkLimit) {
            y = block.optimizeQuartet(a, c, b, d, ac, row + 3 + sites);
        }
    } else if (block.accuracy > 1 || z > x - Constants::closeLogLkLimit) {
        z = block.optimizeQuartet(a, d, c, b, ad, row + 3 + 2 * sites);
    }
    if (threadIdx.x == 0) {
        q.loglk[0] = row[0] = x;
        q.loglk[1] = row[1] = y;
        q.loglk[2] = row[2] = z;
    }
}

__global__ void optimizeNNI(Block block, CudaQuartet *jobs) {
    CudaQuartet &q = jobs[blockIdx.x];
    const int a = q.node[0], b = q.node[1], c = q.node[2], d = q.node[3];
    const double *len = q.length;
    double ab[5] = {len[0], len[1], len[2], len[3], len[4]};
    double ac[5] = {len[0], len[2], len[1], len[3], len[4]};
    double ad[5] = {len[0], len[3], len[2], len[1], len[4]};
    const double limit = Constants::closeLogLkLimit;
    const double shortEdge = 2.0 * Constants::MLMinBranchLengthDouble;
    bool considerAC = true, considerAD = true, star = false;
    double x = 0.0, y = 0.0, z = 0.0;
    const int rounds = block.accuracy < 2 ? 2 : block.accuracy;
    for (int iter = 0; iter < rounds; ++iter) {
        x = block.optimizeQuartet(a, b, c, d, ab, nullptr, &star);
        if (star) {
            y = z = -1e20;
            break;
        }
        if (considerAC) y = block.optimizeQuartet(a, c, b, d, ac, nullptr);
        if (considerAD) z = block.optimizeQuartet(a, d, c, b, ad, nullptr);
        if (block.accuracy < 2) {
            if (y < x - limit || (ac[4] <= shortEdge && y < x)) considerAC = false;
            if (z < x - limit || (ad[4] <= shortEdge && z < x)) considerAD = false;
            if ((!considerAC && !considerAD) || (y > x + limit && y > z + limit)
                || (z > x + limit && z > y + limit)) break;
        }
    }
    if (threadIdx.x == 0) {
        q.loglk[0] = x;
        q.loglk[1] = y;
        q.loglk[2] = z;
        q.star = star;
        if (star) {
            q.choice = 0;
            q.length[4] = ab[4];
        } else {
            q.choice = y > x && y > z ? 1 : z > x && z > y ? 2 : 0;
            const double *best = q.choice == 1 ? ac : q.choice == 2 ? ad : ab;
            for (int i = 0; i < 5; ++i) {
                q.length[i] = best[i];
            }
        }
    }
}

}
}
