#pragma once

#include "Brent.h"
#include "CudaQuartets.h"
#include "DeterministicMath.h"
#include <math_constants.h>

namespace veryfasttree {
namespace quartet {

// Each topology has two posteriors, one triplet, and (for alignments
// exceeding the shared-memory budget) one transposed array of products.
constexpr int temporaries = 4;

// All lanes execute the same scalar search. The rate table and site terms
// are cooperative, with a single ordered fold to retain underflow boundaries.
struct Block {
    CudaTree tree;
    int categories, accuracy, upCapacity;
    const double *rates;
    const int64_t *ratecat;
    double *workspace;
    bool sharedProducts;

    __device__ int temporary(int index) const {
        return -(upCapacity + temporaries * (int) blockIdx.x + index + 1);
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
        // Standalone profile jobs span multiple blocks along the alignment.
        // Inside a branch search the same block owns all positions.
        for (int p = blockIdx.y * blockDim.x + threadIdx.x; p < tree.sites; p += blockDim.x * gridDim.y) {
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

    __device__ double *products() const {
        extern __shared__ double scratch[];
        return sharedProducts ? scratch + categories * 20 + tree.sites + 1 : vectors(temporary(3), 0);
    }

    __device__ void preparePair(int a, int b) const {
        double *product = products();
        for (int p = threadIdx.x; p < tree.sites; p += blockDim.x) {
            const double *left = read(a, p), *right = read(b, p);
            if (left == tree.model->freq[20] && right == tree.model->freq[20]) {
                product[p] = CUDART_NAN;
                continue;
            }
            #pragma unroll
            for (int k = 0; k < 20; ++k) product[k * tree.sites + p] = left[k] * right[k];
        }
    }

    // Keep one-shot pair scores in their original (rate * left) * right
    // order. Brent reuses the same (left * right) products at every length.
    template<bool prepared = false>
    __device__ __noinline__ double pair(int a, int b, double length, double *sites = nullptr,
                                        bool first = false) const {
        extern __shared__ double scratch[];
        double *terms = scratch + categories * 20;
        exponentials(scratch, length);
        __syncthreads();
        for (int p = threadIdx.x; p < tree.sites; p += blockDim.x) {
            double value = 1.0;
            const double *exp = scratch + 20 * ratecat[p];
            if (prepared) {
                const double *product = products() + p;
                if (!isnan(product[0])) {
                    double site[20];
                    #pragma unroll
                    for (int k = 0; k < 20; ++k) site[k] = product[k * tree.sites];
                    value = dot20(site, exp);
                }
            } else {
                const double *left = read(a, p), *right = read(b, p);
                if (left != tree.model->freq[20] || right != tree.model->freq[20])
                    value = dot20(exp, left, right);
            }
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
                    const unsigned low = __double2hiint(Constants::LkUnderflow) + 1;
                    const unsigned high = __double2hiint(Constants::LkUnderflowInv) - 1;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        value *= terms[p + j];
                        prefix[j] = value;
                        // A matching high word can end the lookahead early,
                        // but the actual rescale always uses the full value.
                        if (__double2hiint(value) - low > high - low) crossings |= 1u << j;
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
        __device__ double operator()(double length, const Block &block) const {
            return -block.pair<true>(0, 0, length);
        }
    };

    __device__ __noinline__ double optimize(int a, int b, double &length) const {
        preparePair(a, b);
        const double xmin = Constants::MLMinBranchLengthDouble;
        const branch_search::Bracket bracket(xmin, fmax(length, xmin), 6.0);
        double value, second;
        length = branch_search::minimize(xmin, bracket, 6.0, Objective{}, *this,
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

    __device__ double optimizeCenter(int a, int b, int c, int d, double *len) const {
        const double xmin = Constants::MLMinBranchLengthDouble;
        for (int i = 0; i < 5; ++i) {
            len[i] = fmax(len[i], xmin);
        }
        const int ab = temporary(0), cd = temporary(1);
        posterior(ab, a, b, len[0], len[1]);
        posterior(cd, c, d, len[2], len[3]);
        return optimize(ab, cd, len[4]);
    }

    __device__ __noinline__ double optimizeSides(int a, int b, int c, int d, double *len,
                                                 double *sites) const {
        const int ab = temporary(0), cd = temporary(1), triple = temporary(2);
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

    __device__ double optimizeQuartet(int a, int b, int c, int d, double *len, double *sites) const {
        optimizeCenter(a, b, c, d, len);
        return optimizeSides(a, b, c, d, len, sites);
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

// One block per topology. The stream boundary between center and side
// searches broadcasts AB's star decision without a trip to the host.
// The same block index owns the same AB/CD posteriors in both kernels.
struct Trials {
    double length[3][5], lk[3];
    unsigned active;
    bool star;
};

__global__ void centerNNI(Block block, const CudaQuartet *jobs, Trials *states, bool first) {
    const int job = blockIdx.x / 3, t = blockIdx.x % 3;
    Trials &s = states[job];
    if (!first && !(s.active & (1u << t))) return;
    const CudaQuartet &q = jobs[job];
    const int b = t + 1, c = t == 1 ? 1 : 2, d = t == 2 ? 1 : 3;
    double len[5] = {q.length[0], q.length[b], q.length[c], q.length[d], q.length[4]};
    if (!first) {
        for (int i = 0; i < 5; ++i) len[i] = s.length[t][i];
    }
    const double center = block.optimizeCenter(q.node[0], q.node[b], q.node[c], q.node[d], len);
    if (t == 0) {
        const bool star = block.pair<true>(0, 0, Constants::MLMinBranchLengthDouble)
                          < center - Constants::closeLogLkLimit;
        if (star) {
            const double left = block.pair(q.node[0], q.node[1], len[0] + len[1]);
            const double right = block.pair(q.node[2], q.node[3], len[2] + len[3]);
            if (threadIdx.x == 0) s.lk[0] = center + (left + right);
        }
        if (threadIdx.x == 0) s.star = star;
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < 5; ++i) s.length[t][i] = len[i];
    }
}

__global__ void optimizeNNI(Block block, const CudaQuartet *jobs, Trials *states, bool first) {
    const int job = blockIdx.x / 3, t = blockIdx.x % 3;
    Trials &s = states[job];
    if (s.star || (!first && !(s.active & (1u << t)))) return;
    const int *node = jobs[job].node;
    double len[5];
    for (int i = 0; i < 5; ++i) len[i] = s.length[t][i];
    const double lk = block.optimizeSides(node[0], node[t + 1], node[t == 1 ? 1 : 2],
                                          node[t == 2 ? 1 : 3], len, nullptr);
    if (threadIdx.x == 0) {
        s.lk[t] = lk;
        for (int i = 0; i < 4; ++i) s.length[t][i] = len[i];
    }
}

__global__ void selectNNI(CudaQuartet *jobs, Trials *states, int count, bool first, bool last, bool fast) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Trials &s = states[i];
    if (!first && !s.active) return;
    CudaQuartet &q = jobs[i];
    if (s.star) {
        s.active = 0;
        q.star = true;
        q.choice = 0;
        q.loglk[0] = s.lk[0];
        q.loglk[1] = q.loglk[2] = -1e20;
        q.length[4] = s.length[0][4];
        return;
    }
    const double x = s.lk[0], y = s.lk[1], z = s.lk[2];
    if (!last) {
        unsigned active = 7;
        if (fast) {
            const double limit = Constants::closeLogLkLimit;
            const double shortEdge = 2.0 * Constants::MLMinBranchLengthDouble;
            if (y < x - limit || (s.length[1][4] <= shortEdge && y < x)) active &= ~2u;
            if (z < x - limit || (s.length[2][4] <= shortEdge && z < x)) active &= ~4u;
            if (active == 1 || (y > x + limit && y > z + limit)
                || (z > x + limit && z > y + limit)) active = 0;
        }
        s.active = active;
        if (active) return;
    }
    q.star = false;
    q.loglk[0] = x;
    q.loglk[1] = y;
    q.loglk[2] = z;
    q.choice = y > x && y > z ? 1 : z > x && z > y ? 2 : 0;
    for (int k = 0; k < 5; ++k) q.length[k] = s.length[q.choice][k];
}

}
}
