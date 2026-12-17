#pragma once

#include "Brent.h"
#include "SiteProduct.h"
#include "CudaQuartets.h"
#include "DeterministicMath.h"
#include <math_constants.h>

namespace veryfasttree {
namespace quartet {

// Each topology gets two posteriors, one triplet and transposed products.
// Four read-only input slots are shared by the three trials of a job.
constexpr int inputs = 12;
constexpr int temporaries = inputs + 4;

__device__ inline double *sharedScratch() {
    extern __shared__ __align__(32) unsigned char rawShared[];
    return reinterpret_cast<double *>(rawShared);
}

// All lanes execute the same scalar search. Prepared searches distribute the
// products over fixed lanes. One-shot scores retain the original serial fold.
struct Block {
    CudaTree tree;
    int categories, accuracy, upCapacity;
    const double *rates;
    const int64_t *ratecat;
    double *workspace;
    bool sharedProducts;
    int upLimit;
    double *overflow;
    double *scratchProfiles;
    int modelOffset;

    __device__ const CudaModel &model() const {
        return modelOffset > 0 ? *reinterpret_cast<const CudaModel *>(sharedScratch() + modelOffset)
                               : *tree.model;
    }

    __device__ void initModel() const {
        if (modelOffset > 0) {
            loadCudaModel(*reinterpret_cast<CudaModel *>(sharedScratch() + modelOffset), *tree.model);
            __syncthreads();
        }
    }

    __device__ int temporary(int index) const {
        const int base = temporaries * int(blockIdx.x);
        const int offset = index < inputs ? 4 * int(blockIdx.z) + index : index;
        return -(upCapacity + base + offset + 1);
    }

    __device__ double *vectors(int node, int pos) const {
        if (node >= 0) return tree.profile(node, pos);
        int index = -node - 1;
        if (index >= upCapacity)
            return scratchProfiles + (size_t(index - upCapacity) * tree.sites + pos) * 20;
        if (index >= upLimit)
            return overflow + (size_t(index - upLimit) * tree.sites + pos) * 20;
        return workspace + (size_t(index) * tree.sites + pos) * 20;
    }

    __device__ int input(int node, int k) const {
        const bool mapped = node >= 0 ? node >= tree.leaves + tree.resident
                                      : -node - 1 >= upLimit;
        return mapped ? temporary(inputs + k) : node;
    }

    __device__ const double *read(int node, int pos) const {
        const CudaModel &m = model();
        if (node >= 0 && node < tree.leaves) {
            return m.freq[tree.codes[(size_t) node * tree.sites + pos]];
        }
        const double *v = vectors(node, pos);
        return isnan(v[0]) ? m.freq[20] : v;
    }

    __device__ void exponentials(double *table, double length) const {
        const CudaModel &m = model();
        for (int i = threadIdx.x; i < categories * 20; i += blockDim.x) {
            const double rel = fmax(length * rates[i / 20], Constants::MLMinRelBranchLengthDouble);
            table[i] = deterministic_exp(rel * m.eigen[i % 20]);
        }
    }

    __device__ __noinline__ void posterior(int dest, int a, int b, double lenA, double lenB) const {
        double *scratch = sharedScratch();
        double *expA = scratch, *expB = expA + categories * 20;
        exponentials(expA, fmax(lenA, Constants::MLMinBranchLengthDouble));
        exponentials(expB, fmax(lenB, Constants::MLMinBranchLengthDouble));
        __syncthreads();
        const CudaModel &m = model();
        // Standalone profile jobs span multiple blocks along the alignment.
        // Inside a branch search the same block owns all positions.
        for (int p = blockIdx.y * blockDim.x + threadIdx.x; p < tree.sites; p += blockDim.x * gridDim.y) {
            const double *left = read(a, p), *right = read(b, p);
            double *out = vectors(dest, p);
            if (left == m.freq[20] && right == m.freq[20]) {
                out[0] = CUDART_NAN;
            } else {
                const int offset = 20 * ratecat[p];
                posterior20(m, left, right, expA + offset, expB + offset, out);
            }
        }
        __syncthreads();
    }

    __device__ double *products() const {
        double *scratch = sharedScratch();
        // One-shot site terms are written only after the last use of a
        // prepared pair, so both can follow the exponential table.
        return sharedProducts ? scratch + categories * 20 : vectors(temporary(3), 0);
    }

    __device__ void preparePair(int a, int b) const {
        double *product = products();
        const double *gap = model().freq[20];
        for (int p = threadIdx.x; p < tree.sites; p += blockDim.x) {
            const double *left = read(a, p), *right = read(b, p);
            if (left == gap && right == gap) {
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
        double *scratch = sharedScratch();
        // The transposed product bank also holds the ordered one-shot terms.
        // For wide inputs this bank is in global memory, private to this trial.
        double *terms = products();
        exponentials(scratch, length);
        __syncthreads();
        const double *gap = model().freq[20];
        double partial = 1.0;
        int power = 0;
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
                if (left != gap || right != gap)
                    value = dot20(exp, left, right);
            }
            if (prepared) partial = normalizedProduct(partial * value, power);
            else terms[p] = value;
            if (sites) {
                sites[p] = first ? value : sites[p] * value;
            }
        }
        __syncthreads();
        if (prepared) {
            // All rate reads have completed. Reuse the rate table for four
            // warp products and their exact integer scale factors.
            #pragma unroll
            for (int d = 16; d; d >>= 1) {
                partial *= __shfl_down_sync(0xffffffff, partial, d);
                power += __shfl_down_sync(0xffffffff, power, d);
            }
            if ((threadIdx.x & 31) == 0) {
                scratch[threadIdx.x / 32] = partial;
                scratch[4 + threadIdx.x / 32] = power;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const int scale = int((scratch[4] + scratch[5]) + (scratch[6] + scratch[7]));
                scratch[0] = logProduct((scratch[0] * scratch[2]) * (scratch[1] * scratch[3]), scale);
            }
            __syncthreads();
            const double result = scratch[0];
            __syncthreads();
            return result;
        }
        // Each lane stops at its own prefix. All eight start with the
        // actual running product and multiply in site order. An associative
        // warp scan would round intermediate products differently.
        if (threadIdx.x < 8) {
            double lk = 1.0, loglk = 0.0;
            int p = 0;
            while (p + 8 <= tree.sites) {
                double prefix = lk;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (threadIdx.x >= j) prefix *= terms[p + j];
                }
                const bool outside = prefix < Constants::LkUnderflow || prefix > Constants::LkUnderflowInv;
                const int last = __ffs(__ballot_sync(0xff, outside) | 0x80) - 1;
                lk = __shfl_sync(0xff, prefix, last);
                p += last + 1;
                rescale(lk, loglk);
            }
            while (p < tree.sites) {
                lk *= terms[p++];
                rescale(lk, loglk);
            }
            if (threadIdx.x == 0) terms[tree.sites] = loglk + deterministic_log(lk);
        }
        __syncthreads();
        const double result = terms[tree.sites];
        __syncthreads();
        return result;
    }

    __device__ static void rescale(double &lk, double &loglk) {
        while (lk < Constants::LkUnderflow) {
            lk *= Constants::LkUnderflowInv;
            loglk -= Constants::LogLkUnderflow;
        }
        while (lk > Constants::LkUnderflowInv) {
            lk *= Constants::LkUnderflow;
            loglk += Constants::LogLkUnderflow;
        }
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

// Use contiguous loads across lanes for host-mapped vectors. Downward and
// ancestor slots have different resident boundaries. Keep the original IDs
// in the job so that the host can apply a swap without translating it back.
__global__ void gatherInputs(Block block, const CudaQuartet *jobs) {
    const int k = blockIdx.y, node = jobs[blockIdx.x].node[k];
    const int dst = block.input(node, k);
    if (dst == node) return;
    const auto *from = block.vectors(node, 0);
    auto *to = block.vectors(dst, 0);
    for (int i = threadIdx.x; i < block.tree.sites * 20; i += blockDim.x) to[i] = from[i];
}

__global__ void prepareUp(Block block, const CudaQuartet *jobs) {
    block.initModel();
    const CudaQuartet &q = jobs[blockIdx.x];
    block.posterior(q.node[0], q.node[2], q.node[3], q.length[2], q.length[3]);
}

__global__ void scoreCherries(Block block, CudaQuartet *jobs) {
    block.initModel();
    auto &q = jobs[blockIdx.x];
    block.posterior(q.node[0], q.node[2], q.node[3], q.length[2], q.length[3]);
    const double score = block.pair(q.node[2], q.node[3], q.length[2] + q.length[3]);
    if (!threadIdx.x) q.loglk[0] = score;
}

__global__ void optimizeLengths(Block block, CudaQuartet *jobs) {
    block.initModel();
    CudaQuartet &q = jobs[blockIdx.x];
    double len[3] = {q.length[0], q.length[1], q.length[2]};
    const int other = block.temporary(0);
    const int nodes[] = {block.input(q.node[0], 0), block.input(q.node[1], 1), block.input(q.node[2], 2)};
    for (int round = 0; round < 2; ++round) {
        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            block.posterior(other, nodes[b], nodes[c], len[b], len[c]);
            block.optimize(nodes[a], other, len[a]);
        }
    }
    if (q.node[3] >= 0) {
        const int dst = block.input(q.node[3], 3);
        block.posterior(dst, nodes[0], nodes[1], len[0], len[1]);
        if (dst != q.node[3]) {
            const auto *from = block.vectors(dst, 0);
            auto *to = block.vectors(q.node[3], 0);
            for (int i = threadIdx.x; i < block.tree.sites * 20; i += blockDim.x) to[i] = from[i];
        }
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < 3; ++i) {
            q.length[i] = len[i];
        }
    }
}

__global__ void testSplits(Block block, CudaQuartet *jobs, double *rows) {
    block.initModel();
    CudaQuartet &q = jobs[blockIdx.x];
    const int a = block.input(q.node[0], 0), b = block.input(q.node[1], 1);
    const int c = block.input(q.node[2], 2), d = block.input(q.node[3], 3);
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

// The center test is a dependency of all three fits. Its two posteriors
// stay in the AB slots until optimizeSides consumes them. A kernel boundary
// publishes the star decision before either alternative touches the inputs.
struct Trials {
    double length[3][5], score[3];
    unsigned active;
};

__global__ void testCenter(Block block, CudaQuartet *jobs, Trials *trials, int round) {
    CudaQuartet &q = jobs[blockIdx.x];
    Trials &t = trials[blockIdx.x];
    if (round && !t.active) return;
    block.initModel();
    const int a = block.input(q.node[0], 0), b = block.input(q.node[1], 1);
    const int c = block.input(q.node[2], 2), d = block.input(q.node[3], 3);
    const auto *l = round ? t.length[0] : q.length;
    double ab[5] = {l[0], l[1], l[2], l[3], l[4]};
    const double center = block.optimizeCenter(a, b, c, d, ab);
    const double xmin = Constants::MLMinBranchLengthDouble;
    if (block.pair<true>(0, 0, xmin) < center - Constants::closeLogLkLimit) {
        const double left = block.pair(a, b, ab[0] + ab[1]);
        const double right = block.pair(c, d, ab[2] + ab[3]);
        if (!threadIdx.x) {
            t.active = 0;
            q.star = true;
            q.choice = 0;
            q.loglk[0] = center + (left + right);
            q.loglk[1] = q.loglk[2] = -1e20;
            q.length[4] = ab[4];
        }
        return;
    }
    if (!threadIdx.x) {
        for (int k = 0; k < 5; ++k) t.length[0][k] = ab[k];
        if (!round) {
            t.active = 7;
            for (int k = 0; k < 5; ++k) {
                t.length[1][k] = l[k == 1 ? 2 : k == 2 ? 1 : k];
                t.length[2][k] = l[k == 1 ? 3 : k == 3 ? 1 : k];
            }
        }
    }
}

__global__ void optimizeNNI(Block block, const CudaQuartet *jobs, Trials *trials) {
    const int k = blockIdx.z;
    Trials &t = trials[blockIdx.x];
    if (!(t.active & (1u << k))) return;
    block.initModel();
    const auto &q = jobs[blockIdx.x];
    const int a = block.input(q.node[0], 0), b = block.input(q.node[1], 1);
    const int c = block.input(q.node[2], 2), d = block.input(q.node[3], 3);
    double len[5];
    for (int j = 0; j < 5; ++j) len[j] = t.length[k][j];
    const double score = k == 0 ? block.optimizeSides(a, b, c, d, len, nullptr)
                       : k == 1 ? block.optimizeQuartet(a, c, b, d, len, nullptr)
                                : block.optimizeQuartet(a, d, c, b, len, nullptr);
    if (!threadIdx.x) {
        t.score[k] = score;
        for (int j = 0; j < 5; ++j) t.length[k][j] = len[j];
    }
}

// Each job retains the previous score of a pruned alternative, just as on
// the CPU. Add gap votes only after all requested rounds have completed.
__global__ void selectNNI(CudaQuartet *jobs, Trials *trials, int count, int round, int accuracy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !trials[i].active) return;
    auto &t = trials[i];
    const double x = t.score[0], y = t.score[1], z = t.score[2];
    if (accuracy < 2) {
        const double limit = Constants::closeLogLkLimit;
        const double tiny = 2 * Constants::MLMinBranchLengthDouble;
        if (y < x - limit || (t.length[1][4] <= tiny && y < x)) t.active &= ~2u;
        if (z < x - limit || (t.length[2][4] <= tiny && z < x)) t.active &= ~4u;
        if ((y > x + limit && y > z + limit) || (z > x + limit && z > y + limit)) t.active = 1;
    }
    if (t.active != 1 && round + 1 < max(2, accuracy)) return;
    t.active = 0;
    auto &q = jobs[i];
    q.star = false;
    for (int j = 0; j < 3; ++j) q.loglk[j] = t.score[j] + q.votes[j];
    const double *r = q.loglk;
    q.choice = r[1] > r[0] && r[1] > r[2] ? 1 : r[2] > r[0] && r[2] > r[1] ? 2 : 0;
    for (int j = 0; j < 5; ++j) q.length[j] = t.length[q.choice][j];
}

}
}
