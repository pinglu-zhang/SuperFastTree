#pragma once

#include "DeterministicMath.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace veryfasttree {
namespace g4 {

// An ordered pruning program. Destinations are single-assignment, so
// independent nodes at a given height can run together on the device.
// A negative matrix materializes the unscaled input product for a local fit.
struct Send { int out, a, b, matrix, tip; };
struct Score { int a, b, c, d; };
struct Derivative { int a, b, c, matrix, tip; };
struct Plan {
    std::vector<Send> sends;
    std::vector<Score> scores; // first row is the incumbent
    std::vector<Derivative> gradients;
    int slots = 0, prefix = 0, base = 0, matrices = 0;
    int branches = 0; // variable branches per candidate in a factored local fit
    int rows() const { return int(scores.size() + 2 * gradients.size()); }
    int add(int a, int b, int matrix, int tip = -1) {
        sends.push_back({slots++, a, b, matrix, tip});
        return slots-1;
    }
};

constexpr int lanes = 8;
constexpr int group = 64; // independently reduced patterns
// Keep each category's largest partial in [2^-128,1]. Even a four-way
// junction then has headroom for products of discordant conditionals.
// A shared exponent during propagation can erase an entire category
// before a complementary subtree makes it the dominant one.
constexpr int scaleBits = 128;
constexpr double logScale = scaleBits * 0.69314718055994530942;
#ifdef __CUDACC__
__host__ __device__
#endif
inline int shifts(double largest) {
    return (1022-int(math_detail::bits(largest)>>52))/scaleBits;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline double scale(int steps) {
    // Only exact powers of two. At a gap of eight steps even a unit
    // partial is negligible relative to the least scaled product.
    int exponent = 1023 + steps*scaleBits;
    return exponent>0 ? math_detail::value(uint64_t(exponent)<<52) : 0.;
}
template<int S> struct Matrix { double a[4][S][S]; };

template<int S> struct Model {
    double pi[S], q[S][S], rate[4], dr[4];
};

template<int S> class Device {
    struct State;
    std::unique_ptr<State> state;
public:
    Device(const std::vector<std::vector<unsigned char>> &code, const std::vector<int> &weights,
           size_t arenaLimit = size_t(-1));
    ~Device();
    // Return false when even the model and one eight-wide tile require
    // more than the device budget. The caller can stream the same plan.
    bool evaluate(const Plan &, const Model<S> &, const std::vector<Matrix<S>> &,
                  const std::vector<Matrix<S>> &, int stride, int samples, size_t version,
                  double *totals, int contrasts);
    // The current contrast rows remain on the device until resampling ends.
    int splitCapacity() const;
    const double *contrasts() const;
    void bootstrap(int splits, const uint32_t *weights, int replicates, double *sums);
};
}
}
