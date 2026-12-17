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
    // Walk i reads only the prefix and its earlier parent. Its single
    // score can be emitted before recycling the preceding depth.
    bool walks = false;
    // Only canonical half-edge layouts can survive a topology edit.
    const int *order = nullptr;
    const double *length = nullptr;
    double alpha = 0.;
    int branches = 0; // variable branches per candidate in a factored local fit
    int rows() const { return int(scores.size() + 2 * gradients.size()); }
    int add(int a, int b, int matrix, int tip = -1) {
        sends.push_back({slots++, a, b, matrix, tip});
        return slots-1;
    }
};

// A cached slot is the message arriving at one fixed half-edge. Its
// producer may move in the traversal, so compare actual inputs and length
// instead of matrix indices. Sends are topologically ordered in both
// directions. Missing slots from a root-only evaluation become invalid.
class PrefixCache {
    struct Key { int a,b,tip; double length; };
    std::vector<Key> keys;
    double alpha=0.;
public:
    std::vector<unsigned char> dirty;
    void update(const Plan &plan, bool retained) {
        if (!plan.order) {
            keys.clear();
            dirty.clear();
            return;
        }
        const bool valid=retained && alpha==plan.alpha && int(keys.size())==plan.base;
        keys.resize(plan.base);
        dirty.assign(plan.base,1);
        alpha=plan.alpha;
        for (int i=0; i<plan.prefix; ++i) {
            const auto &s=plan.sends[i];
            auto &old=keys[s.out];
            const double length=plan.length[plan.order[s.matrix]];
            dirty[s.out]=!valid || old.length!=length || old.tip!=s.tip ||
                         old.a!=s.a || old.b!=s.b ||
                         (s.a>=0 && dirty[s.a]) || (s.b>=0 && dirty[s.b]);
            old={s.a,s.b,s.tip,length};
        }
        if (plan.prefix<plan.base)
            for (int i=0; i<plan.base; ++i) if (dirty[i]) keys[i].length=-1.;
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

// Only the transcendental part is evaluated by the host libm. Keep
// identical rounded expm1 values for both implementations of the sum.
template<int S> struct Spectrum {
    double e[4][S];
    bool tip;
};

template<int S> struct Model {
    double pi[S], q[S][S], rate[4], dr[4], basis[S][S];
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
                  double *totals, int contrasts,
                  const std::vector<Spectrum<S>> *spectra = nullptr);
    // The current contrast rows remain on the device until resampling ends.
    int splitCapacity() const;
    const double *contrasts() const;
    void bootstrap(int splits, const uint32_t *weights, int replicates, double *sums);
};
}
}
