#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace veryfasttree {
namespace g4 {

// An ordered pruning program. Destinations are single-assignment, so
// independent nodes at a given height can run together on the device.
struct Send { int out, a, b, matrix, tip; };
struct Score { int a, b, c, d; };
struct Derivative { int a, b, c, matrix, tip; };
struct Plan {
    std::vector<Send> sends;
    std::vector<Score> scores; // first row is the incumbent
    std::vector<Derivative> gradients;
    int slots = 0, prefix = 0, base = 0, matrices = 0;
    int rows() const { return int(scores.size() + 2 * gradients.size()); }
    int add(int a, int b, int matrix, int tip = -1) {
        sends.push_back({slots++, a, b, matrix, tip});
        return slots-1;
    }
};

constexpr int group = 64; // independently reduced patterns
constexpr double logScale = 256 * 0.69314718055994530942;
template<int S> struct Matrix { double a[4][S][S]; };

template<int S> struct Model {
    double pi[S], q[S][S], rate[4], dr[4];
};

template<int S> class Device {
    struct State;
    std::unique_ptr<State> state;
public:
    Device(const std::vector<std::vector<unsigned char>> &code, const std::vector<int> &weights);
    ~Device();
    void evaluate(const Plan &, const Model<S> &, const std::vector<Matrix<S>> &,
                  const std::vector<Matrix<S>> &, int stride, int samples, size_t version,
                  double *partial, double *delta);
    void bootstrap(int splits, const double *delta, const uint32_t *weights, int replicates,
                   double *sums);
};
}
}
