// Independent binary128 reference for the binary64 approximation error.
#include "../../src/operations/DeterministicMath.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <quadmath.h>
#include <random>

struct Maximum {
    double worst = 0;
    double argument = 0;

    void measure(double x, double actual, __float128 reference) {
        int exponent;
        frexpq(reference, &exponent);
        const __float128 ulp = ldexpq(1, std::max(-1021, exponent) - 53);
        const double error = double(fabsq(reference - __float128(actual)) / ulp);
        if (error > worst) {
            worst = error;
            argument = x;
        }
    }
};

int main() {
    using namespace veryfasttree;
    constexpr int samples = 2000000;
    std::mt19937_64 rng(1000);
    std::uniform_real_distribution<double> wide(-746, 709.78), nearZero(-0.016, 0.016);
    std::uniform_int_distribution<uint64_t> positive(1, 0x7fefffffffffffffULL);
    Maximum exponential, logarithm;
    for (int i = 0; i < samples; ++i) {
        const double a = i % 2 ? wide(rng) : nearZero(rng);
        const double b = i % 2 ? 1 + nearZero(rng) : math_detail::value(positive(rng));
        exponential.measure(a, deterministic_exp(a), expq(a));
        logarithm.measure(b, deterministic_log(b), logq(b));
    }
    std::puts("function\tsamples\tmaximum_observed_ulp\targument");
    std::printf("exp\t%d\t%.12g\t%.17g\n", samples, exponential.worst, exponential.argument);
    std::printf("log\t%d\t%.12g\t%.17g\n", samples, logarithm.worst, logarithm.argument);
    return exponential.worst < 0.55 && logarithm.worst < 0.55 ? 0 : 1;
}
