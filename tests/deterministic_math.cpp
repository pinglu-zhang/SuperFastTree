#include "../src/operations/DeterministicExp20.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

using namespace veryfasttree;

namespace {
using D = std::numeric_limits<double>;
const double inf = D::infinity();
long double worstExp = 0, worstLog = 0;

void check(const char *name, double x, double actual, long double ref, long double &worst) {
    if (std::isnan(ref) && std::isnan(actual)) return;
    if (ref > D::max() && actual == inf) return;
    if (ref == actual && std::signbit(ref) == std::signbit(actual)) return;
    if (std::isfinite(ref) && std::isfinite(actual) && ref != 0) {
        int e;
        std::frexp(ref, &e);
        const long double ulp = std::ldexp(1.0L, std::max(e, D::min_exponent) - D::digits);
        const long double error = std::fabs(actual - ref) / ulp;
        worst = std::max(worst, error);
        // On platforms where long double is binary64 only the rounded
        // library reference is available. Allow adjacent roundings there.
        if (error < 0.55L || (std::numeric_limits<long double>::digits == D::digits && error <= 1)) return;
    }
    std::cerr << std::setprecision(22) << name << "(" << x << ") = " << actual
              << ", reference = " << ref << '\n';
    std::exit(1);
}

void checkExp(double x) {
    check("exp", x, deterministic_exp(x), std::exp(static_cast<long double>(x)), worstExp);
}
void checkLog(double x) {
    check("log", x, deterministic_log(x), std::log(static_cast<long double>(x)), worstLog);
}
}

int main() {
    for (double x : {-inf, -1.0, -0.0, 0.0, D::denorm_min(), D::min(), 1.0,
                     D::max(), inf, D::quiet_NaN()}) {
        checkExp(x);
        checkLog(x);
    }
    // Sample both sides of the normal/subnormal, overflow and table boundaries.
    for (double x : {-745.1332191019411, -708.3964185322641, 709.782712893384}) {
        checkExp(std::nextafter(x, -inf));
        checkExp(x);
        checkExp(std::nextafter(x, inf));
    }
    for (int i = 0; i <= 64; ++i) {
        double x = math_detail::value(0x3fe8000000000000ULL + (uint64_t(i) << 46));
        checkLog(std::nextafter(x, 0.0));
        checkLog(x);
        checkLog(std::nextafter(x, inf));
    }
    std::mt19937_64 rng(20261215);
    std::uniform_real_distribution<double> full(-746, 710), small(-0.05, 0.05);
    std::uniform_int_distribution<uint64_t> bits(1, 0x7fefffffffffffffULL);
    for (int i = 0; i < 1000000; ++i) {
        checkExp(i % 4 ? full(rng) : small(rng));
        checkLog(i % 4 ? math_detail::value(bits(rng)) : 1.0 + small(rng));
    }
    double eigen[20], out[20];
    for (int i = 0; i < 50000; ++i) {
        const double scale = 10 * small(rng);
        for (double &e : eigen) e = full(rng);
        deterministic_exp20(scale, eigen, out);
        for (int j = 0; j < 20; ++j)
            if (math_detail::bits(out[j]) != math_detail::bits(deterministic_exp(scale * eigen[j]))) return 1;
    }
    std::cout << "Maximum observed ULP error vs " << std::numeric_limits<long double>::digits
              << "-bit significand reference: exp " << worstExp << ", log " << worstLog << '\n';
}
