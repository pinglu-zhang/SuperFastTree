#include "../src/operations/DeterministicExp20.h"
#include "../src/operations/SiteProduct.h"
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
    // A product on this scale overflows or underflows without an exponent
    // accumulator. Exercise partial warps, lane reuse and missing sites.
    for (int count : {1, 31, 32, 33, 127, 128, 129, 519, 4097}) {
        SiteProduct product;
        long double reference = 0;
        for (int i = 0; i < count; ++i) {
            if (i % 11 == 7) continue;
            const double term = std::ldexp(1.0 + (i % 17) / 32.0, i % 3 ? -700 : 800);
            product.multiply(i, term);
            reference += std::log(static_cast<long double>(term));
        }
        if (std::abs(product.logLikelihood() - reference) > 1e-12L * (1 + std::abs(reference))) return 1;
    }
    double eigen[20], out[20];
    for (int i = 0; i < 50000; ++i) {
        const double scale = 10 * small(rng);
        for (double &e : eigen) e = full(rng);
        deterministic_exp20(scale, eigen, out);
        for (int j = 0; j < 20; ++j)
            if (math_detail::bits(out[j]) != math_detail::bits(deterministic_exp(scale * eigen[j]))) return 1;
    }
    std::vector<double> logIn(1031), logOut(1031);
    for (int rep = 0; rep < 200; ++rep) {
        for (size_t j = 0; j < logIn.size(); ++j) {
            if (rep == 0 && j < 10) {
                const double specials[] = {-inf, -1.0, -0.0, 0.0, D::denorm_min(), D::min(), 1.0,
                                           D::max(), inf, D::quiet_NaN()};
                logIn[j] = specials[j];
            } else {
                logIn[j] = (j % 4) ? math_detail::value(bits(rng)) : 1.0 + small(rng);
            }
        }
        deterministic_log_batch(logIn.data(), logOut.data(), int64_t(logIn.size()));
        for (size_t j = 0; j < logIn.size(); ++j)
            if (math_detail::bits(logOut[j]) != math_detail::bits(deterministic_log(logIn[j]))) return 1;
    }
    std::cout << "Maximum observed ULP error vs " << std::numeric_limits<long double>::digits
              << "-bit significand reference: exp " << worstExp << ", log " << worstLog << '\n';
}
