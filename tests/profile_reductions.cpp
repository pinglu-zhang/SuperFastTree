// g++ -std=c++11 -O3 -ffp-contract=off -march=native -Ilibs/boost-align/include -Ilibs/boost-core/include tests/profile_reductions.cpp -o test_reductions
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
#include "../src/operations/BasicOperations.h"
#if defined(__SSE2__) || defined(__AVX__)
#include "../src/operations/SSE128Operations.h"
#endif
#ifdef __AVX__
#include "../src/operations/AVX256Operations.h"
#endif
#ifdef __AVX512F__
#include "../src/operations/AVX512Operations.h"
#endif

using namespace veryfasttree;

template<typename T, template<typename> class Backend>
void check() {
    BasicOperations<T> reference;
    Backend<T> simd;
    std::mt19937 rng(10);
    std::uniform_real_distribution<T> sample(-32, 32);
    const int capacity = 48;
    alignas(64) T a[capacity], b[capacity], c[capacity], x[capacity], y[capacity], mat[4][20];

    for (int n : {4, 8, 12, 16, 20, 24, 32, 36}) {
        auto compare = [&](const char *name, T *lhs, T *rhs, int count) {
            if (std::memcmp(lhs, rhs, count * sizeof(T))) {
                std::cerr << name << " mismatch, " << sizeof(T) * 8 << "-bit, alignment "
                          << simd.ALIGNMENT << ", n = " << n << '\n';
                std::exit(1);
            }
        };
        for (int rep = 0; rep < 512; ++rep) {
            for (int i = 0; i < capacity; ++i) {
                a[i] = rep ? sample(rng) : i - 7;
                b[i] = rep ? sample(rng) : i % 5 - 2;
                c[i] = rep ? sample(rng) : i % 7 - 3;
            }
            T sums[] = {reference.vector_sum(a, n), reference.vector_multiply_sum(a, b, n),
                        reference.vector_multiply3_sum(a, b, c, n), reference.vector_dot_product_rot(a, b, c, n)};
            T actual[] = {simd.vector_sum(a, n), simd.vector_multiply_sum(a, b, n),
                          simd.vector_multiply3_sum(a, b, c, n), simd.vector_dot_product_rot(a, b, c, n)};
            compare("reductions", sums, actual, 4);
            if (n <= 20) {
                T uSums[] = {reference.vector_sum(a + 1, n), reference.vector_multiply_sum(a + 1, b + 2, n),
                             reference.vector_multiply3_sum(a + 1, b + 2, c + 3, n),
                             reference.vector_dot_product_rot(a + 1, b + 2, c + 3, n)};
                T uActual[] = {simd.vector_sum(a + 1, n), simd.vector_multiply_sum(a + 1, b + 2, n),
                               simd.vector_multiply3_sum(a + 1, b + 2, c + 3, n),
                               simd.vector_dot_product_rot(a + 1, b + 2, c + 3, n)};
                compare("unaligned reductions", uSums, uActual, 4);
                std::copy(a, a + capacity, x);
                std::copy(a, a + capacity, y);
                reference.vector_multiply(a + 1, b + 2, n, x + 3);
                simd.vector_multiply(a + 1, b + 2, n, y + 3);
                reference.vector_add(x + 3, c + 1, n);
                simd.vector_add(y + 3, c + 1, n);
                reference.vector_add_mult(x + 3, a + 2, b[0], n);
                simd.vector_add_mult(y + 3, a + 2, b[0], n);
                reference.vector_multiply_by(x + 3, a[0], n, x + 3);
                simd.vector_multiply_by(y + 3, a[0], n, y + 3);
                compare("unaligned vector ops", x, y, capacity);
            }
            if (!rep) {
                // Small integer products are exact in either precision.
                T expected[4] = {}, ac = 0, bc = 0;
                for (int i = 0; i < n; ++i) {
                    expected[0] += a[i];
                    expected[1] += a[i] * b[i];
                    expected[2] += a[i] * b[i] * c[i];
                    ac += a[i] * c[i];
                    bc += b[i] * c[i];
                }
                expected[3] = ac * bc;
                compare("exact integer reductions", expected, actual, 4);
            }
            std::copy(a, a + capacity, x);
            std::copy(a, a + capacity, y);
            reference.vector_multiply(a, b, n, x);
            simd.vector_multiply(a, b, n, y);
            compare("vector_multiply", x, y, capacity);
            reference.vector_add(x, c, n);
            simd.vector_add(y, c, n);
            compare("vector_add", x, y, capacity);
            reference.vector_add_mult(x, a, b[0], n);
            simd.vector_add_mult(y, a, b[0], n);
            compare("vector_add_mult", x, y, capacity);
            reference.vector_multiply_by(x, a[0], n, x);
            simd.vector_multiply_by(y, a[0], n, y);
            compare("vector_multiply_by", x, y, capacity);
            for (int j = 0; j < 4; ++j) {
                std::copy(c + 4 * j, c + 4 * (j + 1), mat[j]);
            }
            reference.matrix_by_vector4(mat, a, x);
            simd.matrix_by_vector4(mat, a, y);
            compare("matrix_by_vector4", x, y, capacity);
            for (int level = 0; level <= 3; ++level) {
                std::copy(a, a + capacity, x);
                std::copy(a, a + capacity, y);
                reference.fastexp(x, n, level);
                simd.fastexp(y, n, level);
                compare("fastexp", x, y, capacity);
            }
        }
    }
}

template<typename T>
void check_scalar_tails() {
    BasicOperations<T> ops;
    for (int n : {1, 3, 5, 19, 21, 322}) {
        std::vector<T> a(n, 2), b(n, 3), c(n, 4), out(n + 4, -1);
        ops.vector_multiply(a.data(), b.data(), n, out.data());
        ops.vector_add(out.data(), b.data(), n);
        ops.vector_add_mult(out.data(), a.data(), 3, n);
        ops.vector_multiply_by(out.data(), 2, n, out.data());
        if (std::count(out.begin(), out.begin() + n, 30) != n ||
            std::count(out.begin() + n, out.end(), -1) != 4 ||
            ops.vector_sum(a.data(), n) != 2 * n ||
            ops.vector_multiply_sum(a.data(), b.data(), n) != 6 * n ||
            ops.vector_multiply3_sum(a.data(), b.data(), c.data(), n) != 24 * n ||
            ops.vector_dot_product_rot(a.data(), b.data(), c.data(), n) != (8 * n) * (12 * n)) {
            std::cerr << "scalar tail mismatch at n = " << n << '\n';
            std::exit(1);
        }
    }
}

int main() {
    check_scalar_tails<float>();
    check_scalar_tails<double>();
#if defined(__SSE2__) || defined(__AVX__)
    check<float, SSE128Operations>();
    check<double, SSE128Operations>();
#endif
#ifdef __AVX__
    check<float, AVX256Operations>();
    check<double, AVX256Operations>();
#endif
#ifdef __AVX512F__
    check<float, AVX512Operations>();
    check<double, AVX512Operations>();
#endif
}
