// Isolated kernel replay with asymmetric distances, mixed sites, gaps and
// both coded and internal targets. Write one result per shape for comparison.
#include "CudaJoining.h"
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
using namespace veryfasttree;
using Clock = std::chrono::steady_clock;

int main() {
    constexpr int m = 712, n = 8 * m, sites = 384;
    std::mt19937 rng(17);
    std::uniform_real_distribution<double> u(0, 1);
    CudaDistanceMatrix model;
    for (int j = 0; j < 20; ++j) {
        model.total[j] = u(rng);
        model.eigen[j] = 2 * u(rng) - 1;
        for (int k = 0; k < 20; ++k) {
            model.freq[j][k] = u(rng);
            model.distance[j][k] = u(rng);
        }
    }
    std::vector<char> seq(n * sites);
    std::vector<const char *> codes;
    for (int i = 0; i < n; ++i) {
        for (int p = 0; p < sites; ++p) {
            seq[i * sites + p] = u(rng) < .18 ? 127 : u(rng) < .75 ? p % 20 : rng() % 20;
        }
        codes.push_back(&seq[i * sites]);
    }
    CudaJoining engine(n, sites, m, model, codes);
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto bench = [&](const char *name, int nr, int nc, bool leaves, int repeats) {
        auto run = [&]() {
            return engine.pairs(ids.data(), nr, ids.data(), nc, leaves);
        };
        const auto *out = run();
        fwrite(out, sizeof(CudaDistance), nr * nc, stdout);
        auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) run();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
        fprintf(stderr, "%s\t%d\t%d\t%.6f\n", name, nr, nc, ms);
    };
    bench("leaf", m, 2 * m, true, 10);
    for (int i = 0; i < 2 * m; ++i) {
        engine.join(n + i, 2 * i, 2 * i + 1, .5, n - i - 1, false);
        ids[i] = i % 3 ? n + i : i + 4 * m;
    }
    bench("mixed", m, 2 * m, false, 8);
    bench("small", 1, 2 * m, false, 500);
    std::iota(ids.begin(), ids.end(), n);
    bench("internal", m, 2 * m, false, 8);
}
