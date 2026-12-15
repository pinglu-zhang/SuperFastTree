#include "CudaJoining.h"
#include "CudaMemory.cuh"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>

using namespace veryfasttree;
using Clock = std::chrono::steady_clock;

template<typename F>
void measure(const char *label, int repetitions, F operation) {
    operation();
    cudaCheck(cudaDeviceSynchronize());
    auto start = Clock::now();
    for (int j = 0; j < repetitions; ++j) operation();
    cudaCheck(cudaDeviceSynchronize());
    double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    std::cout << label << '\t' << repetitions << '\t' << us / repetitions << '\n';
}

int main(int argc, char **argv) {
    constexpr int n = 4096, l = 395, m = 96, gap = 127;
    std::mt19937_64 rng(188);
    std::uniform_real_distribution<double> unit(0, 1);
    CudaDistanceMatrix matrix;
    for (int j = 0; j < 20; ++j) {
        matrix.total[j] = unit(rng);
        matrix.eigen[j] = 2 * unit(rng) - 1;
        for (int k = 0; k < 20; ++k) {
            matrix.freq[j][k] = unit(rng);
            matrix.distance[j][k] = unit(rng);
        }
    }
    std::vector<char> codes(n * l);
    std::vector<const char *> leaves;
    for (int j = 0; j < n; ++j) {
        leaves.push_back(&codes[j * l]);
        for (int i = 0; i < l; ++i)
            codes[j * l + i] = unit(rng) < .2 ? gap : rng() % 20;
    }
    CudaJoining engine(n, l, m, matrix, leaves);
    int next = 0;
    auto add = [&](bool reset) {
        int i = next++;
        engine.join(n + i, 2 * i, 2 * i + 1, .3, n - next, reset);
    };
    while (next < n / 4) add(false);
    measure("join", 512, [&]{ add(false); });
    measure("joinReset", 12, [&]{ add(true); });
    std::vector<int> active;
    for (int i = 2 * next; i < n + next; ++i) active.push_back(i);
    std::shuffle(active.begin(), active.end(), rng);
    std::ofstream output(argv[1], std::ios::binary);
    auto query = [&](const char *name, int iterations, const int *rows, int nr, int nc) {
        const CudaDistance *distances;
        measure(name, iterations, [&]{ distances = engine.pairs(rows, nr, active.data(), nc); });
        output.write(reinterpret_cast<const char *>(distances), nr * nc * sizeof(*distances));
    };
    const int rows[2] = {-1, n};
    query("2x100", 256, rows, 2, 100);
    query("2x278", 128, rows, 2, 278);
    query("2x714", 64, rows, 2, 714);
    query("2xAll", 32, rows, 2, active.size());
    query("mx2m", 12, active.data(), m, 2 * m);
    output.close();
    return !output;
}
