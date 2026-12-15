#include "../src/operations/CudaJoining.h"
#include "../src/operations/CudaReductions.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

using namespace veryfasttree;

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    // 34 x 68 reaches the many-pair kernel. Two rows use the short path.
    constexpr int n = 96, sites = 137, m = 34, gap = 127;
    std::mt19937_64 rng(187);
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
    std::vector<std::vector<char>> codes(n, std::vector<char>(sites));
    std::vector<const char *> leaves;
    std::vector<std::vector<CudaSite>> host(2 * n, std::vector<CudaSite>(sites));
    auto &out = host.back();
    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    for (int j : active) {
        leaves.push_back(codes[j].data());
        for (int i = 0; i < sites; ++i) {
            auto &s = host[j][i];
            s.code = codes[j][i] = !i || unit(rng) < .35 ? gap : rng() % 20;
            s.weight = s.code != gap;
            if (s.weight) std::copy_n(matrix.freq[s.code], 20, s.freq);
        }
    }
    auto normalize = [&](CudaSite &s) {
        const double sum = dot20(s.freq, matrix.total);
        if (sum > 1e-20) {
            const double scale = 1.0 / sum;
            for (double &x : s.freq) x *= scale;
        } else std::copy_n(matrix.freq[0], 20, s.freq);
    };
    // Compare the symmetric triangle path to a rectangular scan with
    // independent index arrays. Keep the asymmetric tests below.
    {
        auto sym = matrix;
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < i; ++j) sym.distance[i][j] = sym.distance[j][i];
        CudaJoining triangle(n, sites, m, sym, leaves);
        auto targets = active;
        for (int i = 0; i < 20; ++i) {
            triangle.join(n + i, 2 * i, 2 * i + 1, .5, n - i - 1, false);
            targets[i] = n + i;
        }
        std::copy(active.begin() + 40, active.end(), targets.begin() + 20);
        const auto rows = targets;
        const auto *full = triangle.pairs(rows.data(), m, targets.data(), 2 * m);
        const std::vector<CudaDistance> expected(full, full + 2 * m * m);
        const auto *half = triangle.pairs(targets.data(), m, targets.data(), 2 * m);
        if (std::memcmp(half, expected.data(), expected.size() * sizeof(*half))) return 1;
    }
    CudaJoining engine(n, sites, m, matrix, leaves);
    // A close-neighbor transfer must not overwrite the remaining seed rows.
    const int seeds = CudaJoining::seedBatch;
    std::vector<int> rows(active.rbegin(), active.rbegin() + seeds);
    const auto *batch = engine.seeds(rows.data(), seeds);
    // Exercise the final partial block of query rows as well.
    const int nrClose = seeds - 1;
    const auto *close = engine.pairs(rows.data(), nrClose, active.data(), 2 * m, true);
    for (int r = 0; r < seeds; ++r) {
        for (int c = 0; c < n; ++c) {
            CudaDistance expected{};
            for (int i = 0; i < sites; ++i) {
                const int x = codes[rows[r]][i], y = codes[c][i];
                if (x == gap || y == gap) continue;
                expected.top += matrix.distance[x][y];
                ++expected.weight;
            }
            if (std::memcmp(&expected, batch + r * n + c, sizeof(expected)) ||
                (r < nrClose && c < 2 * m && std::memcmp(&expected, close + r * 2 * m + c, sizeof(expected)))) {
                std::cerr << "Leaf distance mismatch at row " << r << ", column " << c << '\n';
                return 1;
            }
        }
    }
    // Pair leaves and then join the internal profiles, forcing slot reuse.
    for (int step = 0; step <= n - 3; ++step) {
        const bool reset = step % 11 == 0;
        const int a = active[0], b = active[1], node = n + step - 1;
        if (step) {
            const double lambda = step % 5 == 0 ? 0 : step % 7 == 0 ? 1 : unit(rng);
            active.erase(active.begin(), active.begin() + 2);
            active.push_back(node);
            engine.join(node, a, b, lambda, active.size(), reset);
            for (int i = 0; i < sites; ++i) {
                const auto &x = host[a][i], &y = host[b][i];
                auto &s = host[node][i];
                const double wx = x.weight * lambda, wy = y.weight * (1 - lambda);
                s.weight = wx + wy;
                s.code = gap;
                if (!s.weight) continue;
                if (!x.weight) s.code = y.code;
                else if (!y.weight || x.code == y.code) s.code = x.code;
                if (s.code != gap) std::copy_n(matrix.freq[s.code], 20, s.freq);
                else {
                    for (int k = 0; k < 20; ++k) s.freq[k] = x.freq[k] * wx + y.freq[k] * wy;
                    normalize(s);
                }
            }
        }
        const int count = active.size();
        for (int i = 0; i < sites; ++i) {
            auto &s = out[i];
            if (reset) {
                s = {};
                s.code = gap;
                for (int id : active) {
                    const auto &h = host[id][i];
                    s.weight += h.weight * (1.0 / count);
                    for (int k = 0; k < 20; ++k) s.freq[k] += h.weight * h.freq[k];
                }
            } else {
                const auto &x = host[a][i], &y = host[b][i], &z = host[node][i];
                const double old = s.weight * (count + 1);
                s.weight = (old + z.weight - x.weight - y.weight) / count;
                for (int k = 0; k < 20; ++k)
                    s.freq[k] = s.freq[k] * old - x.weight * x.freq[k] - y.weight * y.freq[k] + z.weight * z.freq[k];
            }
            if (s.weight <= 0) s.weight = 1e-20;
            normalize(s);
        }
        if (reset) {
            const auto *profile = engine.resetProfile();
            for (int i = 0; i < sites; ++i) {
                if (std::memcmp(&out[i].weight, &profile[i].weight, sizeof(double)) ||
                    std::memcmp(out[i].freq, profile[i].freq, 20 * sizeof(double))) {
                    std::cerr << "Reset profile mismatch at join " << step << ", site " << i << '\n';
                    return 1;
                }
            }
        }
        // Queue several joins without a readback. Compare both kernel shapes,
        // including non-multiple-of-warp tails and the two-row refresh.
        if (step % 3 && step != n - 3) continue;
        const int width = std::min(count, 2 * m);
        std::vector<int> rows(active.end() - std::min(count, m), active.end());
        rows.front() = -1;
        for (const int nr : {2, int(rows.size())}) {
            engine.submit(rows.data(), nr, active.data(), width);
            const auto *device = engine.collect();
            for (int r = 0; r < nr; ++r) {
                for (int c = 0; c < width; ++c) {
                    CudaDistance expected = {};
                    for (int i = 0; i < sites; ++i) {
                        const auto &x = rows[r] < 0 ? out[i] : host[rows[r]][i];
                        const auto &y = host[active[c]][i];
                        const double w = x.weight * y.weight;
                        if (!w) continue;
                        const double distance = x.code == gap || y.code == gap
                                ? dot20(x.freq, y.freq, matrix.eigen) : matrix.distance[x.code][y.code];
                        expected.top += w * distance;
                        expected.weight += w;
                    }
                    if (std::memcmp(&expected, device + r * width + c, sizeof(expected))) {
                        std::cerr << "NJ distance mismatch at join " << step << ", row " << r << ", col " << c << '\n';
                        return 1;
                    }
                }
            }
        }
        // Changed endpoints and stale out-distances can have different widths.
        const auto *ref = engine.pairs(rows.data(), 2, active.data(), width);
        const std::vector<CudaDistance> expected(ref, ref + 2 * width);
        for (int prefix : {0, width / 3, width}) {
            engine.cols.assign(active.begin(), active.begin() + width);
            engine.submitCandidates(rows[1], prefix);
            const auto *got = engine.collect();
            for (int i = 0; i < width; ++i) {
                if (std::memcmp(got + i, &expected[(i < prefix ? 0 : width) + i], sizeof(*got))) {
                    std::cerr << "Mixed NJ row mismatch at " << i << " for prefix " << prefix << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "Bit-identical NJ profile and out distances after weighted joins and resets\n";
}
