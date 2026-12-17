#include "../src/operations/CudaLikelihood.h"
#include "../src/operations/DeterministicMath.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <random>

using namespace veryfasttree;

namespace {
constexpr int n = 8, sites = 7043, cats = 20;
constexpr double minimum = 2.5e-9;

void compare(double cpu, double gpu, int node, int pos, int component) {
    if (math_detail::bits(cpu) == math_detail::bits(gpu)) return;
    std::cerr << "Mismatch at node " << node << ", position " << pos << ", component " << component
              << ", CPU 0x" << std::hex << math_detail::bits(cpu) << ", GPU 0x" << math_detail::bits(gpu) << '\n';
    std::exit(1);
}
}

int verify(size_t profileBytes) {
    // The third child has a deeper subtree than the second. Node numbering,
    // postorder and dependency order are all different.
    const std::vector<CudaBranch> branches = {
        {12, 0, 1, -1, 0, 0.5, 0.75, 1.25, 0},
        {11, 12, 2, -1, 1, 5e-9, 5e-9, -0.01, 0},
        {9, 3, 4, -1, 2, 0.3, 0.1, 0.4, 0},
        {8, 5, 6, -1, 3, 0.02, 0.23, 0.25, 0},
        {10, 8, 7, -1, 4, 0.01, 0.49, 0.5, 0},
        {13, 11, 9, 10, 5, 0.1, 0.2, 0.1 + 0.2, 0.03}
    };
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> unit(0, 1);
    CudaModel model = {};
    double rates[cats];
    for (int j = 0; j < 20; ++j) {
        rates[j] = 0.05 + 0.8 * j;
        model.statinv[j] = 1.0 + unit(rng);
        model.eigen[j] = -unit(rng);
        for (int k = 0; k < 20; ++k) {
            model.freq[j][k] = unit(rng) * 0.1;
            model.inverse[j][k] = unit(rng) * 0.05;
        }
        model.freq[20][j] = 0.5;
    }
    char letters[n][sites];
    std::vector<const char *> codes;
    for (auto &leaf : letters) {
        for (int i = 0; i < sites; ++i) leaf[i] = i == 0 || rng() % 3 == 0 ? 127 : rng() % 20;
        codes.push_back(leaf);
    }
    CudaLikelihood engine(n, sites, cats, minimum, model, codes, profileBytes);
    std::vector<double> output(cats * sites);
    engine.sweep(branches, rates, cats, output.data());
    // Use a nonconsecutive slice that crosses a tile and ends on a
    // partial block. Every retained uniform-rate score must be identical.
    std::vector<int> first;
    for (int i=0; i<sites; ++i) if (i%3!=1) first.push_back(i);
    std::vector<double> compact(first.size()*cats);
    engine.sweep(branches,rates,cats,compact.data(),first);
    for (int c=0; c<cats; ++c)
        for (size_t j=0; j<first.size(); ++j)
            compare(output[c*sites+first[j]],compact[c*first.size()+j],c,first[j],0);
    int64_t category[sites];
    for (auto &index : category) index = rng() % cats;
    if (!engine.recompute(branches, rates, cats, category)) return 1;
    engine.transfer(n, n - 2, false);

    // A noncontiguous frontier in cursor order. Exchange two rows, fetch
    // them in the opposite order, then restore before checking the CAT log.
    const int ids[] = {12, 9}, reversed[] = {9, 12};
    const int stride = sites * 20;
    std::vector<double> original(engine.stage(), engine.stage() + (n - 2) * stride);
    engine.transfer(ids, 2, false);
    engine.transfer(reversed, 2, true);
    engine.transfer(reversed, 2, false);
    for (int j = 0; j < 2; ++j)
        for (int k = 0; k < stride; ++k)
            compare(original[(ids[j] - n) * stride + k], engine.stage()[j * stride + k],
                    ids[j], k / 20, k % 20);
    engine.transfer(ids, 2, true);
    engine.transfer(n, n - 2, false);
    std::vector<double> terms((branches.size() + 1) * sites);
    for (int r = 0; r < cats; ++r) {
        for (int pos = 0; pos < sites; ++pos) {
            const double *profile[n * 2];
            double vectors[n][20];
            for (int leaf = 0; leaf < n; ++leaf) {
                const int c = letters[leaf][pos];
                profile[leaf] = c == 127 ? nullptr : model.freq[c];
            }
            double product = 1, loglk = 0;
            for (const auto &b : branches) {
                auto exponents = [&](double length, double *e) {
                    const double x = std::max(minimum, length * rates[r]);
                    for (int j = 0; j < 20; ++j) e[j] = deterministic_exp(x * model.eigen[j]);
                };
                auto pair = [&](int a, int b, double length) {
                    if (!profile[a] && !profile[b]) return 1.0;
                    double e[20];
                    exponents(length, e);
                    return dot20(e, profile[a] ? profile[a] : model.freq[20],
                                 profile[b] ? profile[b] : model.freq[20]);
                };
                const double *a = profile[b.a], *c = profile[b.b];
                if (a || c) {
                    double ea[20], eb[20];
                    exponents(b.lenA, ea);
                    exponents(b.lenB, eb);
                    double *out = vectors[b.node - n];
                    posterior20(model, a ? a : model.freq[20], c ? c : model.freq[20], ea, eb, out);
                    profile[b.node] = out;
                } else profile[b.node] = nullptr;
                if (category[pos] == r) {
                    terms[b.order * sites + pos] = pair(b.a, b.b, b.lenPair);
                    if (b.third >= 0) terms[(b.order + 1) * sites + pos] = pair(b.node, b.third, b.lenThird);
                    const double *gpu = engine.stage() + ((b.node - n) * sites + pos) * 20;
                    if (profile[b.node]) {
                        for (int j = 0; j < 20; ++j) compare(profile[b.node][j], gpu[j], b.node, pos, j);
                    } else if (gpu[0] == gpu[0]) return 1;
                }
                product *= pair(b.a, b.b, b.lenPair);
                while (product < Constants::LkUnderflow) {
                    product *= Constants::LkUnderflowInv;
                    loglk -= Constants::LogLkUnderflow;
                }
                if (b.third >= 0) product *= pair(b.node, b.third, b.lenThird);
            }
            compare(loglk + deterministic_log(product), output[r * sites + pos], -1, pos, r);
        }
    }
    double total = 0;
    for (size_t i = 0; i <= branches.size(); ++i) {
        double lk = 1.0, loglk = 0.0;
        for (int p = 0; p < sites; ++p) {
            lk *= terms[i * sites + p];
            while (lk < Constants::LkUnderflow) {
                lk *= Constants::LkUnderflowInv;
                loglk -= Constants::LogLkUnderflow;
            }
            while (lk > Constants::LkUnderflowInv) {
                lk *= Constants::LkUnderflow;
                loglk += Constants::LogLkUnderflow;
            }
        }
        total += loglk + deterministic_log(lk);
    }
    compare(total, engine.logLikelihood(branches, rates, cats, category), -1, -1, -1);
    std::cout << "Identical postorder site log likelihoods and CAT profiles across " << cats << " rates\n";
    return 0;
}

// A dense profile just beyond the 65535-block limit on the y axis.
// Round-trip through the indexed transfer path used by the host collar.
void wideTransfer() {
    const int width = 65535 * 128 / 20 + 19;
    std::vector<char> leaf(width, 0);
    std::vector<const char *> codes(4, leaf.data());
    CudaModel model = {};
    CudaLikelihood engine(4, width, 1, minimum, model, codes);
    const int node = 4;
    for (int i = 0; i < width * 20; ++i) engine.stage()[i] = i + 0.25;
    engine.transfer(&node, 1, true);
    std::fill_n(engine.stage(), width * 20, -1.0);
    engine.transfer(&node, 1, false);
    for (int i = 0; i < width * 20; ++i) compare(i + 0.25, engine.stage()[i], node, i/20, i%20);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    wideTransfer();
    const size_t row = sites * 20 * sizeof(double);
    // Fourteen profile rows force a batch of three rates. Two force
    // site tiling and split the noncontiguous transfer across both banks.
    return verify(cats * n * row) || verify(14 * row) || verify(2 * row);
}
