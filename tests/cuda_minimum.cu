#include "../src/operations/CudaMinimum.h"
#include "../src/operations/CudaReductions.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>

using namespace veryfasttree;

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int n = 8, sites = 389;
    std::mt19937_64 rng(54);
    std::uniform_real_distribution<double> unit(0, 1);
    CudaDistanceMatrix matrix;
    std::vector<std::vector<char>> codes(n, std::vector<char>(sites));
    std::vector<const char *> addresses;
    std::vector<CudaSite> host((n + 6) * sites);
    for (int i = 0; i < 20; ++i) {
        matrix.total[i] = unit(rng);
        matrix.eigen[i] = 2 * unit(rng) - 1;
        for (int j = 0; j < 20; ++j) {
            matrix.freq[i][j] = unit(rng);
            matrix.distance[i][j] = unit(rng);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int pos = 0; pos < sites; ++pos) {
            const int code = unit(rng) < 0.3 ? 127 : rng() % 20;
            codes[j][pos] = code;
            auto &s = host[j * sites + pos];
            s.weight = code != 127;
            s.code = code;
            if (code != 127) std::copy_n(matrix.freq[code], 20, s.freq);
        }
        addresses.push_back(codes[j].data());
    }
    CudaMinimum engine(n, sites, matrix, addresses, 6);
    // Two levels, with both downward and up-profile destinations in each.
    const int children[6][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}};
    const int ids[6] = {8, 9, -1, -2, 10, -3};
    auto deviceId = [&](int node) { return node < n ? node : ids[node - n]; };
    for (int first : {0, 4}) {
        const int count = first ? 2 : 4;
        for (int i = first; i < first + count; ++i) {
            auto &job = engine.jobs()[i - first];
            job.node[0] = ids[i];
            job.node[2] = deviceId(children[i][0]);
            job.node[3] = deviceId(children[i][1]);
        }
        engine.prepareUp(count);
        for (int i = first; i < first + count; ++i) {
            engine.transfer(ids[i], 1, false);
            for (int pos = 0; pos < sites; ++pos) {
                auto &a = host[children[i][0] * sites + pos];
                auto &b = host[children[i][1] * sites + pos];
                auto &out = host[(n + i) * sites + pos];
                out.weight = 0.5 * a.weight + 0.5 * b.weight;
                out.code = 127;
                if (a.weight > 0 && a.code != 127 && (b.weight <= 0 || a.code == b.code)) out.code = a.code;
                else if (a.weight <= 0 && b.weight > 0 && b.code != 127) out.code = b.code;
                if (out.code != 127) std::copy_n(matrix.freq[out.code], 20, out.freq);
                if (out.weight > 0 && out.code == 127) {
                    for (int k = 0; k < 20; ++k)
                        out.freq[k] = (0.5 * a.weight) * a.freq[k] + (0.5 * b.weight) * b.freq[k];
                    const double inv = 1 / dot20(out.freq, matrix.total);
                    for (double &x : out.freq) x *= inv;
                }
                const auto &gpu = engine.stage()[pos];
                if (out.code != gpu.code || out.weight != gpu.weight ||
                    (out.code == 127 && out.weight > 0 && std::memcmp(out.freq, gpu.freq, sizeof(out.freq)))) {
                    std::cerr << "ME profile mismatch at node " << ids[i] << ", site " << pos << '\n';
                    return 1;
                }
            }
            if (i == 3) engine.transfer(ids[i], 1, true);
        }
    }
    // The walk path builds an immutable version and commits it into a
    // downward slot. The following quartet consumes the committed row.
    engine.averagePair(-4,8,9);
    engine.publish(10,-4);
    const int nodes[4] = {0, 7, 12, 13};
    for (int i = 0; i < 4; ++i) engine.jobs()[0].node[i] = deviceId(nodes[i]);
    const auto *result = engine.distances(1);
    int slot=0;
    for (int j=0; j<4; ++j)
        for (int h=j+1; h<4; ++h) {
            auto *pair=engine.jobs()[slot++].node;
            pair[0]=deviceId(nodes[j]);
            pair[1]=deviceId(nodes[h]);
        }
    const auto *terms=engine.pairTerms(6);
    int k = 0;
    for (int j = 0; j < 4; ++j) {
        for (int h = j + 1; h < 4; ++h, ++k) {
            double sum = 0, den = 0;
            for (int i = 0; i < sites; ++i) {
                const auto &a = host[nodes[j] * sites + i], &b = host[nodes[h] * sites + i];
                const double weight = a.weight * b.weight;
                if (weight > 0) {
                    sum += weight * (a.code != 127 && b.code != 127 ? matrix.distance[a.code][b.code]
                                                                    : dot20(a.freq, b.freq, matrix.eigen));
                    den += weight;
                }
            }
            double wide=0., weight=0.;
            for (int p=0; p<sites; ++p) {
                wide+=terms[k*sites+p].top;
                weight+=terms[k*sites+p].weight;
            }
            if (wide!=sum || weight!=den || result[k].top != sum || result[k].weight != den) {
                std::cerr << "ME distance mismatch at pair " << k << '\n';
                return 1;
            }
        }
    }
    std::cout << "Identical ME averages and all six quartet distances\n";
}
