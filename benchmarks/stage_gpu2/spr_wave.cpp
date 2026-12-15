// Compare one resident average and the six distances of a synthetic SPR
// quartet with independent CPU cursors. Exclude tree edits on both sides.
#include "../../src/operations/CudaMinimum.h"
#include "../../src/operations/ProfileReductions.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <random>

using namespace veryfasttree;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int sites = 534, capacity = 256, n = capacity * 5, repeats = 200;
struct alignas(64) Vector {
    double x[20];
};
using Profile = Vector[sites];
detail::ProfileReductions<double, 64> simd;
Vector eigen, total;

void average(Profile &out, Profile &a, Profile &b) {
    for (int pos = 0; pos < sites; ++pos) {
        double *f = out[pos].x;
        for (int k = 0; k < 20; ++k) f[k] = 0.5 * a[pos].x[k] + 0.5 * b[pos].x[k];
        const double scale = 1.0 / simd.vector_multiply_sum(f, total.x, 20);
        for (int k = 0; k < 20; ++k) f[k] *= scale;
    }
}

double distance(Profile &a, Profile &b) {
    double sum = 0;
    for (int pos = 0; pos < sites; ++pos)
        sum += simd.vector_multiply3_sum(a[pos].x, b[pos].x, eigen.x, 20);
    return sum;
}

// Each worker loops over its own cursors. In particular, there is no
// inter-cursor barrier after each quartet as there is in a lockstep wave.
double cpu(Profile *profiles, double *result, int width, int misses) {
    const int threads = std::min(width, omp_get_max_threads());
    const auto start = Clock::now();
    #pragma omp parallel num_threads(threads)
    {
        for (int r = 0; r < repeats; ++r) {
            for (int i = omp_get_thread_num(); i < width; i += omp_get_num_threads()) {
                auto *p = profiles + 6 * i;
                average(p[3], p[4], p[5]);
                const int a[] = {0, 0, 0, 1, 1, 2}, b[] = {1, 2, 3, 2, 3, 3};
                for (int k = 6 - misses; k < 6; ++k)
                    result[i * 6 + k] = distance(p[a[k]], p[b[k]]);
            }
        }
    }
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
}
}

int main() {
    std::mt19937_64 rng(54);
    std::uniform_real_distribution<double> random(0.1, 1.);
    CudaDistanceMatrix matrix{};
    for (int k = 0; k < 20; ++k) {
        matrix.eigen[k] = eigen.x[k] = 2.0 * random(rng) - 1;
        matrix.total[k] = total.x[k] = random(rng);
    }
    std::vector<char> leaf(sites, 0);
    CudaMinimum gpu(n, sites, matrix, std::vector<const char *>(n, leaf.data()), capacity);
    std::unique_ptr<Profile[]> profiles(new Profile[capacity * 6]);
    // All sites are mixed and non-gapped, which maximizes arithmetic per hit.
    for (int begin = 0; begin < n; begin += gpu.chunk()) {
        const int count = std::min(gpu.chunk(), n - begin);
        for (int j = 0; j < count; ++j) {
            int id = begin + j;
            auto &p = profiles[id / 5 * 6 + id % 5 + (id % 5 >= 3)];
            for (int pos = 0; pos < sites; ++pos) {
                auto &dst = gpu.stage()[j * sites + pos];
                dst.code = 127;
                dst.weight = 1;
                for (int k = 0; k < 20; ++k) dst.freq[k] = p[pos].x[k] = random(rng);
            }
        }
        gpu.transfer(n + begin, count, true);
    }
    std::vector<CudaQuartet> up(capacity), quartet(capacity);
    for (int i = 0; i < capacity; ++i) {
        const int first = n + 5 * i;
        up[i].node[0] = quartet[i].node[3] = -1 - i;
        up[i].node[2] = first + 3;
        up[i].node[3] = first + 4;
        for (int k = 0; k < 3; ++k) quartet[i].node[k] = first + k;
    }
    std::puts("sites\twidth\tthreads\trepeats\tavx512_2_misses_us\tavx512_6_misses_us\tcuda_6_pairs_us\tidentical");
    for (int width : {1, 4, 8, 16, 64, 256}) {
        auto wave = [&]() {
            std::copy_n(up.data(), width, gpu.jobs());
            gpu.prepareUp(width);
            std::copy_n(quartet.data(), width, gpu.jobs());
            return gpu.distances(width);
        };
        std::vector<double> ref(width * 6);
        wave();
        const auto start = Clock::now();
        for (int r = 0; r < repeats; ++r) wave();
        double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
        const auto *result = wave();
        double partial = cpu(profiles.get(), ref.data(), width, 2);
        double full = cpu(profiles.get(), ref.data(), width, 6);
        for (int k = 0; k < 6 * width; ++k)
            if (std::memcmp(&result[k].top, &ref[k], sizeof(double)) || result[k].weight != sites) return 1;
        std::printf("%d\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t1\n", sites, width,
                    std::min(width, omp_get_max_threads()), repeats, partial, full, elapsed);
    }
}
