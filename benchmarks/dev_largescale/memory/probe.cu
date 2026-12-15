// Separate NJ and ML lifetimes, with live quartet growth inside the ML scope.
#include "CudaJoining.h"
#include "CudaMemory.cuh"
#include "CudaQuartets.h"
#include "CudaSupport.h"
#include <sys/resource.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <vector>

using namespace veryfasttree;

// GNU ld wraps the actual production runtime calls. This also observes the
// brief overlap of the old and new allocations inside DeviceBuffer::grow().
struct Allocations {
    std::map<void *, size_t> sizes;
    size_t live = 0, peak = 0;
    void add(void *ptr, size_t bytes) {
        sizes.emplace(ptr, bytes);
        live += bytes;
        peak = std::max(peak, live);
    }
    void remove(void *ptr) {
        auto it = sizes.find(ptr);
        if (it == sizes.end()) return;
        live -= it->second;
        sizes.erase(it);
    }
};
static Allocations device, pinned, mapped;

extern "C" {
cudaError_t __real_cudaMalloc(void **, size_t);
cudaError_t __real_cudaFree(void *);
cudaError_t __real_cudaHostAlloc(void **, size_t, unsigned);
cudaError_t __real_cudaFreeHost(void *);

cudaError_t __wrap_cudaMalloc(void **ptr, size_t bytes) {
    auto status = __real_cudaMalloc(ptr, bytes);
    if (status == cudaSuccess) device.add(*ptr, bytes);
    return status;
}

cudaError_t __wrap_cudaFree(void *ptr) {
    auto status = __real_cudaFree(ptr);
    if (status == cudaSuccess) device.remove(ptr);
    return status;
}

cudaError_t __wrap_cudaHostAlloc(void **ptr, size_t bytes, unsigned flags) {
    auto status = __real_cudaHostAlloc(ptr, bytes, flags);
    if (status == cudaSuccess) {
        pinned.add(*ptr, bytes);
        if (flags & cudaHostAllocMapped) mapped.add(*ptr, bytes);
    }
    return status;
}

cudaError_t __wrap_cudaFreeHost(void *ptr) {
    auto status = __real_cudaFreeHost(ptr);
    if (status == cudaSuccess) {
        pinned.remove(ptr);
        mapped.remove(ptr);
    }
    return status;
}
}

namespace {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

size_t available() {
    size_t free, total;
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaMemGetInfo(&free, &total));
    return free;
}

struct Probe {
    int n, l, m;
    size_t initial = available();
    void sample(const char *step, int catRows = 0, int upSlots = 0) const {
        const size_t free = available();
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << n << '\t' << l << '\t' << m << '\t' << step
                  << '\t' << free << '\t' << int64_t(initial) - int64_t(free)
                  << '\t' << device.live << '\t' << device.peak << '\t' << pinned.live
                  << '\t' << pinned.peak << '\t' << mapped.live << '\t' << usage.ru_maxrss
                  << '\t' << catRows << '\t' << upSlots << std::endl;
    }

    void joining(const std::vector<const char *> &codes) const {
        CudaDistanceMatrix matrix{};
        for (int c = 0; c < 20; ++c) {
            matrix.total[c] = matrix.eigen[c] = 1;
            matrix.freq[c][c] = matrix.distance[c][c] = 1;
        }
        CudaJoining nj(n, l, m, matrix, codes);
        sample("nj_allocated");
        check(device.live && pinned.live, "missing allocation interception");
        int seeds[CudaJoining::seedBatch];
        std::iota(seeds, seeds + CudaJoining::seedBatch, n - CudaJoining::seedBatch);
        const auto lastSeed = nj.seeds(seeds, CudaJoining::seedBatch)[size_t(n) * CudaJoining::seedBatch - 1];
        check(lastSeed.top == l && lastSeed.weight == l, "last seed transfer");

        // Disjoint leaf pairs fill floor(n/2) slots. The next parent needs
        // the final temporary slot before either child can be recycled.
        const int pairs = n / 2, last = n + pairs;
        for (int j = 0; j < pairs; ++j)
            nj.join(n + j, 2 * j, 2 * j + 1, 0.5, n - j - 1, false);
        nj.join(last, n, n + 1, 0.5, n - pairs - 1, false);
        auto score = [&](int a, int b, double expected) {
            const auto d = nj.pairs(&a, 1, &b, 1)[0];
            check(d.top == l * expected && d.weight == l, "joined profile distance");
        };
        score(last, last, 0.25);
        score(last, last - 1, 0);
        nj.join(last + 1, last - 1, n + 2, 0.5, n - pairs - 2, false);
        score(last + 1, last + 1, 0.25);
        score(last, last + 1, 0.125);
        sample("nj_recycled");
    }

    void transfer(CudaLikelihood &ml) const {
        const int split = n + ml.tree().resident;
        std::vector<int> ids{n, 2 * n - 1};
        if (split > n && split < 2 * n) {
            ids.push_back(split - 1);
            ids.push_back(split);
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const size_t row = size_t(l) * 20;
        std::vector<double> expected(row * ids.size());
        std::iota(expected.begin(), expected.end(), 1.0);
        std::copy(expected.begin(), expected.end(), ml.stage());
        ml.transfer(ids.data(), ids.size(), true);
        std::fill_n(ml.stage(), expected.size(), 0.0);
        std::reverse(ids.begin(), ids.end());
        ml.transfer(ids.data(), ids.size(), false);
        for (size_t j = 0; j < ids.size(); ++j)
            check(!std::memcmp(ml.stage() + j * row, expected.data() + (ids.size() - 1 - j) * row,
                               row * sizeof(double)), "indexed CAT bank transfer");
    }

    void likelihood(const std::vector<const char *> &codes) const {
        CudaModel model{};
        model.exact = true;
        double rates[20];
        for (int c = 0; c < 20; ++c)
            rates[c] = model.statinv[c] = model.freq[c][c] = model.inverse[c][c] = 1;
        std::vector<int64_t> cat(l);
        CudaLikelihood ml(n, l, 20, Constants::MLMinRelBranchLengthDouble, model, codes);
        const auto tree = ml.tree();
        transfer(ml);
        sample("cat_checked", tree.resident);

        // Match the default protein queue, with 24 aligned double lanes.
        const int width = std::min(1024, int((64ULL << 20) / (l * (25 * sizeof(double) + 1))));
        const int capacity = std::max(259 + 50, width);
        const int up = std::min(n, int((1ULL << 30) / (size_t(l) * 20 * sizeof(double))) + 1);
        CudaQuartets q(tree, 20, rates, cat.data(), 1, capacity, up - 2);
        auto posterior = [&](int dest, int source) {
            auto &job = q.jobs()[0];
            job = {};
            job.node[0] = dest;
            job.node[2] = job.node[3] = source;
            job.length[2] = job.length[3] = 0.1;
            q.prepareUp(1);
        };
        posterior(-1, 0);
        posterior(2 - up, 1);
        q.wait();
        sample("ancestors_initial", tree.resident, up - 2);
        q.reserveUp(up);
        posterior(-up, -1);
        posterior(2 * n - 1, -up);
        posterior(n, 2 - up);
        q.wait();
        for (int node : {n, 2 * n - 1}) {
            ml.transfer(node, 1, false);
            for (int i = 0; i < l * 20; ++i)
                check(ml.stage()[i] == double(i % 20 == (node == n)), "ancestor grow and readback");
        }
        sample("ancestors_grown", tree.resident, up);

        constexpr int boots = 1000;
        std::vector<double> counts(size_t(l) * boots, 1.0);
        CudaSupport support(counts.data(), l, boots, std::min(n - 3, width));
        auto *row = support.rows();
        row[0] = 10;
        row[1] = row[2] = 0;
        std::fill_n(row + 3, 3 * l, 1.0);
        check(support.evaluate(1)[0] == boots, "support vote readback");
        sample("support_checked", tree.resident, up);
    }
};
}

int main(int argc, char **argv) try {
    check(argc == 4, "usage: allocation_probe N SITES TOP_HITS");
    const int n = std::stoi(argv[1]), l = std::stoi(argv[2]), m = std::stoi(argv[3]);
    check(n >= CudaJoining::seedBatch && l > 0 && l <= 6144 - 40 * 20 - 1 && m > 0,
          "requires N >= 16, 1..5343 sites and M > 0");
    std::vector<std::vector<char>> letters(6);
    for (int c = 0; c < 6; ++c) letters[c].assign(l, c);
    std::vector<const char *> codes(n);
    for (int j = 0; j < n; ++j)
        codes[j] = letters[j / 2 == n / 2 - 1 ? 4 + j % 2 : j % 4].data();
    Probe probe{n, l, m};
    std::cout << "n\tsites\tm\tstep\tfree_B\tdevice_delta_B\tcuda_live_B\tcuda_peak_B"
                 "\tpinned_live_B\tpinned_peak_B\tmapped_live_B\trss_peak_KiB\tcat_resident_rows\tup_slots\n";
    probe.sample("context");
    probe.joining(codes);
    check(!device.live && !pinned.live, "NJ allocations still live");
    probe.sample("nj_released");
    device.peak = pinned.peak = 0;
    probe.likelihood(codes);
    check(!device.live && !pinned.live, "ML allocations still live");
    probe.sample("ml_released");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
