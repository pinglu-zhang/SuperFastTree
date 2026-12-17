#include "CudaSupport.h"
#include "CudaMemory.cuh"
#include "CudaQuartet.cuh"
#include "DeterministicMath.h"
#include <algorithm>

namespace veryfasttree {
namespace {

    __global__ void logSites(double *rows, int64_t positions) {
        double *sites = rows + blockIdx.x * (3 + 3 * positions) + 3;
        for (int64_t j = threadIdx.x; j < 3 * positions; j += blockDim.x) {
            sites[j] = deterministic_log(sites[j]);
        }
    }

    // Threads in a warp read adjacent multiplicities and the same three
    // likelihoods. Each thread owns the complete ordered sum for one draw.
    __global__ void bootstrapSplits(const double *rows, const double *counts, int64_t positions,
                                    int bootstraps, int *votes) {
        const double *lk = rows + blockIdx.x * (3 + 3 * positions);
        const double delta = fmin(lk[0] - lk[1], lk[0] - lk[2]);
        if (delta <= 0) {
            return;
        }
        const int b = blockIdx.y * blockDim.x + threadIdx.x;
        bool supported = false;
        if (b < bootstraps) {
            double x = -lk[0], y = -lk[1], z = -lk[2];
            const double *sites = lk + 3;
            for (int64_t p = 0; p < positions; ++p) {
                const double weight = counts[p * bootstraps + b];
                x += sites[p] * weight;
                y += sites[positions + p] * weight;
                z += sites[2 * positions + p] * weight;
            }
            const double high = fmax(x, y), low = fmin(x, y);
            supported = fmax(high, z) - fmax(low, fmin(high, z)) < delta;
        }
        const unsigned mask = __ballot_sync(0xffffffff, supported);
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(votes + blockIdx.x, __popc(mask));
        }
    }

}

struct CudaSupport::Storage {
    int64_t positions;
    int bootstraps;
    CudaStream stream;
    std::unique_ptr<PinnedBuffer<double>> hostRows;
    PinnedBuffer<int> hostVotes;
    DeviceBuffer<double> deviceRows, deviceCounts;
    DeviceBuffer<int> deviceVotes;

    Storage(const double *counts, int64_t n, int b, int capacity)
            : positions(n), bootstraps(b), hostVotes(capacity),
              deviceRows(size_t(capacity) * (3 + 3 * n)), deviceCounts(size_t(n) * b), deviceVotes(capacity) {
        stream.upload(deviceCounts.data(), counts, size_t(n) * b);
    }

    double *rows() {
        if (!hostRows) hostRows.reset(new PinnedBuffer<double>(deviceRows.size()));
        return hostRows->data();
    }
};

CudaSupport::CudaSupport(const double *counts, int64_t positions, int bootstraps, int capacity)
        : buffers(new Storage(counts, positions, bootstraps, capacity)) {}

CudaSupport::~CudaSupport() = default;

double *CudaSupport::rows() {
    return buffers->rows();
}

const int *CudaSupport::evaluate(int size) {
    Storage &s = *buffers;
    s.stream.upload(s.deviceRows.data(), s.rows(), size * (3 + 3 * s.positions));
    return evaluateDevice(size);
}

const int *CudaSupport::evaluateDevice(int size) {
    Storage &s = *buffers;
    cudaCheck(cudaMemsetAsync(s.deviceVotes.data(), 0, size * sizeof(int), s.stream));
    constexpr int threads = 256;
    logSites<<<size, threads, 0, s.stream>>>(s.deviceRows.data(), s.positions);
    const dim3 blocks(size, (s.bootstraps + threads - 1) / threads);
    bootstrapSplits<<<blocks, threads, 0, s.stream>>>(s.deviceRows.data(), s.deviceCounts.data(), s.positions,
                                                      s.bootstraps, s.deviceVotes.data());
    s.stream.download(s.hostVotes.data(), s.deviceVotes.data(), size);
    s.stream.wait();
    return s.hostVotes.data();
}

struct CudaQuartets::Storage {
    const int upLimit;
    CudaStream stream;
    PinnedBuffer<CudaQuartet> host, pending;
    size_t queued = 0;
    DeviceBuffer<CudaQuartet> jobs;
    DeviceBuffer<quartet::Trials> trials;
    DeviceBuffer<double> rates, workspace, scratchProfiles;
    MappedBuffer<double> overflow;
    DeviceBuffer<int64_t> categories;
    quartet::Block block;
    size_t shared;

    static size_t elements(int slots, size_t capacity, int sites) {
        return (slots + quartet::temporaries * capacity) * sites * 20;
    }

    static int residentSlots(size_t bytes, int sites) {
        size_t available, total;
        cudaCheck(cudaMemGetInfo(&available, &total));
        return std::min(bytes, available / 4) / (size_t(sites) * 20 * sizeof(double));
    }

    Storage(CudaTree tree, int n, int accuracy, int capacity, int upCapacity, size_t upBytes)
            : upLimit(residentSlots(upBytes, tree.sites)),
              host(capacity), pending(8 * capacity), jobs(capacity), trials(capacity), rates(n),
              workspace(elements(std::max(1, std::min(upCapacity, upLimit)), 0, tree.sites)),
              scratchProfiles(elements(0, capacity, tree.sites)),
              overflow(elements(std::max(0, upCapacity - upLimit), 0, tree.sites)),
              categories(tree.sites),
              block{tree, n, accuracy, upCapacity, rates.data(), categories.data(), workspace.data(),
                    false, upLimit, overflow.data(), scratchProfiles.data(), 0} {}

    void submit(int count) {
        stream.upload(jobs.data(), host.data(), count);
    }
    void gather(int count, int inputs) {
        if (block.tree.overflow || block.overflow)
            quartet::gatherInputs<<<dim3(count, inputs), 256, 0, stream>>>(block, jobs.data());
    }
    void wait() {
        stream.wait();
        queued = 0;
    }
    void receive(int count) {
        stream.download(host.data(), jobs.data(), count);
        wait();
    }
};

CudaQuartets::CudaQuartets(CudaTree tree, int rates, const double *rate, const int64_t *ratecat,
                           int accuracy, int capacity, int upCapacity, size_t upBytes)
        : buffers(new Storage(tree, rates, accuracy, capacity, upCapacity, upBytes)) {
    setRates(rates, rate, ratecat);
}

CudaQuartets::~CudaQuartets() = default;

void CudaQuartets::reserveUp(int slots) {
    Storage &s = *buffers;
    if (slots <= s.block.upCapacity) return;
    const int resident = std::min(slots, s.upLimit);
    s.workspace.grow(Storage::elements(resident, 0, s.block.tree.sites), s.stream);
    s.overflow.grow(Storage::elements(slots - resident, 0, s.block.tree.sites), s.stream);
    s.block.workspace = s.workspace.data();
    s.block.overflow = s.overflow.data();
    s.block.upCapacity = slots;
}

void CudaQuartets::setRates(int n, const double *rate, const int64_t *ratecat) {
    Storage &s = *buffers;
    const int sites = s.block.tree.sites;
    s.rates.grow(n, s.stream);
    s.block.rates = s.rates.data();
    s.block.categories = n;
    s.stream.upload(s.rates.data(), rate, n);
    s.stream.upload(s.categories.data(), ratecat, sites);

    // Posterior construction uses two rate tables. Pair scores need one
    // table followed by either one-shot terms or reusable Brent products.
    int device, limit;
    cudaCheck(cudaGetDevice(&device));
    cudaCheck(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const size_t cached = 20ULL * (n + sites) * sizeof(double);
    s.block.sharedProducts = cached <= size_t(limit);
    const size_t baseDoubles = s.block.sharedProducts
        ? std::max<size_t>(40 * n, 20ULL * (n + sites))
        : size_t(40 * n);
    const size_t alignedDoubles = ((baseDoubles + 3) / 4) * 4;
    const size_t withModel = alignedDoubles * sizeof(double) + sizeof(CudaModel);
    const bool shareModel = s.block.sharedProducts
        ? (withModel <= 32 * 1024 || (cached > 64 * 1024 && withModel <= size_t(limit)))
        : (withModel <= 48 * 1024);
    s.block.modelOffset = shareModel ? int(alignedDoubles) : 0;
    s.shared = shareModel ? withModel : baseDoubles * sizeof(double);
    if (s.shared > 48 * 1024) {
        cudaCheck(cudaFuncSetAttribute(quartet::optimizeLengths, cudaFuncAttributeMaxDynamicSharedMemorySize, limit));
        cudaCheck(cudaFuncSetAttribute(quartet::testCenter, cudaFuncAttributeMaxDynamicSharedMemorySize, limit));
        cudaCheck(cudaFuncSetAttribute(quartet::optimizeNNI, cudaFuncAttributeMaxDynamicSharedMemorySize, limit));
        cudaCheck(cudaFuncSetAttribute(quartet::testSplits, cudaFuncAttributeMaxDynamicSharedMemorySize, limit));
    }
    s.wait();
}

CudaQuartet *CudaQuartets::jobs() {
    return buffers->host.data();
}

void CudaQuartets::prepareUp(int count) {
    Storage &s = *buffers;
    // The caller immediately reuses jobs(). Give each pending H2D copy
    // stable storage while the stream processes dependent ancestor levels.
    if (s.queued + count > s.pending.size()) s.wait();
    auto *batch = s.pending.data() + s.queued;
    std::copy_n(s.host.data(), count, batch);
    s.queued += count;
    s.stream.upload(s.jobs.data(), batch, count);
    const dim3 grid(count, (s.block.tree.sites + 127) / 128);
    const int aligned40 = ((40 * s.block.categories + 3) / 4) * 4;
    const size_t upShared = aligned40 * sizeof(double) + sizeof(CudaModel);
    const bool shareM = upShared <= 48 * 1024;
    quartet::Block upBlock = s.block;
    upBlock.modelOffset = shareM ? aligned40 : 0;
    quartet::prepareUp<<<grid, 128, shareM ? upShared : 40 * s.block.categories * sizeof(double), s.stream>>>(
        upBlock, s.jobs.data());
}

void CudaQuartets::wait() {
    buffers->wait();
}

void CudaQuartets::scoreCherries(int count) {
    Storage &s = *buffers;
    s.submit(count);
    const int n = s.block.categories;
    const int baseDoubles = s.block.sharedProducts ? std::max(40 * n, 20 * n + s.block.tree.sites + 1) : 40 * n;
    const int alignedDoubles = ((baseDoubles + 3) / 4) * 4;
    const size_t withModel = alignedDoubles * sizeof(double) + sizeof(CudaModel);
    const bool shareM = withModel <= 48 * 1024;
    quartet::Block cb = s.block;
    cb.modelOffset = shareM ? alignedDoubles : 0;
    quartet::scoreCherries<<<count, 128, shareM ? withModel : baseDoubles * sizeof(double), s.stream>>>(
        cb, s.jobs.data());
    s.receive(count);
}

void CudaQuartets::optimizeLengths(int count) {
    Storage &s = *buffers;
    s.submit(count);
    s.gather(count, 3);
    quartet::optimizeLengths<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data());
    s.receive(count);
}

void CudaQuartets::optimizeNNI(int count) {
    Storage &s = *buffers;
    s.submit(count);
    s.gather(count, 4);
    for (int round = 0; round < std::max(2, s.block.accuracy); ++round) {
        quartet::testCenter<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data(), s.trials.data(), round);
        quartet::optimizeNNI<<<dim3(count, 1, 3), 128, s.shared, s.stream>>>(s.block, s.jobs.data(), s.trials.data());
        quartet::selectNNI<<<(count + 127) / 128, 128, 0, s.stream>>>(
            s.jobs.data(), s.trials.data(), count, round, s.block.accuracy);
    }
    s.receive(count);
}

const int *CudaQuartets::testSplits(int count, CudaSupport &support) {
    Storage &s = *buffers;
    s.submit(count);
    s.gather(count, 4);
    quartet::testSplits<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data(),
                                                           support.buffers->deviceRows.data());
    s.receive(count);
    return support.evaluateDevice(count);
}

}
