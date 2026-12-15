#include "CudaSupport.h"
#include "CudaMemory.cuh"
#include "CudaQuartet.cuh"
#include "DeterministicMath.h"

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
    PinnedBuffer<double> hostRows;
    PinnedBuffer<int> hostVotes;
    DeviceBuffer<double> deviceRows, deviceCounts;
    DeviceBuffer<int> deviceVotes;

    Storage(const double *counts, int64_t n, int b, int capacity)
            : positions(n), bootstraps(b), hostRows(capacity * (3 + 3 * n)), hostVotes(capacity),
              deviceRows(hostRows.size()), deviceCounts(n * b), deviceVotes(capacity) {
        stream.upload(deviceCounts.data(), counts, n * b);
    }
};

CudaSupport::CudaSupport(const double *counts, int64_t positions, int bootstraps, int capacity)
        : buffers(new Storage(counts, positions, bootstraps, capacity)) {}

CudaSupport::~CudaSupport() = default;

double *CudaSupport::rows() {
    return buffers->hostRows.data();
}

const int *CudaSupport::evaluate(int size) {
    Storage &s = *buffers;
    s.stream.upload(s.deviceRows.data(), s.hostRows.data(), size * (3 + 3 * s.positions));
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
    CudaStream stream;
    PinnedBuffer<CudaQuartet> host;
    DeviceBuffer<CudaQuartet> jobs;
    DeviceBuffer<double> rates, workspace;
    DeviceBuffer<int64_t> categories;
    quartet::Block block;
    size_t shared;

    Storage(CudaTree tree, int n, const double *rate, const int64_t *ratecat,
            int accuracy, int capacity, int upCapacity)
            : host(capacity), jobs(capacity), rates(n),
              workspace((size_t) (upCapacity + 3 * capacity) * tree.sites * 20),
              categories(tree.sites),
              block{tree, n, accuracy, upCapacity, rates.data(), categories.data(), workspace.data()},
              shared((40 * n + tree.sites + 1) * sizeof(double)) {
        stream.upload(rates.data(), rate, n);
        stream.upload(categories.data(), ratecat, tree.sites);
        stream.wait();
    }

    void submit(int count) {
        stream.upload(jobs.data(), host.data(), count);
    }
    void receive(int count) {
        stream.download(host.data(), jobs.data(), count);
        stream.wait();
    }
};

CudaQuartets::CudaQuartets(CudaTree tree, int rates, const double *rate, const int64_t *ratecat,
                           int accuracy, int capacity, int upCapacity)
        : buffers(new Storage(tree, rates, rate, ratecat, accuracy, capacity, upCapacity)) {}

CudaQuartets::~CudaQuartets() = default;

CudaQuartet *CudaQuartets::jobs() {
    return buffers->host.data();
}

void CudaQuartets::prepareUp(int count) {
    Storage &s = *buffers;
    s.submit(count);
    quartet::prepareUp<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data());
    s.stream.wait();
}

void CudaQuartets::optimizeLengths(int count) {
    Storage &s = *buffers;
    s.submit(count);
    quartet::optimizeLengths<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data());
    s.receive(count);
}

void CudaQuartets::optimizeNNI(int count) {
    Storage &s = *buffers;
    s.submit(count);
    quartet::optimizeNNI<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data());
    s.receive(count);
}

const int *CudaQuartets::testSplits(int count, CudaSupport &support) {
    Storage &s = *buffers;
    s.submit(count);
    quartet::testSplits<<<count, 128, s.shared, s.stream>>>(s.block, s.jobs.data(),
                                                           support.buffers->deviceRows.data());
    s.receive(count);
    return support.evaluateDevice(count);
}

}
