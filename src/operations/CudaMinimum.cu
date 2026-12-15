#include "CudaMinimum.h"
#include "CudaMemory.cuh"
#include "CudaReductions.h"
#include <algorithm>

namespace veryfasttree {
namespace {
constexpr int gap = 127;
constexpr int block = 128;

struct MEProfiles {
    int leaves, sites;
    const unsigned char *codes;
    const CudaDistanceMatrix *matrix;
    CudaSite *down, *up;

    __device__ CudaSite &at(int id, int pos) const {
        return id < 0 ? up[size_t(-id - 1) * sites + pos] : down[size_t(id - leaves) * sites + pos];
    }
    __device__ const double *get(int id, int pos, int &code, double &weight) const {
        if (id >= 0 && id < leaves) {
            code = codes[size_t(id) * sites + pos];
            weight = code != gap;
        } else {
            const CudaSite &s = at(id, pos);
            weight = s.weight;
            code = s.code;
            if (code == gap) return s.freq;
        }
        return code == gap ? nullptr : matrix->freq[code];
    }
};

// Resolve packed codes before averaging. A lone mixed site still needs
// renormalization after weighting to preserve the CPU arithmetic exactly.
__global__ void average(MEProfiles profiles, const CudaQuartet *jobs) {
    const int pos = blockIdx.y * blockDim.x + threadIdx.x;
    if (pos >= profiles.sites) return;
    const int *ids = jobs[blockIdx.x].node;
    int ca, cb;
    double wa, wb;
    const double *fa = profiles.get(ids[2], pos, ca, wa);
    const double *fb = profiles.get(ids[3], pos, cb, wb);
    CudaSite &out = profiles.at(ids[0], pos);
    const double a = 0.5 * wa, b = 0.5 * wb;
    out.weight = a + b;
    int code = gap;
    if (out.weight > 0) {
        if (wa > 0 && ca != gap && (wb <= 0 || ca == cb)) code = ca;
        else if (wa <= 0 && wb > 0 && cb != gap) code = cb;
    }
    out.code = code;
    if (out.weight <= 0 || code != gap) return;
    double f[20];
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        if (wa > 0) {
            f[i] = fa[i] * a;
            if (wb > 0) f[i] += fb[i] * b;
        } else f[i] = fb[i] * b;
    }
    const double total = dot20(f, profiles.matrix->total);
    const double scale = 1.0 / total;
    #pragma unroll
    for (int i = 0; i < 20; ++i)
        out.freq[i] = total > Constants::fPostTotalToleranceDouble ? f[i] * scale : profiles.matrix->freq[0][i];
}

__global__ void distancePairs(MEProfiles profiles, const CudaQuartet *jobs, CudaDistance *result) {
    // Consecutive blocks within a quartet evaluate AB, AC, AD, BC, BD, CD.
    const int k = blockIdx.y;
    const int *ids = jobs[blockIdx.x].node;
    const int a = ids[k < 3 ? 0 : k < 5 ? 1 : 2];
    const int b = ids[k < 3 ? k + 1 : k < 5 ? k - 1 : 3];
    __shared__ CudaDistance terms[block];
    double sum = 0, weight = 0;
    for (int first = 0; first < profiles.sites; first += block) {
        const int pos = first + threadIdx.x;
        if (pos < profiles.sites) {
            double wa, wb;
            int ca, cb;
            const double *fa = profiles.get(a, pos, ca, wa);
            const double *fb = profiles.get(b, pos, cb, wb);
            const double w = wa * wb;
            double term = 0;
            if (wa > 0 && wb > 0) {
                term = ca != gap && cb != gap ? profiles.matrix->distance[ca][cb] :
                       dot20(fa, fb, profiles.matrix->eigen);
            }
            terms[threadIdx.x] = {w * term, w};
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int j = 0; j < min(block, profiles.sites - first); ++j) {
                sum += terms[j].top;
                weight += terms[j].weight;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) result[blockIdx.x * 6 + k] = {sum, weight};
}
}

struct CudaMinimum::Storage {
    int chunkSize;
    CudaStream stream;
    DeviceBuffer<unsigned char> codes;
    DeviceBuffer<CudaDistanceMatrix> matrix;
    DeviceBuffer<CudaSite> down, up;
    DeviceBuffer<CudaQuartet> work;
    DeviceBuffer<CudaDistance> results;
    PinnedBuffer<CudaSite> staging;
    PinnedBuffer<CudaQuartet> queue;
    PinnedBuffer<CudaDistance> host;
    MEProfiles profiles;
    Storage(int n, int l, int cap)
        : chunkSize(std::min(n, std::max(1, int((16ULL << 20) / (size_t(l) * sizeof(CudaSite)))))),
          codes(size_t(n) * l), matrix(1), down(codes.size()), up(codes.size()), work(cap),
          results(cap * 6), staging(size_t(chunkSize) * l), queue(cap), host(results.size()),
          profiles{n, l, codes.data(), matrix.data(), down.data(), up.data()} {}
};

CudaMinimum::CudaMinimum(int n, int l, const CudaDistanceMatrix &matrix,
                         const std::vector<const char *> &codes, int capacity)
    : storage(new Storage(n, l, capacity)) {
    auto &s = *storage;
    std::vector<unsigned char> packed(s.codes.size());
    for (int i = 0; i < n; ++i) std::copy_n(codes[i], l, packed.data() + size_t(i) * l);
    s.stream.upload(s.codes.data(), packed.data(), packed.size());
    s.stream.upload(s.matrix.data(), &matrix, 1);
    s.stream.wait();
}

CudaMinimum::~CudaMinimum() = default;
int CudaMinimum::chunk() const { return storage->chunkSize; }
CudaSite *CudaMinimum::stage() { return storage->staging.data(); }
CudaQuartet *CudaMinimum::jobs() { return storage->queue.data(); }

void CudaMinimum::transfer(int first, int count, bool upload) {
    auto &s = *storage;
    const size_t l = s.profiles.sites;
    CudaSite *d = first < 0 ? s.up.data() + size_t(-first - 1) * l :
                              s.down.data() + size_t(first - s.profiles.leaves) * l;
    if (upload) s.stream.upload(d, stage(), count * l);
    else s.stream.download(stage(), d, count * l);
    s.stream.wait();
}

void CudaMinimum::prepareUp(int count) {
    auto &s = *storage;
    s.stream.upload(s.work.data(), jobs(), count);
    average<<<dim3(count, (s.profiles.sites + block - 1) / block), block, 0, s.stream>>>(
        s.profiles, s.work.data());
    s.stream.wait();
}

const CudaDistance *CudaMinimum::distances(int count) {
    auto &s = *storage;
    s.stream.upload(s.work.data(), jobs(), count);
    distancePairs<<<dim3(count, 6), block, 0, s.stream>>>(s.profiles, s.work.data(), s.results.data());
    s.stream.download(s.host.data(), s.results.data(), count * 6);
    s.stream.wait();
    return s.host.data();
}
}
