#include "CudaJoining.h"
#include "CudaMemory.cuh"
#include "CudaJoinProfile.cuh"
#include <algorithm>

namespace veryfasttree {
namespace {
__global__ void sftProbeKernel() {}
}

bool cudaProbeDevice(int device, std::string &error, std::string *deviceName) {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        cudaGetLastError();
        error = std::string("CUDA device query failed: ") + cudaGetErrorString(status);
        return false;
    }
    if (count <= 0) {
        error = "no CUDA devices available";
        return false;
    }
    const int dev = device >= 0 ? device : 0;
    if (dev >= count) {
        error = "CUDA device " + std::to_string(dev) + " out of range (available: 0.." +
                std::to_string(count - 1) + ")";
        return false;
    }
    status = cudaSetDevice(dev);
    if (status != cudaSuccess) {
        cudaGetLastError();
        error = "cannot select CUDA device " + std::to_string(dev) + ": " + cudaGetErrorString(status);
        return false;
    }
    cudaFuncAttributes attr{};
    status = cudaFuncGetAttributes(&attr, sftProbeKernel);
    if (status == cudaSuccess) {
        sftProbeKernel<<<1, 1>>>();
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            status = cudaDeviceSynchronize();
        }
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        error = std::string("GPU/driver incompatible with this CUDA build: ") + cudaGetErrorString(status);
        return false;
    }
    if (deviceName) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            *deviceName = prop.name;
        }
    }
    return true;
}

bool cudaAvailable() {
    std::string err;
    return cudaProbeDevice(0, err, nullptr);
}

bool cudaSelectDevice(int device, std::string &error) {
    return cudaProbeDevice(device, error, nullptr);
}

namespace {
constexpr int gap = 127;
constexpr int block = 128;
// Below 64 warps a lane per pair leaves most multiprocessors idle.
constexpr int wideBatch = 64 * 32;

// A short query reads adjacent sites in the same profile. Keep metadata
// contiguous so constant residues never fetch an unused 20-double vector.
struct Bank {
    unsigned char *codes;
    double *weights, *frequencies;
};

struct Profiles {
    int leaves, sites, stride, firstMapped;
    const unsigned char *codes;
    const CudaDistanceMatrix *model;
    Bank internal, mapped;
    CudaSite *out;
    double *codeDist;

    __device__ int code(int node, int pos) const {
        return codes[size_t(pos) * stride + node];
    }
    __device__ Bank location(int slot, int pos) const {
        const bool host = slot >= firstMapped;
        const Bank &b = host ? mapped : internal;
        const size_t i = size_t(slot - (host ? firstMapped : leaves)) * sites + pos;
        return {b.codes + i, b.weights + i, b.frequencies + 20 * i};
    }
    __device__ const double *get(int slot, int pos, double &weight, int &c) const {
        if (slot < 0) {
            weight = out[pos].weight;
            c = gap;
            return out[pos].freq;
        }
        if (slot < leaves) {
            c = code(slot, pos);
            weight = c != gap;
        } else {
            const auto s = location(slot, pos);
            c = *s.codes;
            weight = *s.weights;
            if (c == gap) return s.frequencies;
        }
        return c == gap ? nullptr : model->freq[c];
    }
};

// Four rows share one target load per lane. Query codes are warp
// broadcasts. The padded lookup includes a zero row and column for gaps.
constexpr int leafRows = 4;
__global__ void leafPairs(Profiles p, const int *rows, int nr, const int *cols,
                          int n, CudaDistance *result) {
    __shared__ double table[21][21];
    for (int j = threadIdx.x; j < 441; j += blockDim.x) {
        const int r = j / 21, c = j % 21;
        table[r][c] = r < 20 && c < 20 ? p.model->distance[r][c] : 0.0;
    }
    __syncthreads();
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int first = blockIdx.y * leafRows;
    const int b = cols ? cols[k] : k;
    int count[leafRows] = {}, a[leafRows];
    double sum[leafRows] = {};
    #pragma unroll
    for (int r = 0; r < leafRows; ++r) a[r] = rows[min(first + r, nr - 1)];
    #pragma unroll 4
    for (int pos = 0; pos < p.sites; ++pos) {
        const int y = min(p.code(b, pos), 20);
        #pragma unroll
        for (int r = 0; r < leafRows; ++r) {
            const int x = min(p.code(a[r], pos), 20);
            sum[r] += table[x][y];
            count[r] += (x < 20) & (y < 20);
        }
    }
    #pragma unroll
    for (int r = 0; r < leafRows; ++r)
        if (first + r < nr) result[size_t(first + r) * n + k] = {sum[r], double(count[r])};
}

struct PairTable {
    double distance[20][20], eigen[20];

    __device__ void load(const CudaDistanceMatrix *m) {
        for (int j = threadIdx.x; j < 400; j += blockDim.x)
            distance[j / 20][j % 20] = m->distance[j / 20][j % 20];
        if (threadIdx.x < 20) eigen[threadIdx.x] = m->eigen[threadIdx.x];
    }
};

__device__ __forceinline__ CudaDistance term(const Profiles &p, const PairTable &table, int a, int b, int i) {
    double wa, wb;
    int ca, cb;
    const double *fa = p.get(a, i, wa, ca);
    const double *fb = p.get(b, i, wb, cb);
    if (wa <= 0 || wb <= 0) return {0, 0};
    const double w = wa * wb;
    double d;
    if (ca != gap && cb != gap) d = table.distance[ca][cb];
    else if (a == -1 && cb != gap) d = p.codeDist[i * 20 + cb];
    else d = dot20(fa, fb, table.eigen);
    return {w * d, w};
}

// A refresh has enough independent pairs for one ordered fold per lane.
// Each block is exactly one warp, sharing one read-only model.
__global__ void profilePairs(Profiles p, const int *rows, const int *cols, int nc,
                             size_t count, CudaDistance *result, int expired, int mirror) {
    __shared__ PairTable table;
    table.load(p.model);
    __syncwarp();
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const int r = k / nc, c = k % nc;
    // A transfer matrix queries its own prefix. When direct distances
    // agree in both directions, compute the overlapping triangle once.
    if (c < r && r < mirror) return;
    const int a = rows[r + (k < size_t(expired))], b = cols[c];
    CudaDistance sum = {};
    if (a != -2 && b != -2) {
        for (int i = 0; i < p.sites; ++i) {
            const auto t = term(p, table, a, b, i);
            sum.top += t.top;
            sum.weight += t.weight;
        }
    }
    result[k] = sum;
    if (r < c && c < mirror) result[size_t(c) * nc + r] = sum;
}

// For a short row, overlap site loads and dot products of the next tile
// with a dedicated accumulator warp preserving exact serial site order.
constexpr int shortThreads = block + 32;
__global__ void shortPairs(Profiles p, const int *rows, const int *cols, CudaDistance *result, int expired) {
    __shared__ PairTable table;
    __shared__ CudaDistance terms[2][block];
    table.load(p.model);
    __syncthreads();
    const int a = rows[blockIdx.y + (int(blockIdx.x) < expired)], b = cols[blockIdx.x];
    const bool valid = a != -2 && b != -2;
    const int tiles = (p.sites + block - 1) / block;
    if (tiles > 0 && threadIdx.x < block) {
        const int i = threadIdx.x;
        terms[0][i] = (i < p.sites && valid) ? term(p, table, a, b, i) : CudaDistance{};
    }
    __syncthreads();
    double sum = 0, count = 0;
    for (int t = 0; t < tiles; ++t) {
        const int nextFirst = (t + 1) * block;
        if (nextFirst < p.sites && threadIdx.x < block) {
            const int i = nextFirst + threadIdx.x;
            terms[(t + 1) & 1][threadIdx.x] = (i < p.sites && valid) ? term(p, table, a, b, i) : CudaDistance{};
        }
        if (threadIdx.x == block) {
            const int n = min(block, p.sites - t * block);
            const CudaDistance *buf = terms[t & 1];
            #pragma unroll 8
            for (int j = 0; j < n; ++j) {
                sum += buf[j].top;
                count += buf[j].weight;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == block) result[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = {sum, count};
}

// Rebuild in active-node order, with one warp sharing the profile load
// for each site. Lanes 0..19 accumulate the amino acids, lane 20 the weight.
__global__ void resetOut(Profiles p, int n, const int *active) {
    const int i = blockIdx.x, k = threadIdx.x;
    const double inv = 1.0 / n;
    double sum = 0;
    #pragma unroll 4
    for (int j = 0; j < n; ++j) {
        double w;
        int c;
        const double *v = p.get(active[j], i, w, c);
        if (w > 0) sum += w * (k < 20 ? v[k] : inv);
    }
    __shared__ double sums[20];
    if (k < 20) sums[k] = sum;
    __syncwarp();
    auto &out = p.out[i];
    if (k == 20) out.weight = sum > 0 ? sum : 1e-20;
    const double total = dot20(sums, p.model->total);
    if (k < 20) out.freq[k] = total > 1e-20 ? sum * (1.0 / total) : p.model->freq[0][k];
}

// A site's two children stay live through both the join and the out-profile
// update. Only a reset needs a separate pass over the active nodes.
__global__ void joinProfile(Profiles p, int a, int b, int slot, double lambda, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.sites) return;
    double wa, wb;
    int ca, cb;
    const double *fa = p.get(a, i, wa, ca);
    const double *fb = p.get(b, i, wb, cb);
    CudaSite joined;
    weightedJoin(joined, *p.model, ca, wa, fa, cb, wb, fb, lambda);
    auto dest = p.location(slot, i);
    *dest.weights = joined.weight;
    *dest.codes = joined.code;
    if (joined.code == gap && joined.weight > 0) {
        #pragma unroll
        for (int k = 0; k < 20; ++k) dest.frequencies[k] = joined.freq[k];
    }
    if (!n) return;

    auto &out = p.out[i];
    const double wn = joined.weight;
    const bool denseJoin = joined.code == gap;
    const double *fnRow = denseJoin ? nullptr : p.model->freq[joined.code];
    const double old = out.weight * (n + 1);
    const double weight = (old + wn - wa - wb) / n;
    double f[20];
    #pragma unroll
    for (int k = 0; k < 20; ++k) {
        double v = out.freq[k] * old;
        if (wa > 0) v += -wa * fa[k];
        if (wb > 0) v += -wb * fb[k];
        if (wn > 0) v += wn * (denseJoin ? joined.freq[k] : fnRow[k]);
        f[k] = v;
    }
    out.weight = weight > 0 ? weight : 1e-20;
    const double total = dot20(f, p.model->total);
    const double scale = 1.0 / total;
    #pragma unroll
    for (int k = 0; k < 20; ++k)
        out.freq[k] = total > 1e-20 ? f[k] * scale : p.model->freq[0][k];
}

__global__ void fillDistances(Profiles p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < 20 * p.sites)
        p.codeDist[j] = dot20(p.out[j / 20].freq, p.model->freq[j % 20], p.model->eigen);
}
}

struct CudaJoining::Storage {
    CudaStream stream;
    DeviceBuffer<unsigned char> leaves;
    DeviceBuffer<CudaDistanceMatrix> model;
    DeviceBuffer<CudaSite> out;
    DeviceBuffer<double> distances;
    DeviceBuffer<int> indices, active;
    DeviceBuffer<CudaDistance> results;
    const int resident;
    DeviceBuffer<unsigned char> codes;
    DeviceBuffer<double> weights, freq;
    MappedBuffer<unsigned char> hostCodes;
    MappedBuffer<double> hostWeights, hostFreq;
    PinnedBuffer<CudaSite> hostOut;
    PinnedBuffer<int> ids;
    PinnedBuffer<CudaDistance> host, seedRows;
    // One outstanding short row. The producer publishes IDs before
    // launch, the host consumes results only after stream completion.
    const int shortCap;
    MappedBuffer<int> shortIds;
    MappedBuffer<CudaDistance> shortResults;
    bool direct=false;
    Profiles profiles;
    std::vector<int> slots, free[2];
    bool symmetric = true;
    bool codeDistDirty = true;

    static int residentSlots(int n, int l) {
        size_t available, total;
        cudaCheck(cudaMemGetInfo(&available, &total));
        const size_t budget = available * 3 / 4;
        return std::min<size_t>(n / 2 + 1, budget / (size_t(l) * (sizeof(double) * 21 + 1)));
    }

    // Each live internal profile represents at least two disjoint leaves.
    // Reserve one more slot for a join before either child can be recycled.
    Storage(int n, int l, int m, int stride) :
        leaves(size_t(stride) * l), model(1), out(l), distances(20 * l),
        indices(2 * n + m), active(n), results(std::max<size_t>(size_t(seedBatch) * n, size_t(m) * 2 * m)),
        resident(residentSlots(n, l)), codes(std::max<size_t>(1, size_t(resident) * l)),
        weights(codes.size()), freq(codes.size() * 20),
        hostCodes(size_t(n / 2 + 1 - resident) * l), hostWeights(size_t(n / 2 + 1 - resident) * l),
        hostFreq(size_t(n / 2 + 1 - resident) * l * 20), hostOut(l),
        ids(indices.size()), host(std::max<size_t>(2 * n, size_t(m) * 2 * m)), seedRows(size_t(seedBatch) * n),
        shortCap(std::min<int>(wideBatch, std::max(64, 4 * n + 2 * m))),
        shortIds(shortCap + 2), shortResults(shortCap),
        profiles{n, l, stride, n + resident, leaves.data(), model.data(),
                 {codes.data(), weights.data(), freq.data()},
                 {hostCodes.data(), hostWeights.data(), hostFreq.data()}, out.data(), distances.data()},
        slots(2 * n, -2) {
        for (int i = 0; i < n; ++i) slots[i] = i;
        // Reuse device slots before drawing from the host-mapped tail.
        free[0].reserve(resident);
        free[1].reserve(n / 2 + 1 - resident);
        for (int i = n / 2; i >= 0; --i) free[i >= resident].push_back(n + i);
    }

    void reset(int n) {
        int *ptr = ids.data();
        for (int s : slots) if (s >= 0) *ptr++ = s;
        stream.upload(active.data(), ids.data(), n);
        stream.wait();
        resetOut<<<profiles.sites, 32, 0, stream>>>(profiles, n, active.data());
        stream.download(hostOut.data(), out.data(), profiles.sites);
    }
};

CudaJoining::CudaJoining(int n, int l, int m, const CudaDistanceMatrix &matrix,
                         const std::vector<const char *> &codes) :
    storage(new Storage(n, l, m, (n + 31) & ~31)) {
    auto &s = *storage;
    for (int i = 0; i < 20; ++i)
        for (int j = 0; j < i; ++j)
            s.symmetric &= matrix.distance[i][j] == matrix.distance[j][i];
    std::vector<unsigned char> transposed(s.leaves.size());
    constexpr int tile = 64;
    const int nBlocks = (n + tile - 1) / tile;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(size_t(n) * l > 65536)
#endif
    for (int jb = 0; jb < nBlocks; ++jb) {
        const int j0 = jb * tile, j1 = std::min(n, j0 + tile);
        for (int i0 = 0; i0 < l; i0 += tile) {
            const int i1 = std::min(l, i0 + tile);
            for (int j = j0; j < j1; ++j) {
                const char *src = codes[j];
                for (int i = i0; i < i1; ++i)
                    transposed[size_t(i) * s.profiles.stride + j] = src[i];
            }
        }
    }
    s.stream.upload(s.leaves.data(), transposed.data(), s.leaves.size());
    s.stream.upload(s.model.data(), &matrix, 1);
    s.reset(n);
    rows.reserve(m);
    cols.reserve(n);
    colIndex.resize(2 * n, -1);
}
CudaJoining::~CudaJoining() = default;

void CudaJoining::join(int node, int a, int b, double lambda, int active, bool reset) {
    auto &s = *storage;
    auto &available = s.free[s.free[0].empty()];
    const int sa = s.slots[a], sb = s.slots[b], slot = available.back();
    available.pop_back();
    s.slots[node] = slot;
    s.slots[a] = s.slots[b] = -2;
    if (sa >= s.profiles.leaves) s.free[sa >= s.profiles.firstMapped].push_back(sa);
    if (sb >= s.profiles.leaves) s.free[sb >= s.profiles.firstMapped].push_back(sb);
    joinProfile<<<(s.profiles.sites + 31) / 32, 32, 0, s.stream>>>(
        s.profiles, sa, sb, slot, lambda, reset ? 0 : active);
    if (reset) s.reset(active);
    s.codeDistDirty = true;
}

const CudaSite *CudaJoining::resetProfile() {
    storage->stream.wait();
    return storage->hostOut.data();
}

const CudaDistance *CudaJoining::seeds(const int *nodes, int count) {
    auto &s = *storage;
    const int n = s.profiles.leaves;
    std::copy_n(nodes, count, s.ids.data());
    s.stream.upload(s.indices.data(), s.ids.data(), count);
    leafPairs<<<dim3((n + block - 1) / block, (count + leafRows - 1) / leafRows), block, 0, s.stream>>>(
        s.profiles, s.indices.data(), count, nullptr, n, s.results.data());
    s.stream.download(s.seedRows.data(), s.results.data(), size_t(n) * count);
    s.stream.wait();
    return s.seedRows.data();
}

void CudaJoining::submit(const int *left, int nr, const int *right, int nc, bool leaf) {
    auto &s = *storage;
    s.direct=false;
    int *ids = s.ids.data();
    for (int i = 0; i < nr; ++i) {
        ids[i] = left[i] < 0 ? -1 : s.slots[left[i]];
        if (ids[i] == -1 && s.codeDistDirty) {
            const int size = 20 * s.profiles.sites;
            fillDistances<<<(size + block - 1) / block, block, 0, s.stream>>>(s.profiles);
            s.codeDistDirty = false;
        }
    }
    for (int i = 0; i < nc; ++i) ids[nr + i] = right[i] < 0 ? -2 : s.slots[right[i]];
    s.stream.upload(s.indices.data(), ids, nr + nc);
    int *row = s.indices.data(), *col = row + nr;
    if (leaf) {
        leafPairs<<<dim3((nc + block - 1) / block, (nr + leafRows - 1) / leafRows), block, 0, s.stream>>>(
            s.profiles, row, nr, col, nc, s.results.data());
    } else if (size_t(nr) * nc >= wideBatch) {
        const size_t count = size_t(nr) * nc;
        const int mirror = s.symmetric && left == right ? std::min(nr, nc) : 0;
        profilePairs<<<(count + 31) / 32, 32, 0, s.stream>>>(
            s.profiles, row, col, nc, count, s.results.data(), 0, mirror);
    } else {
        shortPairs<<<dim3(nc, nr), shortThreads, 0, s.stream>>>(s.profiles, row, col, s.results.data(), 0);
    }
    s.stream.download(s.host.data(), s.results.data(), size_t(nr) * nc);
}

void CudaJoining::submitCandidates(int node, int expired) {
    auto &s = *storage;
    const int count = cols.size();
    s.direct=count<s.shortCap;
    int *ids = s.direct ? s.shortIds.hostData() : s.ids.data();
    ids[0] = s.slots[node];
    ids[1] = -1;
    for (int i = 0; i < count; ++i) ids[2 + i] = s.slots[cols[i]];
    if (!s.direct) s.stream.upload(s.indices.data(), ids, count + 2);
    if (expired && s.codeDistDirty) {
        const int size = 20 * s.profiles.sites;
        fillDistances<<<(size + block - 1) / block, block, 0, s.stream>>>(s.profiles);
        s.codeDistDirty = false;
    }
    auto *row = s.indices.data();
    if (count >= wideBatch) {
        profilePairs<<<(count + 31) / 32, 32, 0, s.stream>>>(s.profiles, row, row + 2, count, count,
                                                            s.results.data(), expired, 0);
    } else if (!s.direct) {
        shortPairs<<<count, shortThreads, 0, s.stream>>>(s.profiles, row, row + 2, s.results.data(), expired);
    } else {
        row=s.shortIds.data();
        shortPairs<<<count, shortThreads, 0, s.stream>>>(s.profiles, row, row + 2, s.shortResults.data(), expired);
        return;
    }
    s.stream.download(s.host.data(), s.results.data(), count);
}

const CudaDistance *CudaJoining::collect() {
    auto &s = *storage;
    const auto status = cudaStreamQuery(s.stream);
    if (status == cudaErrorNotReady) s.stream.wait();
    else cudaCheck(status);
    return s.direct ? s.shortResults.hostData() : s.host.data();
}

const CudaDistance *CudaJoining::pairs(const int *left, int nr, const int *right, int nc, bool leaf) {
    submit(left, nr, right, nc, leaf);
    storage->stream.wait();
    return storage->host.data();
}
}
