#include "CudaLikelihood.h"
#include "CudaMemory.cuh"
#include "DeterministicMath.h"
#include <algorithm>

namespace veryfasttree {
namespace {
constexpr int block = 128;

// One block per (internal node, rate). Uniform sweeps share 60 exponentials
// across all sites. A CAT recomputation shares one 40-value table per rate.
template<bool Sweep>
__global__ void level(CudaTree tree, const CudaBranch *branches, const double *rates, int categories,
                      const int64_t *ratecat, double minimum, double *rows) {
    extern __shared__ double table[];
    const CudaBranch branch = branches[blockIdx.x];
    const size_t rateOffset = size_t(blockIdx.y) * tree.leaves * tree.sites;
    tree.vectors += rateOffset * 20;
    const CudaModel &m = *tree.model;
    const int width = Sweep ? (branch.third < 0 ? 60 : 80) : 40;
    for (int i = threadIdx.x; i < width * categories; i += blockDim.x) {
        const int term = (i % width) / 20;
        const double length = term == 0 ? branch.lenA : term == 1 ? branch.lenB :
                              term == 2 ? branch.lenPair : branch.lenThird;
        const double x = length * rates[blockIdx.y + i / width];
        table[i] = deterministic_exp((x < minimum ? minimum : x) * m.eigen[i % 20]);
    }
    __syncthreads();
    for (int pos = threadIdx.x; pos < tree.sites; pos += blockDim.x) {
        const double *a = tree.get(branch.a, pos);
        const double *b = tree.get(branch.b, pos);
        const bool gap = !a && !b;
        if (!a) a = m.freq[20];
        if (!b) b = m.freq[20];
        const double *e = table + (Sweep ? 0 : ratecat[pos] * 40);
        double *out = tree.vectors + (size_t(branch.node - tree.leaves) * tree.sites + pos) * 20;
        if (gap) out[0] = math_detail::value(0x7ff8000000000000ULL);
        else posterior20(m, a, b, e, e + 20, out);
        if (Sweep) {
            const size_t offset = rateOffset + size_t(branch.order) * tree.sites + pos;
            rows[offset] = gap ? 1.0 : dot20(e + 40, a, b);
            if (branch.third >= 0) {
                const double *c = tree.get(branch.third, pos);
                rows[offset + tree.sites] = gap && !c ? 1.0 :
                    dot20(e + 60, gap ? m.freq[20] : out, c ? c : m.freq[20]);
            }
        }
    }
}

// The three-way root contributes one last pair after the ordinary postorder
// product. The host likewise does not rescale between this pair and log().
__global__ void fold(const double *rows, int leaves, int sites, int count, bool third, double *result) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= sites) return;
    const double *p = rows + size_t(blockIdx.y) * leaves * sites + pos;
    double product = 1.0, loglk = 0.0;
    for (int j = 0; j < count; ++j, p += sites) {
        product *= *p;
        while (product < Constants::LkUnderflow) {
            product *= Constants::LkUnderflowInv;
            loglk -= Constants::LogLkUnderflow;
        }
    }
    if (third) product *= *p;
    result[size_t(blockIdx.y) * sites + pos] = loglk + deterministic_log(product);
}

int rateBatch(int n, int l, int cats) {
    size_t available, total;
    cudaCheck(cudaMemGetInfo(&available, &total));
    // Reserve room for active quartet and support work alongside the sweep.
    const size_t bytes = size_t(n) * l * 21 * sizeof(double);
    return int(std::min<size_t>(cats, std::max<size_t>(1, available / (2 * bytes))));
}
}

struct CudaLikelihood::Storage {
    const int nodes, sites, batch, chunkSize;
    CudaStream stream;
    DeviceBuffer<unsigned char> codes;
    DeviceBuffer<CudaModel> model;
    DeviceBuffer<CudaBranch> branches;
    DeviceBuffer<double> vectors, rows, categories, output;
    DeviceBuffer<int64_t> assignments;
    PinnedBuffer<double> staging;
    PinnedBuffer<CudaBranch> ordered;
    CudaTree tree;
    double minimum;
    int sharedBytes;
    std::vector<int> ends;

    Storage(int n, int l, int cats, double minRelative)
        : nodes(n), sites(l), batch(rateBatch(n, l, cats)),
          chunkSize(std::min(n, std::max(1, int((16ULL << 20) / (size_t(l) * 20 * sizeof(double)))))),
          codes(size_t(n) * l), model(1), branches(n), vectors(size_t(n) * l * 20 * batch),
          rows(size_t(n) * l * batch), categories(cats), output(size_t(l) * cats), assignments(l),
          staging(size_t(chunkSize) * l * 20), ordered(n),
          tree{n, l, codes.data(), vectors.data(), model.data()}, minimum(minRelative) {
        int device;
        cudaCheck(cudaGetDevice(&device));
        cudaCheck(cudaDeviceGetAttribute(&sharedBytes, cudaDevAttrMaxSharedMemoryPerBlock, device));
    }

    // Stable counting sort by dependency level, retaining each node's
    // original postorder index for the final sequential likelihood fold.
    void prepare(const std::vector<CudaBranch> &postorder, const double *rates, int count) {
        std::vector<int> depth(2 * nodes, 0);
        ends.clear();
        for (const auto &b : postorder) {
            int level = std::max(depth[b.a], depth[b.b]);
            if (b.third >= 0) level = std::max(level, depth[b.third]);
            depth[b.node] = level + 1;
            if (int(ends.size()) == level) ends.push_back(0);
            ++ends[level];
        }
        int start = 0;
        for (auto &v : ends) {
            const int next = start + v;
            v = start;
            start = next;
        }
        for (const auto &b : postorder) ordered.data()[ends[depth[b.node] - 1]++] = b;
        stream.upload(branches.data(), ordered.data(), postorder.size());
        stream.upload(categories.data(), rates, count);
    }
};

CudaLikelihood::CudaLikelihood(int n, int l, int cats, double minRelative, const CudaModel &model,
                               const std::vector<const char *> &codes)
    : storage(new Storage(n, l, cats, minRelative)) {
    auto &s = *storage;
    std::vector<unsigned char> data(size_t(n) * l);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < l; ++i)
            data[size_t(j) * l + i] = codes[j][i] == 127 ? 20 : codes[j][i];
    s.stream.upload(s.codes.data(), data.data(), data.size());
    s.stream.upload(s.model.data(), &model, 1);
    s.stream.wait();
}

CudaLikelihood::~CudaLikelihood() = default;
CudaTree CudaLikelihood::tree() { return storage->tree; }
int CudaLikelihood::chunk() const { return storage->chunkSize; }
double *CudaLikelihood::stage() { return storage->staging.data(); }

void CudaLikelihood::transfer(int first, int nodes, bool upload) {
    auto &s = *storage;
    const size_t stride = size_t(s.sites) * 20;
    double *d = s.vectors.data() + (first - s.nodes) * stride;
    if (upload) s.stream.upload(d, stage(), nodes * stride);
    else s.stream.download(stage(), d, nodes * stride);
    s.stream.wait();
}

void CudaLikelihood::sweep(const std::vector<CudaBranch> &postorder, const double *rates,
                          int count, double *result) {
    auto &s = *storage;
    s.prepare(postorder, rates, count);
    for (int first = 0; first < count; first += s.batch) {
        const int size = std::min(count - first, s.batch);
        int start = 0;
        for (int end : s.ends) {
            level<true><<<dim3(end - start, size), block, 80 * sizeof(double), s.stream>>>(
                s.tree, s.branches.data() + start, s.categories.data() + first, 1, nullptr,
                s.minimum, s.rows.data());
            start = end;
        }
        fold<<<dim3((s.sites + block - 1) / block, size), block, 0, s.stream>>>(
            s.rows.data(), s.nodes, s.sites, postorder.size(), postorder.back().third >= 0,
            s.output.data() + size_t(first) * s.sites);
    }
    s.stream.download(result, s.output.data(), size_t(count) * s.sites);
    s.stream.wait();
}

bool CudaLikelihood::recompute(const std::vector<CudaBranch> &postorder, const double *rates,
                               int count, const int64_t *ratecat) {
    auto &s = *storage;
    const size_t shared = size_t(count) * 40 * sizeof(double);
    if (shared > size_t(s.sharedBytes)) return false;
    s.prepare(postorder, rates, count);
    s.stream.upload(s.assignments.data(), ratecat, s.sites);
    int start = 0;
    for (int end : s.ends) {
        level<false><<<end - start, block, shared, s.stream>>>(
            s.tree, s.branches.data() + start, s.categories.data(), count, s.assignments.data(),
            s.minimum, nullptr);
        start = end;
    }
    s.stream.wait();
    return true;
}
}
