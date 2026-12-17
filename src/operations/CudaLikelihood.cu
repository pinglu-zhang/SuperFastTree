#include "CudaLikelihood.h"
#include "CudaMemory.cuh"
#include "DeterministicMath.h"
#include <algorithm>

namespace veryfasttree {
namespace {
constexpr int block = 128;

// Independent site strips expose parallelism even at the last tree level.
inline int strips(int sites) {
    return std::min(65535, (sites + 8 * block - 1) / (8 * block));
}

// One block per (internal node, rate). Uniform sweeps share 60 exponentials
// across all sites. A CAT recomputation shares one 40-value table per rate.
template<bool Sweep>
__global__ void level(CudaTree tree, const CudaBranch *branches, const double *rates, int categories,
                      const int64_t *ratecat, double minimum, double *rows, int codeStride,
                      bool shareModel, const int *positions=nullptr) {
    extern __shared__ __align__(32) unsigned char sharedRaw[];
    double *table = reinterpret_cast<double *>(sharedRaw);
    const CudaBranch branch = branches[blockIdx.x];
    const size_t rateOffset = size_t(blockIdx.y) * tree.leaves * tree.sites;
    if (Sweep) {
        tree.vectors += size_t(blockIdx.y) * (tree.leaves / 2) * tree.sites * 20;
        tree.overflow = nullptr;
    }
    const int width = Sweep ? (branch.third < 0 ? 60 : 80) : 40;
    const int tableDoubles = ((width * categories + 3) / 4) * 4;
    CudaModel *sm = reinterpret_cast<CudaModel *>(table + tableDoubles);
    if (shareModel) loadCudaModel(*sm, *tree.model);
    for (int i = threadIdx.x; i < width * categories; i += blockDim.x) {
        const int term = (i % width) / 20;
        const double length = term == 0 ? branch.lenA : term == 1 ? branch.lenB :
                              term == 2 ? branch.lenPair : branch.lenThird;
        const double x = length * rates[blockIdx.y + i / width];
        table[i] = deterministic_exp((x < minimum ? minimum : x) * tree.model->eigen[i % 20]);
    }
    __syncthreads();
    if (shareModel) tree.model = sm;
    const CudaModel &m = *tree.model;
    for (int pos = blockIdx.z * blockDim.x + threadIdx.x; pos < tree.sites; pos += gridDim.z * blockDim.x) {
        const double *a = tree.get(branch.a, pos, codeStride, positions);
        const double *b = tree.get(branch.b, pos, codeStride, positions);
        const bool gap = !a && !b;
        if (!a) a = m.freq[20];
        if (!b) b = m.freq[20];
        const double *e = table + (Sweep ? 0 : ratecat[pos] * 40);
        // In a sweep the parent may overwrite a child. Score first, then
        // posterior20 consumes both input vectors before its first store.
        const size_t offset = rateOffset + size_t(branch.order) * tree.sites + pos;
        if (Sweep) rows[offset] = gap ? 1.0 : dot20(e + 40, a, b);
        double *out = tree.profile(branch.node, pos);
        if (gap) out[0] = math_detail::value(0x7ff8000000000000ULL);
        else posterior20(m, a, b, e, e + 20, out);
        if (Sweep && branch.third >= 0) {
            const double *c = tree.get(branch.third, pos, codeStride, positions);
            rows[offset + tree.sites] = gap && !c ? 1.0 :
                dot20(e + 60, gap ? m.freq[20] : out, c ? c : m.freq[20]);
        }
    }
}

// The three-way root contributes one last pair after the ordinary postorder
// product. The host likewise does not rescale between this pair and log().
__global__ void fold(const double *rows, int leaves, int sites, int count, bool third,
                     double *result, int stride) {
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
    result[size_t(blockIdx.y) * stride + pos] = loglk + deterministic_log(product);
}

constexpr int branchThreads = block + 32;
// A round can leave slightly stale posteriors after NNI swaps. Read the
// stored children just like treeLogLk, without rebuilding the whole tree.
__global__ void branchLogLk(CudaTree tree, const CudaBranch *branches, const double *rates, int cats,
                            const int64_t *ratecat, double minimum, double *scores) {
    extern __shared__ double exp[];
    const auto b = branches[blockIdx.x];
    for (int i = threadIdx.x; i < 20 * cats; i += blockDim.x) {
        exp[i] = deterministic_exp(fmax(b.lenPair * rates[i / 20], minimum) * tree.model->eigen[i % 20]);
    }
    __syncthreads();
    // Double-buffer site terms so four producer warps load and score the next
    // tile while a dedicated warp carries the ordered rescaled product.
    double *terms0 = exp + 20 * cats, *terms1 = terms0 + block;
    auto evalPos = [&](int pos) -> double {
        const double *a = tree.get(b.a, pos, tree.sites), *c = tree.get(b.b, pos, tree.sites);
        const double *gap = tree.model->freq[20];
        return !a && !c ? 1.0 : dot20(exp + 20 * ratecat[pos], a ? a : gap, c ? c : gap);
    };
    const int tiles = (tree.sites + block - 1) / block;
    if (tiles > 0 && threadIdx.x < block && threadIdx.x < tree.sites) {
        terms0[threadIdx.x] = evalPos(threadIdx.x);
    }
    __syncthreads();
    double lk = 1.0, loglk = 0.0;
    for (int t = 0; t < tiles; ++t) {
        const int nextStart = (t + 1) * block;
        if (nextStart < tree.sites && threadIdx.x < block) {
            const int pos = nextStart + threadIdx.x;
            if (pos < tree.sites) ((t & 1) ? terms0 : terms1)[threadIdx.x] = evalPos(pos);
        }
        if (threadIdx.x == block) {
            const int start = t * block;
            const double *buf = (t & 1) ? terms1 : terms0;
            for (int p = 0; p < block && start + p < tree.sites; ++p) {
                lk *= buf[p];
                while (lk < Constants::LkUnderflow) {
                    lk *= Constants::LkUnderflowInv;
                    loglk -= Constants::LogLkUnderflow;
                }
                while (lk > Constants::LkUnderflowInv) {
                    lk *= Constants::LkUnderflow;
                    loglk += Constants::LogLkUnderflow;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == block) scores[blockIdx.x] = loglk + deterministic_log(lk);
}

template<bool Upload>
__global__ void copyProfiles(CudaTree tree, const int *nodes, double *buffer) {
    const size_t stride = size_t(tree.sites) * 20;
    const size_t i = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    double &profile = tree.profile(nodes[blockIdx.x], 0)[i];
    double &staged = buffer[blockIdx.x * stride + i];
    if (Upload) profile = staged;
    else staged = profile;
}

// CAT needs random access to every downward profile. A uniform-rate sweep
// invalidates those profiles and uses the same allocation for both its
// live vectors and its ordered factors. Sites are independent across tiles.
struct Layout {
    int resident, tile, batch, waveCapacity;
    size_t doubles;
    Layout(int n, int l, int cats, size_t limit) {
        size_t available, total;
        cudaCheck(cudaMemGetInfo(&available, &total));
        // The bank shares memory with the code array, transfer staging,
        // the ancestor cache and 16 transient profiles per quartet.
        // Budget a third of the remaining sixth for wave scratch.
        waveCapacity = int(std::max<size_t>(1, available / 18 / (16 * 20 * sizeof(double) * l)));
        const size_t perSite = size_t(n / 2) * 20 + n;
        const size_t budget = std::max(perSite, std::min(limit, available / 6 * 5) / sizeof(double));
        resident = std::min<size_t>(n, budget / (size_t(l) * 20));
        tile = std::min<size_t>(l, budget / perSite);
        // Reuse the downward bank for rate sweeps. Extra free memory need
        // not inflate the allocation once the complete tree fits.
        const size_t bank = std::max(size_t(resident) * l * 20, tile * perSite);
        batch = std::min<size_t>(cats, bank / (tile * perSite));
        doubles = std::max(size_t(resident) * l * 20, size_t(batch) * tile * perSite);
    }
};
}

struct CudaLikelihood::Storage {
    const int nodes, sites, chunkSize;
    const Layout layout;
    CudaStream stream;
    DeviceBuffer<unsigned char> codes;
    DeviceBuffer<CudaModel> model;
    DeviceBuffer<CudaBranch> branches;
    DeviceBuffer<double> vectors, scores, categories, output;
    MappedBuffer<double> overflow;
    DeviceBuffer<int64_t> assignments;
    DeviceBuffer<int> ids, representatives;
    DeviceBuffer<double> packed;
    PinnedBuffer<double> staging;
    PinnedBuffer<CudaBranch> ordered;
    CudaTree tree;
    double minimum;
    int sharedBytes;
    std::vector<int> ends;

    Storage(int n, int l, int cats, double minRelative, size_t limit)
        : nodes(n), sites(l),
          chunkSize(std::min(n, std::max(1, int((16ULL << 20) / (size_t(l) * 20 * sizeof(double)))))),
          layout(n, l, cats, limit),
          codes(size_t(n) * l), model(1), branches(n), vectors(layout.doubles),
          scores(n), categories(cats), output(size_t(l) * cats),
          overflow(0), assignments(l),
          ids(chunkSize), representatives(l), packed(size_t(chunkSize) * l * 20), staging(packed.size()), ordered(n),
          tree{n, l, codes.data(), vectors.data(), model.data(), overflow.data(), layout.resident},
          minimum(minRelative) {
        int device;
        cudaCheck(cudaGetDevice(&device));
        cudaCheck(cudaDeviceGetAttribute(&sharedBytes, cudaDevAttrMaxSharedMemoryPerBlock, device));
    }

    // Uniform-rate sweeps pack live nodes into the device bank. Only
    // random-access CAT operations need the full tree's mapped tail.
    CudaTree residentTree() {
        overflow.grow(size_t(nodes - layout.resident) * sites * 20, stream);
        tree.overflow = overflow.data();
        return tree;
    }

    // Stable counting sort by dependency level, retaining each node's
    // original postorder index for the final sequential likelihood fold.
    void prepare(const std::vector<CudaBranch> &postorder, const double *rates, int count, bool sweep) {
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
        if (sweep) {
            // An internal has just one consumer. Only a pair of leaves
            // needs a fresh slot, so floor(n/2) suffices even on a comb.
            auto &slot = depth;
            int next = nodes;
            for (size_t i = 0; i < postorder.size(); ++i) {
                auto &b = ordered.data()[i];
                if (b.a >= nodes) b.a = slot[b.a];
                if (b.b >= nodes) b.b = slot[b.b];
                if (b.third >= nodes) b.third = slot[b.third];
                b.node = slot[b.node] = b.a >= nodes ? b.a : b.b >= nodes ? b.b : next++;
            }
        }
        stream.upload(branches.data(), ordered.data(), postorder.size());
        stream.upload(categories.data(), rates, count);
    }
};

CudaLikelihood::CudaLikelihood(int n, int l, int cats, double minRelative, const CudaModel &model,
                               const std::vector<const char *> &codes, size_t profileBytes)
    : storage(new Storage(n, l, cats, minRelative, profileBytes)) {
    auto &s = *storage;
    std::vector<unsigned char> data(size_t(n) * l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(size_t(n) * l > 65536)
#endif
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < l; ++i)
            data[size_t(j) * l + i] = codes[j][i] == 127 ? 20 : codes[j][i];
    s.stream.upload(s.codes.data(), data.data(), data.size());
    s.stream.upload(s.model.data(), &model, 1);
    s.stream.wait();
}

CudaLikelihood::~CudaLikelihood() = default;
CudaTree CudaLikelihood::tree() { return storage->residentTree(); }
int CudaLikelihood::waveCapacity() const { return storage->layout.waveCapacity; }
bool CudaLikelihood::spilled() const { return storage->layout.resident < storage->nodes; }
int CudaLikelihood::chunk() const { return storage->chunkSize; }
double *CudaLikelihood::stage() { return storage->staging.data(); }

void CudaLikelihood::transfer(int first, int nodes, bool upload) {
    auto &s = *storage;
    if (first - s.nodes + nodes > s.layout.resident) {
        std::vector<int> ids(nodes);
        for (int i = 0; i < nodes; ++i) ids[i] = first + i;
        return transfer(ids.data(), nodes, upload);
    }
    const size_t stride = size_t(s.sites) * 20;
    double *d = s.vectors.data() + (first - s.nodes) * stride;
    if (upload) s.stream.upload(d, stage(), nodes * stride);
    else s.stream.download(stage(), d, nodes * stride);
    s.stream.wait();
}

void CudaLikelihood::transfer(const int *ids, int nodes, bool upload) {
    auto &s = *storage;
    const size_t stride = size_t(s.sites) * 20;
    // Initial imports visit nodes in order. Copy resident runs directly
    // and postpone mapping the tail until the first nonresident node.
    if (ids[0]+nodes<=s.nodes+s.layout.resident && ids[nodes-1]==ids[0]+nodes-1) {
        int i=1;
        while (i<nodes && ids[i]==ids[0]+i) ++i;
        if (i==nodes) return transfer(ids[0],nodes,upload);
    }
    s.stream.upload(s.ids.data(), ids, nodes);
    const size_t blocks = (stride + block - 1) / block;
    const dim3 grid(nodes, std::min<size_t>(65535, blocks), (blocks + 65534) / 65535);
    if (upload) {
        s.stream.upload(s.packed.data(), stage(), nodes * stride);
        copyProfiles<true><<<grid, block, 0, s.stream>>>(s.residentTree(), s.ids.data(), s.packed.data());
    } else {
        copyProfiles<false><<<grid, block, 0, s.stream>>>(s.residentTree(), s.ids.data(), s.packed.data());
        s.stream.download(stage(), s.packed.data(), nodes * stride);
    }
    s.stream.wait();
}

double CudaLikelihood::logLikelihood(const std::vector<CudaBranch> &postorder, const double *rates,
                                    int count, const int64_t *ratecat) {
    auto &s = *storage;
    s.residentTree();
    int rows = postorder.size();
    std::copy(postorder.begin(), postorder.end(), s.ordered.data());
    const auto &root = postorder.back();
    if (root.third >= 0)
        s.ordered.data()[rows++] = {0, root.node, root.third, -1, 0, 0, 0, root.lenThird, 0};
    s.stream.upload(s.branches.data(), s.ordered.data(), rows);
    s.stream.upload(s.categories.data(), rates, count);
    s.stream.upload(s.assignments.data(), ratecat, s.sites);
    // The final three-way pair alone needs a fresh posterior.
    if (root.third >= 0) {
        const size_t baseSh = ((40 * count + 3) / 4) * 4 * sizeof(double);
        const bool shareM = baseSh + sizeof(CudaModel) <= size_t(s.sharedBytes);
        level<false><<<dim3(1, 1, strips(s.sites)), block, baseSh + (shareM ? sizeof(CudaModel) : 0), s.stream>>>(
            s.tree, s.branches.data() + rows - 2, s.categories.data(), count, s.assignments.data(),
            s.minimum, nullptr, s.sites, shareM);
    }
    branchLogLk<<<rows, branchThreads, (20 * count + 2 * block) * sizeof(double), s.stream>>>(
        s.tree, s.branches.data(), s.categories.data(), count, s.assignments.data(), s.minimum, s.scores.data());
    std::vector<double> scores(rows);
    s.stream.download(scores.data(), s.scores.data(), rows);
    s.stream.wait();
    double total = 0.0;
    for (double score : scores) total += score;
    return total;
}

void CudaLikelihood::sweep(const std::vector<CudaBranch> &postorder, const double *rates,
                          int count, double *result, const std::vector<int> &positions) {
    auto &s = *storage;
    s.prepare(postorder, rates, count, true);
    const int sites=positions.empty() ? s.sites : int(positions.size());
    if (!positions.empty()) s.stream.upload(s.representatives.data(),positions.data(),sites);
    constexpr size_t sweepSh = 80 * sizeof(double) + sizeof(CudaModel);
    const bool shareSweepM = sweepSh <= size_t(s.sharedBytes);
    for (int p = 0; p < sites; p += s.layout.tile) {
        CudaTree tree = s.tree;
        tree.sites = std::min(sites - p, s.layout.tile);
        if (positions.empty()) tree.codes += p;
        double *rows = tree.vectors + size_t(s.layout.batch) * (s.nodes / 2) * tree.sites * 20;
        for (int first = 0; first < count; first += s.layout.batch) {
            const int size = std::min(count - first, s.layout.batch);
            int start = 0;
            for (int end : s.ends) {
                level<true><<<dim3(end - start, size, strips(tree.sites)), block,
                              shareSweepM ? sweepSh : 80 * sizeof(double), s.stream>>>(
                    tree, s.branches.data() + start, s.categories.data() + first, 1, nullptr,
                    s.minimum, rows, s.sites, shareSweepM,
                    positions.empty() ? nullptr : s.representatives.data()+p);
                start = end;
            }
            fold<<<dim3((tree.sites + block - 1) / block, size), block, 0, s.stream>>>(
                rows, s.nodes, tree.sites, postorder.size(), postorder.back().third >= 0,
                s.output.data() + size_t(first) * sites + p, sites);
        }
    }
    s.stream.download(result, s.output.data(), size_t(count) * sites);
    s.stream.wait();
}

bool CudaLikelihood::recompute(const std::vector<CudaBranch> &postorder, const double *rates,
                               int count, const int64_t *ratecat) {
    auto &s = *storage;
    const size_t rawSh = size_t(count) * 40 * sizeof(double);
    if (rawSh > size_t(s.sharedBytes)) return false;
    const size_t alignedSh = ((size_t(count) * 40 + 3) / 4) * 4 * sizeof(double);
    const bool shareM = alignedSh + sizeof(CudaModel) <= size_t(s.sharedBytes);
    const size_t shared = shareM ? alignedSh + sizeof(CudaModel) : rawSh;
    s.residentTree();
    s.prepare(postorder, rates, count, false);
    s.stream.upload(s.assignments.data(), ratecat, s.sites);
    int start = 0;
    for (int end : s.ends) {
        level<false><<<dim3(end - start, 1, strips(s.sites)), block, shared, s.stream>>>(
            s.tree, s.branches.data() + start, s.categories.data(), count, s.assignments.data(),
            s.minimum, nullptr, s.sites, shareM);
        start = end;
    }
    s.stream.wait();
    return true;
}
}
