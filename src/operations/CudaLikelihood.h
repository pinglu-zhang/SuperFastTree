#pragma once

#include "CudaPosterior.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace veryfasttree {
struct CudaTree {
    int leaves, sites;
    const unsigned char *codes;
    double *vectors;
    const CudaModel *model;
    double *overflow;
    int resident;
#ifdef __CUDACC__
    __device__ double *profile(int node, int pos) const {
        const int index = node - leaves;
        if (overflow && index >= resident)
            return overflow + (size_t(index - resident) * sites + pos) * 20;
        return vectors + (size_t(index) * sites + pos) * 20;
    }
    __device__ const double *get(int node, int pos, int codeStride, const int *positions=nullptr) const {
        if (node < leaves) {
            const int c = codes[size_t(node) * codeStride + (positions ? positions[pos] : pos)];
            return c == 20 ? nullptr : model->freq[c];
        }
        const double *p = profile(node, pos);
        return p[0] == p[0] ? p : nullptr;
    }
#endif
};

struct CudaBranch {
    int node, a, b, third, order;
    double lenA, lenB, lenPair, lenThird;
};

class CudaLikelihood {
    struct Storage;
    std::unique_ptr<Storage> storage;
public:
    CudaLikelihood(int n, int l, int cats, double minRelative, const CudaModel &model,
                   const std::vector<const char *> &codes, size_t profileBytes = size_t(-1));
    ~CudaLikelihood();
    CudaTree tree();
    int waveCapacity() const;
    bool spilled() const;
    int chunk() const;
    double *stage();
    void transfer(int first, int nodes, bool upload);
    void transfer(const int *ids, int nodes, bool upload);
    double logLikelihood(const std::vector<CudaBranch> &postorder, const double *rates, int count,
                         const int64_t *ratecat);
    void sweep(const std::vector<CudaBranch> &postorder, const double *rates, int count, double *result,
               const std::vector<int> &positions = {});
    bool recompute(const std::vector<CudaBranch> &postorder, const double *rates, int count,
                   const int64_t *ratecat);
};
}
