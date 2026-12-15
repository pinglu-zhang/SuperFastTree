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
#ifdef __CUDACC__
    __device__ const double *get(int node, int pos) const {
        if (node < leaves) {
            const int c = codes[size_t(node) * sites + pos];
            return c == 20 ? nullptr : model->freq[c];
        }
        const double *p = vectors + (size_t(node - leaves) * sites + pos) * 20;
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
                   const std::vector<const char *> &codes);
    ~CudaLikelihood();
    CudaTree tree();
    int chunk() const;
    double *stage();
    void transfer(int first, int nodes, bool upload);
    void transfer(const int *ids, int nodes, bool upload);
    double logLikelihood(const std::vector<CudaBranch> &postorder, const double *rates, int count,
                         const int64_t *ratecat);
    void sweep(const std::vector<CudaBranch> &postorder, const double *rates, int count, double *result);
    bool recompute(const std::vector<CudaBranch> &postorder, const double *rates, int count,
                   const int64_t *ratecat);
};
}
