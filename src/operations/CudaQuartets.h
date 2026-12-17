#pragma once

#include "CudaLikelihood.h"
#include <cstdint>
#include <memory>

namespace veryfasttree {

struct CudaQuartet {
    // Nonnegative IDs index CudaTree. An ID of -(slot + 1) identifies
    // a reusable up-profile outside the downward tree.
    int node[4];
    double length[5], loglk[3];
    int choice;
    bool star;
    double votes[3]; // bounded gap scores in AB, AC, AD order for NNI
};

class CudaSupport;

class CudaQuartets {
    struct Storage;
    std::unique_ptr<Storage> buffers;
public:
    // Each rate category stages two 20-state transition vectors (40 doubles) in
    // shared memory within the 48 KiB (6144-double) static CUDA block budget.
    static constexpr size_t maxRateCategories = 6144 / 40;
    CudaQuartets(CudaTree tree, int rates, const double *rate, const int64_t *ratecat,
                 int accuracy, int capacity, int upCapacity, size_t upBytes = size_t(-1));
    ~CudaQuartets();
    void reserveUp(int slots);
    void setRates(int n, const double *rates, const int64_t *ratecat);
    CudaQuartet *jobs();
    // Enqueue the posterior of node[2], node[3] into node[0]. Subsequent
    // operations here are ordered. Wait before using the tree elsewhere.
    void prepareUp(int count);
    // As prepareUp, also return log P(node[2],node[3]) in loglk[0].
    void scoreCherries(int count);
    void wait();
    // Two iterations on node[0..2]. Rebuild node[3] from the two children
    // if node[3] is an internal tree node, or leave it unchanged if negative.
    void optimizeLengths(int count);
    void optimizeNNI(int count);
    const int *testSplits(int count, CudaSupport &support);
};

}
