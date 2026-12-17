#pragma once

#include "CudaJoining.h"
#include "CudaQuartets.h"

namespace veryfasttree {
class CudaMinimum {
    struct Storage;
    std::unique_ptr<Storage> storage;
public:
    static bool fits(int leaves, int sites);
    static bool fitsWalk(int leaves, int sites, int scratch);
    CudaMinimum(int leaves, int sites, const CudaDistanceMatrix &matrix,
                const std::vector<const char *> &codes, int capacity, int upCapacity = 0);
    ~CudaMinimum();
    int chunk() const;
    CudaSite *stage();
    void transfer(int first, int count, bool upload);
    CudaQuartet *jobs();
    void prepareUp(int count);
    void reserveUp(int slots);
    const CudaDistance *distances(int count);
    // A serial SPR trial fans out across sites. Only terms for cache
    // misses cross to the host for the ordered sums.
    void averagePair(int dest, int a, int b);
    void publish(int dest, int source);
    const CudaDistance *pairTerms(int count);
};
}
