#pragma once

#include "CudaJoining.h"
#include "CudaQuartets.h"

namespace veryfasttree {
class CudaMinimum {
    struct Storage;
    std::unique_ptr<Storage> storage;
public:
    static bool fits(int leaves, int sites);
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
};
}
