#ifndef VERYFASTTREE_CUDA_SUPPORT_H
#define VERYFASTTREE_CUDA_SUPPORT_H

#include <cstdint>
#include <memory>

namespace veryfasttree {

    // Rows hold three quartet log likelihoods followed by their three vectors
    // of site likelihoods. The host writes directly into pinned batch storage.
    class CudaSupport {
        struct Storage;
        std::unique_ptr<Storage> buffers;
        friend class CudaQuartets;
        const int *evaluateDevice(int size);

    public:
        CudaSupport(const double *counts, int64_t positions, int bootstraps, int capacity);
        ~CudaSupport();
        double *rows();
        const int *evaluate(int size);
    };

}

#endif
