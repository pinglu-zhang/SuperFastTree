#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace veryfasttree {
    struct CudaDistance {
        double top, weight;
    };
    struct alignas(32) CudaDistanceMatrix {
        double distance[20][20], freq[20][20], eigen[20], total[20];
    };
    struct CudaSite {
        double weight;
        double freq[20];
        int code;
    };
    // Leaves occupy [0, leaves). Internal nodes are mapped to recyclable slots.
    class CudaJoining {
        struct Storage;
        std::unique_ptr<Storage> storage;
    public:
        CudaJoining(int leaves, int sites, int m, const CudaDistanceMatrix &matrix,
                    const std::vector<const char *> &codes);
        ~CudaJoining();
        CudaSite *staging();
        void join(int node, int a, int b, int active, bool reset);
        const CudaDistance *seed(int node);
        const CudaDistance *pairs(const int *left, int rows, const int *right, int cols, bool leaves = false);
        std::vector<int> rows, cols;
    };
}
