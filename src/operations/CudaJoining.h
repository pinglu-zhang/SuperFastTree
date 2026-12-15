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
    // Read the code and weight from the same sector for constant sites.
    struct alignas(16) CudaSite {
        double weight;
        int code;
        double freq[20];
    };
    // Leaves occupy [0, leaves). Internal nodes are mapped to recyclable slots.
    class CudaJoining {
        struct Storage;
        std::unique_ptr<Storage> storage;
    public:
        CudaJoining(int leaves, int sites, int m, const CudaDistanceMatrix &matrix,
                    const std::vector<const char *> &codes);
        ~CudaJoining();
        void join(int node, int a, int b, double lambda, int active, bool reset);
        const CudaSite *resetProfile();
        enum { seedBatch = 16 };
        const CudaDistance *seeds(const int *nodes, int count);
        // The pinned ID and answer buffers belong to one outstanding query.
        void submit(const int *left, int rows, const int *right, int cols, bool leaves = false);
        void submitCandidates(int node, int expired);
        const CudaDistance *collect();
        const CudaDistance *pairs(const int *left, int rows, const int *right, int cols, bool leaves = false);
        std::vector<int> rows, cols, colIndex;
        int outCount = -1; // prefix length of a queued candidate row, -1 if scored on host
    };
}
