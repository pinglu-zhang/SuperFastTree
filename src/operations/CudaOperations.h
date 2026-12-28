#pragma once

#include <string>
#include <boost/align/aligned_allocator.hpp>
#if defined(__AVX512F__)
#include "AVX512Operations.h"
#elif defined(__AVX__)
#include "AVX256Operations.h"
#else
#include "BasicOperations.h"
#endif

namespace veryfasttree {
    // Short, dependent operations stay in the host's SIMD registers.
    template<class T>
    class CudaOperations : public
#if defined(__AVX512F__)
        AVX512Operations<T>
#elif defined(__AVX__)
        AVX256Operations<T>
#else
        BasicOperations<T>
#endif
    {
    public:
        static constexpr int ALIGNMENT = 64;
        using Allocator = boost::alignment::aligned_allocator<T, ALIGNMENT>;
    };

    bool cudaAvailable();
    bool cudaSelectDevice(int device, std::string &error);
    bool cudaProbeDevice(int device, std::string &error, std::string *deviceName = nullptr);
}
