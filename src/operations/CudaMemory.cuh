#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace veryfasttree {
inline void cudaCheck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T, bool Host = false>
class DeviceBuffer {
    T *ptr;
    size_t count;
public:
    explicit DeviceBuffer(size_t n) : count(n) {
        if (Host) cudaCheck(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault));
        else cudaCheck(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (Host) cudaFreeHost(ptr);
        else cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    T *data() const { return ptr; }
    size_t size() const { return count; }
    void grow(size_t n, cudaStream_t stream) {
        if (n <= count) return;
        DeviceBuffer<T> larger(n);
        cudaCheck(cudaMemcpyAsync(larger.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        cudaCheck(cudaStreamSynchronize(stream));
        std::swap(ptr, larger.ptr);
        std::swap(count, larger.count);
    }
};
template<class T> using PinnedBuffer = DeviceBuffer<T, true>;

struct CudaStream {
    cudaStream_t stream;
    CudaStream() { cudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~CudaStream() { cudaStreamDestroy(stream); }
    operator cudaStream_t() const { return stream; }
    void wait() const { cudaCheck(cudaStreamSynchronize(stream)); }
    template<class T>
    void upload(T *dst, const T *src, size_t n) const {
        cudaCheck(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    template<class T>
    void download(T *dst, const T *src, size_t n) const {
        cudaCheck(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
};
}
