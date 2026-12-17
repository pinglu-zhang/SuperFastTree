#pragma once

#include <cuda_runtime.h>
#include <algorithm>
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

// Only the tail of an oversized profile array lives in mapped RAM. Grow
// between waves, once pending writes to the old mapping have completed.
template<class T>
class MappedBuffer {
    T *host = nullptr, *device = nullptr;
    size_t count = 0;
public:
    explicit MappedBuffer(size_t n) : count(n) {
        if (!n) return;
        cudaCheck(cudaHostAlloc(&host, n * sizeof(T), cudaHostAllocMapped));
        cudaCheck(cudaHostGetDevicePointer(&device, host, 0));
    }
    ~MappedBuffer() { if (host) cudaFreeHost(host); }
    MappedBuffer(const MappedBuffer &) = delete;
    MappedBuffer &operator=(const MappedBuffer &) = delete;
    T *data() const { return device; }
    T *hostData() const { return host; }
    void grow(size_t n, cudaStream_t stream) {
        if (n <= count) return;
        MappedBuffer<T> larger(n);
        if (count) {
            cudaCheck(cudaStreamSynchronize(stream));
            std::copy_n(host, count, larger.host);
        }
        std::swap(host, larger.host);
        std::swap(device, larger.device);
        std::swap(count, larger.count);
    }
};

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
