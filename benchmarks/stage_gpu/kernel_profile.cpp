// Build as a separate CUPTI activity collector. Loaded only for profiling.
#include <cupti.h>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace {
struct Summary {
    unsigned long long calls = 0, ns = 0;
};
struct Trace {
    std::map<std::string, Summary> kernels;
    std::mutex mutex;
    size_t dropped = 0;
};
Trace *trace;

void CUPTIAPI request(uint8_t **buffer, size_t *bytes, size_t *maxRecords) {
    *bytes = 1024 * 1024;
    *buffer = static_cast<uint8_t *>(std::malloc(*bytes));
    *maxRecords = 0;
}

void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t *buffer, size_t, size_t used) {
    CUpti_Activity *record = nullptr;
    std::lock_guard<std::mutex> lock(trace->mutex);
    while (cuptiActivityGetNextRecord(buffer, used, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto *k = reinterpret_cast<const CUpti_ActivityKernel9 *>(record);
        auto &entry = trace->kernels[k->name];
        ++entry.calls;
        entry.ns += k->end - k->start;
    }
    size_t dropped = 0;
    cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped);
    trace->dropped += dropped;
    std::free(buffer);
}

void finish() {
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    std::fprintf(stderr, "CUPTI dropped %zu\n", trace->dropped);
    for (const auto &pair : trace->kernels) {
        char *name = abi::__cxa_demangle(pair.first.c_str(), nullptr, nullptr, nullptr);
        std::fprintf(stderr, "CUPTI kernel %llu %llu %s\n", pair.second.calls, pair.second.ns,
                     name ? name : pair.first.c_str());
        std::free(name);
    }
}
}

extern "C" int InitializeInjection() {
    trace = new Trace;
    if (cuptiActivityRegisterCallbacks(request, collect) != CUPTI_SUCCESS ||
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) return 0;
    std::atexit(finish);
    return 1;
}
