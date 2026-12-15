#include "../src/operations/CudaMemory.cuh"
#include "../src/operations/CudaPosterior.h"
#include "../src/operations/DeterministicMath.h"
#include "../src/operations/ProfileReductions.h"
#include <cstdlib>
#include <iostream>
#include <random>

using namespace veryfasttree;

namespace {
// Padded host rows keep each vector aligned for the widest SIMD backend.
struct Sample {
    double a[24], b[24];
    double lenA, lenB, expArg, logArg, weightA, weightB, pad[2];
};
struct Result {
    double exponential, logarithm, distance, likelihood, posterior[20];
};
struct alignas(64) HostRows {
    double freq[20][24], inverse[20][24], eigen[24];
};

constexpr int sites = 64;
constexpr int batch = 16000;
constexpr int count = 1000000;

__global__ void evaluate(const CudaModel *model, const Sample *input, Result *result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Sample &s = input[i];
    Result &r = result[i];
    r.exponential = deterministic_exp(s.expArg);
    r.logarithm = deterministic_log(s.logArg);
    double ea[20], eb[20], eab[20];
    #pragma unroll
    for (int j = 0; j < 20; ++j) {
        const double x = model->eigen[j];
        ea[j] = deterministic_exp(s.lenA * x);
        eb[j] = deterministic_exp(s.lenB * x);
        eab[j] = deterministic_exp((s.lenA + s.lenB) * x);
    }
    posterior20(*model, s.a, s.b, ea, eb, r.posterior);
    __shared__ double top[sites], weights[sites], products[sites];
    weights[threadIdx.x] = s.weightA * s.weightB;
    top[threadIdx.x] = weights[threadIdx.x] * dot20(s.a, s.b, model->eigen);
    products[threadIdx.x] = dot20(eab, s.a, s.b);
    __syncthreads();
    if (!threadIdx.x) {
        double sum = 0, denom = 0, lk = 1, loglk = 0;
        for (int j = 0; j < sites; ++j) {
            sum += top[j];
            denom += weights[j];
            lk *= products[j];
            while (lk < Constants::LkUnderflow) {
                lk *= Constants::LkUnderflowInv;
                loglk -= Constants::LogLkUnderflow;
            }
            while (lk > Constants::LkUnderflowInv) {
                lk *= Constants::LkUnderflow;
                loglk += Constants::LogLkUnderflow;
            }
            result[i + j].distance = sum / denom;
            result[i + j].likelihood = loglk + deterministic_log(lk);
        }
    }
}

void compare(const char *name, int alignment, int sample, double cpu, double gpu) {
    if (math_detail::bits(cpu) == math_detail::bits(gpu)) return;
    std::cerr << name << " mismatch at sample " << sample << ", alignment " << alignment
              << ", cpu=0x" << std::hex << math_detail::bits(cpu)
              << ", gpu=0x" << math_detail::bits(gpu) << '\n';
    std::exit(1);
}

template<int Alignment>
void verify(const CudaModel &m, HostRows &rows, Sample *input, const Result *result, int start, int n) {
    detail::ProfileReductions<double, Alignment> op;
    double sum = 0, denom = 0, lk = 1, loglk = 0;
    for (int i = 0; i < n; ++i) {
        Sample &s = input[i];
        const Result &r = result[i];
        compare("exp", Alignment, start + i, deterministic_exp(s.expArg), r.exponential);
        compare("log", Alignment, start + i, deterministic_log(s.logArg), r.logarithm);
        if (i % sites == 0) {
            sum = denom = loglk = 0;
            lk = 1;
        }
        const double weight = s.weightA * s.weightB;
        sum += weight * op.vector_multiply3_sum(s.a, s.b, rows.eigen, 20);
        denom += weight;
        compare("profileDist", Alignment, start + i, sum / denom, r.distance);

        alignas(64) double a[20], b[20], eab[20], post[20];
        for (int j = 0; j < 20; ++j) {
            a[j] = s.a[j] * deterministic_exp(s.lenA * m.eigen[j]);
            b[j] = s.b[j] * deterministic_exp(s.lenB * m.eigen[j]);
            eab[j] = deterministic_exp((s.lenA + s.lenB) * m.eigen[j]);
        }
        lk *= op.vector_multiply3_sum(eab, s.a, s.b, 20);
        while (lk < Constants::LkUnderflow) {
            lk *= Constants::LkUnderflowInv;
            loglk -= Constants::LogLkUnderflow;
        }
        while (lk > Constants::LkUnderflowInv) {
            lk *= Constants::LkUnderflow;
            loglk += Constants::LogLkUnderflow;
        }
        compare("pairLogLk", Alignment, start + i, loglk + deterministic_log(lk), r.likelihood);
        for (int j = 0; j < 20; ++j) {
            const double v = op.vector_dot_product_rot(a, b, rows.freq[j], 20) * m.statinv[j];
            post[j] = v >= 0 ? v : 0;
        }
        const double scale = 1.0 / op.vector_sum(post, 20);
        for (double &v : post) v *= scale;
        int ch = -1;
        double w = 0;
        if (!m.exact) {
            for (int j = 0; j < 20; ++j)
                if (post[j] >= Constants::approxMLminf) { ch = j; break; }
            if (ch >= 0) {
                w = (post[ch] - m.nearP[ch][ch]) / (1.0 - m.nearP[ch][ch]);
                for (int j = 0; j < 20; ++j)
                    if (j != ch && (1.0 - w) * m.nearP[ch][j] < post[j] * Constants::approxMLminratio) {
                        ch = -1;
                        break;
                    }
            }
        }
        for (int j = 0; j < 20; ++j) {
            const double x = ch < 0 ? op.vector_multiply_sum(post, rows.inverse[j], 20)
                                    : w * m.statinv[ch] * m.freq[ch][j] + (1 - w) * m.nearFreq[ch][j];
            compare("posteriorProfile", Alignment, start + i, x, r.posterior[j]);
        }
    }
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    CudaStream stream;
    DeviceBuffer<CudaModel> model(1);
    DeviceBuffer<Sample> inputs(batch);
    DeviceBuffer<Result> outputs(batch);
    PinnedBuffer<Sample> samples(batch);
    PinnedBuffer<Result> results(batch);
    std::mt19937_64 rng(20261215);
    std::uniform_real_distribution<double> unit(0.0, 1.0), full(-746.0, 710.0);
    std::uniform_int_distribution<uint64_t> bits(1, 0x7fefffffffffffffULL);
    CudaModel m = {};
    HostRows rows;
    for (int j = 0; j < 20; ++j) {
        m.statinv[j] = 20.0;
        rows.eigen[j] = m.eigen[j] = -unit(rng);
        for (int k = 0; k < 20; ++k) {
            rows.freq[j][k] = m.freq[j][k] = j == k ? 1.0 : (unit(rng) - 0.5) * 1e-5;
            rows.inverse[j][k] = m.inverse[j][k] = unit(rng) - 0.5;
            m.nearP[j][k] = j == k ? 0.8 : 0.2 / 19;
            m.nearFreq[j][k] = unit(rng);
        }
    }
    for (int start = 0; start < count; start += batch) {
        const int n = count - start < batch ? count - start : batch;
        m.exact = (start / batch) % 2;
        stream.upload(model.data(), &m, 1);
        for (int i = 0; i < n; ++i) {
            auto &s = samples.data()[i];
            s.expArg = full(rng);
            s.logArg = math_detail::value(bits(rng));
            s.weightA = unit(rng);
            s.weightB = unit(rng);
            s.lenA = unit(rng);
            s.lenB = unit(rng);
            for (int j = 0; j < 20; ++j) {
                s.a[j] = unit(rng);
                s.b[j] = unit(rng);
            }
            // Exercise both underflow correction and near-constant posteriors.
            if (i % 7 == 0) {
                s.lenA = s.lenB = 0.0001;
                for (int j = 0; j < 20; ++j) s.a[j] = s.b[j] = (i % 20 == j) ? 1e-3 : 1e-6;
            }
        }
        stream.upload(inputs.data(), samples.data(), n);
        evaluate<<<n / sites, sites, 0, stream>>>(model.data(), inputs.data(), outputs.data());
        stream.download(results.data(), outputs.data(), n);
        stream.wait();
        verify<8>(m, rows, samples.data(), results.data(), start, n);
#ifdef __AVX2__
        verify<32>(m, rows, samples.data(), results.data(), start, n);
#endif
#ifdef __AVX512F__
        verify<64>(m, rows, samples.data(), results.data(), start, n);
#endif
    }
    std::cout << count << " bit-identical exp, log, profileDist, posteriorProfile and pairLogLk checks: CUDA NONE"
#ifdef __AVX2__
              << " AVX2"
#endif
#ifdef __AVX512F__
              << " AVX512"
#endif
              << '\n';
}
