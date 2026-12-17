#include <limits>
#include <omp.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include "operations/CudaGamma.h"
#include "operations/DeterministicMath.h"
#include <boost/align/aligned_allocator.hpp>
#include "GammaTree.h"
#include "Knuth.h"
#include "Constants.h"
#include <algorithm>
#include <array>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <memory>
#include <string>
#include <numeric>
#include <queue>
#include <ostream>
#include <unordered_map>

namespace veryfasttree {
namespace {
// Regularized lower incomplete gamma. In the range needed for quartiles
// (shape <= 100), the positive power series converges without cancellation.
double lowerGamma(double a, double x) {
    if (x == 0) return 0;
    double term = 1, sum = 1;
    for (int k = 1; term > sum * 2e-16; ++k) {
        term *= x / (a + k);
        sum += term;
    }
    return sum * std::exp(a * std::log(x) - x - std::lgamma(a + 1));
}

// Asymptotic complexity budgets that schedule G4 search stages purely from
// problem dimensions (tips, unique site patterns, alphabet size S), independent
// of hardware backend, thread count, or available memory.
constexpr double kExhaustiveWalkWorkBudget = 4e9;   // O(N^3 * S^2) exhaustive SPR walk budget
constexpr double kBioNJStartWorkBudget     = 4e8;   // O(N^2 * S^2) pairwise ML-distance BioNJ budget
constexpr double kPerturbationWorkBudget   = 4e7;   // O(N * U * S^2) perturbation restart budget
constexpr int    kMinPilotPatterns         = 4096;
constexpr int    kPilotPatternBudget       = 131072;
constexpr int    kFiveBranchPatternBudget  = 196608;
constexpr int    kPolishPatternBudget      = 65536;
constexpr int    kScreenPatternBudget      = 8192;
constexpr double kMinLogLkGain             = 0.001;

// The cubic joining budget also bounds exhaustive two-sided SPR walks.
// This only schedules the walk. Every tree is fitted and scored with G4.
bool exhaustiveWalks(int tips, int states) {
    return tips<=int(std::cbrt(kExhaustiveWalkWorkBudget/(states*states)));
}
}

void gammaMeans(double a, double rates[4]) {
    double prev = 0;
    for (int i = 1; i < 4; ++i) {
        // Bisection in log x retains relative accuracy for small shape.
        double lo = -2 / a - 2, hi = std::log(a + 2 * std::sqrt(a) + 1);
        for (int it = 0; it < 56; ++it) {
            double mid = (lo + hi) / 2;
            if (lowerGamma(a, std::exp(mid)) < i * 0.25) lo = mid;
            else hi = mid;
        }
        const double moment = lowerGamma(a + 1, std::exp((lo + hi) / 2));
        rates[i - 1] = 4 * (moment - prev);
        prev = moment;
    }
    rates[3] = 4 * (1 - prev);
}

SitePatterns::SitePatterns(const std::vector<const char *> &leaves, int sites) : id(sites) {
    // Hash in row order. Scanning one column at a time misses the cache
    // on tall alignments. A hash match is never sufficient for equality.
    std::vector<uint64_t> hash(sites);
    for (auto *row : leaves) {
        #pragma omp simd
        for (int p=0; p<sites; ++p)
            hash[p]=(hash[p]^static_cast<unsigned char>(row[p]))*UINT64_C(1099511628211);
    }
    std::vector<int> head(sites,-1), link;
    for (int p=0; p<sites; ++p) {
        int &bucket=head[hash[p]%sites];
        int k=bucket;
        for (; k>=0; k=link[k]) {
            const int q=first[k];
            if (hash[q]==hash[p] && std::all_of(leaves.begin(),leaves.end(),
                    [&](const char *row){return row[p]==row[q];})) break;
        }
        if (k<0) {
            k=int(first.size());
            first.push_back(p);
            link.push_back(bucket);
            bucket=k;
            weight.push_back(0);
        }
        id[p]=k;
        ++weight[k];
    }
}

namespace {
using Vec = std::vector<double>;
using namespace g4;
constexpr double minLength = Constants::MLMinBranchLengthDouble;
constexpr int cutPartitions = 3;

struct Patterns : SitePatterns {
    std::vector<std::vector<unsigned char>> code;
    explicit Patterns(const GammaTree &t)
        : SitePatterns(t.columns ? *t.columns : SitePatterns(t.leaves,t.sites)), code(t.leaves.size()) {
        #pragma omp parallel for schedule(static)
        for (int i=0; i<int(code.size()); ++i) {
            auto &row=code[i];
            row.resize((weight.size()+lanes-1)/lanes*lanes,127);
            for (size_t j=0; j<first.size(); ++j) row[j]=t.leaves[i][first[j]];
        }
    }
};

// Half-edges 3*v, 3*v+1, 3*v+2 meet at internal vertex v. A tip uses
// only 3*v. An incoming message is indexed at the receiving end of an edge.
inline int next(int i) { return i % 3 == 2 ? i - 2 : i + 1; }
inline int prev(int i) { return i % 3 == 0 ? i + 2 : i - 1; }

struct Tree {
    int tips, root;
    std::vector<int> mate, order;
    Vec length;
    void link(int x, int y, double t) {
        mate[x] = y;
        mate[y] = x;
        length[x] = length[y] = t;
    }
    explicit Tree(const GammaTree &in) : tips(in.leaves.size()), root(in.root),
            mate(3 * (in.edges.size()+1), -1), length(mate.size()) {
        std::vector<int> degree(in.edges.size()+1);
        for (const auto &e : in.edges) {
            link(3*e.node + degree[e.node]++, 3*e.parent + degree[e.parent]++,
                 std::min(5.0, std::max(minLength, e.length)));
        }
        orient();
    }
    void orient() {
        order.clear();
        for (int j = 0; j < 3; ++j) order.push_back(mate[root*3+j]);
        for (size_t k = 0; k < order.size(); ++k) {
            int i = order[k];
            if (i/3 >= tips) {
                order.push_back(mate[next(i)]);
                order.push_back(mate[prev(i)]);
            }
        }
    }
};

double dot(const Vec &a, const Vec &b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

// Minimize minus mean log likelihood. Square-root lengths give a finite
// boundary and stabilize the information matrix near short branches.
template<class Objective>
double minimize(Vec &x, int iterations, double tolerance, size_t branches, Objective eval,
                const Vec &diagonal={}) {
    struct Pair { Vec s, y; double rho, alpha; };
    std::vector<Pair> history;
    Vec g(x.size()), trial(x), grad(g);
    double f = eval(x, g);
    for (int it = 0; it < iterations; ++it) {
        Vec p(g);
        for (auto i = history.rbegin(); i != history.rend(); ++i) {
            i->alpha = i->rho * dot(i->s, p);
            for (size_t k = 0; k < x.size(); ++k) p[k] -= i->alpha * i->y[k];
        }
        double scale = 0.25;
        if (!history.empty()) {
            const Pair &b = history.back();
            double norm=0.;
            for (size_t k=0; k<x.size(); ++k)
                norm+=b.y[k]*b.y[k]*(diagonal.empty() ? 1. : diagonal[k]);
            scale=dot(b.s,b.y)/norm;
        }
        for (size_t k=0; k<x.size(); ++k)
            p[k]*=scale*(diagonal.empty() ? 1. : diagonal[k]);
        for (const auto &i : history) {
            double b = i.alpha - i.rho * dot(i.y, p);
            for (size_t k = 0; k < x.size(); ++k) p[k] += b * i.s[k];
        }
        // The first coordinates are sqrt(length). A joint fit also
        // includes log(shape) as the last coordinate.
        auto project = [&](const Vec &direction) {
            for (size_t k = 0; k < x.size(); ++k) {
                const bool shape = k == branches;
                const double lo = shape ? std::log(0.02) : std::sqrt(minLength);
                const double hi = shape ? std::log(100.0) : std::sqrt(10.0);
                p[k] = std::max(lo, std::min(hi, x[k] - direction[k])) - x[k];
            }
        };
        project(p);
        if (dot(g,p) >= 0) {
            history.clear();
            project(g);
        }
        const double slope = dot(g, p);
        if (slope >= 0) break;
        double step = 1, ft;
        for (;;) {
            for (size_t k = 0; k < x.size(); ++k) trial[k] = x[k] + step * p[k];
            ft = eval(trial, grad);
            if (ft <= f + 1e-4 * step * slope) break;
            step /= 2;
            if (step < 1e-7) return f;
        }
        Pair b{trial, grad, 0, 0};
        for (size_t k = 0; k < x.size(); ++k) {
            b.s[k] -= x[k];
            b.y[k] -= g[k];
        }
        double sy = dot(b.s, b.y);
        if (sy > 1e-16) {
            b.rho = 1 / sy;
            if (history.size() == 8) history.erase(history.begin());
            history.push_back(std::move(b));
        }
        x.swap(trial);
        g.swap(grad);
        if (f - ft < tolerance) return ft;
        f = ft;
    }
    return f;
}

// Stream two adjacent eight-pattern tiles through the same coefficient
// loads. Their reductions remain separate, including for strided samples.
constexpr int widthCPU=2*lanes;

// A matrix row always accumulates states in ascending order. Block the
// output rows so one vector load feeds independent multiply/add chains.
template<int S>
inline void transformMax(const double (&a)[S][S], const double (&x)[S][widthCPU],
                         double (&out)[S][widthCPU], double *hiOut) {
#if defined(__AVX512F__)
    constexpr int step = (S == 20) ? 10 : 4;
    __m512d max0 = _mm512_setzero_pd(), max1 = _mm512_setzero_pd();
    for (int i = 0; i < S; i += step) {
        __m512d lo[step] = {}, hi[step] = {};
        for (int k = 0; k < S; ++k) {
            const __m512d x0 = _mm512_load_pd(x[k]), x1 = _mm512_load_pd(x[k] + 8);
            for (int r = 0; r < step; ++r) {
                const __m512d v = _mm512_set1_pd(a[i + r][k]);
                lo[r] = _mm512_add_pd(lo[r], _mm512_mul_pd(v, x0));
                hi[r] = _mm512_add_pd(hi[r], _mm512_mul_pd(v, x1));
            }
        }
        for (int r = 0; r < step; ++r) {
            _mm512_store_pd(out[i + r], lo[r]);
            _mm512_store_pd(out[i + r] + 8, hi[r]);
            if (hiOut) {
                max0 = _mm512_max_pd(lo[r], max0);
                max1 = _mm512_max_pd(hi[r], max1);
            }
        }
    }
    if (hiOut) {
        _mm512_store_pd(hiOut, max0);
        _mm512_store_pd(hiOut + 8, max1);
    }
#elif defined(__AVX2__)
    for (int h = 0; h < widthCPU; h += 8) {
        __m256d max0 = _mm256_setzero_pd(), max1 = _mm256_setzero_pd();
        for (int i = 0; i < S; i += 4) {
            __m256d lo[4] = {}, hi[4] = {};
            for (int k = 0; k < S; ++k) {
                const __m256d x0 = _mm256_load_pd(x[k] + h), x1 = _mm256_load_pd(x[k] + h + 4);
                for (int r = 0; r < 4; ++r) {
                    const __m256d v = _mm256_set1_pd(a[i + r][k]);
                    lo[r] = _mm256_add_pd(lo[r], _mm256_mul_pd(v, x0));
                    hi[r] = _mm256_add_pd(hi[r], _mm256_mul_pd(v, x1));
                }
            }
            for (int r = 0; r < 4; ++r) {
                _mm256_store_pd(out[i + r] + h, lo[r]);
                _mm256_store_pd(out[i + r] + h + 4, hi[r]);
                if (hiOut) {
                    max0 = _mm256_max_pd(lo[r], max0);
                    max1 = _mm256_max_pd(hi[r], max1);
                }
            }
        }
        if (hiOut) {
            _mm256_store_pd(hiOut + h, max0);
            _mm256_store_pd(hiOut + h + 4, max1);
        }
    }
#else
    if (hiOut) std::fill_n(hiOut, widthCPU, 0.0);
    for (int i = 0; i < S; ++i) {
        alignas(64) double y[widthCPU] = {};
        for (int k = 0; k < S; ++k) {
            #pragma omp simd
            for (int j = 0; j < widthCPU; ++j) y[j] += a[i][k] * x[k][j];
        }
        std::copy_n(y, widthCPU, out[i]);
        if (hiOut) {
            for (int j = 0; j < widthCPU; ++j) hiOut[j] = std::max(hiOut[j], y[j]);
        }
    }
#endif
}

template<int S>
inline void transform(const double (&a)[S][S], const double (&x)[S][widthCPU],
                      double (&out)[S][widthCPU]) {
    transformMax(a, x, out, nullptr);
}

// A missing observation contributes one at a tip and zero to its derivative.
template<int S>
inline void columnsGeneric(const unsigned char *code, const double (&p)[S][S],
                           double missing, double (&out)[S][widthCPU]) {
#if defined(__AVX2__)
    for (int h = 0; h < widthCPU; h += 4) {
        uint32_t four;
        std::memcpy(&four, code + h, sizeof(four));
        const __m128i index = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(four));
        const auto mask = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpgt_epi32(_mm_set1_epi32(S), index)));
        for (int i = 0; i < S; ++i)
            _mm256_store_pd(out[i] + h, _mm256_mask_i32gather_pd(_mm256_set1_pd(missing), p[i], index, mask, 8));
    }
#else
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < widthCPU; ++j) out[i][j] = code[j] < S ? p[i][code[j]] : missing;
#endif
}

inline void columns(const unsigned char *code, const double (&p)[20][20],
                    double missing, double (&out)[20][widthCPU]) {
#ifdef __AVX512F__
    const __m512d vmiss = _mm512_set1_pd(missing);
    const __m512i idx0 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(code)));
    const __m512i idx1 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(code + 8)));
    const __m512i c16 = _mm512_set1_epi64(16), c20 = _mm512_set1_epi64(20);
    const __mmask8 m01_0 = _mm512_cmplt_epu64_mask(idx0, c16);
    const __mmask8 m01_1 = _mm512_cmplt_epu64_mask(idx1, c16);
    const __mmask8 m2_0 = static_cast<__mmask8>(~m01_0 & _mm512_cmplt_epu64_mask(idx0, c20));
    const __mmask8 m2_1 = static_cast<__mmask8>(~m01_1 & _mm512_cmplt_epu64_mask(idx1, c20));
    for (int i = 0; i < 20; ++i) {
        const __m512d r0 = _mm512_loadu_pd(p[i]);
        const __m512d r1 = _mm512_loadu_pd(p[i] + 8);
        const __m512d r2 = _mm512_castpd256_pd512(_mm256_loadu_pd(p[i] + 16));
        __m512d v0 = _mm512_mask_blend_pd(m01_0, vmiss, _mm512_permutex2var_pd(r0, idx0, r1));
        __m512d v1 = _mm512_mask_blend_pd(m01_1, vmiss, _mm512_permutex2var_pd(r0, idx1, r1));
        v0 = _mm512_mask_permutexvar_pd(v0, m2_0, idx0, r2);
        v1 = _mm512_mask_permutexvar_pd(v1, m2_1, idx1, r2);
        _mm512_store_pd(out[i], v0);
        _mm512_store_pd(out[i] + 8, v1);
    }
#else
    columnsGeneric(code, p, missing, out);
#endif
}

inline void columns(const unsigned char *code, const double (&p)[4][4],
                    double missing, double (&out)[4][widthCPU]) {
#ifdef __AVX512F__
    const __m512d vmiss = _mm512_set1_pd(missing);
    const __m512i idx0 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(code)));
    const __m512i idx1 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(code + 8)));
    const __m512i c4 = _mm512_set1_epi64(4);
    const __mmask8 m0 = _mm512_cmplt_epu64_mask(idx0, c4);
    const __mmask8 m1 = _mm512_cmplt_epu64_mask(idx1, c4);
    for (int i = 0; i < 4; ++i) {
        const __m512d r0 = _mm512_castpd256_pd512(_mm256_loadu_pd(p[i]));
        _mm512_store_pd(out[i], _mm512_mask_permutexvar_pd(vmiss, m0, idx0, r0));
        _mm512_store_pd(out[i] + 8, _mm512_mask_permutexvar_pd(vmiss, m1, idx1, r0));
    }
#else
    columnsGeneric(code, p, missing, out);
#endif
}

template<int S> struct Message {
    alignas(64) double v[4][S][widthCPU];
    int exponent[4][widthCPU];

    // Every producer writes all lanes, including the padding of the last
    // tile. Avoid clearing a multi-gigabyte arena on the allocating thread.
    Message() {}

    void product(const Message &a, const Message &b) {
        for (int c = 0; c < 4; ++c) {
            #pragma omp simd
            for (int j = 0; j < widthCPU; ++j) exponent[c][j] = a.exponent[c][j] + b.exponent[c][j];
            for (int k = 0; k < S; ++k) {
                #pragma omp simd
                for (int j = 0; j < widthCPU; ++j) v[c][k][j] = a.v[c][k][j] * b.v[c][k][j];
            }
        }
    }

    void tip(const unsigned char *row, const Matrix<S> &p) {
        for (auto &e : exponent) std::fill_n(e, widthCPU, 0);
        for (int c = 0; c < 4; ++c) columns(row, p.a[c], 1., v[c]);
    }
    // Evaluate P(t) (A .* B) for adjacent tiles. Each lane is a separate
    // pattern, so changing SIMD width cannot reassociate a state sum.
    void send(const Message &a, const Message *b, const Matrix<S> &p) {
        static_assert(scaleBits == 128, "scaleBits must be 128");
        for (int c = 0; c < 4; ++c) {
            alignas(64) double hi[widthCPU];
            if (b) {
                alignas(64) double prod[S][widthCPU];
                for (int k = 0; k < S; ++k) {
                    #pragma omp simd
                    for (int j = 0; j < widthCPU; ++j)
                        prod[k][j] = a.v[c][k][j] * b->v[c][k][j];
                }
                transformMax(p.a[c], prod, v[c], hi);
            } else {
                transformMax(p.a[c], a.v[c], v[c], hi);
            }
#if defined(__AVX2__)
            const __m256i c1022 = _mm256_set1_epi32(1022);
            const __m256i c127 = _mm256_set1_epi32(scaleBits - 1);
            auto computeShifts = [&](const double *hp) -> __m256i {
#if defined(__AVX512F__)
                const __m256i expBits = _mm512_cvtepi64_epi32(
                    _mm512_srli_epi64(_mm512_castpd_si512(_mm512_load_pd(hp)), 52));
#else
                const __m256i m0 = _mm256_srli_epi64(_mm256_castpd_si256(_mm256_load_pd(hp)), 52);
                const __m256i m1 = _mm256_srli_epi64(_mm256_castpd_si256(_mm256_load_pd(hp + 4)), 52);
                const __m256i packed = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(m0), _mm256_castsi256_ps(m1), _MM_SHUFFLE(2, 0, 2, 0)));
                const __m256i expBits = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
#endif
                const __m256i diff = _mm256_sub_epi32(c1022, expBits);
                const __m256i bias = _mm256_and_si256(_mm256_srai_epi32(diff, 31), c127);
                return _mm256_srai_epi32(_mm256_add_epi32(diff, bias), 7);
            };
            const __m256i e0 = computeShifts(hi);
            const __m256i e1 = computeShifts(hi + 8);
            __m256i outE0 = _mm256_add_epi32(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(a.exponent[c])), e0);
            __m256i outE1 = _mm256_add_epi32(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(a.exponent[c] + 8)), e1);
            if (b) {
                outE0 = _mm256_add_epi32(outE0,
                    _mm256_load_si256(reinterpret_cast<const __m256i *>(b->exponent[c])));
                outE1 = _mm256_add_epi32(outE1,
                    _mm256_load_si256(reinterpret_cast<const __m256i *>(b->exponent[c] + 8)));
            }
            _mm256_store_si256(reinterpret_cast<__m256i *>(exponent[c]), outE0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(exponent[c] + 8), outE1);
            const __m256i anyE = _mm256_or_si256(e0, e1);
            if (!_mm256_testz_si256(anyE, anyE)) {
                auto makeScale = [](__m256i e, double *sp) {
                    __m256i sExp = _mm256_add_epi32(_mm256_set1_epi32(1023),
                        _mm256_slli_epi32(e, 7));
                    sExp = _mm256_max_epi32(sExp, _mm256_setzero_si256());
#if defined(__AVX512F__)
                    _mm512_store_pd(sp, _mm512_castsi512_pd(
                        _mm512_slli_epi64(_mm512_cvtepu32_epi64(sExp), 52)));
#else
                    _mm256_store_pd(sp, _mm256_castsi256_pd(
                        _mm256_slli_epi64(_mm256_cvtepu32_epi64(_mm256_castsi256_si128(sExp)), 52)));
                    _mm256_store_pd(sp + 4, _mm256_castsi256_pd(
                        _mm256_slli_epi64(_mm256_cvtepu32_epi64(_mm256_extracti128_si256(sExp, 1)), 52)));
#endif
                };
                alignas(64) double sc[widthCPU];
                makeScale(e0, sc);
                makeScale(e1, sc + 8);
                for (int i = 0; i < S; ++i) {
                    #pragma omp simd
                    for (int j = 0; j < widthCPU; ++j) v[c][i][j] *= sc[j];
                }
            }
#else
            for (int j = 0; j < widthCPU; ++j) {
                int e = shifts(hi[j]);
                exponent[c][j] = a.exponent[c][j] + (b ? b->exponent[c][j] : 0) + e;
                if (e)
                    for (int i = 0; i < S; ++i) v[c][i][j] *= scale(e);
            }
#endif
        }
    }
};

// A path records successive exits from the surviving tree after pruning q.
// The last exit is the target edge. No path vertex is visited twice.
struct Move {
    int q;
    std::vector<int> path;
    double gain;
    std::array<double,3> lengths;
};

// Factor a local likelihood program at the inputs to the fitted branches.
// A quartet or SPR junction only needs the product of the two fixed child
// messages. Share that product across candidates, without rescaling it.
// The incumbent still uses its three original inputs in the original order.
Plan factor(const Plan &source, int branches) {
    Plan plan;
    plan.matrices=source.matrices;
    plan.branches=branches;
    std::vector<int> index(source.slots,-1);
    const Score root=source.scores.front();
    for (int i : {root.a,root.b,root.c}) index[i]=plan.base++;
    std::vector<Send> variable;
    std::vector<bool> fixed(source.slots);
    std::unordered_map<uint64_t,int> products;
    for (Send op : source.sends) {
        if (op.matrix<plan.matrices) {
            fixed[op.out]=true;
            plan.sends.push_back(op);
            continue;
        }
        if (op.a>=0 && fixed[op.a]) {
            const uint64_t key=(uint64_t(op.a)<<32)|unsigned(op.b);
            auto entry=products.emplace(key,int(index.size()));
            if (entry.second) {
                index.push_back(plan.base++);
                plan.sends.push_back({entry.first->second,op.a,op.b,-1,-1});
            }
            op.a=entry.first->second;
            op.b=-1;
        }
        variable.push_back(op);
    }

    // Retain only ancestors of a boundary or the incumbent. Pack the
    // permanent slots first and reuse the remaining workspace on each slab.
    plan.slots=plan.base;
    for (auto it=plan.sends.rbegin(); it!=plan.sends.rend(); ++it)
        if (index[it->out]>=0)
            for (int i : {it->a,it->b})
                if (i>=0 && index[i]<0) index[i]=plan.slots++;
    plan.sends.erase(std::remove_if(plan.sends.begin(),plan.sends.end(),
                     [&](const Send &op){return index[op.out]<0;}),plan.sends.end());
    plan.prefix=int(plan.sends.size());
    for (const Send &op : variable) index[op.out]=plan.slots++;
    plan.sends.insert(plan.sends.end(),variable.begin(),variable.end());
    for (Send &op : plan.sends) {
        op.out=index[op.out];
        if (op.a>=0) op.a=index[op.a];
        if (op.b>=0) op.b=index[op.b];
    }
    for (const Score &op : source.scores)
        plan.scores.push_back({index[op.a],index[op.b],index[op.c],-1});
    for (const Derivative &op : source.gradients)
        plan.gradients.push_back({index[op.a],index[op.b],index[op.c],op.matrix,op.tip});
    return plan;
}

// Stream each likelihood row as soon as its inputs exist. A depth-first
// traversal keeps short subtrees hot and recycles a slot after its last
// reader. The externally visible row numbers never change.
struct CpuProgram {
    struct Row { int end, index; };
    std::vector<Send> sends;
    std::vector<Score> scores;
    std::vector<Derivative> gradients;
    std::vector<Row> rows;
    int slots=0;

    CpuProgram(const Plan &plan, int fixed, bool reuse, const PrefixCache &prefix) {
        const int first=fixed ? plan.prefix : 0;
        const bool pebblePrefix=fixed>0 && !reuse && first>fixed;
        const int scanFrom=(fixed>0 && !pebblePrefix) ? first : 0;
        std::vector<int> address(plan.slots,-1), producer(plan.slots,-1), uses(plan.slots), demand(plan.slots);
        std::vector<unsigned char> rematTip(plan.slots,0);
        std::vector<int> free, stack, liveTips;
        if (fixed>0 && !pebblePrefix) {
            for (int i=0; i<fixed; ++i) address[i]=i;
            if (!reuse) {
                for (int i=0; i<first; ++i) {
                    const auto &op=plan.sends[i];
                    if (!plan.order || prefix.dirty[op.out]) sends.push_back(op);
                }
            }
        }
        if (pebblePrefix)
            for (int i=0; i<fixed; ++i) ++uses[i];
        for (const Score &s : plan.scores) {
            ++uses[s.a]; ++uses[s.b]; ++uses[s.c];
            if (s.d>=0) ++uses[s.d];
        }
        for (const Derivative &g : plan.gradients) {
            ++uses[g.a]; ++uses[g.b]; ++uses[g.c];
        }
        for (int i=int(plan.sends.size())-1; i>=scanFrom; --i) {
            const Send &s=plan.sends[i];
            producer[s.out]=i;
            if (uses[s.out]>0) {
                if (s.a>=0) ++uses[s.a];
                if (s.b>=0) ++uses[s.b];
            }
        }
        for (int i=scanFrom; i<int(plan.sends.size()); ++i) {
            const Send &s=plan.sends[i];
            if (!uses[s.out]) continue;
            if (s.out>=fixed && s.matrix>=0 && s.matrix<plan.matrices && s.tip>=0 && s.a<0 && s.b<0) {
                rematTip[s.out]=1;
                demand[s.out]=0;
            } else {
                const int da=s.a>=0 ? demand[s.a] : 0;
                const int db=s.b>=0 ? demand[s.b] : 0;
                demand[s.out]=std::max({1,da,db})+(da>0 && da==db ? 1 : 0);
            }
        }
        bool inRootScore=false;
        auto flushTips=[&]() {
            for (int t : liveTips) {
                if (address[t]>=fixed) {
                    free.push_back(address[t]);
                    address[t]=-1;
                }
            }
            liveTips.clear();
        };
        auto read=[&](int i) {
            if (i<0) return -1;
            const int addr=address[i];
            if (i>=fixed && !rematTip[i] && !--uses[i]) {
                free.push_back(addr);
                address[i]=-1;
            }
            return addr;
        };
        auto need=[&](int i) {
            if (i<0 || address[i]>=0) return;
            stack.push_back(i);
            while (!stack.empty()) {
                const int h=stack.back();
                if (address[h]>=0) { stack.pop_back(); continue; }
                Send op=plan.sends[producer[h]];
                int c1=(op.a>=0 && address[op.a]<0) ? op.a : -1;
                int c2=(op.b>=0 && address[op.b]<0) ? op.b : -1;
                if (c1>=0 && c2>=0) {
                    const int k1=rematTip[c1] ? -1 : demand[c1];
                    const int k2=rematTip[c2] ? -1 : demand[c2];
                    if (k1<k2) std::swap(c1,c2);
                }
                if (c1>=0) stack.push_back(c1);
                else if (c2>=0) stack.push_back(c2);
                else {
                    stack.pop_back();
                    const int rawA=op.a, rawB=op.b;
                    if (h<fixed) {
                        address[h]=op.out=h;
                    } else {
                        if (free.empty()) free.push_back(fixed+slots++);
                        address[h]=op.out=free.back();
                        free.pop_back();
                    }
                    op.a=read(rawA);
                    op.b=read(rawB);
                    sends.push_back(op);
                    if (rematTip[h]) liveTips.push_back(h);
                    else if (inRootScore && !liveTips.empty()) flushTips();
                }
            }
        };
        scores.resize(plan.scores.size());
        gradients.resize(plan.gradients.size());
        auto needGroup=[&](const int *args, int count) {
            for (int pass=0; pass<2; ++pass)
                for (int j=0; j<count; ++j) {
                    const int x=args[j];
                    if (x>=0 && int(rematTip[x])==pass) need(x);
                }
        };
        auto emitScore=[&](int k) {
            const Score s=plan.scores[k];
            const int args[4]={s.a,s.b,s.c,s.d};
            needGroup(args,4);
            scores[k]={read(s.a),read(s.b),read(s.c),read(s.d)};
            rows.push_back({int(sends.size()),k});
        };
        auto emitDerivative=[&](int k) {
            Derivative g=plan.gradients[k];
            const int args[3]={g.a,g.b,g.c};
            needGroup(args,3);
            g.a=read(g.a); g.b=read(g.b); g.c=read(g.c);
            gradients[k]=g;
            rows.push_back({int(sends.size()),int(plan.scores.size())+2*k});
        };
        if (pebblePrefix) {
            inRootScore=true;
            if (!plan.scores.empty()) {
                const Score &r=plan.scores[0];
                for (int inp : {r.a,r.b,r.c,r.d})
                    if (inp>=0 && inp<fixed) need(inp);
            }
            flushTips();
            inRootScore=false;
            std::vector<int> downNode(plan.slots,0), parent(1,0), depth(1,0);
            auto deeper=[&](int a, int b) {
                if (!a) return b;
                if (!b) return a;
                return depth[a]!=depth[b] ? (depth[a]>depth[b] ? a : b) : (a>b ? a : b);
            };
            for (int i=0; i<first; ++i) {
                const Send &s=plan.sends[i];
                if (!uses[s.out] || address[s.out]>=0 || rematTip[s.out]) continue;
                int bestP=0;
                for (int inp : {s.a,s.b})
                    if (inp>=0) bestP=deeper(bestP,downNode[inp]);
                if (s.out>=fixed && s.matrix>=0 && s.matrix<plan.matrices) {
                    const int node=int(parent.size());
                    downNode[s.out]=node;
                    parent.push_back(bestP);
                    depth.push_back(bestP ? depth[bestP]+1 : 1);
                } else {
                    downNode[s.out]=bestP;
                }
            }
            const int numNodes=int(parent.size());
            std::vector<std::vector<int>> attached(numNodes), children(numNodes);
            for (int b=0; b<fixed; ++b)
                if (address[b]<0 && uses[b]>0) attached[downNode[b]].push_back(b);
            std::vector<int> weight(numNodes,1);
            for (int n=numNodes-1; n>=1; --n) {
                weight[n]+=int(attached[n].size());
                weight[parent[n]]+=weight[n];
                children[parent[n]].push_back(n);
            }
            for (int n=0; n<numNodes; ++n) {
                auto &ch=children[n];
                std::sort(ch.begin(),ch.end(),[&](int a,int b) {
                    return weight[a]!=weight[b] ? weight[a]<weight[b] : a<b;
                });
            }
            std::vector<int> dfs={0};
            while (!dfs.empty()) {
                const int n=dfs.back();
                dfs.pop_back();
                for (int b : attached[n]) {
                    need(b);
                    flushTips();
                }
                const auto &ch=children[n];
                for (auto it=ch.rbegin(); it!=ch.rend(); ++it) dfs.push_back(*it);
            }
        }
        if (!fixed && (plan.scores.size()>1 || !plan.gradients.empty())) {
            if (!plan.scores.empty()) {
                inRootScore=true;
                emitScore(0);
                flushTips();
                inRootScore=false;
            }
            std::vector<int> downNode(plan.slots,0), parent(1,0), depth(1,0);
            auto deeper=[&](int a, int b) {
                if (!a) return b;
                if (!b) return a;
                return depth[a]!=depth[b] ? (depth[a]>depth[b] ? a : b) : (a>b ? a : b);
            };
            for (int i=first; i<int(plan.sends.size()); ++i) {
                const Send &s=plan.sends[i];
                if (!uses[s.out] || address[s.out]>=0 || rematTip[s.out]) continue;
                int bestP=0;
                for (int inp : {s.a,s.b})
                    if (inp>=0) bestP=deeper(bestP,downNode[inp]);
                const bool isDownTree=(s.matrix>=0 && s.matrix<plan.matrices) &&
                                      (!plan.order || s.out<plan.base);
                if (isDownTree) {
                    const int node=int(parent.size());
                    downNode[s.out]=node;
                    parent.push_back(bestP);
                    depth.push_back(bestP ? depth[bestP]+1 : 1);
                } else {
                    downNode[s.out]=bestP;
                }
            }
            const int numNodes=int(parent.size());
            std::vector<std::vector<int>> attachedScores(numNodes), attachedGrads(numNodes), children(numNodes);
            const int candCount=int(plan.scores.size())-1;
            const int groupedWidth=(candCount>0 && !plan.gradients.empty() &&
                                    int(plan.gradients.size())%candCount==0)
                                   ? int(plan.gradients.size())/candCount : 0;
            for (int k=1; k<int(plan.scores.size()); ++k) {
                const Score &s=plan.scores[k];
                int best=0;
                for (int inp : {s.a,s.b,s.c,s.d})
                    if (inp>=0) best=deeper(best,downNode[inp]);
                if (groupedWidth) {
                    const int g0=(k-1)*groupedWidth;
                    for (int g=g0; g<g0+groupedWidth; ++g) {
                        const Derivative &d=plan.gradients[g];
                        for (int inp : {d.a,d.b,d.c})
                            if (inp>=0) best=deeper(best,downNode[inp]);
                    }
                }
                attachedScores[best].push_back(k);
            }
            if (!groupedWidth) {
                for (int g=0; g<int(plan.gradients.size()); ++g) {
                    const Derivative &d=plan.gradients[g];
                    int best=0;
                    for (int inp : {d.a,d.b,d.c})
                        if (inp>=0) best=deeper(best,downNode[inp]);
                    attachedGrads[best].push_back(g);
                }
            }
            std::vector<int> weight(numNodes,1);
            for (int n=numNodes-1; n>=1; --n) {
                weight[n]+=int(attachedScores[n].size()*(groupedWidth+1)+attachedGrads[n].size());
                weight[parent[n]]+=weight[n];
                children[parent[n]].push_back(n);
            }
            for (int n=0; n<numNodes; ++n) {
                auto &ch=children[n];
                std::sort(ch.begin(),ch.end(),[&](int a,int b) {
                    return weight[a]!=weight[b] ? weight[a]<weight[b] : a<b;
                });
            }
            std::vector<int> dfs={0};
            while (!dfs.empty()) {
                const int n=dfs.back();
                dfs.pop_back();
                for (int k : attachedScores[n]) {
                    emitScore(k);
                    if (groupedWidth) {
                        const int g0=(k-1)*groupedWidth;
                        for (int g=g0; g<g0+groupedWidth; ++g) emitDerivative(g);
                    }
                    flushTips();
                }
                for (int g : attachedGrads[n]) {
                    emitDerivative(g);
                    flushTips();
                }
                const auto &ch=children[n];
                for (auto it=ch.rbegin(); it!=ch.rend(); ++it) dfs.push_back(*it);
            }
        } else {
            int g=0;
            const int width=plan.branches;
            for (int k=0; k<int(plan.scores.size()); ++k) {
                inRootScore=(!fixed && k==0);
                emitScore(k);
                inRootScore=false;
                while (g<k*width) emitDerivative(g++);
                flushTips();
            }
            while (g<int(plan.gradients.size())) {
                emitDerivative(g++);
                flushTips();
            }
        }
    }
};

template<int S> class Search {
    using M = Message<S>;
    using P = Matrix<S>;
    GammaTree &model;
    Tree tree;
    Patterns patterns;
    std::ostream &log;
    double alpha = 1, rates[4], dr[4];
    Model<S> kernel;
    std::vector<P> derivative;
    std::vector<Spectrum<S>> spectra;
    alignas(64) double columnsT[S][S];
    size_t version = 0, cached = 0;
    struct {
        int stride=0;
        double alpha=0;
        std::vector<int> order, mate;
        Vec length, gain;
    } lastNNI;
    int cachedStride = 0;
    using Storage = std::vector<M,boost::alignment::aligned_allocator<M,64>>;
    Storage cache;
    PrefixCache prefix;
    std::vector<Storage> workers;
#if USE_CUDA
    std::unique_ptr<Device<S>> gpu;
#endif
    std::vector<P> transition;
    std::vector<int> matrixId;
    int unique, tiles;
    double coverage;

    // For small t, I + V (exp(Dt)-I) V^-1 avoids cancellation.
    // Set the diagonal by row sum to enforce P(t)1 = 1.
    void spectrum(Spectrum<S> &s, double t, bool tip) const {
        s.tip=tip;
        for (int c=0; c<4; ++c)
            for (int k=0; k<S; ++k)
                s.e[c][k]=std::expm1(model.eigenvalue[k]*rates[c]*t);
    }

    void expand(P &p, const Spectrum<S> &s, bool derivative=false) const {
        for (int c = 0; c < (derivative ? 1 : 4); ++c) {
            const double *e=s.e[c];
            for (int i = 0; i < S; ++i) {
                double *row = p.a[c][i];
                std::fill_n(row, S, 0.0);
                for (int k = 0; k < S; ++k) {
                    double f = model.basis[i][k] * e[k] / model.frequency[i];
                    #pragma omp simd
                    for (int j = 0; j < S; ++j) row[j] += f * columnsT[k][j];
                }
                double diag = derivative ? 0 : 1;
                for (int j = 0; j < S; ++j) if (i != j) diag -= row[j];
                row[i] = diag;
            }
        }
    }

    void matrix(P &p, double t, bool derivative=false) const {
        Spectrum<S> s;
        if (derivative) std::copy_n(model.eigenvalue,S,s.e[0]);
        else spectrum(s,t,false);
        expand(p,s,derivative);
    }

    void resizeMatrices(size_t n) {
#if USE_CUDA
        if (gpu) {
            spectra.resize(n);
            return;
        }
#endif
        transition.resize(n);
        derivative.resize(n);
    }

    void prepareEdge(int k, double t, bool tip, bool gradients) {
#if USE_CUDA
        if (gpu) {
            spectrum(spectra[k],t,tip);
            return;
        }
#endif
        matrix(transition[k],t);
        if (tip && gradients) tipDerivative(k);
    }

    // Store Q P at tips. The two derivatives share this table and
    // differ only in their per-category factors r and t dr/dlog(alpha).
    void tipDerivative(int k) {
        const P &p = transition[k];
        P &d = derivative[k];
        for (int c=0; c<4; ++c)
            for (int i=0; i<S; ++i) {
                std::fill_n(d.a[c][i], S, 0.);
                for (int h=0; h<S; ++h) {
                    #pragma omp simd
                    for (int j=0; j<S; ++j) d.a[c][i][j] += kernel.q[i][h]*p.a[c][h][j];
                }
            }
    }

    void prepare(bool gradients=false) {
        ++version;
        resizeMatrices(tree.order.size());
        double up[4], down[4];
        const double h = 1e-5;
        gammaMeans(alpha, rates);
        gammaMeans(alpha * std::exp(h), up);
        gammaMeans(alpha * std::exp(-h), down);
        for (int c = 0; c < 4; ++c) dr[c] = (up[c] - down[c]) / (2*h);
        std::copy_n(rates,4,kernel.rate);
        std::copy_n(dr,4,kernel.dr);
        const int count = int(tree.order.size());
        #pragma omp parallel for schedule(static) if(count > 32)
        for (int k = 0; k < count; ++k) {
            const int i = tree.order[k];
            matrixId[i] = matrixId[tree.mate[i]] = k;
            prepareEdge(k,tree.length[i],i/3<tree.tips,gradients);
        }
    }

    // Internal half edges are dense after subtracting the unused tip slots.
    int slot(int i) const { return i-3*tree.tips; }
    Send incoming(int i, int mat) const {
        if (i/3 < tree.tips) return {-1,-1,-1,mat,i/3};
        return {-1,slot(next(i)),slot(prev(i)),mat,-1};
    }
    Plan pruning(bool both = true) const {
        Plan plan;
        plan.slots = int(tree.mate.size()) - 3*tree.tips;
        auto send = [&](int i) {
            Send op = incoming(i,matrixId[i]);
            op.out = slot(tree.mate[i]);
            plan.sends.push_back(op);
        };
        for (auto it=tree.order.rbegin(); it!=tree.order.rend(); ++it) send(*it);
        if (both)
            for (int i : tree.order) if (i/3 >= tree.tips) send(tree.mate[i]);
        plan.prefix=int(plan.sends.size());
        plan.base=plan.slots;
        plan.matrices=int(tree.order.size());
        plan.order=tree.order.data();
        plan.length=tree.length.data();
        plan.alpha=alpha;
        int r = slot(3*tree.root);
        plan.scores.push_back({r,r+1,r+2,-1});
        return plan;
    }

    struct Mixture {
        alignas(32) int common[widthCPU];
        alignas(64) double weight[4][widthCPU];
        Mixture(const M &a, const M &b, const M &c, const M *d=nullptr) {
#ifdef __AVX2__
            for (int h=0; h<widthCPU; h+=8) {
                __m256i e[4];
                for (int r=0; r<4; ++r) {
                    auto read=[&](const M &x) {
                        return _mm256_load_si256(reinterpret_cast<const __m256i *>(x.exponent[r]+h));
                    };
                    e[r]=_mm256_add_epi32(_mm256_add_epi32(read(a),read(b)),read(c));
                    if (d) e[r]=_mm256_add_epi32(e[r],read(*d));
                }
                const auto lo=_mm256_min_epi32(_mm256_min_epi32(e[0],e[1]),_mm256_min_epi32(e[2],e[3]));
                _mm256_store_si256(reinterpret_cast<__m256i *>(common+h),lo);
                for (int r=0; r<4; ++r) {
                    auto exponent=_mm256_add_epi32(_mm256_set1_epi32(1023),
                        _mm256_mullo_epi32(_mm256_sub_epi32(lo,e[r]),_mm256_set1_epi32(scaleBits)));
                    exponent=_mm256_max_epi32(exponent,_mm256_setzero_si256());
#ifdef __AVX512F__
                    _mm512_store_pd(weight[r]+h,_mm512_castsi512_pd(_mm512_slli_epi64(
                        _mm512_cvtepu32_epi64(exponent),52)));
#else
                    auto store=[](double *out,__m128i x) {
                        _mm256_store_pd(out,_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepu32_epi64(x),52)));
                    };
                    store(weight[r]+h,_mm256_castsi256_si128(exponent));
                    store(weight[r]+h+4,_mm256_extracti128_si256(exponent,1));
#endif
                }
            }
#else
            for (int j=0; j<widthCPU; ++j) {
                int exp[4];
                for (int r=0; r<4; ++r)
                    exp[r]=a.exponent[r][j]+b.exponent[r][j]+c.exponent[r][j]+
                           (d ? d->exponent[r][j] : 0);
                common[j]=*std::min_element(exp,exp+4);
                for (int r=0; r<4; ++r) weight[r][j]=scale(common[j]-exp[r]);
            }
#endif
        }
    };

    void scores(const M &a, const M &b, const M &c, const M *d, double *out) const {
        Mixture mix(a,b,c,d);
        alignas(64) double sum[widthCPU] = {};
        if (d) {
            for (int r=0; r<4; ++r)
                for (int i=0; i<S; ++i) {
                    #pragma omp simd simdlen(8)
                    for (int j=0; j<widthCPU; ++j)
                        sum[j] += kernel.pi[i]*a.v[r][i][j]*b.v[r][i][j]*c.v[r][i][j]*
                                  d->v[r][i][j]*mix.weight[r][j];
                }
        } else {
            for (int r=0; r<4; ++r)
                for (int i=0; i<S; ++i) {
                    #pragma omp simd simdlen(8)
                    for (int j=0; j<widthCPU; ++j)
                        sum[j] += kernel.pi[i]*a.v[r][i][j]*b.v[r][i][j]*c.v[r][i][j]*
                                  mix.weight[r][j];
                }
        }
        #pragma omp simd
        for (int j=0; j<widthCPU; ++j) sum[j] *= 0.25;
        deterministic_log_batch(sum, out, widthCPU);
        #pragma omp simd
        for (int j=0; j<widthCPU; ++j) out[j] -= logScale*mix.common[j];
    }

    struct Messages {
        M *base, *scratch;
        int fixed;
        M &operator[](int i) const { return i<fixed ? base[i] : scratch[i-fixed]; }
    };

    const unsigned char *tipCodes(int tip, int p, int stride, unsigned char *buffer) const {
        const auto *row=patterns.code[tip].data()+p;
        if (stride==1 && p+lanes<unique) return row;
        std::copy_n(row,lanes,buffer);
        if (p+stride*lanes<unique) std::copy_n(row+stride*lanes,lanes,buffer+lanes);
        else std::fill_n(buffer+lanes,lanes,127);
        return buffer;
    }

    void gradient(const Derivative &op, Messages m, int p, int stride, double *out, double *shape) const {
        const M &a=m[op.a], &b=m[op.b], &d=m[op.c];
        Mixture mix(a,b,d);
        alignas(64) double den[widthCPU]={}, num[widthCPU]={}, da[widthCPU]={};
        unsigned char buffer[widthCPU];
        const auto *code=op.tip<0 ? nullptr : tipCodes(op.tip,p,stride,buffer);
        for (int c=0; c<4; ++c) {
            alignas(64) double g[widthCPU]={}, change[S][widthCPU];
            if (code) columns(code,derivative[op.matrix].a[c],0.,change);
            else transform(kernel.q,a.v[c],change);
            for (int i=0; i<S; ++i) {
                #pragma omp simd simdlen(8)
                for (int j=0; j<widthCPU; ++j) {
                    const double rest = kernel.pi[i]*b.v[c][i][j]*d.v[c][i][j];
                    den[j] += a.v[c][i][j]*rest*mix.weight[c][j];
                    g[j] += change[i][j]*rest;
                }
            }
            for (int j=0; j<widthCPU; ++j) {
                num[j] += rates[c]*g[j]*mix.weight[c][j];
                da[j] += dr[c]*g[j]*mix.weight[c][j];
            }
        }
        for (int j=0; j<widthCPU; ++j) {
            out[j] = num[j]/den[j];
            shape[j] = da[j]/den[j];
        }
    }

    // Wide passes stream through one tile per worker. Only a local fit
    // reserves the larger cache, for its distinct boundary products.
    void cpu(const Plan &plan, int stride, int samples, double *partial, double *delta) {
        const int threads=omp_get_max_threads();
        const int blocks = (samples+group-1)/group;
        const size_t entries = size_t(plan.base)*((samples+widthCPU-1)/widthCPU);
        const size_t budget=size_t(plan.branches ? 8 : 2)<<30;
        const bool keep = entries && entries*sizeof(M)<=budget;
        const bool reuse = keep && !plan.order && cached==version && cachedStride==stride;
        if (keep) prefix.update(plan,cachedStride==stride && cache.size()>=entries);
        else if (!cache.empty()) {
            Storage().swap(cache);
            cached = 0;
        }
        // Distribute individual tiles when a partial team would dominate
        // the last group. Fold them into groups in pattern order below.
        const int grain = blocks%threads && blocks<8*threads ? widthCPU : group;
        const int tasks = (samples+grain-1)/grain;
        Vec scratch(grain==widthCPU ? size_t(tasks)*2*plan.rows() : 0);
        const CpuProgram program(plan,keep ? plan.base : 0,reuse,prefix);
        workers.resize(threads);
        const bool bigCache = keep && !reuse && entries*sizeof(M) > (size_t(512)<<20);
        for (int t=0; t<threads; ++t) {
            const size_t cap = workers[t].capacity();
            if (cap > size_t(std::max(program.slots*2, 256)) &&
                ((bigCache && cap*sizeof(M) > (size_t(64)<<20)) ||
                 cap*sizeof(M)*size_t(threads) > (size_t(16)<<30)))
                Storage().swap(workers[t]);
        }
        if (keep && !reuse) {
            const size_t shrinkFloor = std::max(entries*2, (size_t(256)<<20)/sizeof(M));
            if (cache.size()<entries || cache.capacity()>shrinkFloor) Storage(entries).swap(cache);
            cached = version;
            cachedStride = stride;
        }
        #pragma omp parallel if(tasks>1) num_threads(threads)
        {
            unsigned char buffer[widthCPU];
            Storage &temp=workers[omp_get_thread_num()];
            int slots=program.slots;
            if (int(temp.size())<slots) Storage(slots).swap(temp);
            #pragma omp for schedule(static)
            for (int task=0; task<tasks; ++task) {
                double *row = grain==widthCPU ? scratch.data()+size_t(task)*2*plan.rows()
                                                : partial+size_t(task)*plan.rows();
                for (int pos=task*grain; pos<std::min(samples,(task+1)*grain); pos+=widthCPU) {
                    const int p=pos*stride;
                    M *base=keep ? cache.data()+size_t(pos/widthCPU)*plan.base : nullptr;
                    Messages m{base,temp.data(),keep ? plan.base : 0};
                    double root[widthCPU]={}, value[widthCPU], da[widthCPU];

                    int sent=0;
                    for (const auto &action : program.rows) {
                        while (sent<action.end) {
                            const Send &op=program.sends[sent++];
                            if (op.matrix<0)
                                m[op.out].product(m[op.a],m[op.b]);
                            else if (op.tip>=0)
                                m[op.out].tip(tipCodes(op.tip,p,stride,buffer),transition[op.matrix]);
                            else m[op.out].send(m[op.a],op.b<0 ? nullptr : &m[op.b],transition[op.matrix]);
                        }
                        int k=action.index;
                        if (k<int(program.scores.size())) {
                            const Score &s=program.scores[k];
                            scores(m[s.a],m[s.b],m[s.c],s.d<0 ? nullptr : &m[s.d],value);
                            if (!k) std::copy_n(value,widthCPU,root);
                        } else {
                            gradient(program.gradients[(k-program.scores.size())/2],m,p,stride,value,da);
                        }
                        const bool score=k<int(program.scores.size());
                        for (int h=0; h<widthCPU && pos+h<samples; h+=lanes) {
                            const int offset=p+h*stride;
                            const int count=std::min(lanes,samples-pos-h);
                            double sum=0., shape=0.;
                            for (int j=0; j<count; ++j) {
                                const double v=score && k ? value[h+j]-root[h+j] : value[h+j];
                                sum+=v*patterns.weight[offset+j];
                                if (!score) shape+=da[h+j]*patterns.weight[offset+j];
                                else if (delta && k) delta[size_t(k-1)*unique+offset+j]=v;
                            }
                            auto *slot=row+(h && grain==widthCPU ? plan.rows() : 0);
                            slot[k]+=sum;
                            if (!score) slot[k+1]+=shape;
                        }
                    }
                }
            }
        }
        if (grain==widthCPU)
            for (int i=0; i<(samples+lanes-1)/lanes; ++i)
                for (int k=0; k<plan.rows(); ++k)
                    partial[size_t(i*lanes/group)*plan.rows()+k]+=scratch[size_t(i)*plan.rows()+k];
    }

    int samplesFor(int stride) const {
        int last = ((tiles-1)/stride)*lanes;
        return last+std::min(lanes,unique-last*stride);
    }
    Vec evaluate(const Plan &plan, int stride, Vec *delta=nullptr) {
        const int samples=samplesFor(stride), blocks=(samples+group-1)/group;
        Vec result(plan.rows());
#if USE_CUDA
        if (gpu && gpu->evaluate(plan,kernel,transition,derivative,stride,samples,version,
                                 result.data(),delta ? int(plan.scores.size()-1) : 0,&spectra))
            return result;
        if (gpu) {
            // The narrowest device slab did not fit. Materialize only for
            // this evaluation, preserving the device input for later fits.
            transition.resize(spectra.size());
            derivative.resize(spectra.size());
            #pragma omp parallel for schedule(static)
            for (int k=0; k<int(spectra.size()); ++k) {
                expand(transition[k],spectra[k]);
                if (spectra[k].tip && !plan.gradients.empty()) tipDerivative(k);
            }
        }
#endif
        if (delta) delta->resize(size_t(plan.scores.size()-1)*unique);
        Vec partial(size_t(blocks)*plan.rows());
        cpu(plan,stride,samples,partial.data(),delta ? delta->data() : nullptr);
        for (int block=0; block<blocks; ++block)
            for (int k=0; k<plan.rows(); ++k) result[k]+=partial[size_t(block)*plan.rows()+k];
        return result;
    }
    double weight(int stride) const {
        if (stride==1) return model.sites;
        double total=0;
        for (int p=0; p<unique; p+=stride*lanes)
            for (int j=p; j<std::min(p+lanes,unique); ++j) total+=patterns.weight[j];
        return total;
    }

    double fit(int iterations, double tolerance, int stride=1) {
        Vec x;
        for (int i : tree.order) x.push_back(std::sqrt(tree.length[i]));
        x.push_back(std::log(alpha));
        const double total=weight(stride);
        auto apply = [&](const Vec &z) {
            for (size_t k=0; k<tree.order.size(); ++k) {
                const int i=tree.order[k];
                tree.length[i]=tree.length[tree.mate[i]]=z[k]*z[k];
            }
            alpha=std::exp(z.back());
            prepare(true);
        };
        Vec applied;
        auto objective = [&](const Vec &z, Vec &g) {
            apply(z);
            applied=z;
            Plan plan=pruning();
            for (int i : tree.order) {
                int u=tree.mate[i];
                plan.gradients.push_back({slot(u),slot(next(u)),slot(prev(u)),matrixId[i],i/3<tree.tips ? i/3 : -1});
            }
            Vec v=evaluate(plan,stride);
            double shape=0;
            for (size_t k=0; k<tree.order.size(); ++k) {
                g[k]=-v[1+2*k]*(2*z[k])/total;
                shape+=v[2+2*k]*tree.length[tree.order[k]];
            }
            g.back()=-shape/total;
            return -v[0]/total;
        };
        // In sqrt(length), Poisson event information is four per site.
        // Treating repeated substitutions as unobserved lowers it by
        // t/(exp(t)-1). Use its first-order inverse for long edges.
        // Shape, in contrast, changes all edges at once. Scale it by
        // the Poisson information of the four conditional rate means.
        double up[4], down[4], mean[4], information=0., length=0.;
        gammaMeans(alpha,mean);
        gammaMeans(alpha*std::exp(1e-5),up);
        gammaMeans(alpha*std::exp(-1e-5),down);
        for (int c=0; c<4; ++c) {
            double d=(up[c]-down[c])/2e-5;
            information+=.25*d*d/mean[c];
        }
        Vec diagonal;
        for (int i : tree.order) {
            length+=tree.length[i];
            diagonal.push_back(1.+.5*tree.length[i]);
        }
        diagonal.push_back(4./(1.+information*length));
        double f=minimize(x,iterations,tolerance/total,tree.order.size(),objective,diagonal);
        if (x!=applied) apply(x);
        return -f*total;
    }

    void alternatives(Plan &plan, int i) const {
        int v=tree.mate[i];
        for (int c : {next(v),prev(v)}) {
            int h=plan.add(slot(next(i)),slot(c),matrixId[i]);
            plan.scores.push_back({h,slot(prev(i)),slot(c==next(v) ? prev(v) : next(v)),-1});
        }
    }

    Vec neighbors(int stride) {
        if (lastNNI.stride==stride && lastNNI.alpha==alpha && lastNNI.order==tree.order &&
            lastNNI.mate==tree.mate && lastNNI.length==tree.length)
            return lastNNI.gain;
        Plan plan=pruning();
        for (int i : tree.order) if (i/3>=tree.tips) alternatives(plan,i);
        Vec scores=evaluate(plan,stride), result(2*tree.order.size());
        int j=1;
        for (size_t k=0; k<tree.order.size(); ++k)
            if (tree.order[k]/3>=tree.tips)
                for (int side=0; side<2; ++side) result[2*k+side]=scores[j++];
        lastNNI.stride=stride;
        lastNNI.alpha=alpha;
        lastNNI.order=tree.order;
        lastNNI.mate=tree.mate;
        lastNNI.length=tree.length;
        lastNNI.gain=result;
        return result;
    }
    void interchange(int pick) {
        int i = tree.order[pick/2], v = tree.mate[i];
        int a = prev(i), b = (pick%2) ? prev(v) : next(v);
        const int x = tree.mate[a], y = tree.mate[b];
        tree.link(a, y, tree.length[y]);
        tree.link(b, x, tree.length[x]);
    }

    // Fit pairwise path lengths on a logarithmic grid under the current
    // discrete mixture. Missing pairs carry no information. Use BioNJ's
    // variance update to reduce noise in the agglomeration order.
    Tree distanceStart() const {
        const int n=tree.tips, grid=96;
        std::vector<Vec> d(n,Vec(n)), variance;
        Vec cost(grid*S*S), length(grid);
        for (int k=0; k<grid; ++k) {
            length[k]=10*std::exp((k-grid+1)*std::log(1e6)/(grid-1));
            P p;
            matrix(p,length[k]);
            for (int i=0; i<S; ++i)
                for (int j=0; j<S; ++j) {
                    double prob=0;
                    for (int c=0; c<4; ++c) prob+=p.a[c][i][j];
                    cost[(k*S+i)*S+j]=-std::log(prob/4);
                }
        }
        int step=std::max(1,unique/16384);
        #pragma omp parallel for schedule(dynamic)
        for (int i=0; i<n; ++i)
            for (int j=0; j<i; ++j) {
                int pair[S*S]={}, overlap=0;
                for (int p=0; p<unique; p+=step) {
                    int a=patterns.code[i][p], b=patterns.code[j][p];
                    if (a<S && b<S) {
                        pair[a*S+b]+=patterns.weight[p];
                        overlap+=patterns.weight[p];
                    }
                }
                double best=std::numeric_limits<double>::infinity(), t=10;
                if (overlap)
                    for (int k=0; k<grid; ++k) {
                        double f=0;
                        for (int a=0; a<S*S; ++a) f+=cost[k*S*S+a]*pair[a];
                        if (f<best) { best=f; t=length[k]; }
                    }
                d[i][j]=d[j][i]=t;
            }
        variance=d;
        Tree out=tree;
        std::vector<int> active(n), end(n);
        std::iota(active.begin(),active.end(),0);
        for (int i=0; i<n; ++i) end[i]=3*i;
        int node=n;
        Vec sum(n);
        auto clip=[](double t){ return std::min(5.,std::max(1e-4,t)); };
        while (active.size()>3) {
            const int size=int(active.size());
            for (int i : active) {
                sum[i]=0;
                for (int j : active) sum[i]+=d[i][j];
            }
            int a=active[0], b=active[1];
            double best=std::numeric_limits<double>::infinity();
            for (int i : active)
                for (int j : active) if (i<j) {
                    double q=(size-2)*d[i][j]-sum[i]-sum[j];
                    if (q<best) { a=i; b=j; best=q; }
                }
            double ta=(d[a][b]+(sum[a]-sum[b])/(size-2))/2;
            double tb=d[a][b]-ta;
            if (node==out.root) ++node;
            out.link(3*node,end[a],clip(ta));
            out.link(3*node+1,end[b],clip(tb));
            end[a]=3*node+2;
            ++node;
            double delta=0;
            for (int h : active) if (h!=a && h!=b) delta+=variance[b][h]-variance[a][h];
            const double v=variance[a][b];
            const double mix=v>0 ? std::min(1.,std::max(0.,.5+delta/(2*(size-2)*v))) : .5;
            for (int h : active) if (h!=a && h!=b) {
                d[a][h]=d[h][a]=mix*(d[a][h]-ta)+(1-mix)*(d[b][h]-tb);
                variance[a][h]=variance[h][a]=mix*variance[a][h]+(1-mix)*variance[b][h]-mix*(1-mix)*v;
            }
            active.erase(std::find(active.begin(),active.end(),b));
        }
        for (int j=0; j<3; ++j) {
            int a=active[j], b=active[next(j)], c=active[prev(j)];
            out.link(out.root*3+j,end[a],clip((d[a][b]+d[a][c]-d[b][c])/2));
        }
        out.orient();
        return out;
    }

    // Number of tips reached through each end of an edge. Rooting is
    // incidental: both directions are used when scheduling regrafts.
    std::vector<int> componentSizes() const {
        std::vector<int> mass(tree.mate.size());
        for (auto it=tree.order.rbegin(); it!=tree.order.rend(); ++it) {
            int i=*it;
            int size=i/3<tree.tips ? 1 : mass[next(i)]+mass[prev(i)];
            mass[tree.mate[i]]=size;
            mass[i]=tree.tips-size;
        }
        return mass;
    }

    std::vector<Move> screen(const Vec &nni, int radius, int stride, int sweep) {
        struct Visit { int q, in, parent, depth; };
        struct Front {
            double distance;
            int edge, parent, tie;
            bool operator<(const Front &b) const {
                return distance!=b.distance ? distance>b.distance : tie>b.tie;
            }
        };
        const int n=tree.tips;
        const bool exhaustive=exhaustiveWalks(n,S);
        const int width=int(std::ceil(std::sqrt(n)));
        const int local=int(std::ceil(2*std::log2(n)));
        const int limit=std::max({12,4*width,n/8});
        const double barrier=std::log(double(model.sites));
        auto mass=componentSizes();
        if (radius<0) radius=n;
        std::vector<Move> candidates;
        auto better=[](const Move &a,const Move &b){ return a.gain>b.gain; };
        Plan plan=pruning();
        std::vector<Visit> visits;
        std::vector<int> peaks;
        // On the host a walk releases its slots immediately. Group sampled
        // walks so one prefix serves many cuts for every tile. Complete
        // walks keep the original deterministic shortlist boundaries.
        // Keep sampled walk descriptors within a bounded working set.
        // CUDA recycles adjacent depths; host partial rows also allocate one
        // double per reduction task. Because flush() maintains the top-K
        // candidates associatively, batch size only bounds host working memory.
        const int tasks=(samplesFor(stride)+lanes-1)/lanes;
        const size_t row=sizeof(Visit)+sizeof(Send)+sizeof(Score)+sizeof(int);
        const size_t cost=row+(model.cuda ? 0 : sizeof(double)*tasks);
        const int batch=exhaustive ? std::max(2048,4*n) :
                        std::max<size_t>(4*n,(size_t(1)<<30)/cost);
        // There are six walk directions per internal vertex. Each gets a
        // local walk. Stems share one more such round for deeper visits.
        // A ladder can have O(n) stems, so a separate sqrt(n) allowance
        // for every stem would cost O(n^1.5) visits on that topology.
        int64_t extra=6LL*(n-2)*local;
        int walks=0, deepest=0;
        int64_t visited=0;
        auto flush=[&]() {
            if (visits.empty()) return;
            plan.walks=true;
            Vec value=evaluate(plan,stride);
            // Complete walks already test the incoming edge at the
            // preceding vertex. Preserve their ranked alternative exits:
            // reducing an entire tree to one peak can miss a better fit.
            // For sampled walks, nominate one vertex per cut/direction
            // before comparing walks. No walk straddles a batch boundary.
            if (exhaustive) {
                peaks.resize(visits.size());
                std::iota(peaks.begin(),peaks.end(),0);
                std::stable_sort(peaks.begin(),peaks.end(),[&](int a,int b) {
                    return value[a+1]>value[b+1];
                });
                if (int(peaks.size())>limit) peaks.resize(limit);
            } else {
                for (int k=0; k<int(visits.size()); ++k) {
                    if (visits[k].parent<0) peaks.push_back(k);
                    else if (value[k+1]>value[peaks.back()+1]) peaks.back()=k;
                }
            }
            for (int k : peaks) {
                const Visit &v=visits[k];
                std::vector<int> path;
                for (int j=k; visits[j].parent>=0; j=visits[j].parent)
                    path.push_back(tree.mate[visits[j].in]);
                std::reverse(path.begin(),path.end());
                auto add=[&](int x) {
                    double half=tree.length[x]/2;
                    candidates.push_back({v.q,path,value[k+1],{{tree.length[v.q],half,half}}});
                };
                // A four-way peak can also lie at the far end of the
                // incoming edge. Test all incident edges except the cut.
                if (!exhaustive && !path.empty()) add(path.back());
                for (int x : {next(v.in),prev(v.in)}) {
                    path.push_back(x);
                    add(x);
                    path.pop_back();
                }
            }
            std::stable_sort(candidates.begin(),candidates.end(),better);
            int capacity=(exhaustive ? 2 : 3)*limit;
            if (int(candidates.size())>capacity) candidates.resize(capacity);
            visited+=int(visits.size());
            peaks.clear();
            visits.clear();
            plan=pruning();
        };
        for (int q=3*n; q<int(tree.mate.size()); ++q) {
            const bool stem=std::min(mass[q],n-mass[q])>=width;
            for (int a : {next(q),prev(q)}) {
                if (tree.mate[a]/3<n) continue;
                int j=2*matrixId[a];
                bool weak=std::max(nni[j],nni[j+1])>=-barrier;
                // Rotate by vertex, not by half-edge: a residue class
                // of half-edge indices would always select the same port.
                if (!exhaustive && !weak && !stem && (q/3+sweep)%cutPartitions) continue;
                int b=a==next(q) ? prev(q) : next(q);
                const int start=int(visits.size());
                int budget=exhaustive ? n : local;
                if (!exhaustive && stem && width>local)
                    budget+=int(std::min<int64_t>(extra,width-local));
                // Best-first walk by evolutionary distance per descendant.
                // Cap the mass discount so long stems remain expensive.
                // An explicit SPR length is still a hard hop bound.
                std::priority_queue<Front> front;
                ++walks;
                int ordinal=0;
                front.push({0.,a,-1,ordinal++});
                while (budget-- && !front.empty()) {
                    Front f=front.top();
                    front.pop();
                    int x=f.edge, in=tree.mate[x], side=next(x);
                    if (f.parent>=0 && side==visits[f.parent].in) side=prev(x);
                    int depth=f.parent<0 ? 1 : visits[f.parent].depth+1;
                    int k=int(visits.size());
                    visits.push_back({q,in,f.parent,depth});
                    deepest=std::max(deepest,depth);
                    int work=plan.add(f.parent<0 ? slot(b) : plan.base+f.parent,
                                      f.parent<0 ? -1 : slot(side),matrixId[x]);
                    plan.scores.push_back({work,slot(next(in)),slot(prev(in)),slot(q)});
                    if (depth<radius)
                        for (int exit : {next(in),prev(in)}) if (tree.mate[exit]/3>=n) {
                            double cost=(tree.length[exit]+1./model.sites)/std::min(width,mass[exit]);
                            // FIFO for complete walks. For partial walks,
                            // resolve equal costs by stable half-edge ID.
                            if (exhaustive) front.push({0.,exit,k,ordinal++});
                            else front.push({f.distance+cost,exit,k,exit});
                        }
                }
                if (!exhaustive) extra-=std::max(0,int(visits.size())-start-local);
                if (int(visits.size())>=batch) flush();
            }
        }
        flush();
        log << "G4 SPR walks " << walks << " visits " << visited
            << " max depth " << deepest << " candidates " << candidates.size() << std::endl;
        return candidates;
    }

    // Compile only the union of the shortlisted paths. The three incident
    // branches are evaluated together, so local fits are also batched on CUDA.
    Plan junctions(const std::vector<Move> &moves, bool derivatives) {
        Plan plan=pruning();
        std::unordered_map<uint64_t,int> prefix;
        int matrix=int(tree.order.size());
        for (const auto &move : moves) {
            int a=next(move.q), b=prev(move.q);
            if (tree.mate[a]/3!=move.path.front()/3) std::swap(a,b);
            int l=slot(b), r=-1, x=a;
            for (int exit : move.path) {
                uint64_t key=(uint64_t(move.q)<<32)|unsigned(x);
                auto entry=prefix.emplace(key,plan.slots);
                if (entry.second) plan.add(l,r,matrixId[x]);
                l=entry.first->second;
                int in=tree.mate[x];
                r=slot(next(exit)==in ? prev(exit) : next(exit));
                x=exit;
            }
            Send incident[3]={incoming(tree.mate[move.q],matrix),{-1,l,r,matrix+1,-1},
                              incoming(tree.mate[x],matrix+2)};
            int h=plan.slots;
            for (int i=0; i<3; ++i) {
                const auto &op=incident[i];
                plan.add(op.a,op.b,op.matrix,op.tip);
                if (derivatives)
                    plan.gradients.push_back({h+i,h+next(i),h+prev(i),op.matrix,op.tip});
            }
            plan.scores.push_back({h,h+1,h+2,-1});
            matrix+=3;
        }
        return plan;
    }

    // Each candidate has an independent objective. Use a shared line
    // search but retain the best point separately for each candidate.
    Vec localFit(const Plan &source, int stride, int iterations, int width,
                 Vec &lengths, const Vec &bias={}) {
        // A packed boundary has a different slot layout from pruning().
        // Give it a private cache generation for the entire line search.
        Plan packed;
        if (iterations) {
            packed=factor(source,width);
            ++version;
        }
        const Plan &plan=iterations ? packed : source;
        const int count=int(lengths.size())/width;
        const int base=int(tree.order.size());
        const double total=weight(stride);
        resizeMatrices(base+lengths.size());
        const Vec original=lengths;
        Vec x(lengths.size()), best(count,-std::numeric_limits<double>::infinity());
        for (size_t k=0; k<x.size(); ++k) x[k]=std::sqrt(std::max(minLength,lengths[k]));
        auto objective=[&](const Vec &z, Vec &g) {
            #pragma omp parallel for schedule(static) if(count>8)
            for (int k=0; k<int(z.size()); ++k) {
                prepareEdge(base+k,z[k]*z[k],iterations && plan.gradients[k].tip>=0,iterations);
            }
            Vec result=evaluate(plan,stride);
            double sum=0;
            for (int k=0; k<count; ++k) {
                double gain=result[1+k];
                for (int j=k*width; j<(k+1)*width; ++j) {
                    double offset=bias.empty() ? 0 : bias[j];
                    gain-=(z[j]*z[j]-original[j])*offset;
                    if (iterations) g[j]=-(result[1+count+2*j]-offset)*2*z[j]/total;
                }
                sum+=gain;
                if (gain>best[k]) {
                    best[k]=gain;
                    for (int j=k*width; j<(k+1)*width; ++j) lengths[j]=z[j]*z[j];
                }
            }
            return -sum/total;
        };
        minimize(x,iterations,0.001/total,x.size(),objective);
        if (iterations) ++version;
        return best;
    }

    void polish(std::vector<Move> &moves, int stride, int iterations) {
        Plan plan=junctions(moves,iterations!=0);
        Vec lengths;
        for (const auto &m : moves) lengths.insert(lengths.end(),m.lengths.begin(),m.lengths.end());
        Vec gain=localFit(plan,stride,iterations,3,lengths);
        for (size_t k=0; k<moves.size(); ++k) {
            moves[k].gain=gain[k];
            std::copy_n(lengths.data()+3*k,3,moves[k].lengths.begin());
        }
        std::stable_sort(moves.begin(),moves.end(),[](const Move &a,const Move &b){return a.gain>b.gain;});
    }

    // Evaluate both orientations of the central edge for each NNI. The
    // messages from outside the five branches stay unchanged throughout.
    std::array<int,5> quartet(int pick) const {
        int i=tree.order[pick/2], v=tree.mate[i];
        return {{next(i),pick%2 ? prev(v) : next(v),prev(i),pick%2 ? next(v) : prev(v),i}};
    }
    bool refineSplits(double &current, int stride, bool fine=false,
                      std::vector<bool> *active=nullptr) {
        Vec nni=neighbors(stride);
        std::vector<int> picks;
        for (int k=0; k<int(tree.order.size()); ++k)
            if (tree.order[k]/3>=tree.tips) {
                if (active && !active->empty()) {
                    const int i=tree.order[k];
                    if (!(*active)[i/3] && !(*active)[tree.mate[i]/3]) continue;
                }
                picks.push_back(2*k);
                picks.push_back(2*k+1);
            }
        if (picks.empty()) return false;
        std::stable_sort(picks.begin(),picks.end(),[&](int a,int b){return nni[a]>nni[b];});
        int width=int(std::ceil(std::sqrt(tree.tips)));
        int limit=fine ? width : 4*width;
        const bool sampled=!exhaustiveWalks(tree.tips,S);
        if (sampled && !fine) {
            // Include both alternatives independently whenever their
            // fixed-length likelihood loss is within two log site counts.
            double floor=-2*std::log(weight(stride));
            while (limit<int(picks.size()) && nni[picks[limit]]>=floor) ++limit;
        }
        if (int(picks.size())>limit) picks.resize(limit);
        log << "G4 five-branch candidates " << picks.size() << std::endl;
        Plan plan=pruning(), original=plan;
        Vec lengths;
        for (int k : picks) {
            auto q=quartet(k);
            int h=plan.slots, base=int(tree.order.size()+lengths.size());
            for (int i=0; i<5; ++i) {
                int e=q[i];
                // A collapsed central edge gives the same score on all
                // three topologies and a vanishing sqrt-length gradient.
                bool seed=i==4 && sampled;
                lengths.push_back(seed ? std::max(tree.length[e],1./model.sites) : tree.length[e]);
                // Orient the derivative at an internal receiving vertex.
                int tip=tree.mate[e]/3;
                original.gradients.push_back({slot(e),slot(next(e)),slot(prev(e)),matrixId[e],
                                              tip<tree.tips ? tip : -1});
                if (i==4) break;
                Send op=incoming(tree.mate[e],base+i);
                plan.add(op.a,op.b,op.matrix,op.tip);
                plan.gradients.push_back({h+i,h+(i^1),h+4+i/2,base+i,op.tip});
            }
            plan.add(h+2,h+3,base+4);
            plan.add(h,h+1,base+4);
            plan.gradients.push_back({h+4,h,h+1,base+4,-1});
            plan.scores.push_back({h+4,h,h+1,-1});
        }
        int local=std::max(stride,thin(std::max(kMinPilotPatterns,(fine ? 4 : 1)*kFiveBranchPatternBudget/width)));
        Vec bias;
        if (local!=stride) {
            // A pilot sample has a nonzero score even at the full-data
            // optimum. Subtract its linear term on the four outer edges
            // to avoid moving those lengths to fit sampling noise.
            // A restored or score-only state has no derivative table.
            #pragma omp parallel for schedule(static) if(tree.order.size()>32)
            for (int k=0; k<int(tree.order.size()); ++k)
                if (spectra.empty() && tree.order[k]/3<tree.tips) tipDerivative(k);
            Vec score=evaluate(original,local);
            for (size_t j=0; j<lengths.size(); ++j) bias.push_back(j%5==4 ? 0 : score[1+2*j]);
        }
        Vec gain=localFit(plan,local,7,5,lengths,bias);
        if (local!=stride) {
            plan.gradients.clear();
            gain=localFit(plan,stride,0,5,lengths);
        }
        std::vector<int> order(picks.size()), batch;
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return gain[a]>gain[b];});
        std::vector<bool> busy(tree.mate.size()/3);
        for (int j : order) {
            if (gain[j]<=kMinLogLkGain) break;
            auto q=quartet(picks[j]);
            bool conflict=false;
            for (int e : q) conflict|=busy[e/3] || busy[tree.mate[e]/3];
            if (conflict) continue;
            for (int e : q) busy[e/3]=busy[tree.mate[e]/3]=true;
            batch.push_back(j);
        }
        // Only quartets adjacent to a previously accepted move have
        // changed incident edges. Refit those first, then recheck globally.
        const double before=current;
        bool changed=accept(current,stride,int(batch.size()),[&](int k) {
            int j=batch[k];
            auto q=quartet(picks[j]);
            for (int i=0; i<5; ++i) tree.link(q[i],tree.mate[q[i]],lengths[5*j+i]);
            interchange(picks[j]);
        });
        if (changed && active) {
            if (current-before<Constants::treeLogLkDelta) active->clear();
            else active->swap(busy);
        }
        return changed;
    }

    void regraft(const Move &move) {
        const int a = next(move.q), b = prev(move.q);
        const int x = move.path.back(), y = tree.mate[x];
        tree.link(tree.mate[a], tree.mate[b], tree.length[a] + tree.length[b]);
        tree.link(move.q, tree.mate[move.q], move.lengths[0]);
        tree.link(a, x, move.lengths[1]);
        tree.link(b, y, move.lengths[2]);
    }

    // An accepted batch must improve the objective on the entire current
    // alignment (or on the pilot sample inside a provisional trajectory).
    // If interactions hurt, retry the leading move in isolation.
    template<class Change>
    bool accept(double &current, int stride, int count, Change change) {
        if (!count) return false;
        Tree saved=tree;
        for (int size=count; size>0; size=size>1 ? 1 : 0) {
            for (int i=0; i<size; ++i) change(i);
            tree.orient();
            prepare();
            double value=evaluate(pruning(false),stride)[0];
            if (value>current+kMinLogLkGain) {
                current=value;
                return true;
            }
            tree=saved;
        }
        prepare();
        return false;
    }

    std::vector<int> disjoint(const Vec &nni, bool uphill) const {
        std::vector<int> order;
        for (int k=0; k<int(tree.order.size()); ++k) if (tree.order[k]/3>=tree.tips) {
            int pick=2*k+(nni[2*k+1]>nni[2*k]);
            if (!uphill || nni[pick]>kMinLogLkGain) order.push_back(pick);
        }
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return nni[a]>nni[b];});
        std::vector<bool> busy(tree.mate.size()/3);
        std::vector<int> chosen;
        for (int k : order) {
            int i=tree.order[k/2], v=tree.mate[i];
            if (busy[i/3] || busy[v/3]) continue;
            busy[i/3]=busy[v/3]=true;
            chosen.push_back(k);
        }
        return chosen;
    }

    // Budget observed states, so gap-rich data receive more patterns.
    int thin(int target) const { return std::max(1,int(std::ceil(unique*coverage/target))); }

    bool sweep(double &current, int stride, const Vec &nni, int radius, int number) {
        const int width=int(std::ceil(std::sqrt(tree.tips)));
        // A larger sample on later partitions reduces the chance that
        // short or sparsely covered moves are missed on every pass.
        const bool sampled=!exhaustiveWalks(tree.tips,S);
        const int target=std::max(sampled ? 256*(number+1) : 128,kScreenPatternBudget/width);
        const int screenStride=std::max(stride,thin(target));
        auto moves=screen(nni,radius,screenStride,number);
        if (moves.empty()) return false;
        int local=std::max(stride,thin(std::max(1024,kPolishPatternBudget/width)));
        polish(moves,local,5);
        if (local!=stride) {
            int keep=std::max(2*width,tree.tips/8);
            if (int(moves.size())>keep) moves.resize(keep);
            polish(moves,stride,0);
        }
        std::vector<int> batch;
        std::vector<bool> busy(tree.mate.size()/3);
        for (int k=0; k<int(moves.size()); ++k) {
            const Move &m=moves[k];
            if (m.gain<=kMinLogLkGain) break;
            std::vector<int> nodes{m.q/3,tree.mate[m.q]/3,tree.mate[next(m.q)]/3,
                                   tree.mate[prev(m.q)]/3,tree.mate[m.path.back()]/3};
            for (int i : m.path) nodes.push_back(i/3);
            if (std::any_of(nodes.begin(),nodes.end(),[&](int i){return busy[i];})) continue;
            for (int i : nodes) busy[i]=true;
            batch.push_back(k);
        }
        return accept(current,stride,int(batch.size()),[&](int k){regraft(moves[batch[k]]);});
    }

    double climb(double current, int stride, int nniRounds, int sweeps, int radius) {
        int changes=0, number=0;
        while (nniRounds>0 || number<sweeps) {
            Vec nni=neighbors(stride);
            auto picks=disjoint(nni,true);
            if (nniRounds>0 && accept(current,stride,int(picks.size()),
                                      [&](int k){interchange(picks[k]);})) {
                --nniRounds;
                ++changes;
            } else if (number<sweeps && sweep(current,stride,nni,radius,number++)) {
                ++changes;
                log << "G4 SPR sweep " << number << " stride " << stride << " LogLk " << current << std::endl;
            } else if (changes) {
                current=fit(3,.01,stride);
                changes=0;
                continue;
            } else break;
            if (changes>=3) {
                current=fit(3,.01,stride);
                changes=0;
            }
        }
        return current;
    }

    void perturb(int trial, int stride) {
        auto weak=disjoint(neighbors(stride),false);
        int count=std::min(int(weak.size()),int(std::ceil(std::sqrt(tree.tips)/2)));
        for (int j=0; j<count; ++j) {
            int k=weak[(j+trial*count/2)%weak.size()];
            interchange(k^((trial+j)&1));
            int e=tree.order[k/2];
            tree.link(e,tree.mate[e],std::max(minLength,.5*tree.length[e]));
        }
        tree.orient();
    }
    // Keep each split's alternatives together. A device batch retains
    // contrasts across all resamples. On the host only a bounded band
    // of rows survives pruning. Replay the same column draws in either
    // case, leaving the process RNG advanced by exactly one bootstrap.
    Vec support(int replicates) {
        Vec result(tree.order.size(), -1);
        std::vector<int> split;
        for (int k=0; k<int(tree.order.size()); ++k)
            if (tree.order[k]/3>=tree.tips) split.push_back(k);
        const size_t band=size_t(64)<<20;
        // The contrast bank is shared across workers. A larger band
        // avoids replaying the whole tree and the identical draws for
        // every small set of splits. Bound the separate histogram below.
        const size_t contrasts=size_t(1)<<30;
        int capacity=std::max<size_t>(1,contrasts/(size_t(unique)*2*sizeof(double)));
#if USE_CUDA
        if (gpu && gpu->splitCapacity()) capacity=gpu->splitCapacity();
#endif
        if (!replicates) capacity=int(split.size());
        // One pattern-major histogram and one pair of sums per split.
        const int block=std::min<size_t>(32,std::max<size_t>(1,band/
            (size_t(unique)*sizeof(uint32_t)+2*split.size()*sizeof(double))));
        KnuthCheckpoint checkpoint;
        std::vector<uint32_t> counts(replicates ? size_t(unique)*block : 0);
        for (int begin=0; begin<int(split.size()); begin+=capacity) {
            const int count=std::min(capacity,int(split.size())-begin);
            Plan plan=pruning();
            for (int j=0; j<count; ++j)
                alternatives(plan,tree.order[split[begin+j]]);
            Vec delta, sums=evaluate(plan,1,replicates ? &delta : nullptr);
            for (int j=0; j<count; ++j) {
                const double gain=std::max(sums[1+2*j],sums[2+2*j]);
                if (gain>Constants::treeLogLkDelta) {
                    ++model.badSplits;
                    model.worstDelta=std::max(model.worstDelta,gain);
                }
                result[split[begin+j]]=0;
            }
            if (!replicates) break;
            if (begin) checkpoint.restore();
            Vec draws(size_t(count)*2*block);
            for (int first=0; first<replicates; first+=block) {
                const int size=std::min(block,replicates-first);
                std::fill(counts.begin(),counts.end(),0);
                for (int r=0; r<size; ++r)
                    for (int t=0; t<model.sites; ++t) {
                        int col=std::min(model.sites-1,int(knuth_rand()*model.sites));
                        ++counts[size_t(patterns.id[col])*block+r];
                    }
#if USE_CUDA
                if (delta.empty()) gpu->bootstrap(count,counts.data(),block,draws.data());
                else
#endif
                {
                    std::fill(draws.begin(),draws.end(),0.);
                    #pragma omp parallel for schedule(static)
                    for (int i=0; i<2*count; ++i) {
                        const double *d=delta.data()+size_t(i)*unique;
                        double *out=draws.data()+size_t(i)*block;
                        for (int p=0; p<unique; ++p) {
                            #pragma omp simd
                            for (int r=0; r<block; ++r) out[r]+=d[p]*counts[size_t(p)*block+r];
                        }
                    }
                }
                for (int j=0; j<count; ++j) {
                    const double gap=-std::max(sums[1+2*j],sums[2+2*j]);
                    if (gap<=0) continue;
                    const double *a=draws.data()+size_t(2*j)*block, *b=a+block;
                    for (int r=0; r<size; ++r) {
                        double x=a[r]-sums[1+2*j], y=b[r]-sums[2+2*j];
                        const double high=std::max(x,y), low=std::min(x,y);
                        result[split[begin+j]]+=std::max(high,0.)-std::max(low,std::min(0.,high))<gap;
                    }
                }
            }
        }
        if (replicates) for (int k : split) result[k]/=replicates;
        return result;
    }

    // The three cut partitions share weak edges and long stems.
    // Interleave each partition with NNI and a length update.
    // Optimizing the whole topology on a second, thinned alignment
    // would undo the warm start before the full-data acceptance test.
    double rotatingSearch(int rounds, int radius) {
        double current=fit(9,.01);
        log << "G4 initial LogLk " << current << " alpha " << alpha << " stride 1" << std::endl;
        const int passes=std::min(cutPartitions,rounds);
        for (int j=0; j<passes; ++j) {
            auto nni=neighbors(1);
            auto picks=disjoint(nni,true);
            if (accept(current,1,int(picks.size()),[&](int k){interchange(picks[k]);})) {
                log << "G4 NNI pass " << j+1 << " LogLk " << current << std::endl;
                nni=neighbors(1);
            }
            if (sweep(current,1,nni,radius,j))
                log << "G4 SPR sweep " << j+1 << " stride 1 LogLk " << current << std::endl;
            if (j+1<passes) current=fit(3,.01);
        }
        current=fit(5,.005);
        if (refineSplits(current,1))
            log << "G4 five-branch NNI LogLk " << current << std::endl;
        // A changed quartet exposes new regraft locations. Finish the
        // second rotation even when one partition has no improving cut.
        for (int j=0; j<passes; ++j)
            if (sweep(current,1,neighbors(1),radius,j))
                log << "G4 SPR revisit " << j+1 << " stride 1 LogLk " << current << std::endl;
        log << "G4 incumbent LogLk " << current << std::endl;
        return current;
    }

    double completeSearch(int rounds, int radius) {
        int n=tree.tips;
        const double work=double(n)*unique*S*S;
        const int trials=std::min(3,int(std::ceil(std::sqrt(kPerturbationWorkBudget/work))));
        const int pilot=thin(std::max(kMinPilotPatterns,int(kPilotPatternBudget/std::sqrt(n))));
        int sweeps=radius && rounds ? std::min(rounds,2+trials) : 0;
        double current=fit(9,.01,pilot);
        log << "G4 initial LogLk " << current << " alpha " << alpha << " stride " << pilot << std::endl;
        if (sweeps && double(n)*n<=kBioNJStartWorkBudget/(S*S)) {
            Tree old=tree;
            double shape=alpha;
            tree=distanceStart();
            double alternate=fit(8,.01,pilot);
            alternate=climb(alternate,pilot,2,0,radius);
            log << "G4 BioNJ LogLk " << alternate << std::endl;
            Tree other=std::move(tree);
            double otherShape=alpha;
            tree=std::move(old);
            alpha=shape;
            prepare();
            current=climb(current,pilot,2,0,radius);
            if (alternate>current) {
                tree=std::move(other);
                alpha=otherShape;
                current=alternate;
                prepare();
            }
        }
        current=climb(current,pilot,rounds,sweeps,radius);
        if (pilot>1) {
            current=fit(5,.01);
            current=climb(current,1,rounds,sweeps ? 2 : 0,radius);
        }
        current=fit(5,.005);
        std::vector<bool> active;
        for (int j=0; j<rounds; ++j) {
            const double before=current;
            if (!refineSplits(current,1,false,&active)) {
                if (!active.empty()) {
                    active.clear();
                    continue;
                }
                // Exchange breadth for depth before declaring a local
                // optimum on a pilot-ranked set of alternative splits.
                if (thin(std::max(kMinPilotPatterns,kFiveBranchPatternBudget/int(std::ceil(std::sqrt(n)))))==1 ||
                    !refineSplits(current,1,true)) break;
            }
            log << "G4 five-branch NNI LogLk " << current << std::endl;
            if (current-before<Constants::treeLogLkDelta) break;
        }
        log << "G4 incumbent LogLk " << current << std::endl;
        for (int t=0; sweeps && t<trials; ++t) {
            Tree saved=tree;
            double shape=alpha;
            perturb(t,1);
            double other=fit(2,.01);
            other=climb(other,1,std::min(4,rounds),1,radius);
            other=fit(2,.01);
            log << "G4 perturbation " << t+1 << " LogLk " << other << std::endl;
            if (other>current+kMinLogLkGain) current=other;
            else {
                tree=std::move(saved);
                alpha=shape;
                prepare();
            }
        }
        return current;
    }

public:
    Search(GammaTree &in, std::ostream &out) :
            model(in), tree(in), patterns(in), log(out),
            matrixId(tree.mate.size()), unique(patterns.weight.size()), tiles((unique+lanes-1)/lanes) {
        size_t observed=0;
        #pragma omp parallel for reduction(+:observed) schedule(static) if(patterns.code.size()>64)
        for (int i=0; i<int(patterns.code.size()); ++i)
            observed+=std::count_if(patterns.code[i].begin(),patterns.code[i].end(),[](unsigned char x){return x<S;});
        // With sampled cuts, spend the saved work on observed patterns.
        coverage=exhaustiveWalks(tree.tips,S) ? 1.0 :
                 double(observed)/(unique*double(tree.tips));
        for (int i=0; i<S; ++i)
            for (int j=0; j<S; ++j) columnsT[j][i]=kernel.basis[i][j]=model.basis[i][j];
        P q;
        matrix(q,0,true);
        std::copy_n(model.frequency,S,kernel.pi);
        for (int i=0; i<S; ++i) std::copy_n(q.a[0][i],S,kernel.q[i]);
#if USE_CUDA
        if (model.cuda) gpu.reset(new Device<S>(patterns.code,patterns.weight));
#endif
    }

    void run(int rounds, int radius, int replicates) {
        const auto precision=log.precision();
        log << "G4 patterns " << unique << "/" << model.sites << std::setprecision(12) << std::endl;
        const bool rotating=rounds && radius && !exhaustiveWalks(tree.tips,S);
        double current=rotating ? rotatingSearch(rounds,radius) : completeSearch(rounds,radius);
        current=fit(6,.001);
        log << "G4 final LogLk " << current << " alpha " << alpha << std::setprecision(precision) << std::endl;
        Vec sh=support(replicates);
        model.edges.clear();
        for (size_t k=0; k<tree.order.size(); ++k) {
            int i=tree.order[k];
            model.edges.push_back({i/3,tree.mate[i]/3,tree.length[i],sh[k]});
        }
    }
};
}

void GammaTree::refine(int rounds, int radius, int replicates, std::ostream &log) {
    if (states == 4) Search<4>(*this,log).run(rounds, radius, replicates);
    else Search<20>(*this,log).run(rounds, radius, replicates);
}
}
