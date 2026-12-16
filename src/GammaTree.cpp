#include <limits>
#include <omp.h>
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
}

int GammaTree::fullWalkLimit(int states) {
    return int(std::cbrt(4e9/(states*states)));
}

// Budget a single 64-pattern directional tile and the two full
// per-pattern NNI contrasts retained for resampling. Use the column
// count as an upper bound before pattern compression. The limits are
// independent of the selected device, free memory and worker count.
bool GammaTree::fits(int tips, int sites, int states) {
    const double messages = 3.0*(tips-2)*(4*states+4)*g4::group;
    const double contrasts = 2.0*(tips-3)*sites;
    return messages*sizeof(double) <= (size_t(4)<<30) &&
           contrasts*sizeof(double) <= (size_t(2)<<30);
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

namespace {
using Vec = std::vector<double>;
constexpr int lanes = 8;
using namespace g4;
constexpr double minLength = Constants::MLMinBranchLengthDouble;

struct Patterns {
    std::vector<int> id, weight;
    std::vector<std::vector<unsigned char>> code;
    explicit Patterns(const GammaTree &t) : id(t.sites), code(t.leaves.size()) {
        // Equality is checked on the entire column, including missing data.
        // The iteration order of the hash table never enters a sum.
        std::unordered_map<std::string, int> seen;
        std::string col(t.leaves.size(), ' ');
        for (int p = 0; p < t.sites; ++p) {
            for (size_t i = 0; i < col.size(); ++i) col[i] = t.leaves[i][p];
            auto entry = seen.emplace(col, int(weight.size()));
            if (entry.second) {
                weight.push_back(0);
                for (size_t i = 0; i < col.size(); ++i) code[i].push_back(col[i]);
            }
            id[p] = entry.first->second;
            ++weight[id[p]];
        }
        for (auto &row : code) row.resize((weight.size() + lanes - 1) / lanes * lanes, 127);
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
                 std::min(5.0, std::max(1.0 / in.sites, e.length)));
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
double minimize(Vec &x, int iterations, double tolerance, size_t branches, Objective eval) {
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
            scale = dot(b.s, b.y) / dot(b.y, b.y);
        }
        for (auto &v : p) v *= scale;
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

template<int S> struct Message {
    alignas(64) double v[4][S][lanes];
    int exponent[4][lanes];

    void tip(const unsigned char *row, const Matrix<S> &p) {
        for (auto &e : exponent) std::fill_n(e, lanes, 0);
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < lanes; ++j)
                    v[c][i][j] = row[j] < S ? p.a[c][i][row[j]] : 1;
    }
    // Evaluate P(t) (A .* B) for eight patterns. Each lane is a separate
    // pattern, so changing SIMD width cannot reassociate a state sum.
    void send(const Message &a, const Message *b, const Matrix<S> &p) {
        for (int c = 0; c < 4; ++c) {
            alignas(64) double product[S][lanes];
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < lanes; ++j)
                    product[k][j] = a.v[c][k][j] * (b ? b->v[c][k][j] : 1);
            for (int i = 0; i < S; ++i) {
                alignas(64) double y[lanes] = {};
                for (int k = 0; k < S; ++k) {
                    #pragma omp simd
                    for (int j = 0; j < lanes; ++j) y[j] += p.a[c][i][k] * product[k][j];
                }
                std::copy_n(y, lanes, v[c][i]);
            }
            double hi[lanes]={};
            for (int i=0; i<S; ++i)
                for (int j=0; j<lanes; ++j) hi[j]=std::max(hi[j],v[c][i][j]);
            for (int j=0; j<lanes; ++j) {
                int e=shifts(hi[j]);
                exponent[c][j]=a.exponent[c][j]+(b ? b->exponent[c][j] : 0)+e;
                if (e)
                    for (int i=0; i<S; ++i) v[c][i][j]*=scale(e);
            }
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
    size_t version = 0, cached = 0;
    int cachedStride = 0;
    using Storage = std::vector<M,boost::alignment::aligned_allocator<M,64>>;
    Storage cache;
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
    void matrix(P &p, double t, bool derivative = false) const {
        for (int c = 0; c < (derivative ? 1 : 4); ++c) {
            double e[S];
            for (int i = 0; i < S; ++i)
                e[i] = derivative ? model.eigenvalue[i] : std::expm1(model.eigenvalue[i] * rates[c] * t);
            for (int i = 0; i < S; ++i) {
                double *row = p.a[c][i];
                std::fill_n(row, S, 0.0);
                for (int k = 0; k < S; ++k) {
                    double f = model.basis[i][k] * e[k] / model.frequency[i];
                    #pragma omp simd
                    for (int j = 0; j < S; ++j) row[j] += f * model.basis[j][k];
                }
                double diag = derivative ? 0 : 1;
                for (int j = 0; j < S; ++j) if (i != j) diag -= row[j];
                row[i] = diag;
            }
        }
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

    void prepare() {
        ++version;
        transition.resize(tree.order.size());
        derivative.resize(tree.order.size());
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
            matrix(transition[k], tree.length[i]);
            if (i/3 < tree.tips) tipDerivative(k);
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
        if (both) {
            for (int i : tree.order) if (i/3 >= tree.tips) send(tree.mate[i]);
            plan.prefix = int(plan.sends.size());
            plan.base = plan.slots;
            plan.matrices = int(tree.order.size());
        }
        int r = slot(3*tree.root);
        plan.scores.push_back({r,r+1,r+2,-1});
        return plan;
    }

    struct Mixture {
        int common[lanes];
        double weight[4][lanes];
        Mixture(const M &a, const M &b, const M &c, const M *d=nullptr) {
            for (int j=0; j<lanes; ++j) {
                int exp[4];
                for (int r=0; r<4; ++r)
                    exp[r]=a.exponent[r][j]+b.exponent[r][j]+c.exponent[r][j]+
                           (d ? d->exponent[r][j] : 0);
                common[j]=*std::min_element(exp,exp+4);
                for (int r=0; r<4; ++r) weight[r][j]=scale(common[j]-exp[r]);
            }
        }
    };

    void scores(const M &a, const M &b, const M &c, const M *d, double *out) const {
        Mixture mix(a,b,c,d);
        alignas(64) double sum[lanes] = {};
        for (int r=0; r<4; ++r)
            for (int i=0; i<S; ++i)
                for (int j=0; j<lanes; ++j)
                    sum[j] += kernel.pi[i]*a.v[r][i][j]*b.v[r][i][j]*c.v[r][i][j]*
                              (d ? d->v[r][i][j] : 1)*mix.weight[r][j];
        for (int j=0; j<lanes; ++j)
            out[j] = deterministic_log(0.25*sum[j]) - logScale*mix.common[j];
    }

    struct Messages {
        M *base, *scratch;
        int fixed;
        M &operator[](int i) const { return i<fixed ? base[i] : scratch[i-fixed]; }
    };

    void gradient(const Derivative &op, Messages m, int p, double *out, double *shape) const {
        const M &a=m[op.a], &b=m[op.b], &d=m[op.c];
        Mixture mix(a,b,d);
        alignas(64) double den[lanes]={}, num[lanes]={}, da[lanes]={};
        const unsigned char *code = op.tip < 0 ? nullptr : patterns.code[op.tip].data()+p;
        for (int c=0; c<4; ++c) {
            alignas(64) double g[lanes]={};
            for (int i=0; i<S; ++i) {
                alignas(64) double change[lanes]={};
                if (code) {
                    const double *row = derivative[op.matrix].a[c][i];
                    for (int j=0; j<lanes; ++j) change[j] = code[j]<S ? row[code[j]] : 0;
                } else {
                    for (int k=0; k<S; ++k) {
                        #pragma omp simd
                        for (int j=0; j<lanes; ++j) change[j] += kernel.q[i][k]*a.v[c][k][j];
                    }
                }
                for (int j=0; j<lanes; ++j) {
                    const double rest = kernel.pi[i]*b.v[c][i][j]*d.v[c][i][j];
                    den[j] += a.v[c][i][j]*rest*mix.weight[c][j];
                    g[j] += change[j]*rest;
                }
            }
            for (int j=0; j<lanes; ++j) {
                num[j] += rates[c]*g[j]*mix.weight[c][j];
                da[j] += dr[c]*g[j]*mix.weight[c][j];
            }
        }
        for (int j=0; j<lanes; ++j) {
            out[j] = num[j]/den[j];
            shape[j] = da[j]/den[j];
        }
    }

    // Reuse the directional prefix when screening and polishing on the
    // same patterns. Every change in lengths, topology or alpha increments
    // version. Wide full-data passes stream through one tile per worker.
    void cpu(const Plan &plan, int stride, int samples, double *partial, double *delta) {
        const int blocks = (samples+group-1)/group;
        const size_t entries = size_t(plan.base)*((samples+lanes-1)/lanes);
        const bool keep = entries && entries*sizeof(M) <= (size_t(2)<<30);
        const bool reuse = keep && cached==version && cachedStride==stride;
        if (keep && !reuse) {
            cache.resize(entries);
            cached = version;
            cachedStride = stride;
        }
        const int grain = blocks<omp_get_max_threads() ? lanes : group;
        const int tasks = (samples+grain-1)/grain;
        Vec scratch(grain==lanes ? size_t(tasks)*plan.rows() : 0);
        workers.resize(omp_get_max_threads());
        #pragma omp parallel if(tasks>1)
        {
            Vec local(plan.rows());
            Storage &temp=workers[omp_get_thread_num()];
            int slots=plan.slots-(keep ? plan.base : 0);
            if (int(temp.size())<slots) temp.resize(slots);
            #pragma omp for schedule(static)
            for (int task=0; task<tasks; ++task) {
                double *row = (grain==lanes ? scratch.data() : partial) + size_t(task)*plan.rows();
                for (int pos=task*grain; pos<std::min(samples,(task+1)*grain); pos+=lanes) {
                    const int p=pos*stride;
                    M *base=keep ? cache.data()+size_t(pos/lanes)*plan.base : nullptr;
                    Messages m{base,temp.data(),keep ? plan.base : 0};
                    for (int k=reuse ? plan.prefix : 0; k<int(plan.sends.size()); ++k) {
                        const Send &op=plan.sends[k];
                        if (op.tip>=0)
                            m[op.out].tip(patterns.code[op.tip].data()+p,transition[op.matrix]);
                        else m[op.out].send(m[op.a],op.b<0 ? nullptr : &m[op.b],transition[op.matrix]);
                    }
                    double root[lanes]={}, value[lanes], da[lanes];
                    std::fill(local.begin(),local.end(),0.);
                    int k=0;
                    for (const auto &s : plan.scores) {
                        scores(m[s.a],m[s.b],m[s.c],s.d<0 ? nullptr : &m[s.d],value);
                        if (!k) std::copy_n(value,lanes,root);
                        for (int j=0; j<lanes && pos+j<samples; ++j) {
                            double v=k ? value[j]-root[j] : value[j];
                            local[k] += v*patterns.weight[p+j];
                            if (delta && k) delta[size_t(k-1)*unique+p+j]=v;
                        }
                        ++k;
                    }
                    for (const auto &op : plan.gradients) {
                        gradient(op,m,p,value,da);
                        for (int j=0; j<lanes && pos+j<samples; ++j) {
                            local[k] += value[j]*patterns.weight[p+j];
                            local[k+1] += da[j]*patterns.weight[p+j];
                        }
                        k+=2;
                    }
                    for (int j=0; j<plan.rows(); ++j) row[j]+=local[j];
                }
            }
        }
        if (grain==lanes)
            for (int i=0; i<tasks; ++i)
                for (int k=0; k<plan.rows(); ++k)
                    partial[size_t(i*lanes/group)*plan.rows()+k]+=scratch[size_t(i)*plan.rows()+k];
    }

    int samplesFor(int stride) const {
        int last = ((tiles-1)/stride)*lanes;
        return last+std::min(lanes,unique-last*stride);
    }
    Vec evaluate(const Plan &plan, int stride, Vec *delta=nullptr) {
        const int samples=samplesFor(stride), blocks=(samples+group-1)/group;
        if (delta) delta->resize(size_t(plan.scores.size()-1)*unique);
        double *dst = delta ? delta->data() : nullptr;
        Vec partial(size_t(blocks)*plan.rows());
#if USE_CUDA
        if (gpu) gpu->evaluate(plan,kernel,transition,derivative,stride,samples,version,partial.data(),dst);
        else
#endif
            cpu(plan,stride,samples,partial.data(),dst);
        Vec result(plan.rows());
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
            prepare();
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
        double f=minimize(x,iterations,tolerance/total,tree.order.size(),objective);
        if (x!=applied) apply(x);
        return -f*total;
    }

    Vec neighbors(Vec *delta=nullptr, int stride=1) {
        Plan plan=pruning();
        for (int i : tree.order) {
            if (i/3<tree.tips) continue;
            int v=tree.mate[i];
            for (int c : {next(v),prev(v)}) {
                int h=plan.add(slot(next(i)),slot(c),matrixId[i]);
                plan.scores.push_back({h,slot(prev(i)),slot(c==next(v) ? prev(v) : next(v)),-1});
            }
        }
        Vec scores=evaluate(plan,stride,delta), result(2*tree.order.size());
        int j=1;
        for (size_t k=0; k<tree.order.size(); ++k)
            if (tree.order[k]/3>=tree.tips)
                for (int side=0; side<2; ++side) result[2*k+side]=scores[j++];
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
        const bool exhaustive=n<=GammaTree::fullWalkLimit(S);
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
        int walks=0, visited=0, deepest=0;
        auto flush=[&]() {
            if (visits.empty()) return;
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
                if (!exhaustive && !weak && !stem && (q/3+sweep)%3) continue;
                int b=a==next(q) ? prev(q) : next(q);
                int budget=exhaustive ? n : (stem ? std::max(width,local) : local);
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
                if (int(visits.size())>=std::max(2048,4*n)) flush();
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
    Vec localFit(const Plan &plan, int stride, int iterations, int width,
                 Vec &lengths, const Vec &bias={}) {
        const int count=int(lengths.size())/width;
        const int base=int(tree.order.size());
        const double total=weight(stride);
        transition.resize(base+lengths.size());
        derivative.resize(transition.size());
        const Vec original=lengths;
        Vec x(lengths.size()), best(count,-std::numeric_limits<double>::infinity());
        for (size_t k=0; k<x.size(); ++k) x[k]=std::sqrt(std::max(minLength,lengths[k]));
        auto objective=[&](const Vec &z, Vec &g) {
            #pragma omp parallel for schedule(static) if(count>8)
            for (int k=0; k<int(z.size()); ++k) {
                matrix(transition[base+k],z[k]*z[k]);
                if (iterations && plan.gradients[k].tip>=0) tipDerivative(base+k);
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
    bool refineSplits(double &current, int stride, bool fine=false) {
        Vec nni=neighbors(nullptr,stride);
        std::vector<int> picks;
        for (int k=0; k<int(tree.order.size()); ++k)
            if (tree.order[k]/3>=tree.tips) {
                picks.push_back(2*k);
                picks.push_back(2*k+1);
            }
        std::stable_sort(picks.begin(),picks.end(),[&](int a,int b){return nni[a]>nni[b];});
        int width=int(std::ceil(std::sqrt(tree.tips)));
        int limit=fine ? width : 4*width;
        const bool sampled=tree.tips>GammaTree::fullWalkLimit(S);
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
        int local=std::max(stride,thin(std::max(4096,(fine ? 4 : 1)*196608/width)));
        Vec bias;
        if (local!=stride) {
            // A pilot sample has a nonzero score even at the full-data
            // optimum. Subtract its linear term on the four outer edges
            // to avoid moving those lengths to fit sampling noise.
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
            if (gain[j]<=.001) break;
            auto q=quartet(picks[j]);
            bool conflict=false;
            for (int e : q) conflict|=busy[e/3] || busy[tree.mate[e]/3];
            if (conflict) continue;
            for (int e : q) busy[e/3]=busy[tree.mate[e]/3]=true;
            batch.push_back(j);
        }
        return accept(current,stride,int(batch.size()),[&](int k) {
            int j=batch[k];
            auto q=quartet(picks[j]);
            for (int i=0; i<5; ++i) tree.link(q[i],tree.mate[q[i]],lengths[5*j+i]);
            interchange(picks[j]);
        });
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
            if (value>current+0.001) {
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
            if (!uphill || nni[pick]>.001) order.push_back(pick);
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
        const bool sampled=tree.tips>GammaTree::fullWalkLimit(S);
        const int target=std::max(sampled ? 256*(number+1) : 128,8192/width);
        const int screenStride=std::max(stride,thin(target));
        auto moves=screen(nni,radius,screenStride,number);
        if (moves.empty()) return false;
        int local=std::max(stride,thin(std::max(1024,65536/width)));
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
            if (m.gain<=.001) break;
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
            Vec nni=neighbors(nullptr,stride);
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
            } else if (number<sweeps && tree.tips>GammaTree::fullWalkLimit(S)) {
                // A quiet partition does not imply that the other cuts
                // have been visited.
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
        auto weak=disjoint(neighbors(nullptr,stride),false);
        int count=std::min(int(weak.size()),int(std::ceil(std::sqrt(tree.tips)/2)));
        for (int j=0; j<count; ++j) {
            int k=weak[(j+trial*count/2)%weak.size()];
            interchange(k^((trial+j)&1));
            int e=tree.order[k/2];
            tree.link(e,tree.mate[e],std::max(minLength,.5*tree.length[e]));
        }
        tree.orient();
    }
    // Center the two log-likelihood differences against the incumbent.
    // Original columns are drawn with replacement, then pooled by pattern.
    // Streaming batches bound memory independently of the replicate count.
    Vec support(int replicates) {
        Vec result(tree.order.size(), -1);
        Vec delta;
        Vec sums = neighbors(replicates ? &delta : nullptr);
        std::vector<int> split;
        for (size_t k = 0; k < tree.order.size(); ++k) {
            if (tree.order[k]/3 < tree.tips) continue;
            const double gain = std::max(sums[2*k], sums[2*k+1]);
            if (gain > Constants::treeLogLkDelta) {
                ++model.badSplits;
                model.worstDelta = std::max(model.worstDelta, gain);
            }
            split.push_back(int(k));
            result[k] = 0;
        }
        if (!replicates) return result;
        constexpr int block = 32;
        std::vector<uint32_t> counts(size_t(unique)*block);
        for (int first = 0; first < replicates; first += block) {
            const int size = std::min(block, replicates - first);
            std::fill(counts.begin(), counts.end(), 0);
            for (int r = 0; r < size; ++r)
                for (int t = 0; t < model.sites; ++t) {
                    int col = std::min(model.sites-1, int(knuth_rand()*model.sites));
                    ++counts[size_t(patterns.id[col])*block+r];
                }
            Vec draws(split.size()*2*block);
#if USE_CUDA
            if (gpu) gpu->bootstrap(int(split.size()),first ? nullptr : delta.data(),counts.data(),block,draws.data());
            else
#endif
            {
                #pragma omp parallel for schedule(static)
                for (int i=0; i<int(split.size())*2; ++i) {
                    const double *d=delta.data()+size_t(i)*unique;
                    double *out=draws.data()+i*block;
                    for (int p=0; p<unique; ++p) {
                        #pragma omp simd
                        for (int r=0; r<block; ++r) out[r]+=d[p]*counts[size_t(p)*block+r];
                    }
                }
            }
            for (int i=0; i<int(split.size()); ++i) {
                const int k=split[i];
                const double gap=-std::max(sums[2*k],sums[2*k+1]);
                if (gap<=0) continue;
                const double *a=draws.data()+2*i*block, *b=a+block;
                for (int r = 0; r < size; ++r) {
                    double x = a[r] - sums[2*k], y = b[r] - sums[2*k+1];
                    const double high = std::max(x,y), low = std::min(x,y);
                    result[k] += std::max(high,0.0) - std::max(low,std::min(0.0,high)) < gap;
                }
            }
        }
        for (int k : split) result[k] /= replicates;
        return result;
    }

public:
    Search(GammaTree &in, std::ostream &out) :
            model(in), tree(in), patterns(in), log(out), transition(tree.order.size()),
            matrixId(tree.mate.size()), unique(patterns.weight.size()), tiles((unique+lanes-1)/lanes) {
        size_t observed=0;
        for (const auto &row : patterns.code)
            observed+=std::count_if(row.begin(),row.end(),[](unsigned char x){return x<S;});
        // With sampled cuts, spend the saved work on observed patterns.
        coverage=tree.tips<=GammaTree::fullWalkLimit(S) ? 1.0 :
                 double(observed)/(unique*double(tree.tips));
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
        int n=tree.tips;
        const double work=double(n)*unique*S*S;
        const int trials=std::min(3,int(std::ceil(std::sqrt(4e7/work))));
        const int pilot=thin(std::max(4096,int(131072/std::sqrt(n))));
        int sweeps=radius && rounds ? std::min(rounds,2+trials) : 0;
        double current=fit(9,.01,pilot);
        log << "G4 initial LogLk " << current << " alpha " << alpha << " stride " << pilot << std::endl;
        if (sweeps && double(n)*n<=4e8/(S*S)) {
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
        for (int j=0; j<rounds; ++j) {
            if (!refineSplits(current,1)) {
                // Exchange breadth for depth before declaring a local
                // optimum on a pilot-ranked set of alternative splits.
                if (thin(std::max(4096,196608/int(std::ceil(std::sqrt(n)))))==1 ||
                    !refineSplits(current,1,true)) break;
            }
            log << "G4 five-branch NNI LogLk " << current << std::endl;
        }
        log << "G4 incumbent LogLk " << current << std::endl;
        for (int t=0; sweeps && t<trials; ++t) {
            Tree saved=tree;
            double shape=alpha;
            perturb(t,1);
            double other=fit(2,.01);
            // Complete a rotation after the quartet fits have changed
            // which neighboring components can be profitably moved.
            int passes=n>GammaTree::fullWalkLimit(S) ? std::min(3,sweeps) : 1;
            other=climb(other,1,std::min(4,rounds),passes,radius);
            if (passes>1) refineSplits(other,1);
            other=fit(2,.01);
            log << "G4 perturbation " << t+1 << " LogLk " << other << std::endl;
            if (other>current+.001) current=other;
            else {
                tree=std::move(saved);
                alpha=shape;
                prepare();
            }
        }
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
