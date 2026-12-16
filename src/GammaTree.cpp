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
constexpr double logScale = 256 * 0.69314718055994530942;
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

template<int S> struct Matrix {
    double a[4][S][S];
};
template<int S> struct Message {
    double v[4][S][lanes];
    int exponent[lanes];

    void normalize() {
        // The power of two must be common to *all* four classes at a site.
        double hi[lanes] = {};
        for (auto &cat : v)
            for (auto &state : cat)
                for (int j = 0; j < lanes; ++j) hi[j] = std::max(hi[j], state[j]);
        for (int j = 0; j < lanes; ++j) {
            if (hi[j] < std::ldexp(1.0,-256)) {
                ++exponent[j];
                for (auto &cat : v)
                    for (auto &state : cat) state[j] *= std::ldexp(1.0,256);
            }
        }
    }
    void tip(const unsigned char *row, const Matrix<S> &p) {
        std::fill_n(exponent, lanes, 0);
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < lanes; ++j)
                    v[c][i][j] = row[j] < S ? p.a[c][i][row[j]] : 1;
    }
    // Evaluate P(t) (A .* B) for eight patterns. Each lane is a separate
    // pattern, so changing SIMD width cannot reassociate a state sum.
    void send(const Message &a, const Message *b, const Matrix<S> &p) {
        for (int j = 0; j < lanes; ++j)
            exponent[j] = a.exponent[j] + (b ? b->exponent[j] : 0);
        for (int c = 0; c < 4; ++c) {
            double product[S][lanes];
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < lanes; ++j)
                    product[k][j] = a.v[c][k][j] * (b ? b->v[c][k][j] : 1);
            for (int i = 0; i < S; ++i) {
                double y[lanes] = {};
                for (int k = 0; k < S; ++k) {
                    #pragma omp simd
                    for (int j = 0; j < lanes; ++j) y[j] += p.a[c][i][k] * product[k][j];
                }
                std::copy_n(y, lanes, v[c][i]);
            }
        }
        normalize();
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
    double generator[S][S];
    std::vector<P> transition;
    std::vector<int> matrixId;
    int unique, tiles;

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

    void prepare() {
        double up[4], down[4];
        const double h = 1e-5;
        gammaMeans(alpha, rates);
        gammaMeans(alpha * std::exp(h), up);
        gammaMeans(alpha * std::exp(-h), down);
        for (int c = 0; c < 4; ++c) dr[c] = (up[c] - down[c]) / (2*h);
        const int count = int(tree.order.size());
        #pragma omp parallel for schedule(static) if(count > 32)
        for (int k = 0; k < count; ++k) {
            const int i = tree.order[k];
            matrixId[i] = matrixId[tree.mate[i]] = k;
            matrix(transition[k], tree.length[i]);
        }
    }

    void propagate(M &out, const M *msg, int i, int p, const P &mat) const {
        if (i / 3 < tree.tips) out.tip(patterns.code[i/3].data() + p, mat);
        else out.send(msg[next(i)], &msg[prev(i)], mat);
    }

    void messages(M *msg, int p) const {
        for (auto k = tree.order.rbegin(); k != tree.order.rend(); ++k)
            propagate(msg[tree.mate[*k]], msg, *k, p, transition[matrixId[*k]]);
        for (int i : tree.order)
            if (i / 3 >= tree.tips)
                propagate(msg[i], msg, tree.mate[i], p, transition[matrixId[i]]);
    }

    void scores(const M &a, const M &b, const M &d, double *out) const {
        double sum[lanes] = {};
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < lanes; ++j)
                    sum[j] += model.frequency[i] * a.v[c][i][j] * b.v[c][i][j] * d.v[c][i][j];
        for (int j = 0; j < lanes; ++j)
            out[j] = std::log(0.25 * sum[j]) - logScale * (a.exponent[j] + b.exponent[j] + d.exponent[j]);
    }

    // dP/dt = r Q P. At a receiving vertex the product of the other
    // two incoming messages is independent of the edge being differentiated.
    // Chain the four category derivatives into one derivative for log(alpha).
    double gradient(const M &a, const M &b, const M &d, int p, double t, double &shape) const {
        double den[lanes] = {}, num[lanes] = {}, da[lanes] = {};
        for (int c = 0; c < 4; ++c) {
            double g[lanes] = {};
            for (int i = 0; i < S; ++i) {
                double change[lanes] = {};
                for (int k = 0; k < S; ++k) {
                    #pragma omp simd
                    for (int j = 0; j < lanes; ++j) change[j] += generator[i][k] * a.v[c][k][j];
                }
                for (int j = 0; j < lanes; ++j) {
                    const double rest = model.frequency[i] * b.v[c][i][j] * d.v[c][i][j];
                    den[j] += a.v[c][i][j] * rest;
                    g[j] += change[j] * rest;
                }
            }
            for (int j = 0; j < lanes; ++j) {
                num[j] += rates[c] * g[j];
                da[j] += dr[c] * g[j];
            }
        }
        double result = 0;
        for (int j = 0; j < lanes && p+j < unique; ++j) {
            const double w = patterns.weight[p+j] / den[j];
            result += w * num[j];
            shape += w * da[j] * t;
        }
        return result;
    }

    // A bounded number of fixed stripes keeps reductions identical with
    // any number of workers. A stripe owns one site tile's directional CLVs.
    template<class Visit>
    Vec traverse(int width, Visit visit, int stride = 1) const {
        int stripes = std::min(128, (tiles + stride - 1) / stride);
        std::vector<Vec> partial(stripes, Vec(width));
        #pragma omp parallel if(stripes > 1)
        {
            std::unique_ptr<M[]> store(new M[tree.mate.size()]);
            #pragma omp for schedule(static)
            for (int s = 0; s < stripes; ++s) {
                for (int tile = stride*s; tile < tiles; tile += stride*stripes) {
                    const int p = lanes * tile;
                    M *msg = store.get();
                    messages(msg, p);
                    const M *top = msg + 3*tree.root;
                    double lk[lanes];
                    scores(top[0], top[1], top[2], lk);
                    visit(p, msg, lk, partial[s]);
                }
            }
        }
        Vec result(width);
        for (const auto &row : partial)
            for (int k = 0; k < width; ++k) result[k] += row[k];
        return result;
    }

    double fit(int iterations, double tolerance) {
        Vec x;
        for (int i : tree.order) x.push_back(std::sqrt(tree.length[i]));
        x.push_back(std::log(alpha));
        auto apply = [&](const Vec &z) {
            for (size_t k = 0; k < tree.order.size(); ++k) {
                const int i = tree.order[k];
                tree.length[i] = tree.length[tree.mate[i]] = z[k] * z[k];
            }
            alpha = std::exp(z.back());
            prepare();
        };
        auto objective = [&](const Vec &z, Vec &g) {
            apply(z);
            Vec v = traverse(int(z.size())+1, [&](int p, const M *m, const double *lk, Vec &part) {
                for (int j = 0; j < lanes && p+j < unique; ++j)
                    part.back() += lk[j] * patterns.weight[p+j];
                for (size_t k = 0; k < tree.order.size(); ++k) {
                    const int i = tree.mate[tree.order[k]];
                    part[k] += gradient(m[i], m[next(i)], m[prev(i)], p, tree.length[i], part[z.size()-1]);
                }
            });
            for (size_t k = 0; k < g.size(); ++k)
                g[k] = -v[k] * (k+1 == g.size() ? 1 : 2*z[k]) / model.sites;
            return -v.back() / model.sites;
        };
        double f = minimize(x, iterations, tolerance / model.sites, tree.order.size(), objective);
        apply(x);
        return -f * model.sites;
    }

    // Both NNI neighbors retain their incident branch lengths for the first
    // comparison. A joint length/shape fit verifies a batch before acceptance.
    Vec neighbors(Vec *siteDelta = nullptr) const {
        const int n = int(tree.order.size());
        if (siteDelta) siteDelta->resize(size_t(2) * (tree.tips - 3) * unique);
        return traverse(2*n, [&](int p, const M *m, const double *lk, Vec &part) {
            size_t split = 0;
            for (int k = 0; k < n; ++k) {
                const int i = tree.order[k], v = tree.mate[i];
                if (i/3 < tree.tips) continue;
                for (int side = 0; side < 2; ++side) {
                    int c = side ? prev(v) : next(v), d = side ? next(v) : prev(v);
                    M alt;
                    alt.send(m[next(i)], &m[c], transition[k]);
                    double other[lanes];
                    scores(alt, m[prev(i)], m[d], other);
                    for (int j = 0; j < lanes && p+j < unique; ++j) {
                        const double delta = other[j] - lk[j];
                        part[2*k + side] += patterns.weight[p+j] * delta;
                        if (siteDelta) (*siteDelta)[split*unique + p+j] = delta;
                    }
                    ++split;
                }
            }
        });
    }

    void interchange(int pick) {
        int i = tree.order[pick/2], v = tree.mate[i];
        int a = prev(i), b = (pick%2) ? prev(v) : next(v);
        const int x = tree.mate[a], y = tree.mate[b];
        tree.link(a, y, tree.length[y]);
        tree.link(b, x, tree.length[x]);
    }

    // Rank the two possible departure directions at each edge by the cost
    // of breaking its current split. The number of seeds and target edges
    // both grow as sqrt(N) on long alignments. Spend more of the same
    // work budget on additional seeds when few distinct patterns are present.
    std::vector<Move> paths(const Vec &nni, int radius) const {
        std::vector<int> internal;
        for (size_t k = 0; k < tree.order.size(); ++k)
            if (tree.order[k]/3 >= tree.tips) internal.push_back(int(k));
        auto best = [&](int k) { return std::max(nni[2*k], nni[2*k+1]); };
        std::stable_sort(internal.begin(), internal.end(), [&](int a, int b) { return best(a) > best(b); });
        const int width = int(std::ceil(std::sqrt(double(tree.tips))));
        const double density = std::max(1.0, tree.tips / std::sqrt(double(unique)));
        const double budget = 16.0 * width * width * density;
        std::vector<Move> result;
        for (int k : internal) {
            const int edge = tree.order[k];
            for (int a : {edge, tree.mate[edge]}) {
                for (int q : {next(a), prev(a)}) {
                    std::vector<std::vector<int>> queue;
                    auto extend = [&](int i, const std::vector<int> &path) {
                        const int u = tree.mate[i];
                        if (u/3 < tree.tips) return;
                        for (int x : {next(u), prev(u)}) {
                            queue.push_back(path);
                            queue.back().push_back(x);
                        }
                    };
                    extend(a, {});
                    for (size_t j = 0; j < queue.size() && j < size_t(4*width); ++j) {
                        auto path = queue[j];
                        const int x = path.back();
                        if (int(path.size()) < radius) extend(x, path);
                        const double half = tree.length[x]/2;
                        result.push_back({q, std::move(path), 0, {{tree.length[q], half, half}}});
                    }
                }
            }
            if (result.size() >= budget) break;
        }
        return result;
    }

    // Remove q, concatenate its two surviving incident lengths, and rebuild
    // only the path to x. Messages entering from all side branches remain
    // exact, as does the message on the distal side of the destination.
    void scorePaths(std::vector<Move> &moves, int stride, bool optimized) const {
        std::vector<P> half;
        std::vector<std::array<P,3>> fitted;
        if (!optimized) {
            half.resize(tree.order.size());
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < int(tree.order.size()); ++k)
                matrix(half[k], 0.5 * tree.length[tree.order[k]]);
        } else {
            fitted.resize(moves.size());
            for (size_t k = 0; k < moves.size(); ++k)
                for (int j = 0; j < 3; ++j) matrix(fitted[k][j],moves[k].lengths[j]);
        }
        Vec gain = traverse(int(moves.size()), [&](int p, const M *m, const double *lk, Vec &part) {
            for (size_t k = 0; k < moves.size(); ++k) {
                const auto &move = moves[k];
                int a = next(move.q), b = prev(move.q);
                if (tree.mate[a]/3 != move.path.front()/3) std::swap(a,b);
                M work[2], far;
                work[0].send(m[b], nullptr, transition[matrixId[a]]);
                int in = tree.mate[a], current = 0;
                const int target = move.path.back();
                for (int x : move.path) {
                    int side = next(x) == in ? prev(x) : next(x);
                    const auto &mat = x == target ? (optimized ? fitted[k][1] : half[matrixId[x]]) : transition[matrixId[x]];
                    work[1-current].send(work[current], &m[side], mat);
                    current = 1-current;
                    in = tree.mate[x];
                }
                propagate(far, m, in, p, optimized ? fitted[k][2] : half[matrixId[target]]);
                M cut;
                if (optimized) propagate(cut, m, tree.mate[move.q], p, fitted[k][0]);
                double trial[lanes];
                scores(optimized ? cut : m[move.q], work[current], far, trial);
                for (int j = 0; j < lanes && p+j < unique; ++j)
                    part[k] += patterns.weight[p+j] * (trial[j] - lk[j]);
            }
        }, stride);
        for (size_t k = 0; k < moves.size(); ++k) moves[k].gain = gain[k];
        std::stable_sort(moves.begin(), moves.end(), [](const Move &a, const Move &b) {
            return a.gain > b.gain;
        });
    }

    // Cache the three incident subtrees of each promising insertion. Each
    // message is at the root of its subtree, before propagation through the
    // edge whose length will be optimized. The pruning path is rebuilt once.
    struct Junction {
        M subtree[3];
        int first;
        double incumbent[lanes];
    };

    void polish(std::vector<Move> &moves, int stride) const {
        const int count = int(moves.size());
        const int samples = (tiles + stride - 1) / stride;
        std::unique_ptr<Junction[]> cache(new Junction[size_t(count)*samples]);
        traverse(0, [&](int p, const M *msg, const double *lk, Vec &) {
            for (int k = 0; k < count; ++k) {
                const auto &move = moves[k];
                auto &row = cache[k*samples + p/(lanes*stride)];
                row.first = p;
                std::copy_n(lk, lanes, row.incumbent);
                int a = next(move.q), b = prev(move.q);
                if (tree.mate[a]/3 != move.path.front()/3) std::swap(a,b);
                M work[2];
                work[0].send(msg[b], nullptr, transition[matrixId[a]]);
                int in = tree.mate[a], current = 0;
                auto product = [](M &out, const M &u, const M &v) {
                    for (int j = 0; j < lanes; ++j) out.exponent[j] = u.exponent[j] + v.exponent[j];
                    for (int c = 0; c < 4; ++c)
                        for (int i = 0; i < S; ++i)
                            for (int j = 0; j < lanes; ++j) out.v[c][i][j] = u.v[c][i][j]*v.v[c][i][j];
                    out.normalize();
                };
                for (int x : move.path) {
                    int side = next(x) == in ? prev(x) : next(x);
                    if (x == move.path.back()) {
                        product(row.subtree[1], work[current], msg[side]);
                        break;
                    }
                    work[1-current].send(work[current], &msg[side], transition[matrixId[x]]);
                    current = 1-current;
                    in = tree.mate[x];
                }
                for (int h : {0,2}) {
                    int i = tree.mate[h == 0 ? move.q : move.path.back()];
                    if (i/3 >= tree.tips) product(row.subtree[h], msg[next(i)], msg[prev(i)]);
                }
            }
        }, stride);
        #pragma omp parallel for schedule(dynamic)
        for (int k = 0; k < count; ++k) {
            Move &move = moves[k];
            const int side[] = {tree.mate[move.q]/3, -1, tree.mate[move.path.back()]/3};
            double total = 0;
            for (int s = 0; s < samples; ++s) {
                int p = cache[k*samples+s].first;
                for (int j = 0; j < lanes && p+j < unique; ++j) total += patterns.weight[p+j];
            }
            auto objective = [&](const Vec &x, Vec &g) {
                P mat[3];
                for (int i = 0; i < 3; ++i) matrix(mat[i], x[i]*x[i]);
                std::fill(g.begin(), g.end(), 0);
                double gain = 0;
                for (int s = 0; s < samples; ++s) {
                    const auto &row = cache[k*samples+s];
                    int p = row.first;
                    M branch[3];
                    for (int i = 0; i < 3; ++i) {
                        if (side[i] >= 0 && side[i] < tree.tips)
                            branch[i].tip(patterns.code[side[i]].data()+p, mat[i]);
                        else branch[i].send(row.subtree[i], nullptr, mat[i]);
                    }
                    double trial[lanes], unused = 0;
                    scores(branch[0],branch[1],branch[2],trial);
                    for (int j = 0; j < lanes && p+j < unique; ++j)
                        gain += (trial[j] - row.incumbent[j])*patterns.weight[p+j];
                    for (int i = 0; i < 3; ++i)
                        g[i] -= gradient(branch[i],branch[next(i)],branch[prev(i)],p,0,unused);
                }
                for (int i = 0; i < 3; ++i) g[i] *= 2*x[i]/total;
                return -gain/total;
            };
            Vec x(3);
            for (int i = 0; i < 3; ++i) x[i] = std::sqrt(std::max(1.0/model.sites,move.lengths[i]));
            move.gain = -total * minimize(x, 5, 0.01/total, 3, objective);
            for (int i = 0; i < 3; ++i) move.lengths[i] = x[i]*x[i];
        }
        std::stable_sort(moves.begin(),moves.end(),[](const Move &a,const Move &b) {
            return a.gain > b.gain;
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

    // Fit the three insertion lengths as well as the remaining branches.
    // Commit only on a full-data increase. Non-overlapping NNIs need not
    // have additive likelihood gains, hence the same check for a batch.
    template<class Change>
    bool attempt(double &current, Change change) {
        Tree saved = tree;
        double oldAlpha = alpha;
        change();
        tree.orient();
        double value = fit(6, 0.01);
        if (value > current + 0.01) {
            current = value;
            return true;
        }
        tree = std::move(saved);
        alpha = oldAlpha;
        prepare();
        return false;
    }

    bool nniRound(const Vec &nni, double &current) {
        std::vector<int> choices;
        for (size_t k = 0; k < nni.size(); ++k) if (nni[k] > 1e-5) choices.push_back(int(k));
        if (choices.empty()) return false;
        std::stable_sort(choices.begin(), choices.end(), [&](int a, int b) { return nni[a] > nni[b]; });
        auto batch = [&]() {
            std::vector<bool> busy(tree.mate.size()/3);
            for (int k : choices) {
                const int i = tree.order[k/2], v = tree.mate[i];
                if (busy[i/3] || busy[v/3]) continue;
                interchange(k);
                busy[i/3] = busy[v/3] = true;
            }
        };
        if (attempt(current, batch)) return true;
        return choices.size() > 1 && attempt(current, [&]() { interchange(choices.front()); });
    }

    bool sprRound(const Vec &nni, double &current, int radius) {
        auto moves = paths(nni, radius);
        if (moves.empty()) return false;
        // Thin only the screening sample, never the acceptance objective.
        // Bound the work per destination by using O(sqrt(U)) site tiles.
        const int stride = std::max(1, int(std::sqrt(tiles / 32.0)));
        scorePaths(moves, stride, false);
        const double density = std::max(1.0, tree.tips / std::sqrt(double(unique)));
        const int limit = int(std::ceil(4 * std::sqrt(tree.tips * density)));
        moves.resize(std::min(moves.size(),size_t(limit)));
        // Bound cached incident subtrees to 128 MiB, then rescore the
        // optimized branches on every pattern if this needed a subsample.
        const double bytes = double(tiles) * moves.size() * sizeof(Junction);
        const int cacheStride = std::max(1, int(std::ceil(bytes / (128 << 20))));
        polish(moves, cacheStride);
        if (cacheStride > 1) scorePaths(moves, 1, true);
        const int trials = std::min<int>(moves.size(), 1 + int(std::log2(tree.tips)));
        for (int k = 0; k < trials; ++k) {
            const auto &m = moves[k];
            if (m.gain < (cacheStride > 1 ? 0.0 : -Constants::closeLogLkLimit)) break;
            if (attempt(current, [&]() { regraft(m); })) {
                log << "G4 SPR distance " << m.path.size() << " LogLk " << current << '\n';
                return true;
            }
        }
        return false;
    }

    // Center the two log-likelihood differences against the incumbent.
    // Original columns are drawn with replacement, then pooled by pattern.
    // Streaming batches bound memory independently of the replicate count.
    Vec support(int replicates) const {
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
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < int(split.size()); ++i) {
                const int k = split[i];
                const double gap = -std::max(sums[2*k], sums[2*k+1]);
                if (gap <= 0) continue;
                const double *d = delta.data() + size_t(i)*2*unique;
                double a[block] = {}, b[block] = {};
                for (int p = 0; p < unique; ++p) {
                    #pragma omp simd
                    for (int r = 0; r < block; ++r) {
                        double w = counts[size_t(p)*block+r];
                        a[r] += d[p]*w;
                        b[r] += d[unique+p]*w;
                    }
                }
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
        P q;
        matrix(q, 0, true);
        for (int i = 0; i < S; ++i) std::copy_n(q.a[0][i], S, generator[i]);
    }

    void run(int rounds, int radius, int replicates) {
        const auto precision = log.precision();
        log << "G4 patterns " << unique << "/" << model.sites << std::setprecision(12) << std::endl;
        double current = fit(12, 0.01);
        log << "G4 initial LogLk " << current << " alpha " << alpha << std::endl;
        for (int r = 0; r < rounds; ++r) {
            Vec nni = neighbors();
            if (nniRound(nni, current)) {
                log << "G4 NNI LogLk " << current << std::endl;
            } else if (radius == 0 || !sprRound(nni, current, radius)) break;
        }
        current = fit(18, 0.001);
        log << "G4 final LogLk " << current << " alpha " << alpha << std::setprecision(precision) << std::endl;
        Vec sh = support(replicates);
        model.edges.clear();
        for (size_t k = 0; k < tree.order.size(); ++k) {
            int i = tree.order[k];
            model.edges.push_back({i/3, tree.mate[i]/3, tree.length[i], sh[k]});
        }
    }
};
}

void GammaTree::refine(int rounds, int radius, int replicates, std::ostream &log) {
    if (states == 4) Search<4>(*this,log).run(rounds, radius, replicates);
    else Search<20>(*this,log).run(rounds, radius, replicates);
}
}
