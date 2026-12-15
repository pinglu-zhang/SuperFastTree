#include "../src/operations/Brent.h"
#include "../src/operations/CudaMemory.cuh"
#include "../src/operations/CudaQuartets.h"
#include "../src/operations/CudaSupport.h"
#include "../src/operations/DeterministicMath.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using namespace veryfasttree;

namespace {
constexpr int batch = 24, sites = 385, cats = 20, boots = 351;
using Site = std::array<double, 20>;
using Profile = std::vector<Site>;
using Table = std::array<Site, cats>;
using Lengths = std::array<double, 5>;

CudaModel model{};
double rate[cats];
int64_t category[sites];
const double xmin = Constants::MLMinBranchLengthDouble;
constexpr double bonus[3] = {0.025, 0.05, 0.075};

void check(const char *what, int job, double cpu, double gpu) {
    if (math_detail::bits(cpu) == math_detail::bits(gpu)) return;
    std::cerr << what << " differs in quartet " << job << ", CPU 0x" << std::hex << math_detail::bits(cpu)
              << ", GPU 0x" << math_detail::bits(gpu) << '\n';
    std::exit(1);
}

Table multipliers(double length) {
    Table table;
    for (int i = 0; i < cats; ++i) {
        const double t = std::max(length * rate[i], Constants::MLMinRelBranchLengthDouble);
        for (int j = 0; j < 20; ++j) table[i][j] = deterministic_exp(t * model.eigen[j]);
    }
    return table;
}

const double *read(const Site &s) {
    return std::isnan(s[0]) ? model.freq[20] : s.data();
}

Profile posterior(const Profile &a, const Profile &b, double la, double lb) {
    auto x = multipliers(std::max(la, xmin)), y = multipliers(std::max(lb, xmin));
    Profile result(sites);
    for (int p = 0; p < sites; ++p) {
        if (std::isnan(a[p][0]) && std::isnan(b[p][0])) {
            result[p][0] = NAN;
        } else {
            posterior20(model, read(a[p]), read(b[p]), x[category[p]].data(),
                        y[category[p]].data(), result[p].data());
        }
    }
    return result;
}

double pairLog(const Profile &a, const Profile &b, double length, double *row = nullptr,
               bool prepared = false) {
    auto e = multipliers(length);
    double product = 1.0, loglk = 0.0;
    // Independent reference, using frexp instead of extracting exponent bits.
    double lanes[4][32];
    for (auto &warp : lanes) std::fill_n(warp, 32, 1.0);
    int scale = 0;
    for (int p = 0; p < sites; ++p) {
        if (std::isnan(a[p][0]) && std::isnan(b[p][0])) continue;
        const double *rate = e[category[p]].data();
        const double term = prepared ? dot20(read(a[p]), read(b[p]), rate)
                                     : dot20(rate, read(a[p]), read(b[p]));
        if (row) row[p] *= term;
        if (prepared) {
            double &lane = lanes[(p / 32) % 4][p % 32];
            int e;
            lane = 2.0 * std::frexp(lane * term, &e);
            scale += e - 1;
        }
        product *= term;
        while (product < Constants::LkUnderflow) {
            product *= Constants::LkUnderflowInv;
            loglk -= Constants::LogLkUnderflow;
        }
        while (product > Constants::LkUnderflowInv) {
            product *= Constants::LkUnderflow;
            loglk += Constants::LogLkUnderflow;
        }
    }
    const double serial = loglk + deterministic_log(product);
    if (!prepared) return serial;
    for (auto &warp : lanes)
        for (int d = 16; d; d /= 2)
            for (int i = 0; i < d; ++i) warp[i] *= warp[i + d];
    const double x = (lanes[0][0] * lanes[2][0]) * (lanes[1][0] * lanes[3][0]);
    const double result = deterministic_log(x) + scale * 0.69314718055994530942;
    if (std::abs(result - serial) > 1e-10) std::abort();
    return result;
}

double optimize(const Profile &a, const Profile &b, double &length) {
    double value, second;
    branch_search::Bracket bracket(xmin, std::max(length, xmin), 6.0);
    auto evaluate = [&a](double x, const Profile &other) { return -pairLog(a, other, x, nullptr, true); };
    length = branch_search::minimize(xmin, bracket, 6.0, evaluate, b, Constants::MLFTolBranchLengthDouble,
                                      Constants::MLMinBranchLengthToleranceDouble, value, second);
    return -value;
}

double quartet(const Profile &a, const Profile &b, const Profile &c, const Profile &d, Lengths &l,
               double *row, bool *star = nullptr) {
    for (auto &v : l) v = std::max(v, xmin);
    auto ab = posterior(a, b, l[0], l[1]), cd = posterior(c, d, l[2], l[3]);
    const double center = optimize(ab, cd, l[4]);
    if (star) {
        *star = pairLog(ab, cd, xmin, nullptr, true) < center - Constants::closeLogLkLimit;
        if (*star) return center + (pairLog(a, b, l[0] + l[1]) + pairLog(c, d, l[2] + l[3]));
    }
    optimize(a, posterior(b, cd, l[1], l[4]), l[0]);
    optimize(b, posterior(a, cd, l[0], l[4]), l[1]);
    ab = posterior(a, b, l[0], l[1]);
    optimize(c, posterior(ab, d, l[4], l[3]), l[2]);
    auto abc = posterior(ab, c, l[4], l[2]);
    const double right = optimize(d, abc, l[3]);
    if (row) {
        std::fill_n(row, sites, 1.0);
        pairLog(abc, d, l[3], row);
    }
    const double middle = pairLog(ab, c, l[4] + l[2], row);
    return right + middle + pairLog(a, b, l[0] + l[1], row);
}

void verify(int index, const Profile *p, const Lengths &l, const CudaQuartet &split,
            const CudaQuartet &nni, const CudaQuartet &voted, const CudaQuartet &lengths,
            int votes, const double *counts, int accuracy) {
    const Profile &a = p[0], &b = p[1], &c = p[2];
    const Profile d = posterior(c, p[3], l[2], l[3]);
    Lengths la = l, lb = {l[0], l[2], l[1], l[3], l[4]}, lc = {l[0], l[3], l[2], l[1], l[4]};
    Lengths ab = la, ac = lb, ad = lc;
    double row[3][sites];
    std::fill_n(row[0], sites, 1.0);
    double x = pairLog(a, b, l[0] + l[1], row[0]);
    x += pairLog(c, d, l[2] + l[3], row[0]);
    x += pairLog(posterior(a, b, l[0], l[1]), posterior(c, d, l[2], l[3]), l[4], row[0]);
    double y = quartet(a, c, b, d, ac, row[1]);
    double z = quartet(a, d, c, b, ad, row[2]);
    const double limit = Constants::closeLogLkLimit;
    if (accuracy > 1 || std::max(y, z) > x - limit) {
        if (y > z) y = quartet(a, c, b, d, ac, row[1]);
        else z = quartet(a, d, c, b, ad, row[2]);
    }
    check("AB", index, x, split.loglk[0]);
    check("AC", index, y, split.loglk[1]);
    check("AD", index, z, split.loglk[2]);
    for (auto &topology : row) {
        for (double &site : topology) site = deterministic_log(site);
    }
    int expected = 0;
    for (int i = 0; i < boots; ++i) {
        double totals[3] = {-x, -y, -z};
        for (int j = 0; j < sites; ++j) {
            for (int k = 0; k < 3; ++k) totals[k] += row[k][j] * counts[j * boots + i];
        }
        std::sort(totals, totals + 3);
        expected += totals[2] - totals[1] < x - std::max(y, z);
    }
    check("SH support votes", index, expected, votes);

    for (int iter = 0; iter < 2; ++iter) {
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            optimize(p[i], posterior(p[j], p[k], la[j], la[k]), la[i]);
        }
    }
    for (int i = 0; i < 3; ++i) check("branch length", index, la[i], lengths.length[i]);
    bool star = false, tryAC = true, tryAD = true;
    for (int iter = 0; iter < std::max(2, accuracy); ++iter) {
        x = quartet(a, b, c, d, ab, nullptr, &star);
        if (star) {
            y = z = -1e20;
            break;
        }
        if (tryAC) y = quartet(a, c, b, d, lb, nullptr);
        if (tryAD) z = quartet(a, d, c, b, lc, nullptr);
        if (accuracy < 2) {
            if (y < x - limit || (lb[4] <= 2 * xmin && y < x)) tryAC = false;
            if (z < x - limit || (lc[4] <= 2 * xmin && z < x)) tryAD = false;
            if ((!tryAC && !tryAD) || (y > x + limit && y > z + limit)
                || (z > x + limit && z > y + limit)) break;
        }
    }
    if (star) {
        for (int j = 0; j < 4; ++j) ab[j] = l[j];
    }
    auto verifyNNI = [&](const CudaQuartet &q) {
        const int choice = y > x && y > z ? 1 : z > x && z > y ? 2 : 0;
        check("NNI AB", index, x, q.loglk[0]);
        check("NNI AC", index, y, q.loglk[1]);
        check("NNI AD", index, z, q.loglk[2]);
        check("NNI choice", index, choice, q.choice);
        check("star", index, star, q.star);
        auto &result = choice == 1 ? lb : choice == 2 ? lc : ab;
        for (int j = 0; j < 5; ++j) check("NNI lengths", index, result[j], q.length[j]);
    };
    verifyNNI(nni);
    // Gap evidence affects only the final comparison, never a star shortcut
    // or the branch searches and pruning decisions above.
    if (!star) {
        x += bonus[0];
        y += bonus[1];
        z += bonus[2];
    }
    verifyNNI(voted);
}

void verifyTies(CudaQuartets &engine, int gapLeaf) {
    // Four empty profiles make all unadjusted log likelihoods exactly zero.
    // An exact tie between the alternate splits keeps the original split.
    const double offsets[4][3] = {{.05, 0, 0}, {0, .05, 0}, {0, 0, .05}, {0, .05, .05}};
    const int choices[4] = {0, 1, 2, 0};
    auto *jobs = engine.jobs();
    for (int i = 0; i < 4; ++i) {
        jobs[i] = {};
        std::fill_n(jobs[i].node, 4, gapLeaf);
        std::fill_n(jobs[i].length, 5, 0.1);
        std::copy_n(offsets[i], 3, jobs[i].votes);
    }
    engine.optimizeNNI(4);
    for (int i = 0; i < 4; ++i) {
        check("tied quartet star", i, false, jobs[i].star);
        check("tied quartet choice", i, choices[i], jobs[i].choice);
        for (int k = 0; k < 3; ++k) check("tie score", i, offsets[i][k], jobs[i].loglk[k]);
    }
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    std::mt19937_64 rng(134513);
    auto unit = [&]() { return std::uniform_real_distribution<double>(0., 1.)(rng); };
    // Bound the other components so every generated pair has positive likelihood.
    for (int i = 0; i < 20; ++i) {
        model.statinv[i] = 20;
        model.eigen[i] = i == 0 ? 0 : -0.5 - unit();
        model.freq[20][i] = i == 0 ? 0.1 : 0;
        for (int j = 0; j < 20; ++j) {
            model.freq[i][j] = j == 0 ? 0.3 : (unit() - 0.5) * 0.12;
            model.inverse[j][i] = j == 0 ? 1 : (unit() - 0.5) * 0.12;
        }
    }
    // Give the two halves of the alphabet opposite signed components.
    // The first quartet below then strongly favors a nonzero central edge.
    for (int i = 0; i < 20; ++i) {
        model.freq[i][1] = i < 10 ? 0.15 : -0.15;
        model.inverse[1][i] = i < 10 ? 0.6 : -0.6;
    }
    for (int i = 0; i < cats; ++i) rate[i] = 0.01 + i / 4.;
    for (auto &c : category) c = rng() % cats;
    std::vector<double> counts(sites * boots);
    for (int i = 0; i < boots; ++i) {
        for (int j = 0; j < sites; ++j) ++counts[(rng() % sites) * boots + i];
    }
    std::vector<unsigned char> codes(4 * batch * sites);
    std::vector<Profile> profiles(4 * batch, Profile(sites));
    for (size_t i = 0; i < codes.size(); ++i) {
        const int c = codes[i] = i < 4 * sites ? (i < 2 * sites ? 0 : 10)
                                                : (rng() % 6 ? rng() % 20 : 20);
        auto &p = profiles[i / sites][i % sites];
        if (c == 20) p[0] = NAN;
        else std::copy_n(model.freq[c], 20, p.begin());
    }
    constexpr int gapLeaf = 4 * batch;
    codes.resize(codes.size() + sites, 20);
    CudaStream stream;
    DeviceBuffer<unsigned char> gpuCodes(codes.size());
    DeviceBuffer<CudaModel> gpuModel(1);
    stream.upload(gpuCodes.data(), codes.data(), codes.size());
    stream.upload(gpuModel.data(), &model, 1);
    stream.wait();
    CudaTree tree{};
    tree.leaves = gapLeaf + 1;
    tree.sites = sites;
    tree.codes = gpuCodes.data();
    tree.model = gpuModel.data();
    const size_t half = (batch / 2) * sites * 20;
    DeviceBuffer<double> down(half);
    MappedBuffer<double> tail(half);
    CudaSupport support(counts.data(), sites, boots, batch);
    std::vector<Lengths> lengths(batch);
    for (int i = 0; i < batch; ++i) {
        for (double &x : lengths[i]) x = unit();
        if (i % 11 == 0) lengths[i][2] = 0;
        if (i % 13 == 0) lengths[i][4] = 1.e-9;
    }
    for (int accuracy : {1, 2}) {
        int64_t single[sites] = {};
        // Exercise resident and mapped ancestors across a live pool grow.
        // Also store alternate jobs in the two downward profile banks.
        const bool compact = accuracy == 2;
        if (compact) {
            tree.vectors = down.data();
            tree.overflow = tail.data();
            tree.resident = batch / 2;
        }
        CudaQuartets engine(tree, 1, rate, single, accuracy, batch, batch,
                            compact ? half * sizeof(double) : 1ULL << 30);
        engine.setRates(cats, rate, category);
        auto jobs = engine.jobs();
        for (int i = 0; i < batch; ++i) {
            jobs[i] = {};
            for (int j = 0; j < 4; ++j) jobs[i].node[j] = 4 * i + j;
            std::copy_n(lengths[i].data(), 5, jobs[i].length);
            jobs[i].node[0] = compact && i % 2 ? tree.leaves + i : -1 - i;
        }
        engine.prepareUp(batch);
        // Growing the active ancestor pool must retain already queued rows.
        engine.reserveUp(2 * batch);
        for (int i = 0; i < batch; ++i) {
            jobs[i].node[3] = jobs[i].node[0];
            jobs[i].node[0] = 4 * i;
        }
        const int *votes = engine.testSplits(batch, support);
        const std::vector<CudaQuartet> splits(jobs, jobs + batch);
        engine.optimizeNNI(batch);
        const std::vector<CudaQuartet> nni(jobs, jobs + batch);
        check("star shortcut fixture", 0, 1, nni.front().star);

        // Rebuild the same C,D posterior in distinct slots using scoreCherries.
        // Consume it in an NNI so both outputs are checked against the CPU.
        for (int i = 0; i < batch; ++i) {
            jobs[i] = splits[i];
            jobs[i].node[0] = -1 - batch - i;
            jobs[i].node[3] = 4 * i + 3;
        }
        engine.scoreCherries(batch);
        for (int i = 0; i < batch; ++i) {
            const double length = lengths[i][2] + lengths[i][3];
            check("cherry", i, pairLog(profiles[4 * i + 2], profiles[4 * i + 3], length), jobs[i].loglk[0]);
            jobs[i].node[3] = jobs[i].node[0];
            jobs[i].node[0] = 4 * i;
            std::copy_n(bonus, 3, jobs[i].votes);
        }
        engine.optimizeNNI(batch);
        const std::vector<CudaQuartet> voted(jobs, jobs + batch);
        std::copy(splits.begin(), splits.end(), jobs);
        engine.optimizeLengths(batch);
        for (int i = 0; i < batch; ++i) {
            verify(i, &profiles[4 * i], lengths[i], splits[i], nni[i], voted[i], jobs[i],
                   votes[i], counts.data(), accuracy);
        }
        verifyTies(engine, gapLeaf);
        std::cout << batch << " quartets matched CPU lengths, NNIs, split likelihoods and SH votes"
                  << " at accuracy " << accuracy << "\n";
    }
}
