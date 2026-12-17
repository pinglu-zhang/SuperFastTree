
#include "NeighbourJoining.h"
#include "GammaTree.h"
#include "operations/DeterministicExp20.h"
#include "operations/Brent.h"
#include "operations/SiteProduct.h"
#if USE_CUDA
#include "operations/CudaSupport.h"
#include "operations/CudaQuartets.h"
#endif
#include <bitset>
#include <list>
#include <tuple>
#include <unordered_map>
#include <cstring>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#define AbsNeighbourJoining(...) \
template<typename Precision, template<class> class Operations> \
__VA_ARGS__ veryfasttree::NeighbourJoining<Precision, Operations>


AbsNeighbourJoining()::Profile::Profile(int64_t nPos, int64_t nConstraints, size_t reserve) {
    typename op_t::Allocator alloc;
    storeLevel = 0;
    weightsSize = nPos;
    weights = alloc.allocate(weightsSize);
    codes = new char[nPos];
    vectors = nullptr;
    codeDist = nullptr;
    if (nConstraints == 0) {
        nOn = nullptr;
        nOff = nullptr;
    } else {
        nOn = new int64_t[nConstraints]();
        nOff = new int64_t[nConstraints]();
    }
    reset();
    if (reserve) {
        vectors = alloc.allocate(reserve);
        vectorsSize = reserve;
        scratch = true;
    }
}

AbsNeighbourJoining()::Profile::Profile(int64_t nPos, int64_t nConstraints, uintptr_t &mem, uintptr_t vmen, bool test) {
    storeLevel = 1;
    // Keep both the counters and the optional disk handle naturally aligned.
    const uintptr_t alignment = alignof(int64_t);
    mem = (mem + alignment - 1) & ~(alignment - 1);
    nOn = nConstraints ? reinterpret_cast<int64_t *>(mem) : nullptr;
    mem += sizeof(int64_t) * nConstraints;
    nOff = nConstraints ? reinterpret_cast<int64_t *>(mem) : nullptr;
    mem += sizeof(int64_t) * nConstraints;
    weights = reinterpret_cast<numeric_t *>(mem);
    mem += sizeof(numeric_t) * nPos;
    mem = (mem + alignment - 1) & ~(alignment - 1);
    vectors = nullptr;
    codeDist = nullptr;
    codes = reinterpret_cast<char *>(mem);
    if (vmen != 0) {
        if (!test) {
            *reinterpret_cast<uintptr_t *>(mem) = vmen;
            storeLevel = 2;
        }
        codes += sizeof(vmen);//we store vmen before codes
    }
    mem += nPos + (vmen != 0 ? sizeof(vmen) : 0);
    if (!test) {
        if (nConstraints) {
            std::fill_n(nOn, nConstraints, 0);
            std::fill_n(nOff, nConstraints, 0);
        }
        reset();
    }
}

AbsNeighbourJoining()::Profile::Profile(const Profile &ref) {
    storeLevel = -1;
    weights = ref.weights;
    weightsSize = ref.weightsSize;
    codes = ref.codes;
    vectors = ref.vectors;
    vectorsSize = ref.vectorsSize;

    nVectors = ref.nVectors;
    codeDist = ref.codeDist;
    codeDistSize = ref.codeDistSize;
    codeDistDirty = ref.codeDistDirty;

    nOn = ref.nOn;
    nOff = ref.nOff;

    nGaps = ref.nGaps;
}

AbsNeighbourJoining()::Profile::~Profile() {
    if (storeLevel < 0) {
        return;
    }
    if (storeLevel == 0) {
        typename op_t::Allocator alloc;
        alloc.deallocate(weights, weightsSize);
        delete[] codes;
        if (nOn != nullptr) {
            delete[] nOn;
            delete[] nOff;
        }
    }
    scratch = false;
    reset();
}

AbsNeighbourJoining(void)::Profile::setVectorSize(size_t n, numeric_t val, bool fixed) {
    allocateVectors(n,fixed);
    std::fill_n(vectors,n,val);
}

// Scratch and matrix profile builders overwrite every state. Avoid
// faulting and clearing those pages twice on the serial traversal.
AbsNeighbourJoining(void)::Profile::allocateVectors(size_t n, bool fixed) {
    assert(storeLevel != -1);
    if (scratch) {
        assert(n <= vectorsSize);
        return;
    }
    typename op_t::Allocator alloc;
    if (storeLevel == 2) {
        DynDiskMemory *disk = (DynDiskMemory * ) * (((uintptr_t *) codes) - 1);
        if (disk->inAlloc()) {
            disk->release();
        } else if (vectors != nullptr) {
            alloc.deallocate(vectors, vectorsSize);
        }
        vectors = nullptr;
    }
    if (storeLevel == 2 && fixed) {
        DynDiskMemory *disk = (DynDiskMemory * ) * (((uintptr_t *) codes) - 1);
        if (n > 0) {
            vectors = (numeric_t *) disk->alignAllocate<numeric_t>(nullptr, n, op_t::ALIGNMENT);
        }
    } else {
        if (vectors != nullptr) {
            alloc.deallocate(vectors, vectorsSize);
            vectors = nullptr;
        }
        if (n > 0) {
            vectors = alloc.allocate(n);
        }
    }
    vectorsSize = n;
}

AbsNeighbourJoining(void)::Profile::resizeVector(size_t n) {
    assert(vectors != nullptr);
    assert(storeLevel != -1);
    assert(n <= vectorsSize);
    if (scratch) {
        return;
    }
    typename op_t::Allocator alloc;
    if (storeLevel == 2) {
        DynDiskMemory *disk = (DynDiskMemory * ) * (((uintptr_t *) codes) - 1);
        if (!disk->inAlloc()) {
            numeric_t *tmp = vectors;
            vectors = (numeric_t *) disk->alignAllocate<numeric_t>(vectors, n, op_t::ALIGNMENT);
            alloc.deallocate(tmp, vectorsSize);
        } else {
            numeric_t *tmp = alloc.allocate(n);
            std::memcpy(tmp, vectors, n * sizeof(numeric_t));
            disk->release();
            vectors = (numeric_t *) disk->alignAllocate<numeric_t>(tmp, n, op_t::ALIGNMENT);
            alloc.deallocate(tmp, n);
        }
    } else if (vectorsSize != n) {
        numeric_t *tmp = vectors;
        vectors = alloc.allocate(n);
        std::memcpy(vectors, tmp, n * sizeof(numeric_t));
        alloc.deallocate(tmp, vectorsSize);
    }
    vectorsSize = n;
}


AbsNeighbourJoining(void)::Profile::setCodeDistSize(size_t n) {
    assert(storeLevel != -1);
    typename op_t::Allocator alloc;
    if (codeDist != nullptr) {
        alloc.deallocate(codeDist, codeDistSize);
        codeDist = nullptr;
    }
    if (n > 0) {
        codeDist = alloc.allocate(n);
    }
    codeDistSize = n;
    codeDistDirty = false;
}

AbsNeighbourJoining(void)::Profile::reset() {
    assert(storeLevel != -1);
    nGaps = 0;
    nVectors = 0;
    setVectorSize(0, 0);
    setCodeDistSize(0);
}

AbsNeighbourJoining()::Rates::Rates(int64_t nRateCategories, int64_t nPos) {
    reset(nRateCategories, nPos);
}

AbsNeighbourJoining(void)::Rates::reset(int64_t nRateCategories, int64_t nPos) {
    assert(nRateCategories >= 0);
    rates.assign(nRateCategories, 1.0);
    ratecat.assign(nRateCategories ? nPos : 0, 0);
    active.assign(nRateCategories ? 1 : 0, 0);
}

AbsNeighbourJoining()::TopHits::TopHits() {}

AbsNeighbourJoining()::TopHits::TopHits(const Options &options, int64_t _maxnodes, int64_t _m) :
        m(_m), q((int64_t) (0.5 + options.tophits2Mult * std::sqrt(m))),
        maxnodes(_maxnodes), topvisibleAge(0) {
    assert(m > 0);
    if (!options.useTopHits2nd || q >= m) {
        q = 0;
    }
    topHitsLists.resize(maxnodes, {{}, -1, 0});
    seen.resize(maxnodes, false);
    candidates.reserve(m);
    scan.reserve(maxnodes);
    inVisible.resize(maxnodes);
    workers.resize(options.threads);
    for (auto &worker : workers) {
        worker.combined.reserve(3 * m);
        worker.unique.reserve(3 * m);
        worker.index.resize(maxnodes, -1);
    }
    visible.resize(maxnodes, {-1, (numeric_t) 1e20});
    int64_t nTopVisible = (int64_t) (0.5 + options.topvisibleMult * m);
    topvisible.resize(nTopVisible, -1);
}

AbsNeighbourJoining()::
NeighbourJoining(Options &options, std::ostream &log, ProgressReport &progressReport,
                 std::vector<std::string> &seqs, int64_t nPos,
                 std::vector<std::string> &constraintSeqs, int64_t nConstraints,
                 DistanceMatrix <Precision, op_t::ALIGNMENT> &distanceMatrix,
                 TransitionMatrix <Precision, op_t::ALIGNMENT> &transmat,
                 std::unique_ptr<DiskMemory> &seq_disk,
                 std::unique_ptr<DiskMemory> &cons_disk) : log(log),
                                                           options(options),
                                                           progressReport(progressReport),
                                                           counters(options.threads),
                                                           mlWorkers(options.threads),
                                                           nSeqs((int64_t) seqs.size()),
                                                           nCodeSize(alignsz(options.nCodes, 4)),
                                                           distanceMatrix(distanceMatrix),
                                                           transmat(transmat),
                                                           nCons(nConstraints),
                                                           outprofile(nPos, nConstraints),
                                                           rates(1, nPos) {
    this->root = -1;
    this->maxnode = nSeqs;
    this->nPos = nPos;
    this->maxnodes = 2 * nSeqs;


    seqsToProfiles(seqs, constraintSeqs, seq_disk, cons_disk);
    /* profiles from nSeq to maxnodes not yet exists */

    outProfile(outprofile, profiles, nSeqs);

    if (options.verbose > 10) {
        log << "Made out-profile" << std::endl;
    }

    totdiam = 0.0;

    diameter.resize(maxnodes, 0);
    varDiameter.resize(maxnodes, 0);
    selfdist.resize(maxnodes, 0);
    selfweight.resize(maxnodes);
    for (int64_t i = 0; i < (int64_t) nSeqs; i++) {
        selfweight[i] = (numeric_t)(nPos - profiles[i].nGaps);
        assert(selfweight[i] == (nPos - nGaps(i)));
    }

    outDistances.resize(maxnodes);
    outHits.resize(maxnodes);
    nOutDistActive.resize(maxnodes, nSeqs * 10); /* unreasonably high value */
    // parent.empty()        /* so SetOutDistance ignores it */
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t) nSeqs; i++) {
        setOutDistance(i, nSeqs);
    }

    if (options.verbose > 2) {
        for (int64_t i = 0; i < 4 && i < (int64_t) nSeqs; i++) {
            log << strformat("Node %" PRId64 " outdist %f", i, outDistances[i]) << std::endl;
        }
    }

    parent.resize(maxnodes, -1);
    branchlength.resize(maxnodes, 0); /* distance to parent */
    support.resize(maxnodes, -1.0);
    child.resize(maxnodes);
}

AbsNeighbourJoining(void)::printDistances(std::vector<std::string> &names, std::ostream &out) {
    for (int64_t i = 0; i < (int64_t) nSeqs; i++) {
        std::cout << names[i];
        for (int64_t j = 0; j < (int64_t) nSeqs; j++) {
            Besthit hit;
            seqDist(profiles[i].codes, profiles[j].codes, hit);
            if (options.logdist) {
                hit.dist = logCorrect(hit.dist);
            }
            /* Make sure -0 prints as 0 */
            std::cout << strformat(" %f", hit.dist <= 0.0 ? 0.0 : hit.dist);
        }
        std::cout << std::endl;
    }
}

AbsNeighbourJoining(double)::totalLen() {
    double total_len = 0;
    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
        total_len += std::fabs(branchlength[iNode]);
    }
    return total_len;
}

AbsNeighbourJoining(void)::indexColumns() {
    if (options.nCodes!=20 || !transmat || options.diskComputing) return;
    std::vector<const char *> leaves;
    for (int i=0; i<nSeqs; ++i) leaves.push_back(profiles[i].codes);
    columns=make_unique2<SitePatterns>(leaves,nPos);
}

AbsNeighbourJoining(bool)::useGammaSearch() const {
    // The quartet search needs an internal edge and an unconstrained model.
    return options.gammaLogLk && options.nRateCats > 1 && !nCons && nSeqs > 3;
}

AbsNeighbourJoining(void)::refineGamma(int rounds, SplitCount &splits) {
    PhaseTimer timer(timing.ml_nni);
    // CAT has already estimated the exchangeabilities on ML searches.
    // Only fixed-topology requests arrive directly from the ME tree.
    if (!rounds && options.nCodes == 4 && options.bUseGtr && !options.bUseGtrRates) {
        for (int i = 0; i < maxnode; ++i)
            branchlength[i] = std::max<double>(branchlength[i], options.MLMinBranchLength);
        setMLGtr(options.bUseGtrFreq ? options.gtrfreq : nullptr);
    }
    TransitionMatrix<Precision, op_t::ALIGNMENT> jc;
    if (!transmat) {
        double freq[] = {0.25, 0.25, 0.25, 0.25}, exchange[] = {1,1,1,1,1,1};
        jc.createGTR(options, exchange, freq);
    }
    const auto &model = transmat ? transmat : jc;
    GammaTree tree;
    tree.cuda = options.extension == "CUDA";
    tree.columns=columns.get();
    tree.states = options.nCodes;
    tree.root = int(root);
    tree.sites = int(nPos);
    for (int i = 0; i < tree.states; ++i) {
        tree.frequency[i] = model.stat[i];
        tree.eigenvalue[i] = model.eigenval[i];
        std::copy_n(model.codeFreq[i], tree.states, tree.basis[i]);
    }
    for (int i = 0; i < nSeqs; ++i) tree.leaves.push_back(profiles[i].codes);
    for (int i = 0; i < maxnode; ++i)
        if (i != root) tree.edges.push_back({i, int(parent[i]), branchlength[i], -1});
    // Gamma pruning only reads the leaf codes. The reporting sweep
    // constructs fresh likelihoods, so no ME vectors survive the handoff.
    for (int64_t i = nSeqs; i < maxnode; ++i) profiles[i].reset();
    outprofile.reset();
#if USE_CUDA
    waveSearch.reset();
    likelihood.reset();
    deviceML = false;
#endif
    std::ostringstream quiet;
    std::ostream &report = options.verbose || !options.logFileName.empty() ? log : quiet;
    tree.refine(rounds, options.spr ? options.gammaSPRLength : 0, options.nBootstrap, report);
    for (int i = 0; i < maxnode; ++i) child[i].nChild = 0;
    for (const auto &e : tree.edges) {
        auto &c = child[e.parent];
        c.child[c.nChild++] = e.node;
        parent[e.node] = e.parent;
        branchlength[e.node] = e.length;
        support[e.node] = e.support;
    }
    splits.nSplits = nSeqs - 3;
    splits.nBadSplits = tree.badSplits;
    splits.dWorstDeltaUnconstrained = tree.worstDelta;
    // The terminal reporting pass retains the existing rate grid.
    rates.reset(options.nRateCats, nPos);
}

AbsNeighbourJoining(void)::branchlengthScale() {
    std::vector<numeric_t, typename op_t::Allocator> rates;
    std::vector<double> site_loglk;
    MLSiteRates(rates);
    MLSiteLikelihoodsByRate(rates, site_loglk);
    double scale = rescaleGammaLogLk(rates, site_loglk);

    for (int64_t i = 0; i < maxnodes; i++) {
        branchlength[i] *= scale;
    }
}

AbsNeighbourJoining(const std::vector<Precision, typename Operations<Precision>::Allocator> &)::getBranchlength() {
    return branchlength;
}

AbsNeighbourJoining(int64_t)::getMaxnode() {
    return maxnode;
}

AbsNeighbourJoining(int64_t)::getRateCategories() {
    return (int64_t) rates.rates.size();
}

AbsNeighbourJoining(double)::logCorrect(double dist) {
    const double maxscore = 3.0;
    if (options.nCodes == 4 && !options.useMatrix) { /* Jukes-Cantor */
        dist = dist < 0.74 ? -0.75 * deterministic_log(1.0 - dist * 4.0 / 3.0) : maxscore;
    } else {            /* scoredist-like */
        dist = dist < 0.99 ? -1.3 * deterministic_log(1.0 - dist) : maxscore;
    }
    return (dist < maxscore ? dist : maxscore);
}

/* Print topology using node indices as node names */
AbsNeighbourJoining(void)::printNJInternal(std::ostream &out, bool useLen) {
    if (nSeqs < 4) {
        return;
    }
    std::vector<std::pair<int64_t, int64_t>> stack(maxnodes);
    int64_t stackSize = 1;
    stack[0].first = root;
    stack[0].second = 0;

    while (stackSize > 0) {
        auto &last = stack[stackSize - 1];
        stackSize--;
        /* Save last, as we are about to overwrite it */
        int64_t node = last.first;
        int64_t end = last.second;

        if (node < (int64_t) nSeqs) {
            if (child[parent[node]].child[0] != node) {
                out << ",";
            }
            out << node;
            if (useLen) {
                out << strformat(":%.4f", branchlength[node]);
            }
        } else if (end) {
            out << strformat(")%" PRId64, node);
            if (useLen) {
                out << strformat(":%.4f", branchlength[node]);
            }
        } else {
            if (node != root && child[parent[node]].child[0] != node) {
                out << ",";
            }
            out << "(";
            stackSize++;
            stack[stackSize - 1].first = node;
            stack[stackSize - 1].second = 1;
            Children &c = child[node];
            /* put children on in reverse order because we use the last one first */
            for (int i = c.nChild - 1; i >= 0; i--) {
                stackSize++;
                stack[stackSize - 1].first = c.child[i];
                stack[stackSize - 1].second = 0;
            }
        }
    }
    out << ";" << std::endl;
}

AbsNeighbourJoining(void)::seqsToProfiles(std::vector<std::string> &seqs, std::vector<std::string> &constraintSeqs,
                                          std::unique_ptr<DiskMemory> &seq_disk,
                                          std::unique_ptr<DiskMemory> &cons_disk) {
    profiles.reserve(maxnodes);
    if (options.diskComputing) {
        int64_t dynamicLimit = maxnodes;
        if (options.diskComputingLimit > 0) {
            dynamicLimit = seqs.size() + options.diskComputingLimit;
        }
        uintptr_t mem = 0;
        Profile(nPos, nCons, mem, options.diskDynamicComputing ? 1 : 0, true); //Check profiles size
        mem = ((mem + alignof(int64_t) - 1) & ~(alignof(int64_t) - 1)) * maxnodes;
        if (options.diskDynamicComputing) {
            for (int64_t i = 0; i < dynamicLimit; i++) {
                diskProfileVectors.emplace_back(options.diskComputingPath, "vector" + std::to_string(i));
            }
        }
        diskProfiles = make_unique2<DiskMemory>(options.diskComputingPath, "profiles", mem);
        mem = diskProfiles->ptr();

        for (int64_t i = 0; i < maxnodes; i++) {
            if (options.diskDynamicComputing && i < dynamicLimit) {
                profiles.emplace_back(nPos, nCons, mem, (uintptr_t) &diskProfileVectors[i]);
            } else {
                profiles.emplace_back(nPos, nCons, mem, 0);
            }
        }
    } else {
        for (int64_t i = 0; i < maxnodes; i++) {
            profiles.emplace_back(nPos, nCons);
        }
    }

    uint8_t charToCode[256];
    std::unique_ptr<int64_t[]> counts(new int64_t[256 * options.threads]); /*Array of zeros*/

    for (int c = 0; c < 256; c++) {
        charToCode[c] = static_cast<uint8_t>(options.nCodes);
    }
    for (int i = 0; options.codesString[i]; i++) {
        charToCode[static_cast<int>(options.codesString[i])] = static_cast<uint8_t>(i);
        charToCode[std::tolower(options.codesString[i])] = static_cast<uint8_t>(i);
    }
    charToCode['-'] = NOCODE;

    #pragma omp parallel if(options.verbose <= 1)
    {
        int64_t *lcounts = counts.get() + (256 * omp_get_thread_num());
        for (int c = 0; c < 256; c++) {
            lcounts[c] = 0;
        }
        size_t disk_tmp;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < (int64_t) nSeqs; i++) {
            if (options.diskComputing) {
                seq_disk->load(seqs[i], disk_tmp);
            }
            auto &seq = seqs[i];
            auto &profile = profiles[i];
            for (int64_t j = 0; j < nPos; j++) {
                auto character = (uint8_t) seq[j];
                lcounts[character]++;
                auto c = charToCode[character];
                if (options.verbose > 10 && j < 2) {
                    log << strformat("pos %" PRId64 " char %c code %u", j, seq[j], c) << std::endl;
                }
                /* treat unknowns as gaps */
                if (c == options.nCodes || c == NOCODE) {
                    profile.codes[j] = NOCODE;
                    profile.weights[j] = 0.0;
                    profile.nGaps++;
                } else {
                    profile.codes[j] = c;
                    profile.weights[j] = 1.0;
                }
            }
            strrelease(seq);
            if (!constraintSeqs.empty()) {
                if (options.diskComputing) {
                    cons_disk->load(constraintSeqs[i], disk_tmp);
                }
                auto &constraintSeq = constraintSeqs[i];
                for (int64_t j = 0; j < (int64_t) constraintSeq.size(); j++) {
                    if (constraintSeq[j] == '1') {
                        profile.nOn[j] = 1;
                    } else if (constraintSeq[j] == '0') {
                        profile.nOff[j] = 1;
                    } else if (constraintSeq[j] != '-') {
                        #pragma omp critical
                        {
                            log << strformat("Constraint characters in unique sequence %" PRId64
                                             " replaced with gap: %c%" PRId64,
                                             i + 1, constraintSeq[j], j + 1) << std::endl;

                        };
                        /* For the benefit of ConstraintSequencePenalty -- this is a bit of a hack, as
                           this modifies the value read from the alignment
                        */
                        constraintSeq[j] = '-';
                    }
                }
            }
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < 256; i++) {
            for (int j = 1; j < omp_get_num_threads(); j++) {
                counts[i] += counts[i + j * 256];
            }
        }
    }
    if (options.diskComputing) {
        seq_disk.reset();
        cons_disk.reset();
    }

    int64_t totCount = 0;
    for (int i = 0; i < 256; i++) {
        totCount += counts[i];
    }

    /* warnings about unknown characters */
    std::string codesString = options.codesString + options.codesString;
    for (int i = (int) options.codesString.size(); i < (int) codesString.size(); i++) {
        codesString[i] = static_cast<char>(std::tolower(codesString[i]));
    }
    for (int i = 0; i < 256; i++) {
        if (counts[i] == 0 || i == '-') {
            continue;
        }

        if (codesString.find(static_cast<uint8_t>(i)) == std::string::npos) {
            log << strformat("Ignored unknown character %c (seen %" PRId64 " times)", i, counts[i]) << std::endl;
        }
    }

    /* warnings about the counts */
    double fACGTUN = (counts['A'] + counts['C'] + counts['G'] + counts['T'] + counts['U'] + counts['N']
                      + counts['a'] + counts['c'] + counts['g'] + counts['t'] + counts['u'] + counts['n'])
                     / (double) (totCount - counts['-'] - counts['.']);
    if (options.nCodes == 4 && fACGTUN < 0.9) {
        log << strformat("WARNING! ONLY %.1f%% NUCLEOTIDE CHARACTERS -- IS THIS REALLY A NUCLEOTIDE ALIGNMENT?",
                         100.0 * fACGTUN) << std::endl;
    } else if (options.nCodes == 20 && fACGTUN >= 0.9) {
        log << strformat("WARNING! %.1f%% NUCLEOTIDE CHARACTERS -- IS THIS REALLY A PROTEIN ALIGNMENT?",
                         100.0 * fACGTUN) << std::endl;
    }

    if (options.verbose > 10) {
        log << "Made sequence profiles" << std::endl;
    }
}

AbsNeighbourJoining(int64_t)::activeAncestor(int64_t iNode) {
    if (iNode < 0) {
        return iNode;
    }
    while (parent[iNode] >= 0) {
        iNode = parent[iNode];
    }
    return iNode;
}

AbsNeighbourJoining(bool)::getVisible(int64_t nActive, TopHits &tophits, int64_t iNode, Besthit &visible) {
    if (iNode < 0 || parent[iNode] >= 0) {
        return false;
    }
    Hit &v = tophits.visible[iNode];
    if (v.j < 0 || parent[v.j] >= 0) {
        return false;
    }
    hitToBestHit(iNode, v, visible);
    setCriterion(nActive, visible);
    return true;
}

AbsNeighbourJoining(int64_t)::joinConstraintPenalty(int64_t node1, int64_t node2) {
    if (nCons == 0) {
        return 0;
    }
    int64_t penalty = 0;
    for (int64_t iC = 0; iC < nCons; iC++) {
        penalty += joinConstraintPenaltyPiece(node1, node2, iC);
    }
    return penalty;
}

AbsNeighbourJoining(int64_t)::joinConstraintPenaltyPiece(int64_t node1, int64_t node2, int64_t iC) {
    Profile &pOut = outprofile;
    Profile &p1 = profiles[node1];
    Profile &p2 = profiles[node2];
    int64_t nOn1 = p1.nOn[iC];
    int64_t nOff1 = p1.nOff[iC];
    int64_t nOn2 = p2.nOn[iC];
    int64_t nOff2 = p2.nOff[iC];
    int64_t nOnOut = pOut.nOn[iC] - nOn1 - nOn2;
    int64_t nOffOut = pOut.nOff[iC] - nOff1 - nOff2;

    if ((nOn1 + nOff1) > 0 && (nOn2 + nOff2) > 0 && (nOnOut + nOffOut) > 0) {
        /* code is -1 for split, 0 for off, 1 for on */
        int64_t code1 = (nOn1 > 0 && nOff1 > 0) ? -1 : (nOn1 > 0 ? 1 : 0);
        int64_t code2 = (nOn2 > 0 && nOff2 > 0) ? -1 : (nOn2 > 0 ? 1 : 0);
        int64_t code3 = (nOnOut > 0 && nOffOut > 0) ? -1 : (nOnOut > 0 ? 1 : 0);
        int64_t nSplit = (code1 == -1 ? 1 : 0) + (code2 == -1 ? 1 : 0) + (code3 == -1 ? 1 : 0);
        int64_t nOn = (code1 == 1 ? 1 : 0) + (code2 == 1 ? 1 : 0) + (code3 == 1 ? 1 : 0);
        if (nSplit == 1 && nOn == 1) {
            return splitConstraintPenalty(nOn1 + nOn2, nOff1 + nOff2, nOnOut, nOffOut);
        }
    }
    /* else */
    return 0;
}

/* Minimum number of constrained leaves that need to be moved
   to satisfy the constraint (or 0 if constraint is satisfied)
   Defining it this way should ensure that SPR moves that break
   constraints get a penalty
*/
AbsNeighbourJoining(int64_t)::splitConstraintPenalty(int64_t nOn1, int64_t nOff1, int64_t nOn2, int64_t nOff2) {
    return (nOn1 + nOff2 < nOn2 + nOff1 ?
            (nOn1 < nOff2 ? nOn1 : nOff2)
                                        : (nOn2 < nOff1 ? nOn2 : nOff1));
}

/* Computes support for (A,B),(C,D) compared to that for (A,C),(B,D) and (A,D),(B,C) */
AbsNeighbourJoining(double)::
splitSupport(Profile &pA, Profile &pB, Profile &pC, Profile &pD, const std::vector<int64_t> &col) {
    /* Note distpieces are weighted */
    std::vector<double> distpieces(6 * nPos);
    std::vector<double> weights(6 * nPos);

    int64_t iFreqA = 0;
    int64_t iFreqB = 0;
    int64_t iFreqC = 0;
    int64_t iFreqD = 0;
    for (int64_t i = 0; i < nPos; i++) {
        numeric_t *fA = getFreq(pA, i, iFreqA);
        numeric_t *fB = getFreq(pB, i, iFreqB);
        numeric_t *fC = getFreq(pC, i, iFreqC);
        numeric_t *fD = getFreq(pD, i, iFreqD);

        weights[qAB * nPos + i] = pA.weights[i] * pB.weights[i];
        weights[qAC * nPos + i] = pA.weights[i] * pC.weights[i];
        weights[qAD * nPos + i] = pA.weights[i] * pD.weights[i];
        weights[qBC * nPos + i] = pB.weights[i] * pC.weights[i];
        weights[qBD * nPos + i] = pB.weights[i] * pD.weights[i];
        weights[qCD * nPos + i] = pC.weights[i] * pD.weights[i];

        distpieces[qAB * nPos + i] =
                weights[qAB * nPos + i] * profileDistPiece(pA.codes[i], pB.codes[i], fA, fB, nullptr);
        distpieces[qAC * nPos + i] =
                weights[qAC * nPos + i] * profileDistPiece(pA.codes[i], pC.codes[i], fA, fC, nullptr);
        distpieces[qAD * nPos + i] =
                weights[qAD * nPos + i] * profileDistPiece(pA.codes[i], pD.codes[i], fA, fD, nullptr);
        distpieces[qBC * nPos + i] =
                weights[qBC * nPos + i] * profileDistPiece(pB.codes[i], pC.codes[i], fB, fC, nullptr);
        distpieces[qBD * nPos + i] =
                weights[qBD * nPos + i] * profileDistPiece(pB.codes[i], pD.codes[i], fB, fD, nullptr);
        distpieces[qCD * nPos + i] =
                weights[qCD * nPos + i] * profileDistPiece(pC.codes[i], pD.codes[i], fC, fD, nullptr);
    }
    assert(iFreqA == pA.nVectors);
    assert(iFreqB == pB.nVectors);
    assert(iFreqC == pC.nVectors);
    assert(iFreqD == pD.nVectors);

    double totpieces[6];
    double totweights[6];
    double dists[6];
    for (int j = 0; j < 6; j++) {
        totpieces[j] = 0.0;
        totweights[j] = 0.0;
        for (int64_t i = 0; i < nPos; i++) {
            totpieces[j] += distpieces[j * nPos + i];
            totweights[j] += weights[j * nPos + i];
        }
        dists[j] = totweights[j] > 0.01 ? totpieces[j] / totweights[j] : 3.0;
        if (options.logdist) {
            dists[j] = logCorrect(dists[j]);
        }
    }

    /* Support1 = Support(AB|CD over AC|BD) = d(A,C)+d(B,D)-d(A,B)-d(C,D)
       Support2 = Support(AB|CD over AD|BC) = d(A,D)+d(B,C)-d(A,B)-d(C,D)
    */
    double support1 = dists[qAC] + dists[qBD] - dists[qAB] - dists[qCD];
    double support2 = dists[qAD] + dists[qBC] - dists[qAB] - dists[qCD];

    if (support1 < 0 || support2 < 0) {
        debug().nSuboptimalSplits++;    /* Another split seems superior */
    }

    assert(options.nBootstrap > 0);
    int64_t nSupport = 0;

    for (int64_t iBoot = 0; iBoot < options.nBootstrap; iBoot++) {
        const int64_t *colw = &col[nPos * iBoot];

        for (int j = 0; j < 6; j++) {
            double totp = 0;
            double totw = 0;
            double *d = &distpieces[j * nPos];
            double *w = &weights[j * nPos];
            for (int64_t i = 0; i < nPos; i++) {
                int64_t c = colw[i];
                totp += d[c];
                totw += w[c];
            }
            dists[j] = totw > 0.01 ? totp / totw : 3.0;
            if (options.logdist) {
                dists[j] = logCorrect(dists[j]);
            }
        }
        support1 = dists[qAC] + dists[qBD] - dists[qAB] - dists[qCD];
        support2 = dists[qAD] + dists[qBC] - dists[qAB] - dists[qCD];
        if (support1 > 0 && support2 > 0) {
            nSupport++;
        }
    } /* end loop over bootstrap replicates */
    return nSupport / (double) options.nBootstrap;
}

AbsNeighbourJoining(void)::resampleColumns(std::vector<int64_t> &col) {
    col.resize(nPos * options.nBootstrap);
    for (int64_t i = 0; i < options.nBootstrap; i++) {
        for (int64_t j = 0; j < nPos; j++) {
            int64_t pos = (int64_t) (knuth_rand() * nPos);
            if (pos < 0) {
                pos = 0;
            } else if (pos == nPos) {
                pos = nPos - 1;
            }
            col[i * nPos + j] = pos;
        }
    }
    if (options.verbose > 5) {
        for (int i = 0; i < 3 && i < options.nBootstrap; i++) {
            log << "Boot" << i;
            for (int64_t j = 0; j < nPos; j++) {
                log << "\t" << col[i * nPos + j];
            }
            log << std::endl;
        }
    }
}

AbsNeighbourJoining(template<typename Profile_t> void)::
outProfile(Profile &out, std::vector<Profile_t> &_profiles, int64_t nProfiles) {
    out.reset();
    out.nVectors = nPos;
    out.setVectorSize(nPos * nCodeSize, 0);
    if (distanceMatrix) {
        out.setCodeDistSize(nPos * options.nCodes);
    }
    const double inweight = 1.0 / nProfiles;

    // Each worker owns consecutive columns. Only the input vectors are packed:
    // index their starting offsets once, without grouping any floating-point sums.
    std::vector<int64_t> offsets;
    #pragma omp parallel
    {
        const int team = omp_get_num_threads();
        const int tid = omp_get_thread_num();
        const int64_t begin = nPos * tid / team;
        const int64_t end = nPos * (tid + 1) / team;
        #pragma omp single
        { offsets.resize((team - 1) * nProfiles); }

        #pragma omp for schedule(static)
        for (int64_t in = 0; in < nProfiles; ++in) {
            const Profile &p = asRef(_profiles[in]);
            if (p.nVectors == 0) {
                continue;
            }
            int64_t pos = 0, count = 0;
            for (int t = 1; t < team; ++t) {
                const int64_t boundary = nPos * t / team;
                while (pos < boundary) {
                    count += p.weights[pos] > 0 && p.codes[pos] == NOCODE;
                    ++pos;
                }
                offsets[(t - 1) * nProfiles + in] = count;
            }
        }

        for (int64_t i = begin; i < end; ++i) {
            out.codes[i] = NOCODE;
            out.weights[i] = 0;
        }
        for (int64_t in = 0; in < nProfiles; ++in) {
            Profile &p = asRef(_profiles[in]);
            int64_t iFreq = tid == 0 ? 0 : offsets[(tid - 1) * nProfiles + in];
            for (int64_t i = begin; i < end; ++i) {
                const numeric_t w = p.weights[i];
                if (w > 0) {
                    out.weights[i] += w * inweight;
                    addToFreq(out.vectors + i * nCodeSize, w, p.codes[i], getFreq(p, i, iFreq));
                }
            }
        }
        for (int64_t i = begin; i < end; ++i) {
            if (out.weights[i] <= 0) {
                out.weights[i] = (numeric_t) 1e-20; // always store a vector
            }
            normalizeFreq(out.vectors + i * nCodeSize);
            if (distanceMatrix) {
                setCodeDist(out, i);
            }
        }

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < nCons; ++i) {
            out.nOn[i] = out.nOff[i] = 0;
            for (int64_t in = 0; in < nProfiles; ++in) {
                out.nOn[i] += asRef(_profiles[in]).nOn[i];
                out.nOff[i] += asRef(_profiles[in]).nOff[i];
            }
        }
    }
    if (options.verbose > 10) {
        log << strformat("Average %" PRId64 " profiles", nProfiles) << std::endl;
    }
}

AbsNeighbourJoining(void)::addToFreq(numeric_t fOut[], double weight, int64_t codeIn, numeric_t fIn[]) {
    addToFreq(fOut, weight, codeIn, fIn, distanceMatrix);
}

AbsNeighbourJoining(void)::addToFreq(numeric_t fOut[], double weight, int64_t codeIn, numeric_t fIn[],
                                     DistanceMatrix <Precision, op_t::ALIGNMENT> &dmat) {
    assert(fOut != nullptr);
    if (fIn != nullptr) {
        operations.vector_add_mult(fOut, fIn, weight, options.nCodes);
    } else if (dmat) {
        assert(codeIn != NOCODE);
        operations.vector_add_mult(fOut, dmat.codeFreq[codeIn], weight, options.nCodes);
    } else {
        assert(codeIn != NOCODE);
        fOut[codeIn] += weight;
    }
}

/* Make the (unrotated) frequencies sum to 1
   Simply dividing by total_weight is not ideal because of roundoff error
   So compute total_freq instead
*/
AbsNeighbourJoining(void)::normalizeFreq(numeric_t freq[]) {
    normalizeFreq(freq, distanceMatrix);
}

AbsNeighbourJoining(void)::normalizeFreq(numeric_t freq[], DistanceMatrix <Precision, op_t::ALIGNMENT> &dmat) {
    double total_freq = 0;
    if (dmat) {
        /* The total frequency is dot_product(true_frequencies, 1)
           So we rotate the 1 vector by eigeninv (stored in eigentot)
        */
        total_freq = operations.vector_multiply_sum(freq, dmat.eigentot, options.nCodes);
    } else {
        for (int k = 0; k < options.nCodes; k++) {
            total_freq += freq[k];
        }
    }
    if (total_freq > options.fPostTotalTolerance) {
        numeric_t inverse_weight = 1.0 / total_freq;
        operations.vector_multiply_by(freq, inverse_weight, options.nCodes, freq);
    } else {
        /* This can happen if we are in a very low-weight region, e.g. if a mostly-gap position gets weighted down
           repeatedly; just set them all to arbitrary but legal values */
        if (!dmat) {
            for (int k = 0; k < options.nCodes; k++) {
                freq[k] = 1.0 / options.nCodes;
            }
        } else {
            for (int k = 0; k < options.nCodes; k++) {
                freq[k] = dmat.codeFreq[0][k];
            }
        }
    }
}

AbsNeighbourJoining(void)::setCodeDist(Profile &profile, int64_t site) {
    codeDistances(profile.vectors + site * nCodeSize, profile.codeDist + site * options.nCodes);
}

AbsNeighbourJoining(void)::codeDistances(numeric_t *f, numeric_t *dist) {
    const auto &rot = distanceMatrix.eigeninv;
    const auto &eigen = distanceMatrix.eigenval;
    // Vectorize across codes, using the transpose of codeFreq to read contiguous
    // rows. For each code, keep the exact four-lane fold of ProfileReductions.
    if (options.nCodes == 20) {
#if defined(__AVX512F__)
        if (op_t::ALIGNMENT == 64 && sizeof(numeric_t) == sizeof(double)) {
            const auto *fd = reinterpret_cast<const double *>(f);
            const auto *rd = reinterpret_cast<const double (*)[MAXCODES]>(rot);
            const auto *ed = reinterpret_cast<const double *>(eigen);
            auto *dd = reinterpret_cast<double *>(dist);
            auto term8 = [&](int j, int col) {
                return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(fd[j]), _mm512_loadu_pd(&rd[j][col])),
                                     _mm512_set1_pd(ed[j]));
            };
            auto lane8 = [&](int j, int col) {
                const __m512d lo = _mm512_add_pd(term8(j, col), term8(j + 8, col));
                const __m512d hi = _mm512_add_pd(term8(j + 4, col), term8(j + 12, col));
                return _mm512_add_pd(_mm512_add_pd(lo, hi), term8(j + 16, col));
            };
            for (int col = 0; col < 16; col += 8) {
                _mm512_storeu_pd(dd + col, _mm512_add_pd(_mm512_add_pd(lane8(0, col), lane8(2, col)),
                                                         _mm512_add_pd(lane8(1, col), lane8(3, col))));
            }
            auto term4 = [&](int j) {
                return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(fd[j]), _mm256_loadu_pd(&rd[j][16])),
                                     _mm256_set1_pd(ed[j]));
            };
            auto lane4 = [&](int j) {
                const __m256d lo = _mm256_add_pd(term4(j), term4(j + 8));
                const __m256d hi = _mm256_add_pd(term4(j + 4), term4(j + 12));
                return _mm256_add_pd(_mm256_add_pd(lo, hi), term4(j + 16));
            };
            _mm256_storeu_pd(dd + 16, _mm256_add_pd(_mm256_add_pd(lane4(0), lane4(2)),
                                                    _mm256_add_pd(lane4(1), lane4(3))));
            return;
        }
#endif
#if defined(__AVX2__)
        if (op_t::ALIGNMENT == 32 && sizeof(numeric_t) == sizeof(double)) {
            const auto *fd = reinterpret_cast<const double *>(f);
            const auto *rd = reinterpret_cast<const double (*)[MAXCODES]>(rot);
            const auto *ed = reinterpret_cast<const double *>(eigen);
            auto *dd = reinterpret_cast<double *>(dist);
            for (int col = 0; col < 20; col += 4) {
                auto term4 = [&](int j) {
                    return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(fd[j]), _mm256_loadu_pd(&rd[j][col])),
                                         _mm256_set1_pd(ed[j]));
                };
                auto lane4 = [&](int j) {
                    const __m256d lo = _mm256_add_pd(term4(j), term4(j + 8));
                    const __m256d hi = _mm256_add_pd(term4(j + 4), term4(j + 12));
                    return _mm256_add_pd(_mm256_add_pd(lo, hi), term4(j + 16));
                };
                _mm256_storeu_pd(dd + col, _mm256_add_pd(_mm256_add_pd(lane4(0), lane4(2)),
                                                         _mm256_add_pd(lane4(1), lane4(3))));
            }
            return;
        }
#endif
        #pragma omp simd
        for (int k = 0; k < 20; ++k) {
            auto term = [&](int j) { return (f[j] * rot[j][k]) * eigen[j]; };
            auto lane = [&](int j) {
                return ((term(j) + term(j + 8)) + (term(j + 4) + term(j + 12))) + term(j + 16);
            };
            dist[k] = (lane(0) + lane(2)) + (lane(1) + lane(3));
        }
    } else {
        for (int k = 0; k < options.nCodes; ++k) {
            dist[k] = operations.vector_multiply3_sum(f,
                                                     distanceMatrix.codeFreq[k], distanceMatrix.eigenval, options.nCodes);
        }
    }
}

AbsNeighbourJoining(double)::
profileDistPiece(int64_t code1, int64_t code2, numeric_t f1[], numeric_t f2[], numeric_t codeDist2[]) {
    if (distanceMatrix) {
        if (code1 != NOCODE && code2 != NOCODE) { /* code1 vs code2 */
            return distanceMatrix.distances[code1][code2];
        } else if (codeDist2 != nullptr && code1 != NOCODE) { /* code1 vs. codeDist2 */
            return codeDist2[code1];
        } else { /* f1 vs f2 */
            if (f1 == nullptr) {
                if (code1 == NOCODE) { return (10.0); }
                f1 = &distanceMatrix.codeFreq[code1][0];
            }
            if (f2 == nullptr) {
                if (code2 == NOCODE) { return (10.0); }
                f2 = &distanceMatrix.codeFreq[code2][0];
            }
            return operations.vector_multiply3_sum(f1, f2, distanceMatrix.eigenval, options.nCodes);
        }
    } else {
        /* no matrix */
        if (code1 != NOCODE) {
            if (code2 != NOCODE) {
                return (code1 == code2 ? 0.0 : 1.0); /* code1 vs code2 */
            } else {
                if (f2 == nullptr) { return (10.0); }
                return 1.0 - f2[code1]; /* code1 vs. f2 */
            }
        } else {
            if (code2 != NOCODE) {
                if (f1 == nullptr) { return (10.0); }
                return 1.0 - f1[code2]; /* f1 vs code2 */
            } else { /* f1 vs. f2 */
                if (f1 == nullptr || f2 == nullptr) { return (10.0); }
                double piece = 1.0;
                for (int k = 0; k < options.nCodes; k++) {
                    piece -= f1[k] * f2[k];
                }
                return piece;
            }
        }
    }
}

AbsNeighbourJoining(int64_t)::packedOffset(const Profile &p, int64_t begin) const {
    if (!p.nVectors) return 0;
    if (p.nVectors == nPos) return begin;
    int64_t count = 0;
    #pragma omp simd reduction(+:count)
    for (int64_t i = 0; i < begin; ++i)
        count += (p.weights[i] > 0) & (p.codes[i] == NOCODE);
    return count;
}

AbsNeighbourJoining(void)::updateOutProfile(Profile &out, Profile &old1, Profile &old2, Profile &_new,
                                            int64_t nActiveOld) {
    assert(nActiveOld > 0);
    out.codeDistDirty = out.codeDistSize != 0;
    // Each range starts at the corresponding packed offset in each input.
    // The out-profile itself is dense and has no cross-column dependencies.
    auto update = [&](int64_t begin, int64_t end) {
        int64_t iFreq1 = packedOffset(old1, begin), iFreq2 = packedOffset(old2, begin);
        int64_t iFreqNew = packedOffset(_new, begin);
        for (int64_t i = begin; i < end; ++i) {
            numeric_t *fOut = out.vectors + i * nCodeSize;
            numeric_t *fOld1 = getFreq(old1, i, iFreq1);
            numeric_t *fOld2 = getFreq(old2, i, iFreq2);
            numeric_t *fNew = getFreq(_new, i, iFreqNew);

            assert(out.codes[i] == NOCODE && fOut != nullptr); /* No no-vector optimization for outprofiles */
            if (options.verbose > 3 && i < 3) {
                log << strformat("Updating out-profile position %" PRId64 " weight %f (mult %f)",
                                 i, out.weights[i], out.weights[i] * nActiveOld) << std::endl;
            }
            double originalMult = out.weights[i] * nActiveOld;
            double newMult = originalMult + _new.weights[i] - old1.weights[i] - old2.weights[i];
            out.weights[i] = newMult / (nActiveOld - 1);
            if (out.weights[i] <= 0) {
                out.weights[i] = (numeric_t) 1e-20; /* always use the vector */
            }

#if defined(__AVX512F__)
            if (op_t::ALIGNMENT == 64 && sizeof(numeric_t) == sizeof(double) && distanceMatrix && options.nCodes == 20) {
                double *od = reinterpret_cast<double *>(fOut);
                __m512d v0 = _mm512_mul_pd(_mm512_loadu_pd(od), _mm512_set1_pd(originalMult));
                __m512d v1 = _mm512_mul_pd(_mm512_loadu_pd(od + 8), _mm512_set1_pd(originalMult));
                __m256d v2 = _mm256_mul_pd(_mm256_loadu_pd(od + 16), _mm256_set1_pd(originalMult));
                auto addVec = [&](double w, char code, numeric_t *vec) {
                    const double *src = reinterpret_cast<const double *>(
                        vec ? vec : distanceMatrix.codeFreq[int(code)]);
                    v0 = _mm512_add_pd(v0, _mm512_mul_pd(_mm512_loadu_pd(src), _mm512_set1_pd(w)));
                    v1 = _mm512_add_pd(v1, _mm512_mul_pd(_mm512_loadu_pd(src + 8), _mm512_set1_pd(w)));
                    v2 = _mm256_add_pd(v2, _mm256_mul_pd(_mm256_loadu_pd(src + 16), _mm256_set1_pd(w)));
                };
                if (old1.weights[i] > 0) addVec(-old1.weights[i], old1.codes[i], fOld1);
                if (old2.weights[i] > 0) addVec(-old2.weights[i], old2.codes[i], fOld2);
                if (_new.weights[i] > 0) addVec(_new.weights[i], _new.codes[i], fNew);
                const double *et = reinterpret_cast<const double *>(distanceMatrix.eigentot);
                const __m512d p01 = _mm512_add_pd(_mm512_mul_pd(v0, _mm512_loadu_pd(et)),
                                                  _mm512_mul_pd(v1, _mm512_loadu_pd(et + 8)));
                __m256d lanes = _mm256_add_pd(_mm256_setzero_pd(),
                    _mm256_add_pd(_mm512_castpd512_pd256(p01), _mm512_extractf64x4_pd(p01, 1)));
                lanes = _mm256_add_pd(lanes, _mm256_mul_pd(v2, _mm256_loadu_pd(et + 16)));
                const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(lanes), _mm256_extractf128_pd(lanes, 1));
                const double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
                if (total > options.fPostTotalTolerance) {
                    const double inv = 1.0 / total;
                    _mm512_storeu_pd(od, _mm512_mul_pd(v0, _mm512_set1_pd(inv)));
                    _mm512_storeu_pd(od + 8, _mm512_mul_pd(v1, _mm512_set1_pd(inv)));
                    _mm256_storeu_pd(od + 16, _mm256_mul_pd(v2, _mm256_set1_pd(inv)));
                } else {
                    std::copy_n(distanceMatrix.codeFreq[0], 20, fOut);
                }
            } else
#endif
#if defined(__AVX2__)
            if (op_t::ALIGNMENT == 32 && sizeof(numeric_t) == sizeof(double) && distanceMatrix && options.nCodes == 20) {
                double *od = reinterpret_cast<double *>(fOut);
                __m256d v[5];
                for (int b = 0; b < 5; ++b)
                    v[b] = _mm256_mul_pd(_mm256_loadu_pd(od + 4 * b), _mm256_set1_pd(originalMult));
                auto addVec = [&](double w, char code, numeric_t *vec) {
                    const double *src = reinterpret_cast<const double *>(
                        vec ? vec : distanceMatrix.codeFreq[int(code)]);
                    const __m256d vw = _mm256_set1_pd(w);
                    for (int b = 0; b < 5; ++b)
                        v[b] = _mm256_add_pd(v[b], _mm256_mul_pd(_mm256_loadu_pd(src + 4 * b), vw));
                };
                if (old1.weights[i] > 0) addVec(-old1.weights[i], old1.codes[i], fOld1);
                if (old2.weights[i] > 0) addVec(-old2.weights[i], old2.codes[i], fOld2);
                if (_new.weights[i] > 0) addVec(_new.weights[i], _new.codes[i], fNew);
                const double *et = reinterpret_cast<const double *>(distanceMatrix.eigentot);
                const __m256d a02 = _mm256_add_pd(_mm256_mul_pd(v[0], _mm256_loadu_pd(et)),
                                                  _mm256_mul_pd(v[2], _mm256_loadu_pd(et + 8)));
                const __m256d a13 = _mm256_add_pd(_mm256_mul_pd(v[1], _mm256_loadu_pd(et + 4)),
                                                  _mm256_mul_pd(v[3], _mm256_loadu_pd(et + 12)));
                __m256d lanes = _mm256_add_pd(_mm256_setzero_pd(), _mm256_add_pd(a02, a13));
                lanes = _mm256_add_pd(lanes, _mm256_mul_pd(v[4], _mm256_loadu_pd(et + 16)));
                const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(lanes), _mm256_extractf128_pd(lanes, 1));
                const double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
                if (total > options.fPostTotalTolerance) {
                    const __m256d inv = _mm256_set1_pd(1.0 / total);
                    for (int b = 0; b < 5; ++b) _mm256_storeu_pd(od + 4 * b, _mm256_mul_pd(v[b], inv));
                } else {
                    std::copy_n(distanceMatrix.codeFreq[0], 20, fOut);
                }
            } else
#endif
            {
                for (int64_t k = 0; k < options.nCodes; k++) {
                    fOut[k] *= originalMult;
                }

                if (old1.weights[i] > 0) {
                    addToFreq(fOut, -old1.weights[i], old1.codes[i], fOld1);
                }
                if (old2.weights[i] > 0) {
                    addToFreq(fOut, -old2.weights[i], old2.codes[i], fOld2);
                }
                if (_new.weights[i] > 0) {
                    addToFreq(fOut, _new.weights[i], _new.codes[i], fNew);
                }

                /* And renormalize */
                normalizeFreq(fOut);
            }

            if (options.verbose > 2 && i < 3) {
                log << strformat("Updated out-profile position %" PRId64 " weight %f (mult %f)",
                                 i, out.weights[i], out.weights[i] * nActiveOld);
                if (out.weights[i] > 0) {
                    for (int k = 0; k < options.nCodes; k++) {
                        log << strformat(" %c:%f", (distanceMatrix ? '?' : options.codesString[k]), fOut[k]);
                    }
                }
                log << std::endl;
            }
        }
        assert(end != nPos || (iFreq1 == old1.nVectors && iFreq2 == old2.nVectors && iFreqNew == _new.nVectors));
    };
    if (options.threads > 1 && nPos >= 2048 && options.verbose <= 2) {
        #pragma omp parallel num_threads(std::min(16, options.threads))
        {
            const int tid = omp_get_thread_num(), team = omp_get_num_threads();
            update(nPos * tid / team, nPos * (tid + 1) / team);
        }
    } else {
        update(0, nPos);
    }

    /* update constraints -- note in practice this should be a no-op */
    for (int64_t i = 0; i < nCons; i++) {
        out.nOn[i] += _new.nOn[i] - old1.nOn[i] - old2.nOn[i];
        out.nOff[i] += _new.nOff[i] - old1.nOff[i] - old2.nOff[i];
    }
}

// Materialize one generation of the code table only for a batch that
// amortizes it. Publish it before any worker starts reading the table.
AbsNeighbourJoining(void)::prepareOutDistances(int64_t queries) {
    if (!outprofile.codeDistDirty || queries < 16) return;
    #pragma omp parallel for schedule(static) if(nPos >= 2048) num_threads(std::min(16, options.threads))
    for (int64_t i = 0; i < nPos; ++i) setCodeDist(outprofile, i);
    outprofile.codeDistDirty = false;
}

AbsNeighbourJoining(void)::setOutDistance(int64_t iNode, int64_t nActive) {
    if (nOutDistActive[iNode] == nActive) {
        return;
    }

    /* May be called by InitNJ before we have parents */
    assert(iNode >= 0 && (parent.empty() || parent[iNode] < 0));
    Besthit dist;
    profileDist(profiles[iNode], outprofile, dist);
    finishOutDistance(iNode, nActive, dist);
}

AbsNeighbourJoining(void)::finishOutDistance(int64_t iNode, int64_t nActive, const Besthit &dist) {
    debug().outprofileOps++;

    /* out(A) = sum(X!=A) d(A,X)
       = sum(X!=A) (profiledist(A,X) - diam(A) - diam(X))
       = sum(X!=A) profiledist(A,X) - (N-1)*diam(A) - (totdiam - diam(A))

       in the absence of gaps:
       profiledist(A,out) = mean profiledist(A, all active nodes)
       sum(X!=A) profiledist(A,X) = N * profiledist(A,out) - profiledist(A,A)

       With gaps, we need to take the weights of the comparisons into account, where
       w(Ai) is the weight of position i in profile A:
       w(A,B) = sum_i w(Ai) * w(Bi)
       d(A,B) = sum_i w(Ai) * w(Bi) * d(Ai,Bi) / w(A,B)

       sum(X!=A) profiledist(A,X) ~= (N-1) * profiledist(A, Out w/o A)
       profiledist(A, Out w/o A) = sum_X!=A sum_i d(Ai,Xi) * w(Ai) * w(Bi) / ( sum_X!=A sum_i w(Ai) * w(Bi) )
       d(A, Out) = sum_A sum_i d(Ai,Xi) * w(Ai) * w(Bi) / ( sum_X sum_i w(Ai) * w(Bi) )

       and so we get
       profiledist(A,out w/o A) = (top of d(A,Out) - top of d(A,A)) / (weight of d(A,Out) - weight of d(A,A))
       top = dist * weight
       with another correction of nActive because the weight of the out-profile is the average
       weight not the total weight.
    */
    double top = (nActive - 1) * (dist.dist * dist.weight * nActive - selfweight[iNode] * selfdist[iNode]);
    double bottom = (dist.weight * nActive - selfweight[iNode]);
    double pdistOutWithoutA = top / bottom;
    outDistances[iNode] = bottom > 0.01 ?
                          pdistOutWithoutA - diameter[iNode] * (nActive - 1) -
                          (totdiam - diameter[iNode])
                                        : 3.0;
    outHits[iNode] = {dist.dist, dist.weight};
    nOutDistActive[iNode] = nActive;

    if (options.verbose > 3 && iNode < 5) {
        #pragma omp critical
        {
            log << strformat(
                    "NewOutDist for %" PRId64 " %f from dist %f selfd %f diam %f totdiam %f newActive %" PRId64,
                    iNode, outDistances[iNode], dist.dist, selfdist[iNode], diameter[iNode],
                    totdiam, nActive) << std::endl;
        };
    }
    if (options.verbose > 6 && (iNode % 10) == 0) {
        #pragma omp critical
        { ;
            /* Compute the actual out-distance and compare */
            double total = 0.0;
            double total_pd = 0.0;
            for (int64_t j = 0; j < maxnode; j++) {
                if (j != iNode && (parent.empty() || parent[j] < 0)) {
                    Besthit bh;
                    profileDist(profiles[iNode], profiles[j], bh);
                    total_pd += bh.dist;
                    total += bh.dist - (diameter[iNode] + diameter[j]);
                }
            }
            log << strformat("OutDist for Node %" PRId64 " %f truth %f profiled %f truth %f pd_err %f",
                             iNode, outDistances[iNode], total, pdistOutWithoutA, total_pd,
                             fabs(pdistOutWithoutA - total_pd)) << std::endl;
        };
    }
}

AbsNeighbourJoining(void)::setCriterion(int64_t nActive, Besthit &join) {
    if (join.i < 0 || join.j < 0 || parent[join.i] >= 0 || parent[join.j] >= 0) {
        return;
    }
    assert(nOutDistActive[join.i] >= nActive);
    assert(nOutDistActive[join.j] >= nActive);

    int64_t nDiffAllow = options.tophitsMult > 0 ? (int64_t) (nActive * options.staleOutLimit) : 0;
    if (nOutDistActive[join.i] - nActive > nDiffAllow) {
        setOutDistance(join.i, nActive);
    }
    if (nOutDistActive[join.j] - nActive > nDiffAllow) {
        setOutDistance(join.j, nActive);
    }
    double outI = outDistances[join.i];
    if (nOutDistActive[join.i] != nActive) {
        outI *= (nActive - 1) / (double) (nOutDistActive[join.i] - 1);
    }
    double outJ = outDistances[join.j];
    if (nOutDistActive[join.j] != nActive) {
        outJ *= (nActive - 1) / (double) (nOutDistActive[join.j] - 1);
    }
    join.criterion = join.dist - (outI + outJ) / (double) (nActive - 2);
    if (options.verbose > 2 && nActive <= 5) {
        #pragma omp critical
        {
            log << strformat("Set Criterion to join %" PRId64 " %" PRId64 " with nActive=%" PRId64
                             " dist+penalty %.3f criterion %.3f",
                             join.i, join.j, nActive, join.dist, join.criterion) << std::endl;
        }
    }
}

AbsNeighbourJoining(void)::setDistCriterion(int64_t nActive, Besthit &hit) {
    if (hit.i < (int64_t) nSeqs && hit.j < (int64_t) nSeqs) {
        seqDist(profiles[hit.i].codes, profiles[hit.j].codes, hit);
    } else {
        profileDist(profiles[hit.i], profiles[hit.j], hit);
        hit.dist -= (diameter[hit.i] + diameter[hit.j]);
    }
    hit.dist += options.constraintWeight * (double) joinConstraintPenalty(hit.i, hit.j);
    setCriterion(nActive, hit);
}

AbsNeighbourJoining(double)::SHSupport(const double *bootCounts, const double loglk[3],
                                       double *site_likelihoods) {
    const double delta = std::min(loglk[0] - loglk[1], loglk[0] - loglk[2]);
    if (delta <= 0.0) {
        return 0.0;
    }
    if (op_t::ALIGNMENT >= 32) {
        deterministic_log_batch(site_likelihoods, site_likelihoods, 3 * nPos);
    } else {
        for (int64_t i = 0; i < 3 * nPos; ++i) {
            site_likelihoods[i] = deterministic_log(site_likelihoods[i]);
        }
    }

    // Keep one tile of independent replicates in registers. Each lane visits
    // positions in order and reuses the same count for all three topologies.
    int64_t votes = 0;
    const int64_t boots = options.nBootstrap;
    for (int64_t b = 0; b < boots; b += 8) {
        alignas(64) double x[8], y[8], z[8];
        std::fill_n(x, 8, -loglk[0]);
        std::fill_n(y, 8, -loglk[1]);
        std::fill_n(z, 8, -loglk[2]);
        for (int64_t p = 0; p < nPos; ++p) {
            const double *counts = bootCounts + p * boots + b;
            #pragma omp simd simdlen(8)
            for (int lane = 0; lane < 8; ++lane) {
                x[lane] += site_likelihoods[p] * counts[lane];
                y[lane] += site_likelihoods[nPos + p] * counts[lane];
                z[lane] += site_likelihoods[2 * nPos + p] * counts[lane];
            }
        }
        for (int lane = 0; lane < std::min<int64_t>(8, boots - b); ++lane) {
            const double high = std::max(x[lane], y[lane]), low = std::min(x[lane], y[lane]);
            const double second = std::max(low, std::min(high, z[lane]));
            votes += std::max(high, z[lane]) - second < delta;
        }
    }
    return votes / (double) boots;
}

AbsNeighbourJoining(void)::profileDist(Profile &profile1, Profile &profile2, Besthit &hit) {
    double top = 0, denom = 0;
    const bool matrix = distanceMatrix;
    const int n = options.nCodes;
    // Keep the 20-state reduction visible to the compiler even when
    // the alphabet comes from the runtime options.
    auto dot = [&](numeric_t *x, numeric_t *y) {
        return n == 20 ? operations.vector_multiply3_sum(x, y, distanceMatrix.eigenval, 20)
                       : operations.vector_multiply3_sum(x, y, distanceMatrix.eigenval, n);
    };
    if (matrix && n==20 && parallelSites() && (profile1.nVectors || profile2.nVectors)
        && !(profile2.codeDistSize && !profile2.codeDistDirty)) {
        // Parallelize the dot products, then keep the original scalar
        // site order for the two dependent sums.
        distanceTerms.resize(nPos);
        distanceWeights.resize(nPos);
        #pragma omp parallel
        {
            const int worker=omp_get_thread_num(), team=omp_get_num_threads();
            const int64_t first=nPos*worker/team, end=nPos*(worker+1)/team;
            int64_t ix=packedOffset(profile1,first), iy=packedOffset(profile2,first);
            for (int64_t i=first; i<end; ++i) {
                const int x=profile1.codes[i], y=profile2.codes[i];
                const auto wx=profile1.weights[i], wy=profile2.weights[i];
                const int64_t a=ix, b=iy;
                ix+=(wx>0) & (x==NOCODE);
                iy+=(wy>0) & (y==NOCODE);
                double w=0., term=0.;
                if (wx>0 && wy>0) {
                    w=wx*wy;
                    if (x!=NOCODE && y!=NOCODE) term=w*distanceMatrix.distances[x][y];
                    else {
                        auto *u=x==NOCODE ? profile1.vectors+a*nCodeSize : distanceMatrix.codeFreq[x];
                        auto *v=y==NOCODE ? profile2.vectors+b*nCodeSize : distanceMatrix.codeFreq[y];
                        term=w*operations.vector_multiply3_sum(u,v,distanceMatrix.eigenval,20);
                    }
                }
                distanceWeights[i]=w;
                distanceTerms[i]=term;
            }
        }
        for (int64_t i=0; i<nPos; ++i) {
            denom+=distanceWeights[i];
            top+=distanceTerms[i];
        }
    } else if (profile1.nVectors == 0 && profile2.nVectors == 0) {
        for (int64_t i = 0; i < nPos; ++i) {
            const numeric_t w1 = profile1.weights[i], w2 = profile2.weights[i];
            if ((w1 > 0) & (w2 > 0)) {
                const double weight = w1 * w2;
                denom += weight;
                const int a = profile1.codes[i], b = profile2.codes[i];
                top += weight * (matrix ? (double) distanceMatrix.distances[a][b] : (double) (a != b));
            }
        }
    } else if (matrix && profile1.nVectors == nPos && profile2.nVectors == nPos) {
        // Dense profiles have exactly one vector at every position.
        for (int64_t i = 0; i < nPos; ++i) {
            const double weight = profile1.weights[i] * profile2.weights[i];
            denom += weight;
            top += weight * dot(profile1.vectors + i * nCodeSize, profile2.vectors + i * nCodeSize);
        }
    } else if (matrix && (profile1.nVectors == nPos || profile2.nVectors == nPos)) {
        // Only the sparse side has gaps or packed vectors. The dense outprofile
        // also caches its distance to each code for this common NJ operation.
        const bool denseFirst = profile1.nVectors == nPos;
        Profile &dense = denseFirst ? profile1 : profile2;
        Profile &sparse = denseFirst ? profile2 : profile1;
        const bool cached = !denseFirst && dense.codeDistSize && !dense.codeDistDirty;
        int64_t j = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            if (sparse.weights[i] > 0) {
                const double weight = profile1.weights[i] * profile2.weights[i];
                denom += weight;
                const int code = sparse.codes[i];
                if (cached && code != NOCODE) {
                    top += weight * dense.codeDist[i * n + code];
                } else {
                    numeric_t *f = code == NOCODE ? sparse.vectors + j++ * nCodeSize
                                                 : distanceMatrix.codeFreq[code];
                    numeric_t *d = dense.vectors + i * nCodeSize;
                    top += weight * dot(denseFirst ? d : f, denseFirst ? f : d);
                }
            }
        }
        assert(j == sparse.nVectors);
    } else if (matrix && n == 20 && (!profile1.nVectors || !profile2.nVectors)) {
        // A coded leaf has no packed offset. Only advance the mixed
        // profile, including when the leaf has a gap at this site.
        const bool first = profile1.nVectors == 0;
        Profile &mixed = first ? profile2 : profile1;
        Profile &coded = first ? profile1 : profile2;
        int64_t j = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            if (mixed.weights[i] <= 0) continue;
            const int code = mixed.codes[i];
            const int64_t offset = j;
            j += code == NOCODE;
            if (coded.weights[i] <= 0) continue;
            const double weight = profile1.weights[i] * profile2.weights[i];
            denom += weight;
            if (code == NOCODE) {
                auto *v = mixed.vectors + offset * nCodeSize;
                auto *f = distanceMatrix.codeFreq[int(coded.codes[i])];
                top += weight * operations.vector_multiply3_sum(first ? f : v, first ? v : f,
                                                                distanceMatrix.eigenval, 20);
            } else {
                top += weight * distanceMatrix.distances[int(profile1.codes[i])][int(profile2.codes[i])];
            }
        }
        assert(j == mixed.nVectors);
    } else if (matrix && n == 20) {
        // Both inputs are packed. Advance the two offsets independently
        // even when a gap on the other side skips this position.
        int64_t ix = 0, iy = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            const int cx = profile1.codes[i], cy = profile2.codes[i];
            const numeric_t wx = profile1.weights[i], wy = profile2.weights[i];
            const int64_t jx = ix, jy = iy;
            ix += (wx > 0) & (cx == NOCODE);
            iy += (wy > 0) & (cy == NOCODE);
            if ((wx > 0) & (wy > 0)) {
                const double weight = wx * wy;
                denom += weight;
                if ((cx != NOCODE) & (cy != NOCODE)) {
                    top += weight * distanceMatrix.distances[cx][cy];
                } else {
                    auto *fx = cx == NOCODE ? profile1.vectors + jx * nCodeSize : distanceMatrix.codeFreq[cx];
                    auto *fy = cy == NOCODE ? profile2.vectors + jy * nCodeSize : distanceMatrix.codeFreq[cy];
                    top += weight * operations.vector_multiply3_sum(fx, fy, distanceMatrix.eigenval, 20);
                }
            }
        }
        assert(ix == profile1.nVectors && iy == profile2.nVectors);
    } else {
        int64_t iFreq1 = 0, iFreq2 = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            numeric_t *f1 = getFreq(profile1, i, iFreq1);
            numeric_t *f2 = getFreq(profile2, i, iFreq2);
            if (profile1.weights[i] > 0 && profile2.weights[i] > 0) {
                const double weight = profile1.weights[i] * profile2.weights[i];
                denom += weight;
                const double piece = profileDistPiece(profile1.codes[i], profile2.codes[i], f1, f2, nullptr);
                top += weight * piece;
            }
        }
        assert(iFreq1 == profile1.nVectors);
        assert(iFreq2 == profile2.nVectors);
    }

    hit.weight = denom > 0 ? denom : 0.01; /* 0.01 is an arbitrarily low value of weight (normally >>1) */
    hit.dist = denom > 0 ? top / denom : 1;
    debug().profileOps++;
}

AbsNeighbourJoining(double)::pairLogLk(Profile &p1, Profile &p2, double length, double site_likelihoods[]) {
    double lk = 1.0;
    double loglk = 0.0;        /* stores underflow of lk during the loop over positions */

    assert(!rates.rates.empty());
    auto &work = mlScratch();
    auto &expeigenRates = work.eigen1;
    if (transmat) {
        expEigenRates(length, expeigenRates);
    }

    if (!transmat) {    /* Jukes-Cantor */
        assert (options.nCodes == 4);
        auto &pSame = work.same1;
        auto &pDiff = work.diff1;

        pSameVector(length, pSame);
        pDiffVector(pSame, pDiff);

        int64_t iFreqA = 0;
        int64_t iFreqB = 0;
        for (int64_t i = 0; i < nPos; i++) {
            int64_t iRate = rates.ratecat[i];
            double wA = p1.weights[i];
            double wB = p2.weights[i];
            int64_t codeA = p1.codes[i];
            int64_t codeB = p2.codes[i];
            numeric_t *fA = getFreq(p1, i, iFreqA);
            numeric_t *fB = getFreq(p2, i, iFreqB);
            double lkAB = 0;

            if (fA == nullptr && fB == nullptr) {
                if (codeA == NOCODE) {    /* A is all gaps */
                    /* gap to gap is sum(j) 0.25 * (0.25 * pSame + 0.75 * pDiff) = sum(i) 0.25*0.25 = 0.25
                       gap to any character gives the same result
                    */
                    lkAB = 0.25;
                } else if (codeB == NOCODE) { /* B is all gaps */
                    lkAB = 0.25;
                } else if (codeA == codeB) { /* A and B match */
                    lkAB = pSame[iRate] * wA * wB + 0.25 * (1 - wA * wB);
                } else {        /* codeA != codeB */
                    lkAB = pDiff[iRate] * wA * wB + 0.25 * (1 - wA * wB);
                }
            } else if (fA == nullptr) {
                /* Compare codeA to profile of B */
                if (codeA == NOCODE)
                    lkAB = 0.25;
                else
                    lkAB = wA * (pDiff[iRate] + fB[codeA] * (pSame[iRate] - pDiff[iRate])) + (1.0 - wA) * 0.25;
                /* because lkAB = wA * P(codeA->B) + (1-wA) * 0.25
                   P(codeA -> B) = sum(j) P(B==j) * (j==codeA ? pSame : pDiff)
                   = sum(j) P(B==j) * pDiff +
                   = pDiff + P(B==codeA) * (pSame-pDiff)
                */
            } else if (fB == nullptr) { /* Compare codeB to profile of A */
                if (codeB == NOCODE) {
                    lkAB = 0.25;
                } else {
                    lkAB = wB * (pDiff[iRate] + fA[codeB] * (pSame[iRate] - pDiff[iRate])) + (1.0 - wB) * 0.25;
                }
            } else { /* both are full profiles */
                for (int j = 0; j < 4; j++) {
                    lkAB += fB[j] * (fA[j] * pSame[iRate] + (1 - fA[j]) * pDiff[iRate]); /* P(A|B) */
                }
            }
            assert(lkAB > 0);
            lk *= lkAB;
            while (lk < Constants::LkUnderflow) {
                lk *= Constants::LkUnderflowInv;
                loglk -= Constants::LogLkUnderflow;
            }
            if (site_likelihoods != nullptr) {
                site_likelihoods[i] *= lkAB;
            }
        }
    } else if (options.nCodes == 4) {    /* matrix model on nucleotides */
        int64_t iFreqA = 0;
        int64_t iFreqB = 0;
        numeric_t fAmix[4], fBmix[4];
        numeric_t *fGap = &transmat.codeFreq[NOCODE][0];

        for (int64_t i = 0; i < nPos; i++) {
            int64_t iRate = rates.ratecat[i];
            numeric_t *expeigen = &expeigenRates[iRate * nCodeSize];
            double wA = p1.weights[i];
            double wB = p2.weights[i];
            if (wA == 0 && wB == 0 && p1.codes[i] == NOCODE && p2.codes[i] == NOCODE) {
                /* Likelihood of A vs B is 1, so nothing changes
                   Do not need to advance iFreqA or iFreqB */
                continue;
            }
            numeric_t *fA = getFreq(p1, i, iFreqA);
            numeric_t *fB = getFreq(p2, i, iFreqB);
            if (fA == nullptr) {
                fA = &transmat.codeFreq[(int) p1.codes[i]][0];
            }
            if (wA > 0.0 && wA < 1.0) {
                for (int64_t j = 0; j < 4; j++) {
                    fAmix[j] = wA * fA[j] + (1.0 - wA) * fGap[j];
                }
                fA = fAmix;
            }
            if (fB == nullptr) {
                fB = &transmat.codeFreq[(int) p2.codes[i]][0];
            }
            if (wB > 0.0 && wB < 1.0) {
                for (int64_t j = 0; j < 4; j++) {
                    fBmix[j] = wB * fB[j] + (1.0 - wB) * fGap[j];
                }
                fB = fBmix;
            }
            /* SSE3 instructions do not speed this step up:
           numeric_t lkAB = vector_multiply3_sum(expeigen, fA, fB); */
            // dsp this is where check for <=0 was added in 2.1.1.LG
            double lkAB = 0;
            for (int j = 0; j < 4; j++) {
                lkAB += expeigen[j] * fA[j] * fB[j];
            }
            assert(lkAB > 0);
            if (site_likelihoods != nullptr)
                site_likelihoods[i] *= lkAB;
            lk *= lkAB;
            while (lk < Constants::LkUnderflow) {
                lk *= Constants::LkUnderflowInv;
                loglk -= Constants::LogLkUnderflow;
            }
            while (lk > Constants::LkUnderflowInv) {
                lk *= Constants::LkUnderflow;
                loglk += Constants::LogLkUnderflow;
            }
        }
    } else if (options.nCodes == 20) {    /* matrix model on amino acids */
        int64_t iFreqA = 0;
        int64_t iFreqB = 0;
        alignas(op_t::ALIGNMENT) numeric_t fAmix[20], fBmix[20];
        numeric_t *fGap = &transmat.codeFreq[NOCODE][0];

        for (int64_t i = 0; i < nPos; i++) {
            int64_t iRate = rates.ratecat[i];
            numeric_t *expeigen = &expeigenRates[iRate * nCodeSize];
            double wA = p1.weights[i];
            double wB = p2.weights[i];
            if (wA == 0 && wB == 0 && p1.codes[i] == NOCODE && p2.codes[i] == NOCODE) {
                /* Likelihood of A vs B is 1, so nothing changes
                   Do not need to advance iFreqA or iFreqB */
                continue;
            }
            numeric_t *fA = getFreq(p1, i, iFreqA);
            numeric_t *fB = getFreq(p2, i, iFreqB);
            if (fA == nullptr) {
                fA = &transmat.codeFreq[(int) p1.codes[i]][0];
            }
            if (wA > 0.0 && wA < 1.0) {
                #pragma omp simd
                for (int j = 0; j < 20; j++) {
                    fAmix[j] = wA * fA[j] + (1.0 - wA) * fGap[j];
                }
                fA = fAmix;
            }
            if (fB == nullptr) {
                fB = &transmat.codeFreq[(int) p2.codes[i]][0];
            }
            if (wB > 0.0 && wB < 1.0) {
                #pragma omp simd
                for (int j = 0; j < 20; j++) {
                    fBmix[j] = wB * fB[j] + (1.0 - wB) * fGap[j];
                }
                fB = fBmix;
            }
            numeric_t lkAB = operations.vector_multiply3_sum(expeigen, fA, fB, 20);
            if (!(lkAB > 0)) {
                /* If this happens, it indicates a numerical problem that needs to be addressed elsewhere,
                   so report all the details */
                log << "# superFastTree::PairLogLk -- numerical problem!" << std::endl;
                log << "# This block is intended for loading into R" << std::endl;

                log << strformat("lkAB = %.8g", lkAB) << std::endl;
                log << strformat("Branch_length= %.8g\nalignment_position=%" PRId64 "\n"
                                 "nCodes=%d\nrate_category=%" PRId64 "\nrate=%.8g",
                                 length, i, options.nCodes, iRate, rates.rates[iRate]) << std::endl;
                log << strformat("wA=%.8g\nwB=%.8g", wA, wB) << std::endl;
                log << strformat("codeA = %d\ncodeB = %d", p1.codes[i], p2.codes[i]) << std::endl;

                log << "fA = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    log << (j == 0 ? "" : ",") << strformat(" %.8g", fA[j]);
                }
                log << ")" << std::endl;

                log << "fB = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    log << (j == 0 ? "" : ",") << strformat(" %.8g", fB[j]);
                }
                log << ")" << std::endl;

                log << "stat = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    log << (j == 0 ? "" : ",") << strformat(" %.8g", transmat.stat[j]);
                }
                log << ")" << std::endl;

                log << "eigenval = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    log << (j == 0 ? "" : ",") << strformat(" %.8g", transmat.eigenval[j]);
                }
                log << ")" << std::endl;

                log << "expeigen = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    log << (j == 0 ? "" : ",") << strformat(" %.8g", expeigen[j]);
                }
                log << ")" << std::endl;

                log << "codeFreq = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    for (int k = 0; k < options.nCodes; k++) {
                        log << (j == 0 && k == 0 ? "" : ",") << strformat(" %.8g", transmat.codeFreq[j][k]);
                    }
                }
                log << ")" << std::endl;

                log << "eigeninv = c(";
                for (int j = 0; j < options.nCodes; j++) {
                    for (int k = 0; k < options.nCodes; k++) {
                        log << (j == 0 && k == 0 ? "" : ",") << strformat(" %.8g", transmat.eigeninv[j][k]);
                    }
                }
                log << ")" << std::endl;

                log << "# Transform into matrices and compute un-rotated vectors for profiles A and B" << std::endl;
                log << "codeFreq = matrix(codeFreq,nrow=20);" << std::endl;
                log << "eigeninv = matrix(eigeninv,nrow=20);" << std::endl;
                log << "unrotA = stat * (eigeninv %*% fA)" << std::endl;
                log << "unrotB = stat * (eigeninv %*% fB)" << std::endl;
                log << "# End of R block" << std::endl;

            }
            assert(lkAB > 0);
            if (site_likelihoods != nullptr)
                site_likelihoods[i] *= lkAB;
            lk *= lkAB;
            while (lk < Constants::LkUnderflow) {
                lk *= Constants::LkUnderflowInv;
                loglk -= Constants::LogLkUnderflow;
            }
            while (lk > Constants::LkUnderflowInv) {
                lk *= Constants::LkUnderflow;
                loglk += Constants::LogLkUnderflow;
            }
        }
    } else {
        assert(0);            /* illegal nCodes */
    }

    loglk += deterministic_log(lk);
    debug().nLkCompute++;
    return (loglk);
}

// Retain the position of double gaps for the fixed reduction lanes.
// GPU searches round the same (left * right) product before applying rates.
AbsNeighbourJoining(void)::preparePair(QuartetOpt &qo, Profile &a, Profile &b) {
    qo.pair1 = &a;
    qo.pair2 = &b;
    qo.prepared = nullptr;
    if (!transmat || options.nCodes != 20) {
        return;
    }

    auto &work = mlScratch();
    const bool compact=columns && columns->repeated();
    const int64_t size=compact ? int64_t(columns->first.size()) : nPos;
    work.rateOffsets.resize(size);
    work.products.resize(size*nCodeSize);
    auto fill=[&](int64_t begin, int64_t end) {
        int64_t ia=packedOffset(a,begin), ib=packedOffset(b,begin);
        for (int64_t i=begin; i<end; ++i) {
            const numeric_t wa=a.weights[i], wb=b.weights[i];
            if ((wa>0 && wa<1) || (wb>0 && wb<1)) return false;
            numeric_t *fa=getFreq(a,i,ia);
            numeric_t *fb=getFreq(b,i,ib);
            const int64_t k=compact ? columns->id[i] : i;
            if (compact && columns->first[k]!=i) continue;
            if (!wa && !wb && a.codes[i]==NOCODE && b.codes[i]==NOCODE) {
                work.rateOffsets[k]=-1;
                continue;
            }
            operations.vector_multiply(fa ? fa : transmat.codeFreq[int(a.codes[i])],
                                       fb ? fb : transmat.codeFreq[int(b.codes[i])],20,
                                       work.products.data()+k*nCodeSize);
            work.rateOffsets[k]=rates.ratecat[i]*nCodeSize;
        }
        return true;
    };
    if (parallelSites()) {
        bool complete=true;
        #pragma omp parallel reduction(&&:complete)
        {
            const int worker=omp_get_thread_num(), team=omp_get_num_threads();
            complete=fill(nPos*worker/team,nPos*(worker+1)/team);
        }
        if (!complete) return;
    } else if (!fill(0,nPos)) return;
    qo.prepared = &work;
}

// The amino-acid matrix is fixed. setMLRates invalidates the worker
// caches before changing the site assignments.
AbsNeighbourJoining(Precision *)::cachedEigenRates(MLScratch &work, double length) {
    const size_t width = nCodeSize * rates.rates.size();
    uint64_t bits;
    std::memcpy(&bits, &length, sizeof(bits));
    const size_t slot = (((bits ^ (bits >> 32)) * UINT64_C(11400714819323198485)) >> 48) % MLScratch::slots;
    work.multipliers.resize(MLScratch::slots * width);
    numeric_t *table = work.multipliers.data() + slot * width;
    if (work.length[slot] != length) {
        fillEigenRates(length, table);
        work.length[slot] = length;
    }
    return table;
}

AbsNeighbourJoining(double)::preparedPairLogLk(QuartetOpt &qo, double length) {
    auto &work = *qo.prepared;
    auto *table = cachedEigenRates(work, length);
    SiteProduct value;
    auto *product = work.products.data();
    const bool compact=work.rateOffsets.size()!=size_t(nPos);
    const bool parallel=parallelSites();
    if (compact || parallel) {
        // Compute each independent term once, then replay its original
        // position. Even equal columns may belong to different lanes.
        const int64_t size=work.rateOffsets.size();
        work.terms.resize(size);
        auto evaluate=[&](int64_t i) {
            auto offset=work.rateOffsets[i];
            work.terms[i]=offset<0 ? 1 : operations.vector_multiply_sum(
                    product+i*nCodeSize,table+offset,20);
        };
        if (parallel) {
            #pragma omp parallel for schedule(static)
            for (int64_t i=0; i<size; ++i) evaluate(i);
        } else {
            for (int64_t i=0; i<size; ++i) evaluate(i);
        }
        for (int64_t i=0; i<nPos; ++i) {
            const auto term=work.terms[compact ? columns->id[i] : i];
            if (!(term>0)) return pairLogLk(*qo.pair1,*qo.pair2,length,nullptr);
            value.multiply(i,term);
        }
        debug().nLkCompute++;
        return value.logLikelihood();
    }
    for (int64_t i = 0; i < nPos; ++i, product += nCodeSize) {
        const auto offset = work.rateOffsets[i];
        if (offset < 0) continue;
        const numeric_t term = operations.vector_multiply_sum(product, table + offset, 20);
        if (!(term > 0)) {
            // Preserve the detailed numerical diagnostics of the general path.
            return pairLogLk(*qo.pair1, *qo.pair2, length, nullptr);
        }
        value.multiply(i, term);
    }
    debug().nLkCompute++;
    return value.logLikelihood();
}

AbsNeighbourJoining(double)::pairNegLogLk(double x, QuartetOpt &qo) {
    assert(qo.pair1 != nullptr && qo.pair2 != nullptr);
    qo.nEval++;
    double loglk = qo.prepared ? preparedPairLogLk(qo, x) : pairLogLk(*qo.pair1, *qo.pair2, x, nullptr);
    assert(loglk < 1e100);
    if (options.verbose > 5) {
        log << strformat("PairLogLk(%.4f) =  %.4f", x, loglk) << std::endl;
    }
    return -loglk;
}

AbsNeighbourJoining(void)::correctedPairDistances(Profile *_profiles[], int nProfiles, double distances[6]) {
    assert(_profiles != nullptr);
    assert(nProfiles > 1 && nProfiles <= 4);
    Besthit hit[6];

    for (int iHit = 0, i = 0; i < nProfiles; i++) {
        for (int j = i + 1; j < nProfiles; j++, iHit++) {
            profileDist(*_profiles[i], *_profiles[j], hit[iHit]);
        }
    }
    finishPairDistances(hit, nProfiles, distances);
}

AbsNeighbourJoining(void)::finishPairDistances(const Besthit hit[], int nProfiles, double distances[6]) {
    for (int iHit = 0; iHit < nProfiles * (nProfiles - 1) / 2; ++iHit) {
        distances[iHit] = hit[iHit].dist;
    }
    if (options.pseudoWeight > 0) {
        /* Estimate the prior distance */
        double dTop = 0;
        double dBottom = 0;
        for (int iHit = 0; iHit < (nProfiles * (nProfiles - 1)) / 2; iHit++) {
            dTop += hit[iHit].dist * hit[iHit].weight;
            dBottom += hit[iHit].weight;
        }
        double prior = (dBottom > 0.01) ? dTop / dBottom : 3.0;
        for (int iHit = 0; iHit < (nProfiles * (nProfiles - 1)) / 2; iHit++)
            distances[iHit] = (distances[iHit] * hit[iHit].weight + prior * options.pseudoWeight)
                              / (hit[iHit].weight + options.pseudoWeight);
    }
    if (options.logdist) {
        for (int iHit = 0; iHit < (nProfiles * (nProfiles - 1)) / 2; iHit++)
            distances[iHit] = logCorrect(distances[iHit]);
    }
}

AbsNeighbourJoining(void)::quartetConstraintPenalties(Profile *profiles4[4], double penalty[3]) {
    for (int i = 0; i < 3; i++) {
        penalty[i] = 0.0;
    }
    if (nCons == 0) {
        return;
    }

    for (int64_t iC = 0; iC < nCons; iC++) {
        double part[3];
        if (quartetConstraintPenaltiesPiece(profiles4, iC, /*OUT*/part)) {
            for (int i = 0; i < 3; i++) {
                penalty[i] += part[i];
            }

            if (options.verbose > 2
                && (std::fabs(part[ABvsCD] - part[ACvsBD]) > 0.001 || std::fabs(part[ABvsCD] - part[ADvsBC]) > 0.001)) {
                log << strformat("Constraint Penalties at %" PRId64 ": ABvsCD %.3f ACvsBD %.3f ADvsBC %.3f "
                                 "%" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64
                                 " %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64,
                                 iC, part[ABvsCD], part[ACvsBD], part[ADvsBC],
                                 profiles4[0]->nOn[iC], profiles4[0]->nOff[iC],
                                 profiles4[1]->nOn[iC], profiles4[1]->nOff[iC],
                                 profiles4[2]->nOn[iC], profiles4[2]->nOff[iC],
                                 profiles4[3]->nOn[iC], profiles4[3]->nOff[iC]) << std::endl;
            }
        }
    }
    if (options.verbose > 2) {
        log << strformat("Total Constraint Penalties: ABvsCD %.3f ACvsBD %.3f ADvsBC %.3f",
                         penalty[ABvsCD], penalty[ACvsBD], penalty[ADvsBC]) << std::endl;
    }
}

AbsNeighbourJoining(double)::pairConstraintDistance(int64_t nOn1, int64_t nOff1, int64_t nOn2, int64_t nOff2) {
    double f1 = nOn1 / (double) (nOn1 + nOff1);
    double f2 = nOn2 / (double) (nOn2 + nOff2);
    /* 1 - f1 * f2 - (1-f1)*(1-f2) = 1 - f1 * f2 - 1 + f1 + f2 - f1 * f2 */
    return (f1 + f2 - 2.0 * f1 * f2);
}

AbsNeighbourJoining(bool)::splitViolatesConstraint(Profile *profiles[4], int64_t iConstraint) {
    int codes[4]; /* 0 for off, 1 for on, -1 for split (quit if not constrained at all) */
    for (int64_t i = 0; i < 4; i++) {
        if (profiles[i]->nOn[iConstraint] + profiles[i]->nOff[iConstraint] == 0) {
            return false;
        } else if (profiles[i]->nOn[iConstraint] > 0 && profiles[i]->nOff[iConstraint] == 0) {
            codes[i] = 1;
        } else if (profiles[i]->nOn[iConstraint] == 0 && profiles[i]->nOff[iConstraint] > 0) {
            codes[i] = 0;
        } else {
            codes[i] = -1;
        }
    }
    int n0 = 0;
    int n1 = 0;
    for (int i = 0; i < 4; i++) {
        if (codes[i] == 0) {
            n0++;
        } else if (codes[i] == 1) {
            n1++;
        }
    }
    /* 3 on one side means no violation, even if other is code -1
       otherwise must have code != -1 and agreement on the split
     */
    if (n0 >= 3 || n1 >= 3) {
        return (false);
    }
    if (n0 == 2 && n1 == 2 && codes[0] == codes[1] && codes[2] == codes[3]) {
        return (false);
    }
    return true;
}

AbsNeighbourJoining(bool)::quartetConstraintPenaltiesPiece(Profile *profiles4[4], int64_t iC, double piece[3]) {
    int64_t nOn[4];
    int64_t nOff[4];

    int64_t nSplit = 0;
    int64_t nPlus = 0;
    int64_t nMinus = 0;

    for (int64_t i = 0; i < 4; i++) {
        nOn[i] = profiles4[i]->nOn[iC];
        nOff[i] = profiles4[i]->nOff[iC];
        if (nOn[i] + nOff[i] == 0)
            return (false);        /* ignore */
        else if (nOn[i] > 0 && nOff[i] > 0)
            nSplit++;
        else if (nOn[i] > 0)
            nPlus++;
        else
            nMinus++;
    }
    /* If just one of them is split or on the other side and the others all agree, also ignore */
    if (nPlus >= 3 || nMinus >= 3) {
        return false;
    }
    piece[ABvsCD] = options.constraintWeight
                    * (pairConstraintDistance(nOn[0], nOff[0], nOn[1], nOff[1])
                       + pairConstraintDistance(nOn[2], nOff[2], nOn[3], nOff[3]));
    piece[ACvsBD] = options.constraintWeight
                    * (pairConstraintDistance(nOn[0], nOff[0], nOn[2], nOff[2])
                       + pairConstraintDistance(nOn[1], nOff[1], nOn[3], nOff[3]));
    piece[ADvsBC] = options.constraintWeight
                    * (pairConstraintDistance(nOn[0], nOff[0], nOn[3], nOff[3])
                       + pairConstraintDistance(nOn[2], nOff[2], nOn[1], nOff[1]));
    return true;
}

AbsNeighbourJoining(void)::seqDist(char codes1[], char codes2[], Besthit &hit) {
    double top = 0;        /* summed over positions */
    int64_t nUse = 0;
    if (!distanceMatrix) {
        int64_t nDiff = 0;
        #pragma omp simd reduction(+:nUse,nDiff)
        for (int64_t i = 0; i < nPos; i++) {
            if (codes1[i] != NOCODE && codes2[i] != NOCODE) {
                nUse++;
                if (codes1[i] != codes2[i]) nDiff++;
            }
        }
        top = (double) nDiff;
    } else {
        for (int64_t i = 0; i < nPos; i++) {
            if (codes1[i] != NOCODE && codes2[i] != NOCODE) {
                nUse++;
                top += distanceMatrix.distances[(int64_t) codes1[i]][(int64_t) codes2[i]];
            }
        }
    }
    hit.weight = (double) nUse;
    hit.dist = nUse > 0 ? top / (double) nUse : 1.0;
    debug().seqOps++;
}

AbsNeighbourJoining(bool)::updateBestHit(int64_t nActive, Besthit &hit, bool bUpdateDist) {
    int64_t i = activeAncestor(hit.i);
    int64_t j = activeAncestor(hit.j);
    if (i < 0 || j < 0 || i == j) {
        hit.i = -1;
        hit.j = -1;
        hit.weight = 0;
        hit.dist = (numeric_t) 1e20;
        hit.criterion = (numeric_t) 1e20;
        return false;
    }
    if (i != hit.i || j != hit.j) {
        hit.i = i;
        hit.j = j;
        if (bUpdateDist) {
            setDistCriterion(nActive, hit);
        } else {
            hit.dist = (numeric_t) - 1e20;
            hit.criterion = (numeric_t) 1e20;
        }
    }
    return true;
}

AbsNeighbourJoining(double)::MLQuartetOptimize(Profile &pA, Profile &pB, Profile &pC, Profile &pD,
                                               double branch_lengths[5], bool *pStarTest, double *site_likelihoods) {
    double start_length[5];
    for (int j = 0; j < 5; j++) {
        start_length[j] = branch_lengths[j];
        if (branch_lengths[j] < options.MLMinBranchLength) {
            branch_lengths[j] = options.MLMinBranchLength;
        }
    }

    QuartetOpt qopt;
    double f2x, negloglk;

    if (pStarTest != nullptr) {
        *pStarTest = false;
    }

    /* First optimize internal branch, then branch to A, B, C, D, in turn
       May use star test to quit after internal branch
     */
    auto &work = mlScratch();
    Profile &AB = work.ab;
    Profile &CD = work.cd;

    posteriorProfile(AB, pA, pB, branch_lengths[LEN_A], branch_lengths[LEN_B]);
    posteriorProfile(CD, pC, pD, branch_lengths[LEN_C], branch_lengths[LEN_D]);
    preparePair(qopt, AB, CD);
    branch_lengths[LEN_I] = onedimenmin(
            /*xmin*/options.MLMinBranchLength,
            /*xguess*/branch_lengths[LEN_I],
            /*xmax*/6.0,
            /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
            /*data*/qopt,
            /*ftol*/options.MLFTolBranchLength,
            /*atol*/options.MLMinBranchLengthTolerance,
            /*OUT*/negloglk,
            /*OUT*/f2x);

    if (pStarTest != nullptr) {
        assert(site_likelihoods == nullptr);
        double loglkStar = -pairNegLogLk(options.MLMinBranchLength, qopt);
        if (loglkStar < -negloglk - Constants::closeLogLkLimit) {
            *pStarTest = true;
            double off = pairLogLk(pA, pB, branch_lengths[LEN_A] + branch_lengths[LEN_B],/*site_lk*/nullptr)
                         + pairLogLk(pC, pD, branch_lengths[LEN_C] + branch_lengths[LEN_D], /*site_lk*/nullptr);
            return -negloglk + off;
        }
    }
    {
        Profile &BCD = work.triplet;
        posteriorProfile(BCD, pB, CD, branch_lengths[LEN_B], branch_lengths[LEN_I]);
        preparePair(qopt, pA, BCD);
        branch_lengths[LEN_A] = onedimenmin(
                /*xmin*/options.MLMinBranchLength,
                /*xguess*/branch_lengths[LEN_A],
                /*xmax*/6.0,
                /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
                /*data*/qopt,
                /*ftol*/options.MLFTolBranchLength,
                /*atol*/options.MLMinBranchLengthTolerance,
                /*OUT*/negloglk,
                /*OUT*/f2x);
    }
    {
        Profile &ACD = work.triplet;
        posteriorProfile(ACD, pA, CD, branch_lengths[LEN_A], branch_lengths[LEN_I]);
        preparePair(qopt, pB, ACD);
        branch_lengths[LEN_B] = onedimenmin(
                /*xmin*/options.MLMinBranchLength,
                /*xguess*/branch_lengths[LEN_B],
                /*xmax*/6.0,
                /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
                /*data*/qopt,
                /*ftol*/options.MLFTolBranchLength,
                /*atol*/options.MLMinBranchLengthTolerance,
                /*OUT*/negloglk,
                /*OUT*/f2x);
    }
    posteriorProfile(AB, pA, pB, branch_lengths[LEN_A], branch_lengths[LEN_B]);
    {
        Profile &ABD = work.triplet;
        posteriorProfile(ABD, AB, pD, branch_lengths[LEN_I], branch_lengths[LEN_D]);
        preparePair(qopt, pC, ABD);
        branch_lengths[LEN_C] = onedimenmin(
                /*xmin*/options.MLMinBranchLength,
                /*xguess*/branch_lengths[LEN_C],
                /*xmax*/6.0,
                /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
                /*data*/qopt,
                /*ftol*/options.MLFTolBranchLength,
                /*atol*/options.MLMinBranchLengthTolerance,
                /*OUT*/negloglk,
                /*OUT*/f2x);
    }

    Profile &ABC = work.triplet;
    posteriorProfile(ABC, AB, pC, branch_lengths[LEN_I], branch_lengths[LEN_C]);
    preparePair(qopt, pD, ABC);
    branch_lengths[LEN_D] = onedimenmin(
            /*xmin*/options.MLMinBranchLength,
            /*xguess*/branch_lengths[LEN_D],
            /*xmax*/6.0,
            /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
            /*data*/qopt,
            /*ftol*/options.MLFTolBranchLength,
            /*atol*/options.MLMinBranchLengthTolerance,
            /*OUT*/negloglk,
            /*OUT*/f2x);

    /* Compute the total quartet likelihood
       PairLogLk(ABC,D) + PairLogLk(AB,C) + PairLogLk(A,B)
     */
    double loglkABCvsD = -negloglk;
    if (site_likelihoods) {
        for (int64_t j = 0; j < nPos; j++) {
            site_likelihoods[j] = 1.0;
        }
        pairLogLk(ABC, pD, branch_lengths[LEN_D],/*IN/OUT*/site_likelihoods);
    }
    double quartetloglk = loglkABCvsD
                          + pairLogLk(AB, pC, branch_lengths[LEN_I] + branch_lengths[LEN_C],/*IN/OUT*/site_likelihoods)
                          + pairLogLk(pA, pB, branch_lengths[LEN_A] + branch_lengths[LEN_B],/*IN/OUT*/site_likelihoods);

    if (options.verbose > 3) {
        double loglkStart = MLQuartetLogLk(pA, pB, pC, pD, start_length, /*site_lk*/nullptr);
        log << strformat("Optimize loglk from %.5f to %.5f eval %" PRId64 " lengths from\n"
                         "   %.5f %.5f %.5f %.5f %.5f to\n"
                         "   %.5f %.5f %.5f %.5f %.5f",
                         loglkStart, quartetloglk, qopt.nEval,
                         start_length[0], start_length[1], start_length[2], start_length[3], start_length[4],
                         branch_lengths[0], branch_lengths[1], branch_lengths[2], branch_lengths[3], branch_lengths[4])
            << std::endl;
    }
    return quartetloglk;
}

AbsNeighbourJoining(double)::MLPairOptimize(Profile &pA, Profile &pB, double *branch_length) {
    QuartetOpt qopt;
    preparePair(qopt, pA, pB);
    double f2x, negloglk;
    *branch_length = onedimenmin(/*xmin*/options.MLMinBranchLength,
            /*xguess*/*branch_length,
            /*xmax*/6.0,
            /*func*/[this](double x, QuartetOpt &qo) { return pairNegLogLk(x, qo); },
            /*data*/qopt,
            /*ftol*/options.MLFTolBranchLength,
            /*atol*/options.MLMinBranchLengthTolerance,
            /*OUT*/negloglk,
            /*OUT*/f2x);
    return -negloglk;        /* the log likelihood */
}

AbsNeighbourJoining(int64_t)::findSPRSteps(int64_t nodeMove, int64_t nodeAround, std::unique_ptr<Profile> upProfiles[],
                                           SprStep steps[], bool bFirstAC) {
    int64_t iStep;
    for (iStep = 0; iStep < options.maxSPRLength; iStep++) {
        if (child[nodeAround].nChild != 2) {
            break;            /* no further to go */
        }

        /* Consider the NNIs around nodeAround */
        Profile *profiles[4];
        int64_t nodeABCD[4];
        setupABCD(nodeAround, /*OUT*/profiles, /*IN/OUT*/upProfiles, /*OUT*/nodeABCD, /*useML*/false);
        double criteria[3];
        chooseNNI(profiles, criteria);

        /* Do & save the swap */
        auto &step = steps[iStep];
        if (iStep == 0 ? bFirstAC : criteria[ACvsBD] < criteria[ADvsBC]) {
            /* swap B & C to put AC together */
            step.deltaLength = criteria[ACvsBD] - criteria[ABvsCD];
            step.nodes[0] = nodeABCD[1];
            step.nodes[1] = nodeABCD[2];
        } else {
            /* swap AC to put AD together */
            step.deltaLength = criteria[ADvsBC] - criteria[ABvsCD];
            step.nodes[0] = nodeABCD[0];
            step.nodes[1] = nodeABCD[2];
        }

        if (options.verbose > 3) {
            log << strformat("SPR chain step %" PRId64 " for %" PRId64 " around %" PRId64 " swap %" PRId64
                             " %" PRId64 " deltaLen %.5f",
                             iStep + 1, nodeAround, nodeMove, step.nodes[0], step.nodes[1], step.deltaLength)
                << std::endl;
            if (options.verbose > 4)
                printNJInternal(log, /*useLen*/false);
        }
        replaceChild(nodeAround, step.nodes[0], step.nodes[1]);
        replaceChild(parent[nodeAround], step.nodes[1], step.nodes[0]);
        updateForNNI(nodeAround, /*IN/OUT*/upProfiles, /*useML*/false);

        /* set the new nodeAround -- either parent(nodeMove) or sibling(nodeMove) --
           so that it different from current nodeAround
         */
        int64_t newAround[2] = {parent[nodeMove], sibling(nodeMove)};
        if (parent[nodeMove] == root) {
            rootSiblings(nodeMove, /*OUT*/newAround);
        }
        assert(newAround[0] == nodeAround || newAround[1] == nodeAround);
        assert(newAround[0] != newAround[1]);
        nodeAround = newAround[newAround[0] == nodeAround ? 1 : 0];
    }
    return iStep;
}


AbsNeighbourJoining(void)::unwindSPRStep(SprStep &step, std::unique_ptr<Profile> upProfiles[]) {
    int64_t parents[2];
    for (int i = 0; i < 2; i++) {
        assert(step.nodes[i] >= 0 && step.nodes[i] < maxnodes);
        parents[i] = parent[step.nodes[i]];
        assert(parents[i] >= 0);
    }
    assert(parents[0] != parents[1]);
    replaceChild(parents[0], step.nodes[0], step.nodes[1]);
    replaceChild(parents[1], step.nodes[1], step.nodes[0]);
    int iYounger = 0;
    if (parent[parents[0]] == parents[1]) {
        iYounger = 0;
    } else {
        assert(parent[parents[1]] == parents[0]);
        iYounger = 1;
    }
    updateForNNI(parents[iYounger], /*IN/OUT*/upProfiles, /*useML*/false);
}

/* Update the profile of node and its ancestor, and delete nearby out-profiles */
AbsNeighbourJoining(void)::updateForNNI(int64_t node, std::unique_ptr<Profile> upProfiles[], bool useML) {
    if (options.slow) {
        /* exhaustive update */
        for (int64_t i = 0; i < maxnodes; i++) {
            upProfiles[i].reset();
        }

        /* update profiles back to root */
        for (int64_t ancestor = node; ancestor >= 0; ancestor = parent[ancestor]) {
            recomputeProfile(upProfiles, ancestor, useML);
        }

        /* remove any up-profiles made while doing that*/
        for (int64_t i = 0; i < maxnodes; i++) {
            upProfiles[i].reset();
        }
    } else {
        /* if fast, only update around self
           note that upProfile(parent) is still OK after an NNI, but
           up-profiles of uncles may not be
        */
        upProfiles[node].reset();
        for (int64_t i = 0; i < child[node].nChild; i++) {
            upProfiles[child[node].child[i]].reset();
        }
        assert(node != root);
        int64_t iparent = parent[node];
        int64_t neighbors[2] = {iparent, sibling(node)};
        if (iparent == root) {
            rootSiblings(node, /*OUT*/neighbors);
        }
        upProfiles[neighbors[0]].reset();
        upProfiles[neighbors[1]].reset();

        int64_t uncle = sibling(iparent);
        if (uncle >= 0) {
            upProfiles[uncle].reset();
        }
        recomputeProfile(upProfiles, node, useML);
        recomputeProfile(upProfiles, iparent, useML);
    }
}

/* Resets the children entry of parent and also the parent entry of newchild */
AbsNeighbourJoining(void)::replaceChild(int64_t _parent, int64_t oldchild, int64_t newchild) {
    parent[newchild] = _parent;

    for (int64_t iChild = 0; iChild < child[_parent].nChild; iChild++) {
        if (child[_parent].child[iChild] == oldchild) {
            child[_parent].child[iChild] = newchild;
            return;
        }
    }
    assert(0);
}

AbsNeighbourJoining(void)::setupABCD(int64_t node, Profile *profiles4[4], std::unique_ptr<Profile> upProfiles[],
                                     int64_t nodeABCD[4], bool useML) {
    int64_t iparent = parent[node];
    assert(iparent >= 0);
    assert(child[node].nChild == 2);
    nodeABCD[0] = child[node].child[0]; /*A*/
    nodeABCD[1] = child[node].child[1]; /*B*/

    Profile *profile = nullptr;
    if (iparent == root) {
        int64_t sibs[2];
        rootSiblings(node, /*OUT*/sibs);
        nodeABCD[2] = sibs[0];
        nodeABCD[3] = sibs[1];
        if (profiles4 == nullptr) {
            return;
        }
        profile = &profiles[sibs[1]];
    } else {
        nodeABCD[2] = sibling(node);
        assert(nodeABCD[2] >= 0);
        nodeABCD[3] = iparent;
        if (profiles4 == nullptr) {
            return;
        }
        profile = getUpProfile(upProfiles, iparent, useML);
    }
    assert(upProfiles);
    for (int i = 0; i < 3; i++) {
        profiles4[i] = &profiles[nodeABCD[i]];
    }
    profiles4[3] = profile;
}

AbsNeighbourJoining(int64_t)::sibling(int64_t node) {
    int64_t iparent = parent[node];
    if (iparent < 0 || iparent == root) {
        return -1;
    }

    for (int64_t iChild = 0; iChild < child[iparent].nChild; iChild++) {
        if (child[iparent].child[iChild] != node) {
            return (child[iparent].child[iChild]);
        }
    }
    assert(0);
    return -1;
}

AbsNeighbourJoining(void)::rootSiblings(int64_t node, /*OUT*/int64_t sibs[2]) {
    assert(parent[node] == root);
    assert(child[root].nChild == 3);

    int64_t nSibs = 0;
    for (int64_t iChild = 0; iChild < child[root].nChild; iChild++) {
        int64_t ichild = child[root].child[iChild];
        if (ichild != node) {
            assert(nSibs <= 2);
            sibs[nSibs++] = ichild;
        }
    }
}

AbsNeighbourJoining(void)::pSameVector(double length, std::vector<double> &pSame) {
    pSame.resize(rates.rates.size()); /* Value is 1 or 0 so vector operations can not be used*/
    for (int64_t iRate : rates.active) {
        pSame[iRate] = 0.25 + 0.75 * deterministic_exp((-4.0 / 3.0) * std::abs(length * rates.rates[iRate]));
    }
}


AbsNeighbourJoining(void)::pDiffVector(std::vector<double> &pSame, std::vector<double> &pDiff) {
    pDiff.resize(rates.rates.size());
    for (int64_t iRate : rates.active) {
        pDiff[iRate] = (1.0 - pSame[iRate]) / 3.0;
    }
}

AbsNeighbourJoining(void)::
expEigenRates(double length, std::vector<numeric_t, typename op_t::Allocator> &expeigenRates) {
    expeigenRates.resize(nCodeSize * rates.rates.size());
    // A posterior often uses the length just chosen by Brent. Keep a
    // private copy for each side since their cache slots may collide.
    // The uniform-rate sweep changes its rate for every pass.
    if (options.nCodes == 20 && rates.rates.size() > 1 && length > 0) {
        std::copy_n(cachedEigenRates(mlScratch(), length), expeigenRates.size(), expeigenRates.data());
    } else {
        fillEigenRates(length, expeigenRates.data());
    }
}

AbsNeighbourJoining(void)::fillEigenRates(double length, numeric_t *expeigenRates) {
    numeric_t *minimum = nullptr;
    for (int64_t iRate : rates.active) {
        double relLen = length * rates.rates[iRate];
        /* very short branch lengths lead to numerical problems so prevent them */
        if (relLen < options.MLMinRelBranchLength) {
            // Categories clamped to the same length have identical multipliers.
            numeric_t *row = expeigenRates + iRate * nCodeSize;
            if (minimum) {
                std::copy_n(minimum, options.nCodes, row);
                continue;
            }
            minimum = row;
            relLen = options.MLMinRelBranchLength;
        }
        numeric_t *row = expeigenRates + iRate * nCodeSize;
        if (options.fastexp == 0 && sizeof(numeric_t) == sizeof(double)) {
            if (options.nCodes == 20 && op_t::ALIGNMENT >= 32) {
                deterministic_exp20(relLen, reinterpret_cast<const double *>(transmat.eigenval),
                                    reinterpret_cast<double *>(row));
            } else {
                for (int j = 0; j < options.nCodes; ++j)
                    row[j] = deterministic_exp(relLen * transmat.eigenval[j]);
            }
        } else {
            operations.vector_multiply_by(transmat.eigenval, relLen, options.nCodes, row);
            operations.fastexp(row, options.nCodes, options.fastexp);
        }
    }
}

AbsNeighbourJoining(inline Precision*)::getFreq(Profile &p, int64_t &i, int64_t &ivector) {
    return p.weights[i] > 0 && p.codes[i] == NOCODE ? &p.vectors[nCodeSize * (ivector++)] : nullptr;
}

AbsNeighbourJoining(int64_t)::nGaps(int64_t i) {
    assert(i < (int64_t) nSeqs);
    int nGaps = 0;
    for (int64_t p = 0; p < nPos; p++) {
        if (profiles[i].codes[p] == NOCODE) {
            nGaps++;
        }
    }
    return nGaps;
}

AbsNeighbourJoining(void)::setProfile(int64_t node, double weight1) {
    Children &c = child[node];
    assert(c.nChild == 2);
    assert((int64_t) profiles.size() > c.child[0]);
    assert((int64_t) profiles.size() > c.child[1]);
    averageProfile(profiles[node], profiles[c.child[0]], profiles[c.child[1]], weight1);
}

AbsNeighbourJoining(inline void)::averageSite20(numeric_t *f, const Profile &x, const Profile &y, int64_t i,
                                              int64_t jx, int64_t jy, double a, double b,
                                              DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat) {
    const int cx = x.codes[i], cy = y.codes[i];
#if defined(__AVX512F__)
    if (op_t::ALIGNMENT == 64 && sizeof(numeric_t) == sizeof(double)) {
        __m512d m0, m1;
        __m256d m2;
        if (x.weights[i] <= 0) {
            const auto *fy = reinterpret_cast<const double *>(y.vectors + nCodeSize * jy);
            m0 = _mm512_mul_pd(_mm512_loadu_pd(fy), _mm512_set1_pd(b));
            m1 = _mm512_mul_pd(_mm512_loadu_pd(fy + 8), _mm512_set1_pd(b));
            m2 = _mm256_mul_pd(_mm256_loadu_pd(fy + 16), _mm256_set1_pd(b));
        } else {
            const auto *fx = reinterpret_cast<const double *>(cx == NOCODE ? x.vectors + nCodeSize * jx : dmat.codeFreq[cx]);
            m0 = _mm512_mul_pd(_mm512_loadu_pd(fx), _mm512_set1_pd(a));
            m1 = _mm512_mul_pd(_mm512_loadu_pd(fx + 8), _mm512_set1_pd(a));
            m2 = _mm256_mul_pd(_mm256_loadu_pd(fx + 16), _mm256_set1_pd(a));
            if (y.weights[i] > 0) {
                const auto *fy = reinterpret_cast<const double *>(cy == NOCODE ? y.vectors + nCodeSize * jy : dmat.codeFreq[cy]);
                m0 = _mm512_add_pd(m0, _mm512_mul_pd(_mm512_loadu_pd(fy), _mm512_set1_pd(b)));
                m1 = _mm512_add_pd(m1, _mm512_mul_pd(_mm512_loadu_pd(fy + 8), _mm512_set1_pd(b)));
                m2 = _mm256_add_pd(m2, _mm256_mul_pd(_mm256_loadu_pd(fy + 16), _mm256_set1_pd(b)));
            }
        }
        const auto *et = reinterpret_cast<const double *>(dmat.eigentot);
        const __m512d p01 = _mm512_add_pd(_mm512_mul_pd(m0, _mm512_loadu_pd(et)),
                                          _mm512_mul_pd(m1, _mm512_loadu_pd(et + 8)));
        __m256d lanes = _mm256_add_pd(_mm256_setzero_pd(),
            _mm256_add_pd(_mm512_castpd512_pd256(p01), _mm512_extractf64x4_pd(p01, 1)));
        lanes = _mm256_add_pd(lanes, _mm256_mul_pd(m2, _mm256_loadu_pd(et + 16)));
        const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(lanes), _mm256_extractf128_pd(lanes, 1));
        const double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        if (total > options.fPostTotalTolerance) {
            const double inv = 1.0 / total;
            auto *od = reinterpret_cast<double *>(f);
            _mm512_storeu_pd(od, _mm512_mul_pd(m0, _mm512_set1_pd(inv)));
            _mm512_storeu_pd(od + 8, _mm512_mul_pd(m1, _mm512_set1_pd(inv)));
            _mm256_storeu_pd(od + 16, _mm256_mul_pd(m2, _mm256_set1_pd(inv)));
        } else {
            std::copy_n(dmat.codeFreq[0], 20, f);
        }
        return;
    }
#endif
#if defined(__AVX2__)
    if (op_t::ALIGNMENT == 32 && sizeof(numeric_t) == sizeof(double)) {
        __m256d m[5];
        if (x.weights[i] <= 0) {
            const auto *fy = reinterpret_cast<const double *>(y.vectors + nCodeSize * jy);
            const __m256d vb = _mm256_set1_pd(b);
            for (int k = 0; k < 5; ++k) m[k] = _mm256_mul_pd(_mm256_loadu_pd(fy + 4 * k), vb);
        } else {
            const auto *fx = reinterpret_cast<const double *>(cx == NOCODE ? x.vectors + nCodeSize * jx : dmat.codeFreq[cx]);
            const __m256d va = _mm256_set1_pd(a);
            for (int k = 0; k < 5; ++k) m[k] = _mm256_mul_pd(_mm256_loadu_pd(fx + 4 * k), va);
            if (y.weights[i] > 0) {
                const auto *fy = reinterpret_cast<const double *>(cy == NOCODE ? y.vectors + nCodeSize * jy : dmat.codeFreq[cy]);
                const __m256d vb = _mm256_set1_pd(b);
                for (int k = 0; k < 5; ++k)
                    m[k] = _mm256_add_pd(m[k], _mm256_mul_pd(_mm256_loadu_pd(fy + 4 * k), vb));
            }
        }
        const auto *et = reinterpret_cast<const double *>(dmat.eigentot);
        const __m256d a02 = _mm256_add_pd(_mm256_mul_pd(m[0], _mm256_loadu_pd(et)),
                                          _mm256_mul_pd(m[2], _mm256_loadu_pd(et + 8)));
        const __m256d a13 = _mm256_add_pd(_mm256_mul_pd(m[1], _mm256_loadu_pd(et + 4)),
                                          _mm256_mul_pd(m[3], _mm256_loadu_pd(et + 12)));
        __m256d lanes = _mm256_add_pd(_mm256_setzero_pd(), _mm256_add_pd(a02, a13));
        lanes = _mm256_add_pd(lanes, _mm256_mul_pd(m[4], _mm256_loadu_pd(et + 16)));
        const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(lanes), _mm256_extractf128_pd(lanes, 1));
        const double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
        if (total > options.fPostTotalTolerance) {
            const __m256d inv = _mm256_set1_pd(1.0 / total);
            auto *od = reinterpret_cast<double *>(f);
            for (int k = 0; k < 5; ++k) _mm256_storeu_pd(od + 4 * k, _mm256_mul_pd(m[k], inv));
        } else {
            std::copy_n(dmat.codeFreq[0], 20, f);
        }
        return;
    }
#endif
    // Keep the two weighted inputs and their dot product local.
    // Write each output vector only after normalization.
    alignas(op_t::ALIGNMENT) numeric_t mixed[20];
    if (x.weights[i] <= 0) {
        operations.vector_multiply_by(y.vectors + nCodeSize * jy, b, 20, mixed);
    } else {
        auto *fx = cx == NOCODE ? x.vectors + nCodeSize * jx : dmat.codeFreq[cx];
        operations.vector_multiply_by(fx, a, 20, mixed);
        if (y.weights[i] > 0) {
            auto *fy = cy == NOCODE ? y.vectors + nCodeSize * jy : dmat.codeFreq[cy];
            operations.vector_add_mult(mixed, fy, b, 20);
        }
    }
    const double total = operations.vector_multiply_sum(mixed, dmat.eigentot, 20);
    if (total > options.fPostTotalTolerance) {
        operations.vector_multiply_by(mixed, 1.0 / total, 20, f);
    } else {
        std::copy_n(dmat.codeFreq[0], 20, f);
    }
}

AbsNeighbourJoining(void)::averageProfile(Profile &out, Profile &profile1, Profile &profile2, double weight1) {
    averageProfile(out, profile1, profile2, weight1, distanceMatrix);
}

AbsNeighbourJoining(void)::averageProfile(Profile &out, Profile &profile1, Profile &profile2, double bionjWeight,
                                          DistanceMatrix <Precision, op_t::ALIGNMENT> &dmat) {
    if (bionjWeight < 0) {
        bionjWeight = 0.5;
    }
    out.nGaps = 0;
    if (out.codeDistSize) {
        out.setCodeDistSize(0);
    }

    int64_t count = 0;
    #pragma omp simd reduction(+:count)
    for (int64_t i = 0; i < nPos; ++i) {
        const numeric_t x = profile1.weights[i], y = profile2.weights[i];
        const char cx = profile1.codes[i], cy = profile2.codes[i];
        const numeric_t w = bionjWeight * x + (1.0 - bionjWeight) * y;
        const char code = x <= 0 ? cy : (y <= 0 || cx == cy ? cx : NOCODE);
        out.weights[i] = w;
        out.codes[i] = w > 0 ? code : NOCODE;
        count += (w > 0) & (code == NOCODE);
    }
    out.nVectors = count;

    // Matrix profiles overwrite every active element. The unrotated path
    // adds sparse codes to zero, so it still needs cleared vectors.
    const size_t required = out.nVectors * nCodeSize;
    if (!dmat || (!out.scratch && (out.storeLevel == 2 || out.vectorsSize != required))) {
        if (dmat && options.nCodes==20 && options.verbose<=10) out.allocateVectors(required,true);
        else out.setVectorSize(required,0,true);
    }

    debug().nProfileFreqAlloc += out.nVectors;
    debug().nProfileFreqAvoid += nPos - out.nVectors;
    if (dmat && options.nCodes == 20 && options.verbose <= 10) {
        auto fill = [&](int64_t begin, int64_t end) {
            int64_t ix = packedOffset(profile1, begin), iy = packedOffset(profile2, begin);
            int64_t pos = packedOffset(out, begin);
            for (int64_t i = begin; i < end; ++i) {
                const int64_t jx = ix, jy = iy;
                const numeric_t wx = profile1.weights[i], wy = profile2.weights[i];
                ix += (wx > 0) & (profile1.codes[i] == NOCODE);
                iy += (wy > 0) & (profile2.codes[i] == NOCODE);
                if (out.weights[i] > 0 && out.codes[i] == NOCODE) {
                    averageSite20(out.vectors + nCodeSize * pos++, profile1, profile2, i, jx, jy,
                                  wx * bionjWeight, wy * (1.0 - bionjWeight), dmat);
                }
            }
        };
        if (out.nVectors >= 1024 && options.threads > 1 && !omp_get_level()) {
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num(), team = omp_get_num_threads();
                fill(nPos * tid / team, nPos * (tid + 1) / team);
            }
        } else {
            fill(0, nPos);
        }
    } else {
        int64_t iFreqOut = 0;
        int64_t iFreq1 = 0;
        int64_t iFreq2 = 0;
        for (int64_t i = 0; i < nPos; i++) {
            numeric_t *f = getFreq(out, i, iFreqOut);
            numeric_t *f1 = getFreq(profile1, i, iFreq1);
            numeric_t *f2 = getFreq(profile2, i, iFreq2);
            if (f != nullptr) {
                const double a = profile1.weights[i] * bionjWeight;
                const double b = profile2.weights[i] * (1.0 - bionjWeight);
                if (dmat) {
                    if (profile1.weights[i] > 0) {
                        if (!f1) {
                            f1 = dmat.codeFreq[(int) profile1.codes[i]];
                        }
                        operations.vector_multiply_by(f1, a, options.nCodes, f);
                        if (profile2.weights[i] > 0) {
                            if (!f2) {
                                f2 = dmat.codeFreq[(int) profile2.codes[i]];
                            }
                            operations.vector_add_mult(f, f2, b, options.nCodes);
                        }
                    } else {
                        // A single non-gap code would have been packed as a code.
                        assert(f2);
                        operations.vector_multiply_by(f2, b, options.nCodes, f);
                    }
                } else {
                    if (profile1.weights[i] > 0) {
                        addToFreq(f, a, profile1.codes[i], f1, dmat);
                    }
                    if (profile2.weights[i] > 0) {
                        addToFreq(f, b, profile2.codes[i], f2, dmat);
                    }
                }
                normalizeFreq(f, dmat);
            } /* end if computing f */
            if (options.verbose > 10 && i < 5) {
                log << strformat("Average profiles: pos %" PRId64 " in-w1 %f in-w2 %f bionjWeight %f to weight %f code %d",
                                 i, profile1.weights[i], profile2.weights[i], bionjWeight, out.weights[i], out.codes[i])
                    << std::endl;
                if (f != nullptr) {
                    for (int k = 0; k < options.nCodes; k++) {
                        log << strformat("\t%c:%f", options.codesString[k], f ? f[k] : -1.0);
                    }
                    log << std::endl;
                }
            }
        } /* end loop over positions */
        assert(iFreq1 == profile1.nVectors);
        assert(iFreq2 == profile2.nVectors);
        assert(iFreqOut == out.nVectors);
    }

    /* compute total constraints */
    for (int64_t i = 0; i < nCons; i++) {
        out.nOn[i] = profile1.nOn[i] + profile2.nOn[i];
        out.nOff[i] = profile1.nOff[i] + profile2.nOff[i];
    }
    debug().profileAvgOps++;
}

AbsNeighbourJoining(void)::
posteriorProfile(Profile &out, Profile &p1, Profile &p2, double len1, double len2) {
    if (len1 < options.MLMinBranchLength) {
        len1 = options.MLMinBranchLength;
    }
    if (len2 < options.MLMinBranchLength) {
        len2 = options.MLMinBranchLength;
    }

    // Matrix models write exactly one packed vector per non-gap site.
    // Count before filling to avoid copying a dense profile just to shrink it.
    std::fill_n(out.codes, nPos, NOCODE);
    if (transmat) {
        int64_t count = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            const bool gap = p1.codes[i] == NOCODE && p2.codes[i] == NOCODE
                             && p1.weights[i] == 0 && p2.weights[i] == 0;
            out.weights[i] = gap ? 0 : 1;
            count += !gap;
        }
        out.nVectors = count;
    } else {
        std::fill_n(out.weights, nPos, 1);
        out.nVectors = nPos;
    }
    const size_t required = out.nVectors * nCodeSize;
    // Every component is assigned below. Scratch profiles are preallocated,
    // and repeated rate sweeps leave persistent packed sizes unchanged.
    if (!out.scratch && (out.storeLevel == 2 || out.vectorsSize != required)) {
        if (transmat) out.allocateVectors(required,true);
        else out.setVectorSize(required,0,false);
    }

    int64_t iFreqOut = 0;
    int64_t iFreq1 = 0;
    int64_t iFreq2 = 0;
    auto &work = mlScratch();
    auto &expeigenRates1 = work.eigen1;
    auto &expeigenRates2 = len1 == len2 ? work.eigen1 : work.eigen2;

    if (transmat) {
        expEigenRates(len1, expeigenRates1);
        if (len1 != len2) {
            expEigenRates(len2, expeigenRates2);
        }
    }

    if (!transmat) {    /* Jukes-Cantor */
        assert(options.nCodes == 4);

        auto &PSame1 = work.same1;
        auto &PDiff1 = work.diff1;
        auto &PSame2 = work.same2;
        auto &PDiff2 = work.diff2;

        pSameVector(len1, PSame1);
        pDiffVector(PSame1, PDiff1);
        pSameVector(len2, PSame2);
        pDiffVector(PSame2, PDiff2);

        numeric_t mix1[4], mix2[4];

        for (int64_t i = 0; i < nPos; i++) {
            int64_t iRate = rates.ratecat[i];
            double w1 = p1.weights[i];
            double w2 = p2.weights[i];
            int code1 = p1.codes[i];
            int code2 = p2.codes[i];
            numeric_t *f1 = getFreq(p1, i,/*IN/OUT*/iFreq1);
            numeric_t *f2 = getFreq(p2, i,/*IN/OUT*/iFreq2);

            /* First try to store a simple profile */
            if (f1 == nullptr && f2 == nullptr) {
                if (code1 == NOCODE && code2 == NOCODE) {
                    out.codes[i] = NOCODE;
                    out.weights[i] = 0.0;
                    continue;
                } else if (code1 == NOCODE) {
                    /* Posterior(parent | character & gap, len1, len2) = Posterior(parent | character, len1)
                       = PSame() for matching characters and 1-PSame() for the rest
                       = (pSame - pDiff) * character + (1-(pSame-pDiff)) * gap
                    */
                    out.codes[i] = (char) code2;
                    out.weights[i] = w2 * (PSame2[iRate] - PDiff2[iRate]);
                    continue;
                } else if (code2 == NOCODE) {
                    out.codes[i] = (char) code1;
                    out.weights[i] = w1 * (PSame1[iRate] - PDiff1[iRate]);
                    continue;
                } else if (code1 == (char) code2) {
                    out.codes[i] = (char) code1;
                    double f12code = (w1 * PSame1[iRate] + (1 - w1) * 0.25) * (w2 * PSame2[iRate] + (1 - w2) * 0.25);
                    double f12other = (w1 * PDiff1[iRate] + (1 - w1) * 0.25) * (w2 * PDiff2[iRate] + (1 - w2) * 0.25);
                    /* posterior probability of code1/code2 after scaling */
                    double pcode = f12code / (f12code + 3 * f12other);
                    /* Now f = w * (code ? 1 : 0) + (1-w) * 0.25, so to get pcode we need
                       fcode = 1/4 + w1*3/4 or w = (f-1/4)*4/3
                     */
                    out.weights[i] = (pcode - 0.25) * 4.0 / 3.0;
                    /* This can be zero because of numerical problems, I think */
                    if (out.weights[i] < 1e-6) {
                        if (options.verbose > 1) {
                            log << strformat(
                                    "Replaced weight %f with %f from w1 %f w2 %f PSame %f %f f12code %f f12other %f",
                                    out.weights[i], 1e-6,
                                    w1, w2,
                                    PSame1[iRate], PSame2[iRate],
                                    f12code, f12other) << std::endl;
                        }
                        out.weights[i] = (numeric_t) 1e-6;
                    }
                    continue;
                }
            }
            /* if we did not compute a simple profile, then do the full computation and
               store the full vector
            */
            if (f1 == nullptr) {
                for (int j = 0; j < 4; j++) {
                    mix1[j] = (1 - w1) * 0.25;
                }
                if (code1 != NOCODE)
                    mix1[code1] += w1;
                f1 = mix1;
            }
            if (f2 == nullptr) {
                for (int j = 0; j < 4; j++) {
                    mix2[j] = (1 - w2) * 0.25;
                }
                if (code2 != NOCODE) {
                    mix2[code2] += w2;
                }
                f2 = mix2;
            }
            out.codes[i] = NOCODE;
            out.weights[i] = 1.0;
            numeric_t *f = getFreq(out, i,/*IN/OUT*/iFreqOut);
            double lkAB = 0;
            for (int j = 0; j < 4; j++) {
                double value = (f1[j] * PSame1[iRate] + (1.0 - f1[j]) * PDiff1[iRate])
                               * (f2[j] * PSame2[iRate] + (1.0 - f2[j]) * PDiff2[iRate]);
                // GCC 11 SLP can otherwise normalize unrounded doubles in a float profile.
                if (sizeof(numeric_t) == sizeof(float)) {
                    const volatile float rounded = value;
                    value = rounded;
                }
                f[j] = value;
                lkAB += value;
            }
            double lkABInv = 1.0 / lkAB;
            for (int j = 0; j < 4; j++) {
                f[j] *= lkABInv;
            }
        }
    } else if (options.nCodes == 4) {    /* matrix model on nucleotides */
        numeric_t *fGap = &transmat.codeFreq[NOCODE][0];
        numeric_t f1mix[4], f2mix[4];

        for (int64_t i = 0; i < nPos; i++) {
            if (out.weights[i] == 0) {
                continue;
            }
            int64_t iRate = rates.ratecat[i];
            numeric_t *expeigen1 = &expeigenRates1[iRate * nCodeSize];
            numeric_t *expeigen2 = &expeigenRates2[iRate * nCodeSize];
            numeric_t *f1 = getFreq(p1, i,/*IN/OUT*/iFreq1);
            numeric_t *f2 = getFreq(p2, i,/*IN/OUT*/iFreq2);
            numeric_t *fOut = getFreq(out, i,/*IN/OUT*/iFreqOut);
            assert(fOut != nullptr);

            if (f1 == nullptr) {
                f1 = &transmat.codeFreq[(int) p1.codes[i]][0]; /* codeFreq includes an entry for NOCODE */
                double w = p1.weights[i];
                if (w > 0.0 && w < 1.0) {
                    for (int j = 0; j < 4; j++) {
                        f1mix[j] = w * f1[j] + (1.0 - w) * fGap[j];
                    }
                    f1 = f1mix;
                }
            }
            if (f2 == nullptr) {
                f2 = &transmat.codeFreq[(int) p2.codes[i]][0];
                double w = p2.weights[i];
                if (w > 0.0 && w < 1.0) {
                    for (int j = 0; j < 4; j++) {
                        f2mix[j] = w * f2[j] + (1.0 - w) * fGap[j];
                    }
                    f2 = f2mix;
                }
            }

            numeric_t fMult1[4];  /* rotated1 * expeigen1 */
            numeric_t fMult2[4]; /* rotated2 * expeigen2 */

            for (int j = 0; j < 4; j++) {
                fMult1[j] = f1[j] * expeigen1[j];
                fMult2[j] = f2[j] * expeigen2[j];
            }

            alignas(op_t::ALIGNMENT) numeric_t fPost[4];  /* in  unrotated space */
            for (int j = 0; j < 4; j++) {
                double out1 = 0;
                double out2 = 0;
                for (int k = 0; k < 4; k++) {
                    out1 += fMult1[k] * transmat.codeFreq[j][k];
                    out2 += fMult2[k] * transmat.codeFreq[j][k];
                }
                fPost[j] = out1 * out2 * transmat.statinv[j];

            }
            double fPostTot = 0;
            for (int j = 0; j < 4; j++) {
                fPostTot += fPost[j];
            }
            assert(fPostTot > options.fPostTotalTolerance);
            double fPostInv = 1.0 / fPostTot;

            for (int j = 0; j < 4; j++) {
                fPost[j] *= fPostInv;
            }

            /* and finally, divide by stat again & rotate to give the new frequencies */
            operations.matrix_by_vector4(transmat.eigeninvT, fPost, fOut);
        }  /* end loop over position i */
    } else if (options.nCodes == 20) {    /* matrix model on amino acids */
        auto fill=[&](int64_t first, int64_t end, std::vector<char> &projected,
                      std::vector<numeric_t,typename op_t::Allocator> &projections) {
            int64_t iFreq1=packedOffset(p1,first), iFreq2=packedOffset(p2,first);
            int64_t iFreqOut=packedOffset(out,first);
            Debug &worker = debug();
            // A coded site (including a gap) repeats the same projection for
            // every occurrence of this code at this rate on this branch.
            // Keep the two lengths separate and discard tags on the next pair.
            const size_t side = (MAXCODES + 1) * rates.rates.size();
            projected.assign(2*side,0);
            projections.resize(2*side*nCodeSize);
            auto project = [&](Profile &p, int64_t i, int64_t &next, numeric_t *eigen,
                               size_t base, numeric_t *result) {
                numeric_t *f = getFreq(p, i, next);
                alignas(op_t::ALIGNMENT) numeric_t mixed[20], scaled[20];
                const int64_t rate = rates.ratecat[i];
                if (!f) {
                    const int code = p.codes[i];
                    f = transmat.codeFreq[code];
                    const double weight = p.weights[i];
                    if (weight > 0 && weight < 1) {
                        #pragma omp simd
                        for (int j = 0; j < 20; ++j) {
                            mixed[j] = weight * f[j] + (1.0 - weight) * transmat.codeFreq[NOCODE][j];
                        }
                        f = mixed;
                    } else {
                        const size_t key = base + rate * (MAXCODES + 1) + (code == NOCODE ? MAXCODES : code);
                        result = projections.data() + key * nCodeSize;
                        if (projected[key]) return result;
                        projected[key] = 1;
                    }
                }
                operations.vector_multiply(f, eigen + rate * nCodeSize, 20, scaled);
                transmat.rotate20(scaled, transmat.codeFreqT, result);
                return result;
            };
            for (int64_t i = first; i < end; ++i) {
                if (out.weights[i] == 0) {
                    continue;
                }
                alignas(op_t::ALIGNMENT) numeric_t left[20], right[20], fPost[20];
                const auto *a = project(p1, i, iFreq1, expeigenRates1.data(), 0, left);
                const auto *b = project(p2, i, iFreq2, expeigenRates2.data(), side, right);
                numeric_t *fOut = out.vectors + nCodeSize * iFreqOut++;
                #pragma omp simd
                for (int j = 0; j < 20; ++j) {
                    numeric_t value = (a[j] * b[j]) * transmat.statinv[j];
                    fPost[j] = value >= 0 ? value : 0;
                }
                double fPostTot = operations.vector_sum(fPost, 20);
                assert(fPostTot > options.fPostTotalTolerance);
                double fPostInv = 1.0 / fPostTot;
                operations.vector_multiply_by(fPost, fPostInv, 20, fPost);
                int64_t ch = -1;        /* the dominant character, if any */
                if (!options.exactML) {
                    for (int j = 0; j < 20; j++) {
                        if (fPost[j] >= Constants::approxMLminf) {
                            ch = j;
                            break;
                        }
                    }
                }

                /* now, see if we can use the approximation
               fPost ~= (1 or 0) * w + nearP * (1-w)
               to avoid rotating */
                double w = 0;
                if (ch >= 0) {
                    w = (fPost[ch] - transmat.nearP[ch][ch]) / (1.0 - transmat.nearP[ch][ch]);
                    for (int j = 0; j < 20; j++) {
                        if (j != ch) {
                            double fRough = (1.0 - w) * transmat.nearP[ch][j];
                            if (fRough < fPost[j] * Constants::approxMLminratio) {
                                ch = -1;        /* give up on the approximation */
                                break;
                            }
                        }
                    }
                }
                if (ch >= 0) {
                    worker.nAAPosteriorRough++;
                    double wInvStat = w * transmat.statinv[ch];
                    for (int j = 0; j < 20; j++) {
                        fOut[j] = wInvStat * transmat.codeFreq[ch][j] + (1.0 - w) * transmat.nearFreq[ch][j];
                    }
                } else {
                    /* and finally, divide by stat again & rotate to give the new frequencies */
                    worker.nAAPosteriorExact++;
                    transmat.rotate20(fPost, transmat.eigeninvT, fOut);
                }
            } /* end loop over position i */
        };
        if (parallelSites()) {
            #pragma omp parallel
            {
                const int t=omp_get_thread_num(), team=omp_get_num_threads();
                std::vector<char> tags;
                std::vector<numeric_t,typename op_t::Allocator> cache;
                fill(nPos*t/team,nPos*(t+1)/team,tags,cache);
            }
        } else fill(0,nPos,work.projected,work.projections);
        iFreqOut=out.nVectors;
    } else {
        assert(0);            /* illegal nCodes */
    }

    // Jukes-Cantor can also encode matching characters as simple codes.
    if (!transmat) {
        out.nVectors = iFreqOut;
        out.resizeVector(iFreqOut * nCodeSize);
    }
    assert(out.nVectors == iFreqOut);

    debug().nProfileFreqAlloc += out.nVectors;
    debug().nProfileFreqAvoid += nPos - out.nVectors;

    // Likelihood-only temporaries do not store constraints.
    if (out.nOn) {
        for (int64_t i = 0; i < nCons; ++i) {
            out.nOn[i] = p1.nOn[i] + p2.nOn[i];
            out.nOff[i] = p1.nOff[i] + p2.nOff[i];
        }
    }
    debug().nPosteriorCompute++;
}

AbsNeighbourJoining(void)::readTree(Uniquify &unique, HashTable &hashnames, std::istream &fpInTree) {
    assert(nSeqs == unique.uniqueSeq.size());
    /* First, do a preliminary parse of the tree to with non-unique leaves ignored
       We need to store this separately from NJ because it may have too many internal nodes
       (matching sequences show up once in the NJ but could be in multiple places in the tree)
       Will use iUnique as the index of nodes, as in the NJ structure
    */
    int64_t maxnode = unique.alnToUniq.size();
    int64_t maxnodes = maxnode * 2;
    int64_t root = maxnode++;
    std::vector<int64_t> parent(maxnodes, -1);
    std::vector<Children> children(maxnodes);

    /* The stack is the current path to the root, with the root at the first (top) position */
    int64_t stack_size = 1;
    std::vector<int64_t> stack(maxnodes);
    stack[0] = root;
    int64_t nDown = 0;
    int64_t nUp = 0;

    std::string token;
    token.reserve(5000l);

    if (!readTreeToken(fpInTree, token) || token[0] != '(') {
        readTreeError("No '(' at start", token);
    }
    /* nDown is still 0 because we have created the root */

    while (readTreeToken(fpInTree, token)) {
        if (nDown > 0) {        /* In a stream of parentheses */
            if (token[0] == '(') {
                nDown++;
            } else if (token[0] == ',' || token[0] == ';' || token[0] == ':' || token[0] == ')') {
                readTreeError("while reading parentheses", token);
            } else {
                /* Add intermediate nodes if nDown was > 1 (for nDown=1, the only new node is the leaf) */
                while (nDown-- > 0) {
                    int64_t newnode = maxnode++;
                    assert(newnode < maxnodes);
                    readTreeAddChild(stack[stack_size - 1], newnode, parent, children);
                    if (options.verbose > 5) {
                        log << strformat("Added internal child %" PRId64 " of %" PRId64
                                         ", stack size increase to %" PRId64,
                                         newnode, stack[stack_size - 1], stack_size + 1) << std::endl;
                    }
                    stack[stack_size++] = newnode;
                    assert(stack_size < maxnodes);
                }
                readTreeMaybeAddLeaf(stack[stack_size - 1], token, hashnames, unique, parent, children);
            }
        } else if (nUp > 0) {
            if (token[0] == ';') {    /* end the tree? */
                if (nUp != stack_size) {
                    readTreeError("unbalanced parentheses", token);
                } else {
                    break;
                }
            } else if (token[0] == ')') {
                nUp++;
            } else if (token[0] == '(') {
                readTreeError("unexpected '(' after ')'", token);
            } else if (token[0] == ':') {
                /* Read the branch length and ignore it */
                if (!readTreeToken(fpInTree, token) || (token[0] != '-' && !std::isdigit(token[0]))) {
                    readTreeError("not recognized as a branch length", token);
                }
            } else if (token[0] == ',') {
                /* Go back up the stack the correct #times */
                while (nUp-- > 0) {
                    stack_size--;
                    if (options.verbose > 5) {
                        log << strformat("Up to nUp=%" PRId64 " stack size %" PRId64 " at %" PRId64,
                                         nUp, stack_size, stack[stack_size - 1]) << std::endl;
                    }
                    if (stack_size <= 0) {
                        readTreeError("too many ')'", token);
                    }
                }
                nUp = 0;
            } else if (token[0] == '-' || std::isdigit(token[0])) {
                /* ignore bootstrap value */
            } else {
                log << "Warning while parsing tree: non-numeric label " << token << " for internal node" << std::endl;
            }
        } else if (token[0] == '(') {
            nDown = 1;
        } else if (token[0] == ')') {
            nUp = 1;
        } else if (token[0] == ':') {
            if (!readTreeToken(fpInTree, token) || (token[0] != '-' && !std::isdigit(token[0]))) {
                readTreeError("not recognized as a branch length", token);
            }
        } else if (token[0] == ',') {
            /* do nothing */
        } else if (token[0] == ';') {
            readTreeError("unexpected token", token);
        } else {
            readTreeMaybeAddLeaf(stack[stack_size - 1], token, hashnames, unique, parent, children);
        }
    }

    /* Verify that all sequences were seen */
    for (int64_t i = 0; i < (int64_t) unique.uniqueSeq.size(); i++) {
        if (parent[i] < 0) {
            throw std::invalid_argument(
                    strformat("Alignment sequence %" PRId64 " (unique %" PRId64 ") absent from input tree\n"
                              "The starting tree (the argument to -intree) must include all sequences in the alignment!",
                              unique.uniqueFirst[i], i));
        }
    }

    /* Simplify the tree -- remove all internal nodes with < 2 children
       Keep trying until no nodes get removed
    */
    int64_t nRemoved;
    do {
        nRemoved = 0;
        /* Here stack is the list of nodes we haven't visited yet while doing
           a tree traversal */
        stack_size = 1;
        stack[0] = root;
        while (stack_size > 0) {
            int64_t node = stack[--stack_size];
            if (node >= (int64_t) unique.uniqueSeq.size()) { /* internal node */
                if (children[node].nChild <= 1) {
                    if (node != root) {
                        readTreeRemove(parent, children, node);
                        nRemoved++;
                    } else if (node == root && children[node].nChild == 1) {
                        int64_t newroot = children[node].child[0];
                        parent[newroot] = -1;
                        children[root].nChild = 0;
                        nRemoved++;
                        if (options.verbose > 5) {
                            log << strformat("Changed root from %" PRId64 " to %" PRId64, root, newroot)
                                << std::endl;
                        }
                        root = newroot;
                        stack[stack_size++] = newroot;
                    }
                } else {
                    int j;
                    for (j = 0; j < children[node].nChild; j++) {
                        assert(stack_size < maxnodes);
                        stack[stack_size++] = children[node].child[j];
                        if (options.verbose > 5) {
                            log << strformat("Added %" PRId64 " to stack", stack[stack_size - 1]) << std::endl;
                        }
                    }
                }
            }
        }
    } while (nRemoved > 0);

    /* Simplify the root node to 3 children if it has 2 */
    if (children[root].nChild == 2) {
        for (int64_t i = 0; i < 2; i++) {
            int64_t ichild = children[root].child[i];
            assert(ichild >= 0 && ichild < maxnodes);
            if (children[ichild].nChild == 2) {
                readTreeRemove(parent, children, ichild); /* replace root -> child -> A,B with root->A,B */
                break;
            }
        }
    }

    for (int64_t i = 0; i < maxnodes; i++)
        if (options.verbose > 5) {
            log << strformat("Simplfied node %" PRId64 " has parent %" PRId64 " nchild %d", i, parent[i],
                             children[i].nChild)
                << std::endl;
        }

    /* Map the remaining internal nodes to NJ nodes */
    std::vector<int64_t> map(maxnodes);
    for (int64_t i = 0; i < (int64_t) unique.uniqueSeq.size(); i++) {
        map[i] = i;
    }
    for (int64_t i = unique.uniqueSeq.size(); i < maxnodes; i++) {
        map[i] = -1;
    }
    stack_size = 1;
    stack[0] = root;
    while (stack_size > 0) {
        int64_t node = stack[--stack_size];
        if (node >= (int64_t) unique.uniqueSeq.size()) { /* internal node */
            assert(node == root || children[node].nChild > 1);
            map[node] = this->maxnode++;
            for (int64_t i = 0; i < children[node].nChild; i++) {
                assert(stack_size < maxnodes);
                stack[stack_size++] = children[node].child[i];
            }
        }
    }
    for (int64_t i = 0; i < maxnodes; i++)
        if (options.verbose > 5) {
            log << strformat("Map %" PRId64 " to %" PRId64 " (parent %" PRId64 " nchild %d)", i, map[i], parent[i],
                             children[i].nChild)
                << std::endl;
        }

    /* Set parents, children, root */
    this->root = map[root];
    int64_t node;
    for (node = 0; node < maxnodes; node++) {
        int64_t njnode = map[node];
        if (njnode >= 0) {
            child[njnode].nChild = children[node].nChild;
            for (int64_t i = 0; i < children[node].nChild; i++) {
                assert(children[node].child[i] >= 0 && children[node].child[i] < maxnodes);
                child[njnode].child[i] = map[children[node].child[i]];
            }
            if (parent[node] >= 0) {
                this->parent[njnode] = map[parent[node]];
            }
        }
    }

    /* Make sure that parents/child relationships match */
    for (int64_t i = 0; i < this->maxnode; i++) {
        Children &c = child[i];
        for (int64_t j = 0; j < c.nChild; j++) {
            assert(c.child[j] >= 0 && c.child[j] < this->maxnode && this->parent[c.child[j]] == i);
        }
    }
    assert(this->parent[this->root] < 0);

    // Traverse the remapped tree. The parser's local root may have a different ID.
    recomputeProfiles(distanceMatrix);
}

AbsNeighbourJoining(void)::
printNJ(std::ostream &out, std::vector<std::string> &names, Uniquify &unique, bool bShowSupport) {
    /* And print the tree: depth first search
     * The stack contains
     * list of remaining children with their depth
     * parent node, with a flag of -1 so I know to print right-paren
     */
    constexpr auto FP_FORMAT = sizeof(numeric_t) == sizeof(float) ? "%.5f" : "%.9f";

    if (nSeqs == 1 && unique.alnNext[unique.uniqueFirst[0]] >= 0) {
        /* Special case -- otherwise we end up with double parens */
        int64_t first = unique.uniqueFirst[0];
        assert(first >= 0 && first < (int64_t) unique.alnToUniq.size());
        out << "(";
        quotes(out, names[first], options.bQuote) << ":0.0";
        int64_t iName = unique.alnNext[first];
        while (iName >= 0) {
            assert(iName < (int64_t) unique.alnToUniq.size());
            out << ",";
            quotes(out, names[iName], options.bQuote) << ":0.0";
            iName = unique.alnNext[iName];
        }
        out << ");" << std::endl;
        return;
    }

    int64_t stackSize = 1;
    std::vector<std::pair<int64_t, int64_t>> stack(maxnodes);
    stack[0].first = root; //node
    stack[0].second = 0; //end

    while (stackSize > 0) {
        std::pair<int64_t, int64_t> &last = stack[stackSize - 1];
        stackSize--;
        /* Save last, as we are about to overwrite it */
        int64_t node = last.first;
        int64_t end = last.second;

        if (node < (int64_t) nSeqs) {
            if (child[parent[node]].child[0] != node) {
                out << ",";
            }
            int64_t first = unique.uniqueFirst[node];
            assert(first >= 0 && first < (int64_t) unique.alnToUniq.size());
            /* Print the name, or the subtree of duplicate names */
            if (unique.alnNext[first] == -1) {
                quotes(out, names[first], options.bQuote);
            } else {
                out << "(";
                quotes(out, names[first], options.bQuote) << ":0.0";
                int64_t iName = unique.alnNext[first];
                while (iName >= 0) {
                    assert(iName < (int64_t) unique.alnToUniq.size());
                    out << ",";
                    quotes(out, names[iName], options.bQuote) << ":0.0";
                    iName = unique.alnNext[iName];
                }
                out << ")";
            }

            /* Print the branch length */
            out << ":" << strformat(FP_FORMAT, branchlength[node]);
        } else if (end) {
            if (node == root) {
                out << ")";
            } else if (bShowSupport) {
                out << strformat(")%.3f:", support[node]) << strformat(FP_FORMAT, branchlength[node]);
            } else {
                out << "):" << strformat(FP_FORMAT, branchlength[node]);
            }
        } else {
            if (node != root && child[parent[node]].child[0] != node) {
                out << ",";
            }
            out << "(";
            stackSize++;
            stack[stackSize - 1].first = node;
            stack[stackSize - 1].second = 1;
            Children &c = child[node];
            /* put children on in reverse order because we use the last one first */
            for (int i = c.nChild - 1; i >= 0; i--) {
                stackSize++;
                stack[stackSize - 1].first = c.child[i];
                stack[stackSize - 1].second = 0;
            }
        }
    }
    out << ";" << std::endl;
}

AbsNeighbourJoining(void)::fastNJ() {
    PhaseTimer timer(timing.nj);
    assert(nSeqs >= 1);
    if (nSeqs < 3) {
        root = maxnode++;
        child[root].nChild = (int) nSeqs;
        for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
            parent[iNode] = root;
            child[root].child[iNode] = iNode;
        }
        if (nSeqs == 1) {
            branchlength[0] = 0;
        } else {
            assert (nSeqs == 2);
            Besthit hit;
            seqDist(profiles[0].codes, profiles[1].codes, hit);
            branchlength[0] = hit.dist / 2.0;
            branchlength[1] = hit.dist / 2.0;
        }
        return;
    }

    /* else 3 or more sequences */

    /* The visible set stores the best hit of each node (unless using top hits, in which case
       it is handled by the top hits routines) */
    std::vector<Besthit> visible;    /* Not used if doing top hits */
    std::vector<Besthit> besthitNew; /* All hits of new node -- not used if doing top-hits */

    /* The top-hits lists, with the key parameter m = length of each top-hit list */
    std::unique_ptr<TopHits> tophits;
    int64_t m = 0;            /* maximum length of a top-hits list */
    if (options.tophitsMult > 0) {
        m = (int64_t) (0.5 + options.tophitsMult * sqrt(nSeqs));
        if (m < 4 || 2 * m >= (int64_t) nSeqs) {
            m = 0;
            if (options.verbose > 1) {
                log << "Too few leaves, turning off top-hits" << std::endl;
            }
        } else {
            if (options.verbose > 2) {
                log << strformat("Top-hit-list size = %" PRId64 " of %" PRId64, m, nSeqs) << std::endl;
            }
        }
    }
    assert(!(options.slow && m > 0));

    /* Initialize top-hits or visible set */
    if (m > 0) {
        tophits = make_unique2<TopHits>(options, maxnodes, m);
#if USE_CUDA
        // Amortize device upload and kernel launch overhead over enough taxa.
        constexpr int64_t kMinCudaJoiningSeqs = 200;
        if (options.extension == "CUDA" && options.doublePrecision && options.nCodes == 20 &&
            nSeqs >= kMinCudaJoiningSeqs && distanceMatrix && !options.diskComputing && !options.fastest) {
            std::vector<const char *> leaves(nSeqs);
            for (int i = 0; i < nSeqs; ++i) leaves[i] = profiles[i].codes;
            gpu.reset(new CudaJoining(nSeqs, nPos, m, cudaDistanceMatrix(), leaves));
        }
#endif
        setAllLeafTopHits(*tophits);
        resetTopVisible((int64_t) nSeqs, *tophits);
    } else if (!options.slow) {
        visible.resize(maxnodes);
        besthitNew.resize(maxnodes);
        for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
            setBestHit(iNode, /*nActive*/nSeqs, visible[iNode], /*OUT IGNORED*/nullptr);
        }
    }

    /* Iterate over joins */
    int64_t nActiveOutProfileReset = nSeqs;
    for (int64_t nActive = nSeqs; nActive > 3; nActive--) {
        int64_t nJoinsDone = nSeqs - nActive;
        if (nJoinsDone > 0 && (nJoinsDone % 100) == 0) {
            progressReport.print("Joined %6" PRId64 " of %6" PRId64, nJoinsDone, (int64_t) (nSeqs - 3));
        }

        Besthit join;        /* the join to do */
        if (options.slow) {
            exhaustiveNJSearch(nActive,/*OUT*/join);
        } else if (m > 0) {
            topHitNJSearch(nActive, /*IN/OUT*/*tophits, /*OUT*/join);
        } else {
            fastNJSearch(nActive, /*IN/OUT*/visible, /*OUT*/join);
        }

        if (options.verbose > 2) {
            double penalty = options.constraintWeight * (double) joinConstraintPenalty(join.i, join.j);
            if (penalty > 0.001) {
                log << strformat("Constraint violation during neighbor-joining %" PRId64 " %" PRId64
                                 " into %" PRId64 " penalty %.3f",
                                 join.i, join.j, maxnode, penalty) << std::endl;

                for (int64_t iC = 0; iC < nCons; iC++) {
                    int64_t local = joinConstraintPenaltyPiece(join.i, join.j, iC);
                    if (local > 0)
                        log << strformat("Constraint %" PRId64 " piece %" PRId64 " %" PRId64 "/%" PRId64
                                         " %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64,
                                         iC, local,
                                         profiles[join.i].nOn[iC],
                                         profiles[join.i].nOff[iC],
                                         profiles[join.j].nOn[iC],
                                         profiles[join.j].nOff[iC],
                                         outprofile.nOn[iC] - profiles[join.i].nOn[iC] - profiles[join.j].nOn[iC],
                                         outprofile.nOff[iC] - profiles[join.i].nOff[iC] -
                                         profiles[join.j].nOff[iC]) << std::endl;
                }
            }
        }

        /* because of the stale out-distance heuristic, make sure that these are up-to-date */
        setOutDistance(join.i, nActive);
        setOutDistance(join.j, nActive);
        /* Make sure weight is set and criterion is up to date */
        setDistCriterion(nActive, join);
        assert(nOutDistActive[join.i] == nActive);
        assert(nOutDistActive[join.j] == nActive);

        int64_t newnode = maxnode++;
        parent[join.i] = newnode;
        parent[join.j] = newnode;
        child[newnode].nChild = 2;
        child[newnode].child[0] = join.i < join.j ? join.i : join.j;
        child[newnode].child[1] = join.i > join.j ? join.i : join.j;

        double rawIJ = join.dist + diameter[join.i] + diameter[join.j];
        double distIJ = join.dist;

        double deltaDist = (outDistances[join.i] - outDistances[join.j]) / (double) (nActive - 2);
        branchlength[join.i] = (distIJ + deltaDist) / 2;
        branchlength[join.j] = (distIJ - deltaDist) / 2;

        double bionjWeight = 0.5;    /* IJ = bionjWeight*I + (1-bionjWeight)*J */
        double varIJ = rawIJ - varDiameter[join.i] - varDiameter[join.j];

        if (options.bionj && join.weight > 0.01 && varIJ > 0.001) {
            /* Set bionjWeight according to the BIONJ formula, where
           the variance matrix is approximated by
      
           Vij = ProfileVar(i,j) - varDiameter(i) - varDiameter(j)
           ProfileVar(i,j) = distance(i,j) = top(i,j)/weight(i,j)
      
           (The node's distance diameter does not affect the variances.)
      
           The BIONJ formula is equation 9 from Gascuel 1997:
      
           bionjWeight = 1/2 + sum(k!=i,j) (Vjk - Vik) / ((nActive-2)*Vij)
           sum(k!=i,j) (Vjk - Vik) = sum(k!=i,j) Vik - varDiameter(j) + varDiameter(i)
           = sum(k!=i,j) ProfileVar(j,k) - sum(k!=i,j) ProfileVar(i,k) + (nActive-2)*(varDiameter(i)-varDiameter(j))
      
           sum(k!=i,j) ProfileVar(i,k)
           ~= (sum(k!=i,j) distance(i,k) * weight(i,k))/(mean(k!=i,j) weight(i,k))
           ~= (N-2) * top(i, Out-i-j) / weight(i, Out-i-j)
      
           weight(i, Out-i-j) = N*weight(i,Out) - weight(i,i) - weight(i,j)
           top(i, Out-i-j) = N*top(i,Out) - top(i,i) - top(i,j)
            */
            // Both endpoints were brought current before linking the children.
            const auto &outI = outHits[join.i];
            const auto &outJ = outHits[join.j];

            double varIWeight = (nActive * outI.weight - selfweight[join.i] - join.weight);
            double varJWeight = (nActive * outJ.weight - selfweight[join.j] - join.weight);

            double varITop = outI.dist * outI.weight * nActive
                             - selfdist[join.i] * selfweight[join.i] - rawIJ * join.weight;
            double varJTop = outJ.dist * outJ.weight * nActive
                             - selfdist[join.j] * selfweight[join.j] - rawIJ * join.weight;

            double deltaProfileVarOut = (nActive - 2) * (varJTop / varJWeight - varITop / varIWeight);
            double deltaVarDiam = (nActive - 2) * (varDiameter[join.i] - varDiameter[join.j]);
            if (varJWeight > 0.01 && varIWeight > 0.01)
                bionjWeight = 0.5 + (deltaProfileVarOut + deltaVarDiam) / (2 * (nActive - 2) * varIJ);
            if (bionjWeight < 0) bionjWeight = 0;
            if (bionjWeight > 1) bionjWeight = 1;
            if (options.verbose > 2) {
                log << strformat("dVarO %f dVarDiam %f varIJ %f from dist %f weight %f (pos %" PRId64
                                 ") bionjWeight %f %f",
                                 deltaProfileVarOut, deltaVarDiam, varIJ, join.dist, join.weight, nPos, bionjWeight,
                                 1 - bionjWeight);
            }
            if (options.verbose > 3 && (newnode % 5) == 0) {
                /* Compare weight estimated from outprofiles from weight made by summing over other nodes */
                double deltaProfileVarTot = 0;
                for (int64_t iNode = 0; iNode < newnode; iNode++) {
                    if (parent[iNode] < 0) { /* excludes join.i, join.j */
                        Besthit di, dj;
                        profileDist(profiles[join.i], profiles[iNode], di);
                        profileDist(profiles[join.j], profiles[iNode], dj);
                        deltaProfileVarTot += dj.dist - di.dist;
                    }
                }
                double lambdaTot = 0.5 + (deltaProfileVarTot + deltaVarDiam) / (2 * (nActive - 2) * varIJ);
                if (lambdaTot < 0) {
                    lambdaTot = 0;
                }
                if (lambdaTot > 1) {
                    lambdaTot = 1;
                }
                if (fabs(bionjWeight - lambdaTot) > 0.01 || options.verbose > 4) {
                    log << strformat("deltaProfileVar actual %.6f estimated %.6f lambda actual %.3f estimated %.3f\n",
                                     deltaProfileVarTot, deltaProfileVarOut, lambdaTot, bionjWeight);
                }
            }
        }
        if (options.verbose > 2) {
            log << strformat("Join\t%" PRId64 "\t%" PRId64 "\t%.6f\tlambda\t%.6f\tselfw\t%.3f\t%.3f\tnew\t%" PRId64,
                             join.i < join.j ? join.i : join.j,
                             join.i < join.j ? join.j : join.i,
                             join.criterion, bionjWeight,
                             selfweight[join.i < join.j ? join.i : join.j],
                             selfweight[join.i < join.j ? join.j : join.i],
                             newnode) << std::endl;
        }

        diameter[newnode] = bionjWeight * (branchlength[join.i] + diameter[join.i])
                            + (1 - bionjWeight) * (branchlength[join.j] + diameter[join.j]);
        varDiameter[newnode] = bionjWeight * varDiameter[join.i]
                               + (1 - bionjWeight) * varDiameter[join.j]
                               + bionjWeight * (1 - bionjWeight) * varIJ;
        const int64_t changed = nActiveOutProfileReset - (nActive - 1);
        const bool reset = changed >= options.nResetOutProfile && changed >= options.fResetOutProfile * nActiveOutProfileReset;
#if USE_CUDA
        // Queue the join before the host work. The next GPU query consumes
        // the result in stream order, without staging the host profile.
        if (gpu) {
            gpu->join(newnode, join.i, join.j, bionjWeight, nActive - 1, reset);
            // Ancestor resolution only needs the newly linked parents. Let
            // the device score the union while the host builds its profiles.
            prepareJoinedHits(newnode, nActive - 1, *tophits);
            queueCandidates(tophits->workers.front().unique, nActive - 1, false);
        }
#endif
        averageProfile(profiles[newnode], profiles[join.i], profiles[join.j], bionjWeight);

        /* Update out-distances and total diameters */
        if (reset) {
            /* Recompute the outprofile from scratch to avoid roundoff error */
            std::vector<Profile *> activeProfiles(nActive - 1);

            int64_t nSaved = 0;
            totdiam = 0;
            for (int64_t iNode = 0; iNode < maxnode; iNode++) {
                if (parent[iNode] < 0) {
                    assert(nSaved < nActive - 1);
                    activeProfiles[nSaved++] = &profiles[iNode];
                    totdiam += diameter[iNode];
                }
            }
            assert(nSaved == nActive - 1);
            if (options.verbose > 2) {
                log << strformat("Recomputing outprofile %" PRId64 " %" PRId64, nActiveOutProfileReset, nActive - 1)
                    << std::endl;
            }
#if USE_CUDA
            if (gpu && !nCons) {
                // resetOut folds the same active list in node order. Share
                // its normalized result with the host for dependent queries.
                const auto *sites = gpu->resetProfile();
                for (int i = 0; i < nPos; ++i) {
                    outprofile.weights[i] = sites[i].weight;
                    std::copy_n(sites[i].freq, 20, outprofile.vectors + i * nCodeSize);
                }
                outprofile.codeDistDirty = true;
            } else
#endif
            outProfile(outprofile, activeProfiles, nSaved);
            nActiveOutProfileReset = nActive - 1;
        } else {
            updateOutProfile(/*OUT*/outprofile, profiles[join.i], profiles[join.j], profiles[newnode], nActive);
            totdiam += diameter[newnode] - diameter[join.i] - diameter[join.j];
        }

        /* Store self-dist for use in other computations */
        Besthit _selfdist;
        profileDist(profiles[newnode], profiles[newnode], _selfdist);
        selfdist[newnode] = _selfdist.dist;
        selfweight[newnode] = _selfdist.weight;

        /* Find the best hit of the joined node IJ */
        if (m > 0) {
            topHitJoin(newnode, nActive - 1, *tophits);
        } else {
            /* Not using top-hits, so we update all out-distances */
            prepareOutDistances(nActive - 1);
            #pragma omp parallel for schedule(static)
            for (int64_t iNode = 0; iNode < maxnode; iNode++) {
                if (parent[iNode] < 0) {
                    /* True nActive is now nActive-1 */
                    setOutDistance(iNode, nActive - 1);
                }
            }

            if (!visible.empty()) {
                setBestHit(newnode, nActive - 1, visible[newnode], /*OUT OPTIONAL*/besthitNew.data());
                if (options.verbose > 2) {
                    log << strformat("Visible %" PRId64 " %" PRId64 " %f %f",
                                     visible[newnode].i, visible[newnode].j,
                                     visible[newnode].dist, visible[newnode].criterion) << std::endl;
                }
                if (!besthitNew.empty()) {
                    /* Use distances to new node to update visible set entries that are non-optimal */
                    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
                        if (parent[iNode] >= 0 || iNode == newnode) {
                            continue;
                        }
                        auto iOldVisible = visible[iNode].j;
                        assert(iOldVisible >= 0);
                        assert(visible[iNode].i == iNode);

                        /* Update the criterion; use nActive-1 because haven't decremented nActive yet */
                        if (parent[iOldVisible] < 0) {
                            setCriterion(nActive - 1, visible[iNode]);
                        }

                        if (parent[iOldVisible] >= 0
                            || besthitNew[iNode].criterion < visible[iNode].criterion) {
                            if (options.verbose > 3) {
                                log << strformat(
                                        "Visible %" PRId64 " reset from %" PRId64 " to %" PRId64 " (%f vs. %f)",
                                        iNode, iOldVisible,
                                        newnode, visible[iNode].criterion, besthitNew[iNode].criterion)
                                    << std::endl;
                            }
                            if (parent[iOldVisible] < 0) {
                                debug().nVisibleUpdate++;
                            }
                            visible[iNode].j = newnode;
                            visible[iNode].dist = besthitNew[iNode].dist;
                            visible[iNode].criterion = besthitNew[iNode].criterion;
                        }
                    } /* end loop over all nodes */
                } /* end if recording all hits of new node */
            } /* end if keeping a visible set */
        } /* end else (m==0) */
    } /* end loop over nActive */

    /* We no longer need the tophits, visible set, etc. */
    visible.clear();
    visible.reserve(0);
    besthitNew.clear();
    besthitNew.reserve(0);

    /* Add a root for the 3 remaining nodes */
    int64_t top[3];
    int64_t nTop = 0;
    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
        if (parent[iNode] < 0) {
            assert(nTop <= 2);
            top[nTop++] = iNode;
        }
    }
    assert(nTop == 3);

    root = maxnode++;
    child[root].nChild = 3;
    for (nTop = 0; nTop < 3; nTop++) {
        parent[top[nTop]] = root;
        child[root].child[nTop] = top[nTop];
    }

    Besthit dist01, dist02, dist12;
    profileDist(profiles[top[0]], profiles[top[1]], dist01);
    profileDist(profiles[top[0]], profiles[top[2]], dist02);
    profileDist(profiles[top[1]], profiles[top[2]], dist12);

    double d01 = dist01.dist - diameter[top[0]] - diameter[top[1]];
    double d02 = dist02.dist - diameter[top[0]] - diameter[top[2]];
    double d12 = dist12.dist - diameter[top[1]] - diameter[top[2]];
    branchlength[top[0]] = (d01 + d02 - d12) / 2;
    branchlength[top[1]] = (d01 + d12 - d02) / 2;
    branchlength[top[2]] = (d02 + d12 - d01) / 2;

    /* Check how accurate the outprofile is */
    if (options.verbose > 2) {
        std::vector<Profile *> tmp = {&profiles[top[0]], &profiles[top[1]], &profiles[top[2]]};
        Profile out(nPos, nCons);
        /* Use swap to avoid a deep copy of Profile*/
        outProfile(out, tmp, 3);
        double freqerror = 0;
        double weighterror = 0;
        for (int64_t i = 0; i < nPos; i++) {
            weighterror += fabs(out.weights[i] - outprofile.weights[i]);
            for (int k = 0; k < options.nCodes; k++) {
                freqerror += fabs(out.vectors[nCodeSize * i + k] - outprofile.vectors[nCodeSize * i + k]);
            }
        }

        log << strformat("Roundoff error in outprofile@end: WeightError %f FreqError %f", weighterror, freqerror)
            << std::endl;
    }
#if USE_CUDA
    gpu.reset();
#endif
}

AbsNeighbourJoining(void)::traverseReliabilityNJ(int64_t &iDone, int64_t &iDoneT, int64_t node,
                                                 const std::vector<int64_t> &col,
                                                 std::unique_ptr<Profile> upProfiles[], std::vector<ibool> &traversal) {
    int64_t branchRoot = node;
    while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, branchRoot)) >= 0) {
        if (node < (int64_t) nSeqs || node == root) {
            continue; /* nothing to do for leaves or root */
        }

        if (iDoneT > 0 && (iDoneT % 100) == 0) {
            if (!omp_in_parallel() || options.verbose > 0) {
                #pragma omp critical
                {
                    iDone += iDoneT;
                    iDoneT = 0;
                    progressReport.print("Local bootstrap for %6" PRId64 " of %6" PRId64 " internal splits", iDone,
                                         (int64_t) (nSeqs - 3));
                }
            }
        }
        iDoneT++;

        Profile *profiles4[4];
        int64_t nodeABCD[4];
        setupABCD(node, /*OUT*/profiles4, /*IN/OUT*/upProfiles, /*OUT*/nodeABCD, /*useML*/false);

        support[node] = splitSupport(*profiles4[0], *profiles4[1], *profiles4[2], *profiles4[3], col);
        /* no longer needed */
        upProfiles[nodeABCD[0]].reset();
        upProfiles[nodeABCD[1]].reset();
        upProfiles[nodeABCD[2]].reset();
    }
}

AbsNeighbourJoining(void)::reliabilityNJ() {
    /* For each non-root node N, with children A,B, parent P, sibling C, and grandparent G,
       we test the reliability of the split (A,B) versus rest by comparing the profiles
       of A, B, C, and the "up-profile" of P.

       Each node's upProfile is the average of its sibling's (down)-profile + its parent's up-profile
       (If node's parent is the root, then there are two siblings and we don't need an up-profile)

       To save memory, we do depth-first-search down from the root, and we only keep
       up-profiles for nodes in the active path.
    */
    if (nSeqs <= 3 || options.nBootstrap <= 0) {
        return;            /* nothing to do */
    }
    std::vector<int64_t> col;

    resampleColumns(col);

    int64_t iDone = 0;
    std::vector<ibool> traversal(maxnodes, false);
    std::vector<std::unique_ptr<Profile>> upProfiles(maxnodes);
    if (options.threadsLevel > 0) {
        forEachSubtree(treePartitioning(0), [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
            int64_t done = 0;
            traverseReliabilityNJ(iDone, done, node, col, localUp, traversal);
            #pragma omp critical
            { iDone += done; }
        });
    }

    int64_t iDoneT = 0;
    traverseReliabilityNJ(iDone, iDoneT, root, col, upProfiles.data(), traversal);

}

AbsNeighbourJoining(void)::
readTreeAddChild(int64_t iparent, int64_t ichild, std::vector<int64_t> &parents, std::vector<Children> &children) {
    assert(iparent >= 0);
    assert(ichild >= 0);
    assert(parents[ichild] < 0);
    assert(children[iparent].nChild < 3);
    parents[ichild] = iparent;
    children[iparent].child[children[iparent].nChild++] = ichild;
}

AbsNeighbourJoining(void)::readTreeMaybeAddLeaf(int64_t iparent, std::string &name, HashTable &hashnames,
                                                Uniquify &unique,
                                                std::vector<int64_t> &parents, std::vector<Children> &children) {
    auto hi = hashnames.find(name);
    if (hi == nullptr) {
        readTreeError("not recognized as a sequence name", name);
    }

    int64_t iSeqNonunique = *hi;
    assert(iSeqNonunique >= 0 && iSeqNonunique < (int64_t) unique.alnToUniq.size());
    int64_t iSeqUnique = unique.alnToUniq[iSeqNonunique];
    assert(iSeqUnique >= 0 && iSeqUnique < (int64_t) unique.uniqueSeq.size());
    /* Either record this leaves' parent (if it is -1) or ignore this leaf (if already seen) */
    if (parents[iSeqUnique] < 0) {
        readTreeAddChild(iparent, iSeqUnique, /*IN/OUT*/parents, /*IN/OUT*/children);
        if (options.verbose > 5) {
            log << strformat("Found leaf uniq%" PRId64 " name %s child of %" PRId64, iSeqUnique, name.c_str(),
                             iparent) << std::endl;
        }
    } else {
        if (options.verbose > 5) {
            log << strformat("Skipped redundant leaf uniq%" PRId64 " name %s", iSeqUnique, name.c_str()) << std::endl;
        }
    }
}

AbsNeighbourJoining(void)::readTreeRemove(std::vector<int64_t> &parents, std::vector<Children> &children,
                                          int64_t node) {
    if (options.verbose > 5) {
        log << strformat("Removing node %" PRId64 " parent %" PRId64, node, parents[node]) << std::endl;
    }
    assert(parents[node] >= 0);
    int64_t iparent = parents[node];
    parents[node] = -1;
    Children &pc = children[iparent];
    int oldn = 0;
    for (; oldn < pc.nChild; oldn++) {
        if (pc.child[oldn] == node)
            break;
    }
    assert(oldn < pc.nChild);

    /* move successor nodes back in child list and shorten list */
    for (int i = oldn; i < pc.nChild - 1; i++) {
        pc.child[i] = pc.child[i + 1];
    }
    pc.nChild--;

    /* add its children to parent's child list */
    Children &nc = children[node];
    if (nc.nChild > 0) {
        assert(nc.nChild <= 2);
        assert(pc.nChild < 3);
        assert(pc.nChild + nc.nChild <= 3);
        for (int j = 0; j < nc.nChild; j++) {
            if (options.verbose > 5) {
                log << strformat("Repointing parent %" PRId64 " to child %" PRId64, iparent, nc.child[j])
                    << std::endl;
            }
            pc.child[pc.nChild++] = nc.child[j];
            parents[nc.child[j]] = iparent;
        }
        nc.nChild = 0;
    }
}

AbsNeighbourJoining(bool)::readTreeToken(std::istream &fpInTree, std::string &buf) {
    buf.clear();
    int c;
    while ((c = fpInTree.get()) != EOF) {
        if (c == '(' || c == ')' || c == ':' || c == ';' || c == ',') {
            /* standalone token */
            if (buf.empty()) {
                buf += (char) c;
                break;
            } else {
                fpInTree.unget();
                break;
            }
        } else if (std::isspace(c)) {
            if (!buf.empty()) {
                break;
            }
            /* else ignore whitespace at beginning of token */
        } else {
            /* not whitespace or standalone token */
            buf += (char) c;
        }
    }
    return !buf.empty();
}

AbsNeighbourJoining(int64_t)::
traversePostorder(int64_t node, std::vector<ibool> &traversal, bool *pUp, int64_t branchRoot) {
    if (pUp != nullptr) {
        *pUp = false;
    }
    while (true) {
        assert(node >= 0);

        /* move to a child if possible */
        bool found = false;
        int iChild;
        for (iChild = 0; iChild < child[node].nChild; iChild++) {
            int64_t childnode = child[node].child[iChild];
            if (!traversal[childnode]) {
                node = childnode;
                found = true;
                break;
            }
        }
        if (found) {
            continue; /* keep moving down */
        }
        if (!traversal[node]) {
            traversal[node] = true;
            return (node);
        }
        /* If we've already done this node, need to move up */
        if (node == branchRoot) {
            return -1; /* nowhere to go -- done traversing */
        }
        node = parent[node];
        /* If we go up to someplace that was already marked as visited, this is due
           to a change in topology, so return it marked as "up" */
        if (pUp != nullptr && traversal[node]) {
            *pUp = true;
            return node;
        }
    }
}

AbsNeighbourJoining(typename veryfasttree::NeighbourJoining<Precision, Operations>::Profile *)::getUpProfile(
        std::unique_ptr<Profile> upProfiles[], int64_t outnode, bool useML) {
    assert(outnode != root && outnode >= (int64_t) nSeqs); /* not for root or leaves */
    if (upProfiles[outnode]) {
        return upProfiles[outnode].get();
    }

    std::vector<int64_t> path;
    pathToRoot(outnode, path);

    /* depth-1 is root */
    for (int64_t i = path.size() - 2; i >= 0; i--) {
        int64_t node = path[i];

        if (!upProfiles[node]) {
            /* Note -- SetupABCD may call GetUpProfile, but it should do it farther
               up in the path to the root
            */
            Profile *profiles4[4];
            int64_t nodeABCD[4];
            setupABCD(node, profiles4, upProfiles, nodeABCD, useML);
            upProfiles[node] = make_unique2<Profile>(nPos, nCons);
            if (useML) {
                /* If node is a child of root, then the 4th profile is of the 2nd root-sibling of node
                   Otherwise, the 4th profile is the up-profile of the parent of node, and that
                   is the branch-length we need
                 */
                double lenC = branchlength[nodeABCD[2]];
                double lenD = branchlength[nodeABCD[3]];
                if (options.verbose > 3) {
                    log << strformat(
                            "Computing UpProfile for node %" PRId64 " with lenC %.4f lenD %.4f pair-loglk %.3f",
                            node, lenC, lenD,
                            pairLogLk(*profiles4[2], *profiles4[3], lenC + lenD, /*site_lk*/ nullptr))
                        << std::endl;
                    printNJInternal(log, /*useLen*/true);
                }
                posteriorProfile(*upProfiles[node], /*C*/*profiles4[2], /*D*/*profiles4[3], lenC, lenD);
            } else {
                Profile *profiles4CDAB[4] = {profiles4[2], profiles4[3], profiles4[0], profiles4[1]};
                double weight = quartetWeight(profiles4CDAB);
                if (options.verbose > 3) {
                    log << strformat("Compute upprofile of %" PRId64 " from %" PRId64 " and parents "
                                     "(vs. children %" PRId64 " %" PRId64 ") with weight %.3f",
                                     node, nodeABCD[2], nodeABCD[0], nodeABCD[1], weight) << std::endl;
                }
                averageProfile(*upProfiles[node], *profiles4[2], *profiles4[3], weight);
            }
        }
    }
    assert(upProfiles[outnode]);
    return upProfiles[outnode].get();
}

AbsNeighbourJoining(void)::recomputeProfile(std::unique_ptr<Profile> upProfiles[], int64_t node, int64_t useML) {
    if (node < (int64_t) nSeqs || node == root) {
        return;            /* no profile to compute */
    }
    assert(child[node].nChild == 2);

    Profile *profiles4[4] = {nullptr, nullptr, nullptr, nullptr};
    double weight = 0.5;
    if (useML || !options.bionj) {
        profiles4[0] = &profiles[child[node].child[0]];
        profiles4[1] = &profiles[child[node].child[1]];
    } else {
        int64_t nodeABCD[4];
        setupABCD(node, profiles4, upProfiles, nodeABCD, useML);
        weight = quartetWeight(profiles4);
    }
    if (options.verbose > 3) {
        if (useML) {
            log << strformat("Recompute %" PRId64 " from %" PRId64 " %" PRId64 " lengths %.4f %.4f",
                             node,
                             child[node].child[0],
                             child[node].child[1],
                             branchlength[child[node].child[0]],
                             branchlength[child[node].child[1]]) << std::endl;
        } else {
            log << strformat("Recompute %" PRId64 " from %" PRId64 " %" PRId64 " weight %.3f",
                             node, child[node].child[0], child[node].child[1], weight) << std::endl;
        }
    }
    if (useML) {
        posteriorProfile(profiles[node], *profiles4[0], *profiles4[1],
                         branchlength[child[node].child[0]],
                         branchlength[child[node].child[1]]);
    } else {
        averageProfile(profiles[node], *profiles4[0], *profiles4[1], weight);
    }
}

AbsNeighbourJoining(inline void)::traverseRecomputeProfiles(int64_t node,
                                                            DistanceMatrix <Precision, op_t::ALIGNMENT> &dmat) {
    if (child[node].nChild == 2) {
        int64_t *children = child[node].child;
        averageProfile(profiles[node], profiles[children[0]], profiles[children[1]],  /*unweighted*/-1.0, dmat);
    }
}

AbsNeighbourJoining(void)::recomputeProfiles(DistanceMatrix <Precision, op_t::ALIGNMENT> &dmat) {
    if (options.threadsLevel > 0 && options.verbose <= 1 && !parallelSites()) { //level-1
        auto traverse = parallelTraverse();

        #pragma omp parallel
        {
            for (auto &level: traverse) {
                #pragma omp for schedule(static, 1)
                for (int64_t i = 0; i < (int64_t) level.size(); i++) {
                    int64_t node = level[i];
                    traverseRecomputeProfiles(node, dmat);

                }
            }
        }
    } else {
        std::vector<ibool> traversal(maxnodes, false);
        int64_t node = root;
        while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, root)) >= 0) {
            traverseRecomputeProfiles(node, dmat);
        }

    }
}


AbsNeighbourJoining(inline void)::traverseRecomputeMLProfiles(int64_t node) {
    if (child[node].nChild == 2) {
        int64_t *children = child[node].child;
        posteriorProfile(profiles[node], profiles[children[0]], profiles[children[1]],
                         branchlength[children[0]], branchlength[children[1]]);
    }
}

AbsNeighbourJoining(void)::collectLikelihoodNodes(TreeLikelihoodWork &work) {
    if (nSeqs < 2) {
        return;
    }
    std::vector<ibool> traversal(maxnodes, false);
    work.nodes.reserve(nSeqs);
    int64_t node = root;
    while ((node = traversePostorder(node, traversal, nullptr, root)) >= 0) {
        if (child[node].nChild >= 2) {
            work.nodes.push_back(node);
        }
    }
}

AbsNeighbourJoining(void)::recomputeMLProfiles() {
#if USE_CUDA
    if (cudaRecomputeML()) return;
#endif
    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    recomputeMLProfiles(work);
}

AbsNeighbourJoining(void)::recomputeMLProfiles(TreeLikelihoodWork &work) {
    if (options.threadsLevel == 0 || options.threads == 1 || options.verbose > 1 || parallelSites()) {
        for (int64_t node : work.nodes) {
            traverseRecomputeMLProfiles(node);
        }
        return;
    }

    // Leaves never change during the sweep. A worker starts with a parent
    // of leaves, then follows the completed path until it needs its sibling.
    if (!work.pending) {
        work.pending.reset(new std::atomic<int>[maxnodes]);
    }
    work.ready.clear();
    for (int64_t node : work.nodes) {
        const auto &c = child[node];
        if (c.nChild != 2) {
            continue; // a three-way root has no profile
        }
        const int needs = (child[c.child[0]].nChild == 2) + (child[c.child[1]].nChild == 2);
        if (needs == 0) {
            work.ready.push_back(node);
        } else {
            work.pending[node].store(needs, std::memory_order_relaxed);
        }
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t i = 0; i < (int64_t) work.ready.size(); ++i) {
        int64_t node = work.ready[i];
        while (true) {
            traverseRecomputeMLProfiles(node);
            if (node == root) {
                break;
            }
            node = parent[node];
            // Publish the child profile. Only the last child proceeds, in
            // the same left/right argument order as serial postorder.
            if (child[node].nChild != 2 ||
                work.pending[node].fetch_sub(1, std::memory_order_acq_rel) != 1) {
                break;
            }
        }
    }
}

/* The BIONJ-like formula for the weight of A when building a profile for AB is
     1/2 + (avgD(B,CD) - avgD(A,CD))/(2*d(A,B))
*/
AbsNeighbourJoining(double)::quartetWeight(Profile *profiles4[4]) {
    if (!options.bionj) {
        return (-1.0); /* even weighting */
    }
    double d[6];
    correctedPairDistances(profiles4, 4, d);
    if (d[qAB] < 0.01) {
        return -1.0;
    }
    double weight = 0.5 + ((d[qBC] + d[qBD]) - (d[qAC] + d[qAD])) / (4 * d[qAB]);
    if (weight < 0) {
        weight = 0;
    }
    if (weight > 1) {
        weight = 1;
    }
    return weight;
}

AbsNeighbourJoining(void)::pathToRoot(int64_t node, std::vector<int64_t> &path) {
    int64_t ancestor = node;
    while (ancestor >= 0) {
        path.push_back(ancestor);
        ancestor = parent[ancestor];
    }
}

// Every candidate in a row shares the same first profile. Decode it once,
// computing the 20 possible code products only at mixed positions. Never
// reassociate the eigenvalue product or the ordered sum over sites.
AbsNeighbourJoining(void)::prepareScan(int64_t node, int64_t count, ScanRow &scan) {
    if (!distanceMatrix || options.nCodes != 20 || node < nSeqs || count < 2 * MAXCODES) return;
    auto &p = profiles[node];
    scan.sites.reserve(nPos);
    scan.scores.resize(p.nVectors * MAXCODES);
    int64_t j = 0;
    for (int64_t i = 0; i < nPos; ++i) {
        if (p.weights[i] <= 0) continue;
        const int c = p.codes[i];
        if (c == NOCODE) {
            auto *f = p.vectors + j * nCodeSize;
            auto *row = scan.scores.data() + j++ * MAXCODES;
            codeDistances(f, row);
            scan.sites.push_back({f, row, p.weights[i], i});
        } else {
            scan.sites.push_back({distanceMatrix.codeFreq[c], distanceMatrix.distances[c], p.weights[i], i});
        }
    }
}

AbsNeighbourJoining(void)::scanDistance(int64_t nActive, Besthit &hit, const ScanRow &scan) {
    if (scan.sites.empty()) return setDistCriterion(nActive, hit);
    auto &p = profiles[hit.j];
    double sum = 0, total = 0;
    if (hit.j < nSeqs) {
        for (const auto &s : scan.sites) {
            const int c = p.codes[s.pos];
            // Leaves have binary coverage. A gap contributes zero to
            // both sums, with a valid index even when NOCODE is 127.
            const double weight = double(s.weight) * (c != NOCODE);
            total += weight;
            sum += weight * s.scores[std::min(c, MAXCODES - 1)];
        }
    } else if (p.nVectors == 0) {
        for (const auto &s : scan.sites) {
            const numeric_t w = p.weights[s.pos];
            if (w <= 0) continue;
            const double weight = s.weight * w;
            total += weight;
            sum += weight * s.scores[int(p.codes[s.pos])];
        }
    } else if (p.nVectors == nPos) {
        // Dense partners need no packed-offset walk, including on sparse rows.
        for (const auto &s : scan.sites) {
            const double weight = s.weight * p.weights[s.pos];
            total += weight;
            sum += weight * operations.vector_multiply3_sum(s.freq, p.vectors + s.pos * nCodeSize,
                                                            distanceMatrix.eigenval, 20);
        }
    } else if (int64_t(scan.sites.size()) == nPos) {
        // No query gaps, hence no skipped positions in the partner.
        int64_t j = 0;
        for (const auto &s : scan.sites) {
            const auto w = p.weights[s.pos];
            if (w <= 0) continue;
            const double weight = s.weight * w;
            total += weight;
            const int code = p.codes[s.pos];
            const double d = code == NOCODE
                ? operations.vector_multiply3_sum(s.freq, p.vectors + j++ * nCodeSize, distanceMatrix.eigenval, 20)
                : s.scores[code];
            sum += weight * d;
        }
    } else {
        int64_t j = 0, pos = 0;
        for (const auto &s : scan.sites) {
            while (pos < s.pos) {
                j += (p.codes[pos] == NOCODE) & (p.weights[pos] > 0);
                ++pos;
            }
            const int c = p.codes[pos];
            const numeric_t w = p.weights[pos++];
            if (w <= 0) continue;
            const double weight = s.weight * w;
            total += weight;
            const double d = c == NOCODE
                ? operations.vector_multiply3_sum(s.freq, p.vectors + j++ * nCodeSize, distanceMatrix.eigenval, 20)
                : s.scores[c];
            sum += weight * d;
        }
    }
    finishScan(nActive, hit, sum, total);
}

// Independent accumulators share the query descriptor, code lookup and
// projected vector. Each target still sees the original ordered site fold.
// Each mixed target has its own packed cursor, including at skipped sites.
AbsNeighbourJoining(void)::scanFour(int64_t nActive, Besthit *const hits[4], const ScanRow &scan) {
    Profile *p[4];
    bool leaves = true, coded = true, dense = true;
    for (int k = 0; k < 4; ++k) {
        p[k] = &profiles[hits[k]->j];
        leaves &= hits[k]->j < nSeqs;
        coded &= p[k]->nVectors == 0;
        dense &= p[k]->nVectors == nPos;
    }
    double sum[4] = {}, total[4] = {};
    if (leaves) {
        for (const auto &s : scan.sites) {
            #pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const int c = p[k]->codes[s.pos];
                const double w = double(s.weight) * (c != NOCODE);
                total[k] += w;
                sum[k] += w * s.scores[std::min(c, MAXCODES - 1)];
            }
        }
    } else if (coded) {
        for (const auto &s : scan.sites) {
            #pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const numeric_t w = p[k]->weights[s.pos];
                if (w <= 0) continue;
                const double weight = s.weight * w;
                total[k] += weight;
                sum[k] += weight * s.scores[int(p[k]->codes[s.pos])];
            }
        }
    } else if (dense) {
        for (const auto &s : scan.sites) {
            #pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const double w = s.weight * p[k]->weights[s.pos];
                total[k] += w;
                sum[k] += w * operations.vector_multiply3_sum(s.freq, p[k]->vectors + s.pos * nCodeSize,
                                                               distanceMatrix.eigenval, 20);
            }
        }
    } else {
        int64_t packed[4]={}, pos=0;
        for (const auto &s : scan.sites) {
            for (; pos<s.pos; ++pos) {
                #pragma GCC unroll 4
                for (int k=0; k<4; ++k)
                    packed[k]+=(p[k]->codes[pos]==NOCODE) & (p[k]->weights[pos]>0);
            }
            #pragma GCC unroll 4
            for (int k=0; k<4; ++k) {
                const auto w=p[k]->weights[pos];
                if (w<=0) continue;
                const double weight=s.weight*w;
                const int code=p[k]->codes[pos];
                const double d=code==NOCODE
                    ? operations.vector_multiply3_sum(s.freq,p[k]->vectors+packed[k]++*nCodeSize,
                                                      distanceMatrix.eigenval,20)
                    : s.scores[code];
                total[k]+=weight;
                sum[k]+=weight*d;
            }
            ++pos;
        }
    }
    for (int k = 0; k < 4; ++k) finishScan(nActive, *hits[k], sum[k], total[k]);
}

AbsNeighbourJoining(inline void)::finishScan(int64_t nActive, Besthit &hit, double sum, double total) {
    debug().profileOps++;
    hit.weight = total > 0 ? total : 0.01;
    hit.dist = total > 0 ? sum / total : 1.0;
    hit.dist -= diameter[hit.i] + diameter[hit.j];
    hit.dist += options.constraintWeight * (double) joinConstraintPenalty(hit.i, hit.j);
    setCriterion(nActive, hit);
}

AbsNeighbourJoining(void)::setBestHit(int64_t node, int64_t nActive, Besthit &bestjoin, Besthit allhits[]) {
    assert(parent[node] < 0);
    const Besthit empty = {node, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20};
    bestjoin = empty;
    ScanRow scan;
    prepareScan(node, nActive, scan);
    #pragma omp parallel num_threads(std::min(16, options.threads))
    {
        Besthit best = empty;
        Besthit localBuf[3][4];
        Besthit *groups[3][4];
        int used[3] = {};
        auto consider = [&](const Besthit &candidate) {
            if (candidate.j != node && CompareHitsByCriterion()(candidate, best)) best = candidate;
        };
        #pragma omp for schedule(static) nowait
        for (int64_t j = 0; j < maxnode; j++) {
            if (parent[j] >= 0) {
                if (allhits != nullptr) {
                    allhits[j] = empty;
                    allhits[j].i = -1;
                }
                continue;
            }
            if (!scan.sites.empty()) {
                const int bucket = j < nSeqs ? 0 : (profiles[j].nVectors == 0 ? 1 : 2);
                const int slot = used[bucket]++;
                Besthit &sv = allhits != nullptr ? allhits[j] : localBuf[bucket][slot];
                sv.i = node;
                sv.j = j;
                groups[bucket][slot] = &sv;
                if (used[bucket] == 4) {
                    scanFour(nActive, groups[bucket], scan);
                    for (int k = 0; k < 4; ++k) consider(*groups[bucket][k]);
                    used[bucket] = 0;
                }
            } else {
                Besthit tmp;
                Besthit &sv = allhits != nullptr ? allhits[j] : tmp;
                sv.i = node;
                sv.j = j;
                scanDistance(nActive, sv, scan);
                consider(sv);
            }
        }
        for (int b = 0; b < 3; ++b) {
            for (int k = 0; k < used[b]; ++k) {
                scanDistance(nActive, *groups[b][k], scan);
                consider(*groups[b][k]);
            }
        }

        #pragma omp critical
        {
            if (CompareHitsByCriterion()(best, bestjoin)) {
                bestjoin = best;
            }
        }
    }

    if (options.verbose > 5) {
        log << strformat("SetBestHit %" PRId64 " %" PRId64 " %f %f", bestjoin.i, bestjoin.j, bestjoin.dist,
                         bestjoin.criterion)
            << std::endl;
    }
}

AbsNeighbourJoining(void)::exhaustiveNJSearch(int64_t nActive, Besthit &join) {
    const Besthit empty = {-1, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20};
    join = empty;
    #pragma omp parallel
    {
        Besthit join2 = empty;
        #pragma omp for schedule(dynamic) nowait
        for (int64_t i = 0; i < maxnode - 1; i++) {
            if (parent[i] < 0) {
                for (int64_t j = i + 1; j < maxnode; j++) {
                    if (parent[j] < 0) {
                        Besthit hit;
                        hit.i = i;
                        hit.j = j;
                        setDistCriterion(nActive, hit);
                        if (CompareHitsByCriterion()(hit, join2)) {
                            join2 = hit;
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            if (CompareHitsByCriterion()(join2, join)) {
                join = join2;
            }
        };
    };

    assert (join.i >= 0 && join.j >= 0);
}

AbsNeighbourJoining(void)::fastNJSearch(int64_t nActive, std::vector<Besthit> &besthits, Besthit &join) {
    join.i = -1;
    join.j = -1;
    join.dist = (numeric_t) 1e20;
    join.weight = 0;
    join.criterion = (numeric_t) 1e20;

    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
        int64_t jNode = besthits[iNode].j;
        if (parent[iNode] < 0 && parent[jNode] < 0) { /* both i and j still active */
            /* recompute criterion to reflect the current out-distances */
            setCriterion(nActive, besthits[iNode]);
            if (besthits[iNode].criterion < join.criterion) {
                join = besthits[iNode];
            }
        }
    }

    if (!options.fastest) {
        int changed;
        do {
            changed = 0;
            assert(join.i >= 0 && join.j >= 0);
            setBestHit(join.i, nActive, besthits[join.i], nullptr);
            if (besthits[join.i].j != join.j) {
                changed = 1;
                if (options.verbose > 2) {
                    log << strformat("BetterI\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%f\t%f",
                                     join.i, join.j, besthits[join.i].i, besthits[join.i].j,
                                     join.criterion, besthits[join.i].criterion) << std::endl;
                }
            }

            /* Save the best hit either way, because the out-distance has probably changed
               since we started the computation. */
            join.j = besthits[join.i].j;
            join.weight = besthits[join.i].weight;
            join.dist = besthits[join.i].dist;
            join.criterion = besthits[join.i].criterion;

            setBestHit(join.j, nActive, besthits[join.j], nullptr);
            if (besthits[join.j].j != join.i) {
                changed = 1;
                if (options.verbose > 2) {
                    log << strformat("BetterJ\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%f\t%f",
                                     join.i, join.j, besthits[join.j].i, besthits[join.j].j,
                                     join.criterion, besthits[join.j].criterion) << std::endl;
                }
                join.i = besthits[join.j].j;
                join.weight = besthits[join.j].weight;
                join.dist = besthits[join.j].dist;
                join.criterion = besthits[join.j].criterion;
            }
            if (changed) {
                debug().nHillBetter++;
            }
        } while (changed);
    }
}

AbsNeighbourJoining(void)::compactLeaf(int64_t node, const double lookup[][NOCODE + 1],
                                       std::vector<LeafSite> &sites) {
    sites.clear();
    const char *codes = profiles[node].codes;
    for (int64_t i = 0; i < nPos; ++i) {
        if (codes[i] != NOCODE) {
            sites.push_back({i, lookup[(int) codes[i]]});
        }
    }
}

AbsNeighbourJoining(inline void)::finishLeafHit(int64_t seed, int64_t other, double top, int64_t used, Besthit &hit) {
    hit.i = seed;
    hit.j = other;
    hit.weight = (double) used;
    hit.dist = used ? top / (double) used : 1.0;
    if (nCons) {
        hit.dist += options.constraintWeight * (double) joinConstraintPenalty(seed, other);
    }
    // All leaves still have current out-distances. Keep the same rounding as setCriterion.
    const double outI = outDistances[seed], outJ = outDistances[other];
    hit.criterion = hit.dist - (outI + outJ) / (double) (nSeqs - 2);
}

AbsNeighbourJoining(inline void)::scoreLeaf(int64_t seed, int64_t other, const std::vector<LeafSite> &sites,
                                            Besthit &hit) {
    const char *codes = profiles[other].codes;
    double top = 0;
    int64_t used = 0;
    for (const auto &site : sites) {
        const int code = codes[site.pos];
        top += site.row[code];
        used += code != NOCODE;
    }
    finishLeafHit(seed, other, top, used, hit);
}

// The columns within a tile are contiguous. Each lane sums a separate candidate
// in increasing site order, including double accumulation for float profiles.
AbsNeighbourJoining(void)::scanLeafTile(int64_t seed, int64_t first, const char *tile,
                                        const std::vector<LeafSite> &sites, Besthit hits[],
                                        const Besthit *targets, int64_t limit) {
    const int64_t count = std::min<int64_t>(leafTileSize, (targets ? limit : nSeqs) - first);
    debug().seqOps += count;
    if (!tile) {
        for (int64_t j = 0; j < count; ++j) {
            scoreLeaf(seed, first + j, sites, hits[j]);
        }
        return;
    }
    alignas(64) double top[leafTileSize] = {};
    alignas(64) int64_t used[leafTileSize] = {};
#if defined(__AVX512F__)
    if (op_t::ALIGNMENT == 64) {
        __m512d sums[2] = {_mm512_setzero_pd(), _mm512_setzero_pd()};
        __m512i counts[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
        for (const auto &site : sites) {
            const char *codes = tile + site.pos * leafTileSize;
            // Three registers cover the 20 states and a zero entry for the gap.
            const __m512d a = _mm512_loadu_pd(site.row);
            const __m512d b = _mm512_loadu_pd(site.row + 8);
            const __m512d c = _mm512_loadu_pd(site.row + 16);
            for (int v = 0; v < 2; ++v) {
                const __m128i packed = _mm_loadl_epi64((const __m128i *) (codes + 8 * v));
                const __m512i code = _mm512_cvtepu8_epi64(packed);
                const __m512d ab = _mm512_permutex2var_pd(a, code, b);
                const __mmask8 high = _mm512_cmpge_epi64_mask(code, _mm512_set1_epi64(16));
                sums[v] = _mm512_add_pd(sums[v], _mm512_mask_permutexvar_pd(ab, high, code, c));
                const __mmask8 real = _mm512_cmpneq_epi64_mask(code, _mm512_set1_epi64(MAXCODES));
                counts[v] = _mm512_mask_add_epi64(counts[v], real, counts[v], _mm512_set1_epi64(1));
            }
        }
        for (int v = 0; v < 2; ++v) {
            _mm512_store_pd(top + 8 * v, sums[v]);
            _mm512_store_si512(used + 8 * v, counts[v]);
        }
    } else
#endif
#if defined(__AVX2__)
    if (op_t::ALIGNMENT == 32) {
        __m256d sums[4] = {};
        __m256i counts[4] = {};
        for (const auto &site : sites) {
            const char *codes = tile + site.pos * leafTileSize;
            __m128i packed = _mm_loadu_si128((const __m128i *) codes);
            for (int v = 0; v < 4; ++v) {
                const __m256i code = _mm256_cvtepu8_epi64(packed);
                packed = _mm_srli_si128(packed, 4);
                sums[v] = _mm256_add_pd(sums[v], _mm256_i64gather_pd(site.row, code, 8));
                counts[v] = _mm256_sub_epi64(counts[v], _mm256_cmpgt_epi64(_mm256_set1_epi64x(MAXCODES), code));
            }
        }
        for (int v = 0; v < 4; ++v) {
            _mm256_store_pd(top + 4 * v, sums[v]);
            _mm256_store_si256((__m256i *) (used + 4 * v), counts[v]);
        }
    } else
#endif
    {
        for (const auto &site : sites) {
            const char *codes = tile + site.pos * leafTileSize;
            for (int j = 0; j < leafTileSize; ++j) {
                top[j] += site.row[(int) codes[j]];
                used[j] += codes[j] != MAXCODES;
            }
        }
    }
    for (int64_t j = 0; j < count; ++j) {
        const int64_t other = targets ? targets[first + j].j : first + j;
        if (targets && seed == other)
            hits[j] = {seed, other, 0, (numeric_t) -1e20, (numeric_t) 1e20};
        else finishLeafHit(seed, other, top[j], used[j], hits[j]);
    }
}

AbsNeighbourJoining(void)::setAllLeafTopHits(TopHits &tophits) {
    PhaseTimer timer(timing.top_hits);
    double close = options.tophitsClose;
    if (close < 0) {
        if (options.fastest && nSeqs >= 50000) {
            close = 0.99;
        } else {
            double logN = deterministic_log((double) nSeqs) / deterministic_log(2.0);
            close = logN / (logN + 2.0);
        }
    }
    /* Sort the potential seeds, by a combination of nGaps and NJ->outDistances
       We don't store nGaps so we need to compute that
    */
    std::vector<int64_t> nGaps(nSeqs);

    for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
        nGaps[iNode] = (int64_t) (0.5 + nPos - selfweight[iNode]);
    }

    std::vector<int64_t> seeds(nSeqs);
    for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
        seeds[iNode] = iNode;
    }

    psort(seeds.begin(), seeds.end(), CompareSeeds(outDistances, nGaps));

    /* For each seed, save its top 2*m hits and then look for close neighbors */
    assert(2 * tophits.m <= (int64_t) nSeqs);
    int64_t nHasTopHits = 0;
    // Direct scalar lookups use NOCODE. Map it to MAXCODES in the transposed
    // table so the SIMD lookup needs only 21 entries. Both gap entries are zero.
    double lookup[MAXCODES][NOCODE + 1] = {};
    for (int a = 0; a < options.nCodes; ++a) {
        for (int b = 0; b < options.nCodes; ++b) {
            lookup[a][b] = distanceMatrix ? (double) distanceMatrix.distances[a][b] : (double) (a != b);
        }
    }
    std::vector<char> tiles;
#if USE_CUDA
    const bool device = bool(gpu);
#else
    const bool device = false;
#endif
    if (!device && !options.diskComputing) {
        const int64_t nTiles = (nSeqs + leafTileSize - 1) / leafTileSize;
        tiles.resize(nTiles * nPos * leafTileSize, MAXCODES);
        #pragma omp parallel for schedule(static)
        for (int64_t first = 0; first < nSeqs; first += leafTileSize) {
            char *tile = tiles.data() + first * nPos;
            for (int64_t j = first; j < std::min(first + leafTileSize, nSeqs); ++j) {
                const char *codes = profiles[j].codes;
                for (int64_t i = 0; i < nPos; ++i) {
                    tile[i * leafTileSize + j - first] = codes[i] == NOCODE ? MAXCODES : codes[i];
                }
            }
        }
    }
    // All leaf scores depend only on immutable input and the initial
    // out-distances. Scan and rank several prospective seeds in parallel,
    // then publish them in seed order. A close transfer can retire a
    // prospective seed before its turn, in which case its row is unused.
    const int workers = options.verbose <= 1 ? std::min(16, options.threads) : 1;
    int batch = workers;
#if USE_CUDA
    if (device) batch = CudaJoining::seedBatch;
#endif
    std::vector<int> pending;
    std::vector<std::vector<Besthit>> rows(batch);
    for (auto &row : rows) row.resize(nSeqs);
    std::vector<std::pair<int, bool>> transfers;
    int64_t iSeed = 0;
    while (iSeed < nSeqs) {
        pending.clear();
        while (iSeed < nSeqs && int(pending.size()) < batch) {
            if (options.verbose > 0 && iSeed % 100 == 0) {
                progressReport.print("Top hits for %6" PRId64 " of %6" PRId64 " seqs (at seed %6" PRId64 ")",
                                     nHasTopHits, nSeqs, iSeed);
            }
            const int next = seeds[iSeed++];
            if (tophits.topHitsLists[next].hits.empty()) pending.push_back(next);
        }
        const int count = pending.size();
        if (!count) break;
#if USE_CUDA
        const auto *seedRows = device ? gpu->seeds(pending.data(), count) : nullptr;
#endif
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
        for (int r = 0; r < count; ++r) {
            const int seed = pending[r];
            auto &row = rows[r];
#if USE_CUDA
            if (device) {
                const auto *scores = seedRows + r * nSeqs;
                for (int64_t j = 0; j < nSeqs; ++j)
                    finishLeafHit(seed, j, scores[j].top, scores[j].weight, row[j]);
            } else
#endif
            {
                auto &sites = tophits.workers[omp_get_thread_num()].sites;
                compactLeaf(seed, lookup, sites);
                for (int64_t first = 0; first < nSeqs; first += leafTileSize) {
                    const char *tile = tiles.empty() ? nullptr : tiles.data() + first * nPos;
                    scanLeafTile(seed, first, tile, sites, row.data() + first);
                }
            }
            std::partial_sort(row.begin(), row.begin() + 2 * tophits.m, row.end(), CompareHitsByCriterion());
        }
        std::vector<char> closeTiles;
        for (int r = 0; r < count; ++r) {
            const int64_t seed = pending[r];
            if (!tophits.topHitsLists[seed].hits.empty()) continue;
            auto &besthitsSeed = rows[r];
            sortSaveBestHits(seed, besthitsSeed, 2 * tophits.m, tophits.m, tophits, false);
            nHasTopHits++;

            const double neardist = besthitsSeed[2 * tophits.m - 1].dist * close;
            double nearweight = 0;
            for (int64_t iClose = 0; iClose < 2 * tophits.m; iClose++) {
                nearweight += besthitsSeed[iClose].weight;
            }
            nearweight /= 2.0 * tophits.m;
            nearweight *= 1.0 - 2.0 * neardist / 3.0;
            const double nearcover = 1.0 - neardist / 2.0;
            auto eligible = [&](int64_t rank, bool &second) {
                const auto &hit = besthitsSeed[rank];
                if (!tophits.topHitsLists[hit.j].hits.empty()) return false;
                const bool close = hit.dist <= neardist && (hit.weight >= nearweight ||
                                   hit.weight >= (nPos - nGaps[hit.j]) * nearcover);
                const bool identical = hit.dist < 1e-6
                                       && fabs(hit.weight - (nPos - nGaps[seed])) < 1e-5
                                       && fabs(hit.weight - (nPos - nGaps[hit.j])) < 1e-5;
                second = options.useTopHits2nd && rank < tophits.q && (close || identical);
                return close || identical || (options.fastest && rank < (tophits.q + 1) / 2);
            };
            transfers.clear();
            for (int i = 0; i < tophits.m; ++i) {
                bool second;
                if (eligible(i, second)) transfers.emplace_back(i, second);
            }
            if (options.verbose > 2) {
                log << strformat("Distance limit for close neighbors %f weight %f ungapped %" PRId64,
                                 neardist, nearweight, nPos - nGaps[seed]) << std::endl;
            }
            if (transfers.empty()) continue;
#if USE_CUDA
            const CudaDistance *closeDistances = nullptr;
            if (device) {
                auto &left = gpu->rows;
                auto &right = gpu->cols;
                left.clear();
                right.clear();
                for (const auto &t : transfers) left.push_back(besthitsSeed[t.first].j);
                for (int i = 0; i < 2 * tophits.m; ++i) right.push_back(besthitsSeed[i].j);
                closeDistances = gpu->pairs(left.data(), left.size(), right.data(), right.size(), true);
            }
#endif
            const int nTransfers = transfers.size();
            // Transpose once for a block of close leaves. This is the same
            // lookup as the seed scan, now over its ranked target subset.
            const bool tiled = !device && !tiles.empty() && nTransfers >= leafTileSize;
            if (tiled) {
                const int width = 2 * tophits.m;
                const int padded = (width + leafTileSize - 1) / leafTileSize * leafTileSize;
                closeTiles.resize(size_t(padded) * nPos);
                for (int j = 0; j < width; ++j) {
                    const char *codes = profiles[besthitsSeed[j].j].codes;
                    auto *dest = closeTiles.data() + (j / leafTileSize) * leafTileSize * nPos + j % leafTileSize;
                    for (int i = 0; i < nPos; ++i) dest[i * leafTileSize] = codes[i] == NOCODE ? MAXCODES : codes[i];
                }
            }
            #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1 && nTransfers >= 16)
            for (int t = 0; t < nTransfers; ++t) {
                auto &worker = tophits.workers[omp_get_thread_num()];
                const int64_t iClose = transfers[t].first;
                const bool second = transfers[t].second;
                const Besthit &closehit = besthitsSeed[iClose];
                int64_t closeNode = closehit.j;
                TopHitsList &list = tophits.topHitsLists[closeNode];
                int64_t nUse = 2 * tophits.m;
                if (second) {
                    nUse = std::min(tophits.q * options.tophits2Safety, nUse);
                    debug().nClose2Used++;
                    list.hitSource = seed;
                } else {
                    debug().nCloseUsed++;
                    if (options.verbose > 2) {
                        log << strformat("Near neighbor %" PRId64
                                         " (rank %" PRId64 " weight %f ungapped %" PRId64 " %" PRId64 ")",
                                         closeNode, iClose, closehit.weight, nPos - nGaps[seed],
                                         nPos - nGaps[closeNode]) << std::endl;
                    }
                }
                auto &neighbors = worker.combined;
                neighbors.resize(nUse);
#if USE_CUDA
                if (gpu) {
                    const CudaDistance *row = closeDistances + t * 2 * tophits.m;
                    for (int i = 0; i < nUse; ++i) {
                        int other = besthitsSeed[i].j;
                        if (other == closeNode)
                            neighbors[i] = {closeNode, other, 0, (numeric_t) -1e20, (numeric_t) 1e20};
                        else
                            finishLeafHit(closeNode, other, row[i].top, row[i].weight, neighbors[i]);
                    }
                } else
#endif
                {
                    compactLeaf(closeNode, lookup, worker.sites);
                    if (tiled) {
                        for (int j = 0; j < nUse; j += leafTileSize)
                            scanLeafTile(closeNode, j, closeTiles.data() + j * nPos, worker.sites,
                                         neighbors.data() + j, besthitsSeed.data(), nUse);
                    } else transferBestHits(nSeqs, closeNode, besthitsSeed, nUse, neighbors.data(), &worker.sites);
                }
                sortSaveBestHits(closeNode, neighbors, nUse, second ? tophits.q : tophits.m, tophits);
            }
            nHasTopHits += nTransfers;
        }
    }

    for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
        TopHitsList &l = tophits.topHitsLists[iNode];
        assert(!l.hits.empty());
        assert(l.hits[0].j >= 0);
        assert(l.hits[0].j < (int64_t) nSeqs);
        assert(l.hits[0].j != iNode);
        tophits.visible[iNode] = l.hits[0];
    }

    if (options.verbose >= 2) {
        const Debug totals = statistics();
        log << strformat("#Close neighbors among leaves: 1st-level %" PRId64 " 2nd-level %" PRId64 " seeds %" PRId64,
                         totals.nCloseUsed, totals.nClose2Used,
                         nSeqs - totals.nCloseUsed - totals.nClose2Used) << std::endl;
    }

    /* Now add a "checking phase" where we ensure that the q or 2*sqrt(m) hits
       of i are represented in j (if they should be)
     */
    int64_t lReplace = 0;
    int64_t nCheck = tophits.q > 0 ? tophits.q : (int64_t) (0.5 + 2.0 * sqrt(tophits.m));
    for (int64_t iNode = 0; iNode < (int64_t) nSeqs; iNode++) {
        if ((iNode % 100) == 0) {
            progressReport.print("Checking top hits for %6" PRId64 " of %6" PRId64 " seqs", iNode + 1, (int64_t) nSeqs);
        }
        TopHitsList &lNode = tophits.topHitsLists[iNode];
        for (int64_t iHit = 0; iHit < nCheck && iHit < (int64_t) lNode.hits.size(); iHit++) {
            Besthit bh;
            hitToBestHit(iNode, lNode.hits[iHit], bh);
            setCriterion(nSeqs, bh);
            TopHitsList &lTarget = tophits.topHitsLists[bh.j];

            /* If this criterion is worse than the nCheck-1 entry of the target,
           then skip the check.
           This logic is based on assuming that the list is sorted,
           which is true initially but may not be true later.
           Still, is a good heuristic.
            */
            assert(nCheck > 0);
            assert(nCheck <= (int64_t) lTarget.hits.size());
            Besthit bhCheck;
            hitToBestHit(bh.j, lTarget.hits[nCheck - 1], bhCheck);
            setCriterion(nSeqs, bhCheck);
            if (bhCheck.criterion < bh.criterion) {
                continue;        /* no check needed */
            }

            /* Check if this is present in the top-hit list */
            bool bFound = false;
            for (int64_t iHit2 = 0; iHit2 < (int64_t) lTarget.hits.size() && !bFound; iHit2++) {
                if (lTarget.hits[iHit2].j == iNode) {
                    bFound = true;
                }
            }
            if (!bFound) {
                /* Find the hit with the worst criterion and replace it with this one */
                int64_t iWorst = -1;
                double dWorstCriterion = -1e20;
                for (int64_t iHit2 = 0; iHit2 < (int64_t) lTarget.hits.size(); iHit2++) {
                    Besthit bh2;
                    hitToBestHit(bh.j, lTarget.hits[iHit2], bh2);
                    setCriterion(nSeqs, bh2);
                    if (bh2.criterion > dWorstCriterion) {
                        iWorst = iHit2;
                        dWorstCriterion = bh2.criterion;
                    }
                }
                if (dWorstCriterion > bh.criterion) {
                    assert(iWorst >= 0);
                    lTarget.hits[iWorst].j = iNode;
                    lTarget.hits[iWorst].dist = bh.dist;
                    lReplace++;
                    /* and perhaps update visible */
                    Besthit v;
                    bool bSuccess = getVisible(nSeqs, tophits, bh.j, v);
                    (void) bSuccess;
                    assert(bSuccess);
                    if (bh.criterion < v.criterion) {
                        tophits.visible[bh.j] = lTarget.hits[iWorst];
                    }
                }
            }
        }
    }

    if (options.verbose >= 2) {
        log << strformat("Replaced %" PRId64 " top hit entries", lReplace) << std::endl;
    }
}


/*
  Find best hit to do in O(N*log(N) + m*L*log(N)) time, by
  copying and sorting the visible list
  updating out-distances for the top (up to m) candidates
  selecting the best hit
  if !fastest then
  	local hill-climbing for a better join,
	using best-hit lists only, and updating
	all out-distances in every best-hit list
*/
AbsNeighbourJoining(void)::topHitNJSearch(int64_t nActive, TopHits &tophits, Besthit &join) {
/* first, do we have at least m/2 candidates in topvisible?
     And remember the best one */
    int64_t nCandidate = 0;
    int64_t iNodeBestCandidate = -1;
    double dBestCriterion = 1e20;

    for (int64_t i = 0; i < (int64_t) tophits.topvisible.size(); i++) {
        int64_t iNode = tophits.topvisible[i];
        Besthit visible;
        if (getVisible(nActive, tophits, iNode, visible)) {
            nCandidate++;
            if (iNodeBestCandidate < 0 || visible.criterion < dBestCriterion) {
                iNodeBestCandidate = iNode;
                dBestCriterion = visible.criterion;
            }
        }
    }

    tophits.topvisibleAge++;
    /* Note we may have only nActive/2 joins b/c we try to store them once */
    if (2 * tophits.topvisibleAge > tophits.m ||
        (3 * nCandidate < (int64_t) tophits.topvisible.size() && 3 * nCandidate < nActive)) {
        /* recompute top visible */
        if (options.verbose > 2) {
            log << strformat("Resetting the top-visible list at nActive=%" PRId64, nActive) << std::endl;
        }

        /* If age is low, then our visible set is becoming too sparse, because we have
           recently recomputed the top visible subset. This is very rare but can happen
           with -fastest. A quick-and-dirty solution is to walk up
           the parents to get additional entries in top hit lists. To ensure that the
           visible set becomes full, pick an arbitrary node if walking up terminates at self.
        */
        if (tophits.topvisibleAge <= 2) {
            if (options.verbose > 2) {
                log << strformat("Expanding visible set by walking up to active nodes at nActive=%" PRId64, nActive)
                    << std::endl;
            }
            for (int64_t iNode = 0; iNode < maxnode; iNode++) {
                if (parent[iNode] >= 0) {
                    continue;
                }
                Hit &v = tophits.visible[iNode];
                int64_t newj = activeAncestor(v.j);
                if (newj >= 0 && newj != v.j) {
                    if (newj == iNode) {
                        /* pick arbitrarily */
                        newj = 0;
                        while (parent[newj] >= 0 || newj == iNode) {
                            newj++;
                        }
                    }
                    assert(newj >= 0 && newj < maxnodes
                           && newj != iNode
                           && parent[newj] < 0);

                    /* Set v to point to newj */
                    Besthit bh = {iNode, newj, (numeric_t) - 1e20, (numeric_t) - 1e20, (numeric_t) - 1e20};
                    setDistCriterion(nActive, bh);
                    v.j = newj;
                    v.dist = bh.dist;
                }
            }
        }
        resetTopVisible(nActive, tophits);
        /* and recurse to try again */
        topHitNJSearch(nActive, tophits, join);
        return;
    }
    if (options.verbose > 2) {
        log << strformat("Top-visible list size %" PRId64 " (nActive %" PRId64 " m %" PRId64 ")", nCandidate, nActive,
                         tophits.m) << std::endl;
    }
    assert(iNodeBestCandidate >= 0 && parent[iNodeBestCandidate] < 0);
    bool bSuccess = getVisible(nActive, tophits, iNodeBestCandidate, join);
    (void) bSuccess;
    assert(bSuccess);
    assert(join.i >= 0 && parent[join.i] < 0);
    assert(join.j >= 0 && parent[join.j] < 0);

    if (options.fastest) {
        return;
    }

    bool changed;
    do {
        changed = false;
        for (int side = 0; side < 2; side++) {
            Besthit best;
            getBestFromTopHits(side == 0 ? join.i : join.j, nActive, tophits, best);
            if (best.j != (side == 0 ? join.j : join.i) && best.criterion < join.criterion) {
                if (options.verbose > 2) {
                    log << strformat("Better%c\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%f\t%f",
                                     side == 0 ? 'I' : 'J', join.i, join.j, best.i, best.j,
                                     join.criterion, best.criterion) << std::endl;
                }
                join = best;
                changed = true;
            }
        }
        if (changed) {
            debug().nHillBetter++;
        }
    } while (changed);
}

/* Updates out-distances but does not reset or update visible set */
AbsNeighbourJoining(void)::getBestFromTopHits(int64_t iNode, int64_t nActive, TopHits &tophits, Besthit &bestjoin) {
    assert(iNode >= 0 && parent[iNode] < 0);
    TopHitsList &l = tophits.topHitsLists[iNode];
    assert(!l.hits.empty());

    // Different hits can now share an ancestor. Keep the first occurrence so
    // only one worker can refresh each out-distance in setCriterion.
    setOutDistance(iNode, nActive);
    auto &candidates = tophits.candidates;
    candidates.clear();
    int64_t updates = 0, distUpdates = 0, expired = 0;
    const int64_t staleLimit = nActive + (int64_t) (nActive * options.staleOutLimit);
    for (Hit &hit : l.hits) {
        Besthit bh;
        hitToBestHit(iNode, hit, bh);
        if (updateBestHit(nActive, bh, false) && !tophits.seen[bh.j]) {
            tophits.seen[bh.j] = true;
            candidates.push_back(bh);
            const bool stale = nOutDistActive[bh.j] > staleLimit;
            const bool needDist = bh.dist == (numeric_t) -1e20;
            expired += stale;
            distUpdates += needDist;
            updates += needDist || stale;
        }
    }
    // Only changed ancestors and stale partners need a full scan of the alignment.
    // Gate on that work, not the many cheap criterion-only updates.
#if USE_CUDA
    if (!gpu || updates < 12 || !batchCandidates(candidates, nActive, true))
#endif
    {
        ScanRow scan;
        prepareScan(iNode, distUpdates, scan);
        prepareOutDistances(expired);
        auto scoreRange = [&](int64_t begin, int64_t end) {
            if (!scan.sites.empty()) {
                Besthit *groups[3][4];
                int used[3] = {};
                for (int64_t k = begin; k < end; ++k) {
                    Besthit &bh = candidates[k];
                    if (bh.dist == (numeric_t) -1e20) {
                        const int bucket = bh.j < nSeqs ? 0 : (profiles[bh.j].nVectors == 0 ? 1 : 2);
                        groups[bucket][used[bucket]++] = &bh;
                        if (used[bucket] == 4) {
                            scanFour(nActive, groups[bucket], scan);
                            used[bucket] = 0;
                        }
                    } else {
                        setCriterion(nActive, bh);
                    }
                }
                for (int b = 0; b < 3; ++b)
                    for (int k = 0; k < used[b]; ++k)
                        scanDistance(nActive, *groups[b][k], scan);
            } else {
                for (int64_t k = begin; k < end; ++k) {
                    Besthit &bh = candidates[k];
                    if (bh.dist == (numeric_t) -1e20) setDistCriterion(nActive, bh);
                    else setCriterion(nActive, bh);
                }
            }
        };
        // Use the same team across consecutive joins. Varying its size can
        // repeatedly retire and recreate workers between short scoring loops.
        const int workers = std::min(options.threads, 16);
        if (workers < 2 || updates * nPos < 16384) {
            scoreRange(0, (int64_t) candidates.size());
        } else {
            #pragma omp parallel num_threads(workers)
            {
                const int tid = omp_get_thread_num(), team = omp_get_num_threads();
                const int64_t n = (int64_t) candidates.size();
                scoreRange(n * tid / team, n * (tid + 1) / team);
            }
        }
    }

    // A strict improvement in list order gives exact ties to the earliest hit.
    bestjoin = {-1, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20};
    for (const Besthit &bh : candidates) {
        tophits.seen[bh.j] = false;
        if (bh.criterion < bestjoin.criterion) {
            bestjoin = bh;
        }
    }
}

AbsNeighbourJoining(void)::prepareJoinedHits(int64_t newnode, int64_t nActive, TopHits &tophits) {
    auto &work = tophits.workers.front();
    const auto &c = child[newnode].child;
    auto &left = tophits.topHitsLists[c[0]].hits;
    auto &right = tophits.topHitsLists[c[1]].hits;
    work.combined.resize(left.size() + right.size());
    hitsToBestHits(left, c[0], work.combined.data());
    hitsToBestHits(right, c[1], work.combined.data() + left.size());
    uniqueBestHits(nActive, work);
}

/*
  Create a top hit list for the new node, either
  from children (if there are enough best hits left) or by a "refresh"
  Also set visible set for newnode
  Also update visible set for other nodes if we stumble across a "better" hit
*/
AbsNeighbourJoining(void)::topHitJoin(int64_t newnode, int64_t nActive, TopHits &tophits) {
    int64_t startProfileOps = debug().profileOps;
    int64_t startOutProfileOps = debug().outprofileOps;
    assert(child[newnode].nChild == 2);
    TopHitsList &lNew = tophits.topHitsLists[newnode];
    assert(lNew.hits.empty());

    TopHitsList *lChild[2];
    for (int i = 0; i < 2; i++) {
        lChild[i] = &tophits.topHitsLists[child[newnode].child[i]];
        assert(!lChild[i]->hits.empty());
    }
#if USE_CUDA
    if (!gpu) {
#endif
    prepareJoinedHits(newnode, nActive, tophits);
#if USE_CUDA
    }
#endif
    auto &combinedList = tophits.workers.front().combined;
    auto &uniqueList = tophits.workers.front().unique;
    // The new node is the common endpoint of every pair after deduplication.
    // Publish its out-distance before workers evaluate the distinct partners.
    setOutDistance(newnode, nActive);
    // No partner is the new node, so its out-distance update cannot change
    // the stale-partner set recorded when the device query was submitted.
#if USE_CUDA
    if (gpu && gpu->outCount >= 0) finishCandidates(uniqueList, nActive, false);
    else
#endif
    scoreBestHits(nActive, uniqueList);
    int64_t nUnique = uniqueList.size();

    // A child no longer needs its storage. Reuse the larger list for the join.
    const int reuse = lChild[1]->hits.capacity() > lChild[0]->hits.capacity() ? 1 : 0;
    lNew.hits.swap(lChild[reuse]->hits);
    lNew.hits.clear();
    for (int i = 0; i < 2; i++) {
        lChild[i]->hits.clear();
    }

    /* Use the average age, rounded up, by 1 Versions 2.0 and earlier
       used the maximum age, which leads to more refreshes without
       improving the accuracy of the NJ phase. Intuitively, if one of
       them was just refreshed then another refresh is unlikely to help.
     */
    lNew.age = (lChild[0]->age + lChild[1]->age + 1) / 2 + 1;

    /* If top hit ages always match (perfectly balanced), then a
       limit of log2(m) would mean a refresh after
       m joins, which is about what we want.
    */
    int64_t tophitAgeLimit = std::max((int64_t) 1, (int64_t) (0.5 + deterministic_log((double) tophits.m) / deterministic_log(2.0)));

    /* Either use the merged list as candidate top hits, or
       move from 2nd level to 1st level, or do a refresh
       UniqueBestHits eliminates hits to self, so if nUnique==nActive-1,
       we've already done the exhaustive search.

       Either way, we set tophits, visible(newnode), update visible of its top hits,
       and modify topvisible: if we do a refresh, then we reset it, otherwise we update
    */
    bool bSecondLevel = lChild[0]->hitSource >= 0 && lChild[1]->hitSource >= 0;
    bool bUseUnique = nUnique == nActive - 1
                      || (lNew.age <= tophitAgeLimit
                          && nUnique >= (bSecondLevel ? (int64_t) (0.5 + options.tophits2Refresh * tophits.q)
                                                      : (int64_t) (0.5 + tophits.m * options.tophitsRefresh)));
    if (bUseUnique && options.verbose > 2) {
        log << strformat(
                "Top hits for %" PRId64 " from combined %" PRId64 " nActive=%" PRId64 " tophitsage %" PRId64 " %s",
                newnode, nUnique, nActive, lNew.age, bSecondLevel ? "2ndlevel" : "1stlevel") << std::endl;
    }

    if (!bUseUnique && bSecondLevel && lNew.age <= tophitAgeLimit) {
        int64_t source = activeAncestor(lChild[0]->hitSource);
        if (source == newnode) {
            source = activeAncestor(lChild[1]->hitSource);
        }
        /* In parallel mode, it is possible that we would select a node as the
           hit-source and then over-write that top hit with a short list.
           So we need this sanity check.
        */
        if (source != newnode && source >= 0 && tophits.topHitsLists[source].hitSource < 0) {

            /* switch from 2nd-level to 1st-level top hits -- compute top hits list
           of node from what we have so far plus the active source plus its top hits */
            TopHitsList &lSource = tophits.topHitsLists[source];
            assert(lSource.hitSource < 0);
            assert(!lSource.hits.empty());
            int64_t nMerge = (int64_t) lSource.hits.size() + nUnique + 1;
            auto &mergeList = combinedList;
            mergeList.assign(uniqueList.begin(), uniqueList.end());
            mergeList.resize(nMerge);

            int64_t iMerge = nUnique;
            mergeList[iMerge].i = newnode;
            mergeList[iMerge].j = source;
            mergeList[iMerge++].dist = (numeric_t) -1e20;
            hitsToBestHits(lSource.hits, newnode, mergeList.data() + iMerge);
            // Resolve ancestors and discard duplicates before scoring the
            // transferred list against its new endpoint.
            for (; iMerge < nMerge; ++iMerge) mergeList[iMerge].dist = (numeric_t) -1e20;

            uniqueBestHits(nActive, tophits.workers.front());
            scoreBestHits(nActive, uniqueList);
            nUnique = uniqueList.size();

            assert(nUnique > 0);
            bUseUnique = nUnique >= (int64_t) (0.5 + tophits.m * options.tophitsRefresh);
            bSecondLevel = false;

            if (bUseUnique && options.verbose > 2) {
                log << strformat(
                        "Top hits for %" PRId64 " from children and source %" PRId64 "'s %zd hits, nUnique %" PRId64,
                        newnode, source, lSource.hits.size(), nUnique);
            }
        }
    }

    if (bUseUnique) {
        if (bSecondLevel) {
            /* pick arbitrarily */
            lNew.hitSource = lChild[0]->hitSource;
        }
        int64_t nSave = std::min(nUnique, bSecondLevel ? tophits.q : tophits.m);
        assert(nSave > 0);
        if (options.verbose > 2) {
            log << strformat("Combined %" PRId64 " ops so far %" PRId64 "\n", nUnique,
                             debug().profileOps - startProfileOps)
                << std::endl;
        }
        sortSaveBestHits(newnode, uniqueList, nUnique, nSave, tophits);
        assert(!lNew.hits.empty()); /* set by sort/save */
        tophits.visible[newnode] = lNew.hits[0];
        updateTopVisible(nActive, newnode, tophits.visible[newnode], tophits);
        uniqueList.resize(nSave);
        updateVisible(nActive, uniqueList, tophits);
    } else {
        /* need to refresh: set top hits for node and for its top hits */
        if (options.verbose > 2) {
            log << strformat(
                    "Top hits for %" PRId64 " by refresh (%" PRId64 " unique age %" PRId64 ") nActive=%" PRId64,
                    newnode, nUnique, lNew.age, nActive) << std::endl;
        }
        debug().nRefreshTopHits++;
        lNew.age = 0;

        auto &allhits = tophits.scan;
#if USE_CUDA
        if (gpu) {
            refreshDistances(newnode, nActive, allhits);
            if (nActive < 2 * tophits.m)
                allhits.resize(2 * tophits.m, {-1, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20});
        } else
#endif
        {
        allhits.resize(maxnode);
        prepareOutDistances(nActive);
        /* ensure all out-distances are up to date ahead of time
           to avoid any data overwriting issues.
        */
        #pragma omp parallel for schedule(static, 8) if(options.verbose <= 1 && nActive >= 32) num_threads(std::min(16, options.threads))
        for (int64_t iNode = 0; iNode < maxnode; iNode++) {
            if (parent[iNode] < 0) {
                if (options.fastest) {
                    Besthit bh;
                    bh.i = iNode;
                    bh.j = iNode;
                    bh.dist = 0;
                    setCriterion(nActive, bh);
                } else {
                    setOutDistance(iNode, nActive);
                }
            }
        }

        /* exhaustively get the best 2*m hits for newnode, set visible, and save the top m */
        assert(2 * tophits.m <= maxnode);
        Besthit bh;
        setBestHit(newnode, nActive, bh, allhits.data());
        }
        std::partial_sort(allhits.begin(), allhits.begin() + 2 * tophits.m,
                          allhits.end(), CompareHitsByCriterion());
        sortSaveBestHits(newnode, allhits, 2 * tophits.m, tophits.m, tophits, false);

        /* Do not need to call UpdateVisible because we set visible below */

        const CudaDistance *transfer = nullptr;
        int64_t width = 0;
#if USE_CUDA
        if (gpu) {
            // The exhaustive scan has one entry per active node. The valid
            // prefix is already distinct and in the order used by transfer.
            auto &cols = gpu->cols;
            cols.clear();
            while (width < 2 * tophits.m && allhits[width].j >= 0) {
                const int j = allhits[width].j;
                gpu->colIndex[j] = width++;
                cols.push_back(j);
            }
            const int nr = std::min(tophits.m, width);
            transfer = gpu->pairs(cols.data(), nr, cols.data(), width);
        }
#endif
        /* And use the top 2*m entries to expand other best-hit lists, but only for top m */
        #pragma omp parallel for schedule(dynamic) if(options.verbose <= 1) num_threads(std::min(16, options.threads))
        for (int64_t iHit = 0; iHit < tophits.m; iHit++) {
            if (allhits[iHit].i < 0) {
                continue;
            }
            int64_t iNode = allhits[iHit].j;
            assert(iNode >= 0);
            if (parent[iNode] >= 0) {
                continue;
            }
            TopHitsList &l = tophits.topHitsLists[iNode];
            int64_t nHitsOld = l.hits.size();
            assert(nHitsOld <= tophits.m);
            l.age = 0;

            /* Merge: old hits into 0.nHitsOld and hits from iNode above that */
            auto &worker = tophits.workers[omp_get_thread_num()];
            auto &bothList = worker.combined;
            bothList.resize(3 * tophits.m);
            hitsToBestHits(l.hits, iNode, bothList.data()); /* does not compute criterion */
            for (int64_t i = 0; i < nHitsOld; i++) {
                setCriterion(nActive, bothList[i]);
            }
            if (nActive <= 2 * tophits.m) {
                l.hitSource = -1;    /* abandon the 2nd-level top-hits heuristic */
            }
            int64_t nNewHits = l.hitSource >= 0 ? tophits.q : tophits.m;
            assert(nNewHits > 0);

            transferBestHits(nActive, iNode, allhits, 2 * nNewHits, &bothList[nHitsOld], nullptr);
            /* rely on UniqueBestHits to update dist and/or criterion */
            auto &uniqueList2 = worker.unique;
            bothList.resize(nHitsOld + 2 * nNewHits);
            uniqueBestHits(nActive, worker);
            scoreBestHits(nActive, uniqueList2, transfer ? transfer + iHit * width : nullptr);
            assert(!uniqueList2.empty());

            /* Note this will overwrite l, but we saved nHitsOld */
            sortSaveBestHits(iNode, uniqueList2, uniqueList2.size(), nNewHits, tophits);
            /* will update topvisible below */
            tophits.visible[iNode] = tophits.topHitsLists[iNode].hits[0];
        }

#if USE_CUDA
        if (gpu) for (int j : gpu->cols) gpu->colIndex[j] = -1;
#endif
        resetTopVisible(nActive, tophits); /* outside of the parallel phase */
    }
    if (options.verbose > 2) {
        log << "New top-hit list for " << newnode;
        log << strformat(" profile-ops %" PRId64 " (out-ops %" PRId64 ")",
                         debug().profileOps - startProfileOps,
                         debug().outprofileOps - startOutProfileOps);
        log << strformat(": source %" PRId64 " age %" PRId64 " members ",
                         lNew.hitSource, lNew.age);
        for (int64_t i = 0; i < (int64_t) lNew.hits.size(); i++) {
            log << " " << lNew.hits[i].j;
        }
        log << std::endl;
    }
}

AbsNeighbourJoining(void)::sortSaveBestHits(int64_t iNode, std::vector<Besthit> &besthits, int64_t nIn, int64_t nOut,
                                            TopHits &tophits, bool sort) {
    assert(nIn > 0);
    assert(nOut > 0);

    // The input is a row of distinct leaves or the result of
    // uniqueBestHits. At most one entry can be self. Keep one spare
    // candidate so discarding self cannot change the retained prefix.
    if (sort) {
        if (nIn > nOut + 1) {
            std::nth_element(besthits.begin(), besthits.begin() + nOut + 1,
                             besthits.begin() + nIn, CompareHitsByCriterion());
            nIn = nOut + 1;
        }
        std::sort(besthits.begin(), besthits.begin() + nIn, CompareHitsByCriterion());
    }
    auto &hits = tophits.topHitsLists[iNode].hits;
    hits.clear();
    hits.reserve(std::min(nIn, nOut));
    for (int64_t i = 0; i < nIn && int64_t(hits.size()) < nOut; ++i) {
        const auto &hit = besthits[i];
        if (hit.i >= 0 && hit.j >= 0 && hit.j != iNode) {
            assert(hit.i == iNode);
            hits.push_back({hit.j, hit.dist});
        }
    }
    assert(!hits.empty());
}

AbsNeighbourJoining(void)::transferBestHits(int64_t nActive, int64_t iNode, std::vector<Besthit> &oldhits,
                                            int64_t nOldHits, Besthit newhits[], const std::vector<LeafSite> *sites) {
    assert(iNode >= 0);
    assert(parent[iNode] < 0);

    for (int64_t iBest = 0; iBest < nOldHits; iBest++) {
        Besthit &oldhit = oldhits[iBest];
        Besthit &newhit = newhits[iBest];
        newhit.i = iNode;
        newhit.j = activeAncestor(oldhit.j);
        newhit.dist = oldhit.dist;    /* may get reset below */
        newhit.weight = oldhit.weight;
        newhit.criterion = oldhit.criterion;

        if (newhit.j < 0 || newhit.j == iNode) {
            newhit.weight = 0;
            newhit.dist = (numeric_t) - 1e20;
            newhit.criterion = (numeric_t) 1e20;
        } else if (newhit.i != oldhit.i || newhit.j != oldhit.j) {
            if (sites) {
                scoreLeaf(iNode, newhit.j, *sites, newhit);
                debug().seqOps++;
            } else {
                newhit.dist = (numeric_t) - 1e20;
                newhit.criterion = (numeric_t) 1e20;
            }
        } else {
            if (sites) {
                setCriterion(nActive, newhit);
            } else {
                newhit.criterion = (numeric_t) 1e20;    /* leave dist alone */
            }
        }
    }
}

AbsNeighbourJoining(void)::hitsToBestHits(std::vector<Hit> &hits, int64_t iNode, Besthit newhits[]) {
    for (int64_t i = 0; i < (int64_t) hits.size(); i++) {
        Hit &hit = hits[i];
        Besthit &bh = newhits[i];
        bh.i = iNode;
        bh.j = hit.j;
        bh.dist = hit.dist;
        bh.criterion = (numeric_t) 1e20;
        bh.weight = -1;        /* not the true value -- we compute these directly when needed */
    }
}

AbsNeighbourJoining(void)::hitToBestHit(int64_t i, Hit &hit, Besthit &out) {
    out.i = i;
    out.j = hit.j;
    out.dist = hit.dist;
    out.criterion = (numeric_t) 1e20;
    out.weight = -1;
}

AbsNeighbourJoining(void)::updateVisible(int64_t nActive, std::vector<Besthit> &tophitsNode, TopHits &tophits) {
    for (int64_t iHit = 0; iHit < (int64_t) tophitsNode.size(); iHit++) {
        Besthit &hit = tophitsNode[iHit];
        if (hit.i < 0) {
            continue;
        }    /* possible empty entries */
        assert(parent[hit.i] < 0);
        assert(hit.j >= 0 && parent[hit.j] < 0);
        Besthit visible;
        bool bSuccess = getVisible(nActive, tophits, hit.j, visible);
        if (!bSuccess || hit.criterion < visible.criterion) {
            if (bSuccess) {
                debug().nVisibleUpdate++;
            }
            Hit &v = tophits.visible[hit.j];
            v.j = hit.i;
            v.dist = hit.dist;
            updateTopVisible(nActive, hit.j, v, tophits);
            if (options.verbose > 5) {
                log << strformat("NewVisible %" PRId64 " %" PRId64 " %f", hit.j, v.j, v.dist) << std::endl;
            }
        }
    } /* end loop over hits */
}

/* Update the top-visible list to perhaps include visible[iNode] */
AbsNeighbourJoining(void)::updateTopVisible(int64_t nActive, int64_t iIn, Hit &hit, TopHits &tophits) {
    bool bIn = false;        /* placed in the list */

    /* First, if the list is not full, put it in somewhere */
    for (int64_t i = 0; i < (int64_t) tophits.topvisible.size() && !bIn; i++) {
        int64_t iNode = tophits.topvisible[i];
        if (iNode == iIn) {
            /* this node is already in the top hit list */
            bIn = true;
        } else if (iNode < 0 || parent[iNode] >= 0) {
            /* found an empty spot */
            bIn = true;
            tophits.topvisible[i] = iIn;
        }
    }

    int64_t iPosWorst = -1;
    double dCriterionWorst = -1e20;
    if (!bIn) {
        /* Search for the worst hit */
        for (int64_t i = 0; i < (int64_t) tophits.topvisible.size() && !bIn; i++) {
            int64_t iNode = tophits.topvisible[i];
            assert(iNode >= 0 && parent[iNode] < 0 && iNode != iIn);
            Besthit visible;
            if (!getVisible(nActive, tophits, iNode, visible)) {
                /* found an empty spot */
                tophits.topvisible[i] = iIn;
                bIn = true;
            } else if (visible.i == hit.j && visible.j == iIn) {
                /* the reverse hit is already in the top hit list */
                bIn = true;
            } else if (visible.criterion >= dCriterionWorst) {
                iPosWorst = i;
                dCriterionWorst = visible.criterion;
            }
        }
    }

    if (!bIn && iPosWorst >= 0) {
        Besthit visible;
        hitToBestHit(iIn, hit, visible);
        setCriterion(nActive, visible);
        if (visible.criterion < dCriterionWorst) {
            if (options.verbose > 2) {
                int64_t iOld = tophits.topvisible[iPosWorst];
                log << strformat("TopVisible replace %" PRId64 "=>%" PRId64 " with %" PRId64 "=>%" PRId64,
                                 iOld, tophits.visible[iOld].j, visible.i, visible.j) << std::endl;
            }
            tophits.topvisible[iPosWorst] = iIn;
        }
    }

    if (options.verbose > 2) {
        log << "Updated TopVisible: ";
        for (int64_t i = 0; i < (int64_t) tophits.topvisible.size(); i++) {
            int iNode = tophits.topvisible[i];
            if (iNode >= 0 && parent[iNode] < 0) {
                Besthit bh;
                hitToBestHit(iNode, tophits.visible[iNode], bh);
                setDistCriterion(nActive, bh);
                log << strformat(" %" PRId64 "=>%" PRId64 ":%.4f", bh.i, bh.j, bh.criterion);
            }
        }
        log << std::endl;
    }
}

AbsNeighbourJoining(void)::resetTopVisible(int64_t nActive, TopHits &tophits) {
    auto &visibleSorted = tophits.scan;
    visibleSorted.resize(nActive);
    // Updating criteria can require a fresh out-distance for either endpoint.
    // Gather precisely the stale endpoints of valid pairs, once each, before
    // scoring. Reuse the reverse-pair scratch until the prefix is sorted.
    auto &inTopVisible = tophits.inVisible;
    const int64_t stale = nActive + (int64_t) (nActive * options.staleOutLimit);
    int64_t expired = 0;
    auto collect = [&](int64_t node) {
        if (nOutDistActive[node] > stale && !tophits.seen[node]) {
            tophits.seen[node] = true;
            inTopVisible[expired++] = node;
        }
    };
    int64_t nVisible = 0;        /* #entries in visibleSorted */
    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
        if (parent[iNode] >= 0) continue;
        Hit &v = tophits.visible[iNode];
        if (v.j < 0 || parent[v.j] >= 0) continue;
        hitToBestHit(iNode, v, visibleSorted[nVisible++]);
        collect(iNode);
        collect(v.j);
    }
    for (int64_t i = 0; i < expired; ++i) tophits.seen[inTopVisible[i]] = false;
#if USE_CUDA
    if (gpu && expired >= 64) {
        gpu->cols.assign(inTopVisible.begin(), inTopVisible.begin() + expired);
        const int out = -1;
        const auto *distances = gpu->pairs(&out, 1, gpu->cols.data(), expired);
        for (int j : gpu->cols) finishCudaOut(j, *distances++, nActive);
    } else
#endif
    {
        prepareOutDistances(expired);
        const int workers = std::min(options.threads, 16);
        if (workers < 2 || expired * nPos < 16384 || options.verbose > 1) {
            for (int64_t i = 0; i < expired; ++i) setOutDistance(inTopVisible[i], nActive);
        } else {
            #pragma omp parallel for schedule(static) num_threads(workers)
            for (int64_t i = 0; i < expired; ++i) setOutDistance(inTopVisible[i], nActive);
        }
    }
    for (int64_t i = 0; i < nVisible; ++i) setCriterion(nActive, visibleSorted[i]);
    assert(nVisible > 0);

    // Each visible pair has at most one reverse duplicate. Twice the requested
    // prefix therefore suffices, including when the list is sparse.
    const int64_t prefix = std::min<int64_t>(nVisible, 2 * tophits.topvisible.size());
    std::partial_sort(visibleSorted.begin(), visibleSorted.begin() + prefix,
                      visibleSorted.begin() + nVisible, CompareHitsByCriterion());

    /* Only keep the top m items, and try to avoid duplicating i->j with j->i
       Note that visible(i) -> j does not necessarily imply visible(j) -> i,
       so we store what the pairing was (or -1 for not used yet)
     */
    // Only nodes in the retained prefix can be looked up below.
    for (int64_t i = 0; i < prefix; ++i) inTopVisible[visibleSorted[i].i] = -1;

    if (options.verbose > 2) {
        log << strformat("top-hit search: nActive %" PRId64 " nVisible %" PRId64 " considering up to %" PRId64 " items",
                         nActive, nVisible, tophits.m) << std::endl;
    }

    /* save the sorted indices in topvisible */
    int64_t iSave = 0;
    for (int64_t i = 0; i < prefix && iSave < (int64_t) tophits.topvisible.size(); i++) {
        Besthit &v = visibleSorted[i];
        if (inTopVisible[v.i] != v.j) { /* not seen already */
            tophits.topvisible[iSave++] = v.i;
            inTopVisible[v.i] = v.j;
            inTopVisible[v.j] = v.i;
        }
    }
    while (iSave < (int64_t) tophits.topvisible.size()) {
        tophits.topvisible[iSave++] = -1;
    }
    tophits.topvisibleAge = 0;
    if (options.verbose > 2) {
        log << "Reset TopVisible: ";
        for (int64_t i = 0; i < (int64_t) tophits.topvisible.size(); i++) {
            int64_t iNode = tophits.topvisible[i];
            if (iNode < 0) {
                break;
            }
            log << strformat(" %" PRId64 "=>%" PRId64, iNode, tophits.visible[iNode].j);
        }
        log << std::endl;;
    }
}

AbsNeighbourJoining(void)::uniqueBestHits(int64_t nActive, HitWorkspace &work) {
    // Each list has one common active endpoint. Preserve the old IJ sort's
    // duplicate preference while indexing only the distinct partners.
    auto &out = work.unique;
    out.clear();
    for (Besthit &hit : work.combined) {
        if (!updateBestHit(nActive, hit, false)) continue;
        int &index = work.index[hit.j];
        if (index < 0) {
            index = out.size();
            out.push_back(hit);
        } else if (CompareHitsByIJ()(hit, out[index])) {
            out[index] = hit;
        }
    }
    for (const auto &hit : out) work.index[hit.j] = -1;
}

AbsNeighbourJoining(void)::scoreBestHits(int64_t nActive, std::vector<Besthit> &out, const CudaDistance *row) {
    ScanRow scan;
    // During a refresh the outer loop already owns one hit list per worker.
    // Otherwise the list has a single precomputed endpoint and distinct partners.
    auto score = [&](Besthit &hit) {
        if (hit.dist < 0.0) {
#if USE_CUDA
            // Resolve the column after deduplication: an old list entry can
            // now name a transferred ancestor. Only off-matrix hits need SIMD.
            if (row && gpu->colIndex[hit.j] >= 0) {
                finishCudaHit(hit, row[gpu->colIndex[hit.j]], nActive);
                return;
            }
#endif
            scanDistance(nActive, hit, scan);
        } else {
            setCriterion(nActive, hit);
        }
    };
#if USE_CUDA
    if (gpu && !row && out.size() >= 12 && batchCandidates(out, nActive, false)) return;
#endif
    if (!row && !out.empty()) prepareScan(out.front().i, out.size(), scan);
    if (outprofile.codeDistDirty && !omp_get_level()) {
        const int64_t stale = nActive + (int64_t) (nActive * options.staleOutLimit);
        int64_t expired = 0;
        for (const auto &hit : out) expired += nOutDistActive[hit.j] > stale;
        prepareOutDistances(expired);
    }
    const int workers = std::min(options.threads, 16);
    const bool parallel = workers > 1 && out.size() * nPos >= 16384 && !omp_get_level();
    auto scoreSlice = [&](int64_t begin, int64_t end) {
        if (!scan.sites.empty()) {
            Besthit *groups[3][4];
            int used[3] = {};
            for (int64_t i = begin; i < end; ++i) {
                Besthit &hit = out[i];
                if (hit.dist < 0.0) {
                    const int bucket = hit.j < nSeqs ? 0 : (profiles[hit.j].nVectors == 0 ? 1 : 2);
                    groups[bucket][used[bucket]++] = &hit;
                    if (used[bucket] == 4) {
                        scanFour(nActive, groups[bucket], scan);
                        used[bucket] = 0;
                    }
                } else {
                    setCriterion(nActive, hit);
                }
            }
            for (int b = 0; b < 3; ++b)
                for (int k = 0; k < used[b]; ++k)
                    scanDistance(nActive, *groups[b][k], scan);
        } else {
            for (int64_t i = begin; i < end; ++i) score(out[i]);
        }
    };
    if (parallel) {
        #pragma omp parallel num_threads(workers)
        {
            const int tid = omp_get_thread_num(), team = omp_get_num_threads();
            const int64_t n = (int64_t) out.size();
            scoreSlice(n * tid / team, n * (tid + 1) / team);
        }
    } else {
        scoreSlice(0, (int64_t) out.size());
    }
}


AbsNeighbourJoining(typename veryfasttree::NeighbourJoining<Precision, Operations>::NNI)::chooseNNI(
        Profile *profiles4[4],
        double criteria[3]) {
    double d[6];
    correctedPairDistances(profiles4, 4, d);
    return scoreNNI(profiles4, d, criteria);
}

AbsNeighbourJoining(typename veryfasttree::NeighbourJoining<Precision, Operations>::NNI)::scoreNNI(
        Profile *profiles4[4], const double d[6], double criteria[3]) {
    double penalty[3];        /* indexed as nni_t */
    quartetConstraintPenalties(profiles4, penalty);
    criteria[ABvsCD] = d[qAB] + d[qCD] + penalty[ABvsCD];
    criteria[ACvsBD] = d[qAC] + d[qBD] + penalty[ACvsBD];
    criteria[ADvsBC] = d[qAD] + d[qBC] + penalty[ADvsBC];

    auto choice = ABvsCD;
    if (criteria[ACvsBD] < criteria[ABvsCD] && criteria[ACvsBD] <= criteria[ADvsBC]) {
        choice = ACvsBD;
    } else if (criteria[ADvsBC] < criteria[ABvsCD] && criteria[ADvsBC] <= criteria[ACvsBD]) {
        choice = ADvsBC;
    }
    if (options.verbose > 1 && penalty[choice] > penalty[ABvsCD] + 1e-6) {
        log << strformat("Worsen constraint: from %.3f to %.3f distance %.3f to %.3f: ",
                         penalty[ABvsCD], penalty[choice],
                         criteria[ABvsCD], choice == ACvsBD ? criteria[ACvsBD] : criteria[ADvsBC]);

        for (int64_t iC = 0; iC < nCons; iC++) {
            double ppart[3];
            if (quartetConstraintPenaltiesPiece(profiles4, iC, ppart)) {
                double old_penalty = ppart[ABvsCD];
                double new_penalty = ppart[choice];
                if (new_penalty > old_penalty + 1e-6) {
                    log << strformat(
                            " %" PRId64 " (%" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64
                            " %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64 ")",
                            iC,
                            profiles4[0]->nOn[iC], profiles4[0]->nOff[iC],
                            profiles4[1]->nOn[iC], profiles4[1]->nOff[iC],
                            profiles4[2]->nOn[iC], profiles4[2]->nOff[iC],
                            profiles4[3]->nOn[iC], profiles4[3]->nOff[iC]);
                }
            }
        }
        log << std::endl;
    }
    if (options.verbose > 3) {
        log << strformat("NNI scores ABvsCD %.5f ACvsBD %.5f ADvsBC %.5f choice %s",
                         criteria[ABvsCD], criteria[ACvsBD], criteria[ADvsBC],
                         choice == ABvsCD ? "AB|CD" : (choice == ACvsBD ? "AC|BD" : "AD|BC")) << std::endl;
    }
    return (choice);
}

AbsNeighbourJoining(typename veryfasttree::NeighbourJoining<Precision, Operations>::NNI)::
MLQuartetNNI(Profile *profiles4[4], double criteria[3], numeric_t len[5], bool bFast, const double votes[3]) {
    double lenABvsCD[5] = {len[LEN_A], len[LEN_B], len[LEN_C], len[LEN_D], len[LEN_I]};
    double lenACvsBD[5] = {len[LEN_A], len[LEN_C], len[LEN_B], len[LEN_D], len[LEN_I]};   /* Swap B & C */
    double lenADvsBC[5] = {len[LEN_A], len[LEN_D], len[LEN_C], len[LEN_B], len[LEN_I]};   /* Swap B & D */
    bool bConsiderAC = true;
    bool bConsiderAD = true;

    int64_t nRounds = options.mlAccuracy < 2 ? 2 : options.mlAccuracy;
    double penalty[3];
    quartetConstraintPenalties(profiles4, penalty);
    if (penalty[ABvsCD] > penalty[ACvsBD] || penalty[ABvsCD] > penalty[ADvsBC]) {
        bFast = false; /* turn off star topology test */
    }

    int64_t iRound;
    for (iRound = 0; iRound < nRounds; iRound++) {
        // The star test may rule out both alternatives. Make that decision before
        // distributing their independent optimizations, including in the root collar.
        bool bStarTest = false;
        criteria[ABvsCD] = MLQuartetOptimize(*profiles4[0], *profiles4[1], *profiles4[2], *profiles4[3],
                                             lenABvsCD, &bStarTest, nullptr) - penalty[ABvsCD];
        if (bStarTest) {
            debug().nStarTests++;
            criteria[ACvsBD] = -1e20;
            criteria[ADvsBC] = -1e20;
            len[LEN_I] = lenABvsCD[LEN_I];
            return ABvsCD;
        }
        auto optimizeAC = [&]() {
            criteria[ACvsBD] = MLQuartetOptimize(*profiles4[0], *profiles4[2], *profiles4[1], *profiles4[3],
                                                 lenACvsBD, nullptr, nullptr) - penalty[ACvsBD];
        };
        auto optimizeAD = [&]() {
            criteria[ADvsBC] = MLQuartetOptimize(*profiles4[0], *profiles4[3], *profiles4[2], *profiles4[1],
                                                 lenADvsBC, nullptr, nullptr) - penalty[ADvsBC];
        };
        if (bConsiderAC && bConsiderAD && !omp_in_parallel() && !parallelSites() &&
            options.threads > 1 && options.verbose <= 1) {
            #pragma omp parallel sections num_threads(2)
            {
                #pragma omp section
                { optimizeAC(); }
                #pragma omp section
                { optimizeAD(); }
            }
        } else {
            if (bConsiderAC) {
                optimizeAC();
            }
            if (bConsiderAD) {
                optimizeAD();
            }
        }

        if (options.mlAccuracy < 2) {
            /* If clearly worse then ABvsCD, or have short internal branch length and worse, then
               give up */
            if (criteria[ACvsBD] < criteria[ABvsCD] - Constants::closeLogLkLimit
                || (lenACvsBD[LEN_I] <= 2.0 * options.MLMinBranchLength && criteria[ACvsBD] < criteria[ABvsCD])) {
                bConsiderAC = false;
            }
            if (criteria[ADvsBC] < criteria[ABvsCD] - Constants::closeLogLkLimit
                || (lenADvsBC[LEN_I] <= 2.0 * options.MLMinBranchLength && criteria[ADvsBC] < criteria[ABvsCD])) {
                bConsiderAD = false;
            }
            if (!bConsiderAC && !bConsiderAD) {
                break;
            }
            /* If clearly better than either alternative, then give up
               (Comparison is probably biased in favor of ABvsCD anyway) */
            if (criteria[ACvsBD] > criteria[ABvsCD] + Constants::closeLogLkLimit
                && criteria[ACvsBD] > criteria[ADvsBC] + Constants::closeLogLkLimit) {
                break;
            }
            if (criteria[ADvsBC] > criteria[ABvsCD] + Constants::closeLogLkLimit
                && criteria[ADvsBC] > criteria[ACvsBD] + Constants::closeLogLkLimit) {
                break;
            }
        }
    } /* end loop over rounds */
    // Use gap evidence only to separate near-tied topologies, after fitting lengths.
    for (int k = 0; k < 3; ++k) criteria[k] += votes[k];

    if (options.verbose > 2) {
        log << strformat("Optimized quartet for %" PRId64 " rounds: ABvsCD %.5f ACvsBD %.5f ADvsBC %.5f",
                         iRound, criteria[ABvsCD], criteria[ACvsBD], criteria[ADvsBC]) << std::endl;
    }
    if (criteria[ACvsBD] > criteria[ABvsCD] && criteria[ACvsBD] > criteria[ADvsBC]) {
        for (int i = 0; i < 5; i++) {
            len[i] = lenACvsBD[i];
        }
        return (ACvsBD);
    } else if (criteria[ADvsBC] > criteria[ABvsCD] && criteria[ADvsBC] > criteria[ACvsBD]) {
        for (int i = 0; i < 5; i++) {
            len[i] = lenADvsBC[i];
        }
        return (ADvsBC);
    } else {
        for (int i = 0; i < 5; i++) {
            len[i] = lenABvsCD[i];
        }
        return (ABvsCD);
    }
}

AbsNeighbourJoining(inline void)::traverseOptimizeAllBranchLengths(int64_t &iDone, int64_t &iDoneT, int64_t node,
                                                                   std::unique_ptr<Profile> upProfiles[],
                                                                   std::vector<ibool> &traversal) {
    int64_t branchRoot = node;
    while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, branchRoot)) >= 0) {
        int64_t nChild = child[node].nChild;
        if (nChild > 0) {
            if (iDoneT > 0 && (iDoneT % 100) == 0) {
                if (!omp_in_parallel() || options.verbose > 0) {
                    #pragma omp critical
                    {
                        iDone += iDoneT;
                        iDoneT = 0;
                        progressReport.print("ML Lengths %" PRId64 " of %" PRId64 " splits", iDone + 1,
                                             (int64_t) (maxnode - nSeqs));
                    }
                }
            }
            iDoneT++;

            /* optimize the branch lengths between self, parent, and children,
               with two iterations
            */
            assert(nChild == 2 || nChild == 3);
            int64_t nodes[3] = {child[node].child[0],
                                child[node].child[1],
                                nChild == 3 ? child[node].child[2] : node};
            Profile *profiles3[3] = {&profiles[nodes[0]],
                                     &profiles[nodes[1]],
                                     nChild == 3 ? &profiles[nodes[2]]
                                                 : getUpProfile(/*IN/OUT*/upProfiles, node, /*useML*/true)};
            for (int iter = 0; iter < 2; iter++) {
                for (int i = 0; i < 3; i++) {
                    Profile &pA = *profiles3[i];
                    int b1 = (i + 1) % 3;
                    int b2 = (i + 2) % 3;
                    Profile &pB = mlScratch().triplet;
                    posteriorProfile(pB, *profiles3[b1], *profiles3[b2], branchlength[nodes[b1]],
                                     branchlength[nodes[b2]]);
                    double len = branchlength[nodes[i]];
                    if (len < options.MLMinBranchLength) {
                        len = options.MLMinBranchLength;
                    }
                    MLPairOptimize(pA, pB, /*IN/OUT*/&len);
                    branchlength[nodes[i]] = len;
                    if (options.verbose > 3) {
                        log << strformat("Optimize length for %" PRId64 " to %.3f", nodes[i], branchlength[nodes[i]])
                            << std::endl;
                    }
                }
            }
            if (node != root) {
                recomputeProfile(/*IN/OUT*/upProfiles, node, /*useML*/true);
                upProfiles[node].reset();
            }
        }
    }
}

AbsNeighbourJoining(void)::optimizeAllBranchLengths() {
    PhaseTimer timer(timing.ml_len);
    if (nSeqs < 2) {
        return;
    }
    if (nSeqs == 2) {
        int64_t parent = root;
        assert(child[parent].nChild == 2);
        int64_t nodes[2] = {child[parent].child[0], child[parent].child[1]};
        double length = 1.0;
        MLPairOptimize(profiles[nodes[0]], profiles[nodes[1]], /*IN/OUT*/&length);
        branchlength[nodes[0]] = length / 2.0;
        branchlength[nodes[1]] = length / 2.0;
        return;
    };

    int64_t iDone = 0;
    std::vector<ibool> traversal(maxnodes, false);
    std::vector<std::unique_ptr<Profile>> upProfiles(maxnodes);
    if (options.threadsLevel > 2) {
        // Length optimization changes the current node and its children. Leave
        // the cut root's length and profile visible to all other tasks unchanged.
        const auto cuts = treePartitioning(1);
#if USE_CUDA
        int64_t changes = 0;
        double maxDelta = 0;
        if (!cudaWaves(cuts, traversal, true, nullptr, iDone, changes, maxDelta)) {
            hostML();
#endif
            forEachSubtree(cuts, [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
                int64_t done = 0;
                for (int i = 0; i < child[node].nChild; ++i) {
                    traverseOptimizeAllBranchLengths(iDone, done, child[node].child[i], localUp, traversal);
                }
                #pragma omp critical
                { iDone += done; }
            });
#if USE_CUDA
        }
    } else {
        hostML();
#endif
    }

    int64_t iDoneT = 0;
    traverseOptimizeAllBranchLengths(iDone, iDoneT, root, upProfiles.data(), traversal);
#if USE_CUDA
    publishCollar();
#endif
}

AbsNeighbourJoining(inline double)::traverseTreeLogLk(int64_t node, double *site_likelihood) {
    int64_t *children = child[node].child;
    double loglkchild = pairLogLk(profiles[children[0]], profiles[children[1]],
                                  branchlength[children[0]] + branchlength[children[1]], site_likelihood);
    if (options.verbose > 2) {
        log << strformat("At %" PRId64 ": LogLk(%" PRId64 ":%.4f,%" PRId64 ":%.4f) = %.3f",
                         node,
                         children[0], branchlength[children[0]],
                         children[1], branchlength[children[1]],
                         loglkchild) << std::endl;
    }
    return loglkchild;
}

AbsNeighbourJoining(double)::treeLogLk(double site_loglk[]) {
#if USE_CUDA
    if (deviceML && !site_loglk && rates.rates.size() <= CudaQuartets::maxRateCategories) {
        const std::vector<double> cat(rates.rates.begin(), rates.rates.end());
        return likelihood->logLikelihood(cudaBranches(), cat.data(), cat.size(), rates.ratecat.data());
    }
    hostML();
#endif
    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    return treeLogLk(site_loglk, work);
}

AbsNeighbourJoining(double)::treeLogLk(double site_loglk[], TreeLikelihoodWork &work) {
    if (nSeqs < 2) {
        return 0.0;
    }
    // The profiles are read-only here. Evaluate independent pairs in parallel,
    // then fold them in postorder. Each column keeps its own running product
    // across batches, so even the underflow rescaling points are unchanged.
    const auto &nodes = work.nodes;
    const int64_t count = (int64_t) nodes.size();
    const bool parallel = !omp_in_parallel() && options.threadsLevel > 2 && options.verbose <= 1;
    auto &contributions = work.contributions;
    contributions.resize(count);
    // Bound scratch storage independently of the number of nodes in the tree.
    // Give wide alignments a full team of independent rows when possible.
    // A single row already exceeds the usual scratch budget on long inputs.
    const int64_t team = parallel ? omp_get_max_threads() : 1;
    const int64_t width = site_loglk ? std::min<int64_t>(team, (int64_t(1) << 25) / nPos) : 0;
    const int64_t batch = site_loglk ? std::min<int64_t>(count,
            std::max<int64_t>({1, width, (1 << 20) / nPos})) : count;
    auto &rows = work.rows;
    auto &product = work.product;
    if (site_loglk) {
        rows.resize(batch * nPos);
        product.assign(nPos, 1.0);
        std::fill_n(site_loglk, nPos, 0.0);
    }

    #pragma omp parallel if(parallel)
    {
        for (int64_t first = 0; first < count; first += batch) {
            const int64_t size = std::min(batch, count - first);
            #pragma omp for schedule(static)
            for (int64_t j = 0; j < size; ++j) {
                double *sites = site_loglk ? rows.data() + j * nPos : nullptr;
                if (sites) {
                    std::fill_n(sites, nPos, 1.0);
                }
                contributions[first + j] = traverseTreeLogLk(nodes[first + j], sites);
            }
            if (site_loglk) {
                // Work on contiguous strips to reuse each row's cache lines.
                #pragma omp for schedule(static)
                for (int64_t begin = 0; begin < nPos; begin += 8) {
                    const int64_t end = std::min(begin + 8, nPos);
#ifdef __AVX512F__
                    if (op_t::ALIGNMENT == 64 && end - begin == 8) {
                        // One independent column per lane, in postorder.
                        auto x = _mm512_loadu_pd(product.data() + begin);
                        auto logx = _mm512_loadu_pd(site_loglk + begin);
                        const auto low = _mm512_set1_pd(Constants::LkUnderflow);
                        const auto scale = _mm512_set1_pd(Constants::LkUnderflowInv);
                        const auto adjust = _mm512_set1_pd(Constants::LogLkUnderflow);
                        for (int64_t j = 0; j < size; ++j) {
                            x = _mm512_mul_pd(x, _mm512_loadu_pd(rows.data() + j * nPos + begin));
                            while (const auto mask = _mm512_cmp_pd_mask(x, low, _CMP_LT_OQ)) {
                                x = _mm512_mask_mul_pd(x, mask, x, scale);
                                logx = _mm512_mask_sub_pd(logx, mask, logx, adjust);
                            }
                        }
                        _mm512_storeu_pd(product.data() + begin, x);
                        _mm512_storeu_pd(site_loglk + begin, logx);
                        continue;
                    }
#endif
#ifdef __AVX2__
                    if (op_t::ALIGNMENT == 32 && end - begin == 8) {
                        const __m256d low = _mm256_set1_pd(Constants::LkUnderflow);
                        const __m256d scale = _mm256_set1_pd(Constants::LkUnderflowInv);
                        const __m256d adjust = _mm256_set1_pd(Constants::LogLkUnderflow);
                        for (int64_t sub = begin; sub < end; sub += 4) {
                            __m256d x = _mm256_loadu_pd(product.data() + sub);
                            __m256d logx = _mm256_loadu_pd(site_loglk + sub);
                            for (int64_t j = 0; j < size; ++j) {
                                x = _mm256_mul_pd(x, _mm256_loadu_pd(rows.data() + j * nPos + sub));
                                for (;;) {
                                    const __m256d cmp = _mm256_cmp_pd(x, low, _CMP_LT_OQ);
                                    if (!_mm256_movemask_pd(cmp)) break;
                                    x = _mm256_blendv_pd(x, _mm256_mul_pd(x, scale), cmp);
                                    logx = _mm256_blendv_pd(logx, _mm256_sub_pd(logx, adjust), cmp);
                                }
                            }
                            _mm256_storeu_pd(product.data() + sub, x);
                            _mm256_storeu_pd(site_loglk + sub, logx);
                        }
                        continue;
                    }
#endif
                    for (int64_t j = 0; j < size; ++j) {
                        const double *row = rows.data() + j * nPos;
                        for (int64_t i = begin; i < end; ++i) {
                            product[i] *= row[i];
                            while (product[i] < Constants::LkUnderflow) {
                                product[i] *= Constants::LkUnderflowInv;
                                site_loglk[i] -= Constants::LogLkUnderflow;
                            }
                        }
                    }
                }
            }
        }
    }

    double loglk = 0.0;
    for (double value : contributions) {
        loglk += value;
    }
    if (child[root].nChild == 3) {
        int64_t *children = child[root].child;
        Profile &AB = mlScratch().ab;
        posteriorProfile(AB, profiles[children[0]], profiles[children[1]],
                         branchlength[children[0]], branchlength[children[1]]);
        const double up = pairLogLk(AB, profiles[children[2]], branchlength[children[2]],
                                    site_loglk ? product.data() : nullptr);
        loglk += up;
        if (options.verbose > 2) {
            log << strformat("At root %" PRId64 ": LogLk((%" PRId64 "/%" PRId64 "),%" PRId64 ":%.3f) = %.3f",
                             root, children[0], children[1], children[2], branchlength[children[2]], up) << std::endl;
        }
    }
    if (site_loglk) {
        if (parallel && nPos >= 4096) {
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num(), tm = omp_get_num_threads();
                const int64_t b = nPos * tid / tm, e = nPos * (tid + 1) / tm;
                if (op_t::ALIGNMENT >= 32) {
                    deterministic_log_batch(product.data() + b, product.data() + b, e - b);
                    for (int64_t i = b; i < e; ++i) site_loglk[i] += product[i];
                } else {
                    for (int64_t i = b; i < e; ++i) site_loglk[i] += deterministic_log(product[i]);
                }
            }
        } else if (op_t::ALIGNMENT >= 32) {
            deterministic_log_batch(product.data(), product.data(), nPos);
            for (int64_t i = 0; i < nPos; ++i) site_loglk[i] += product[i];
        } else {
            for (int64_t i = 0; i < nPos; ++i) {
                site_loglk[i] += deterministic_log(product[i]);
            }
        }
    }

    /* For Jukes-Cantor, with a tree of size 4, if the children of the root are
       (A,B), C, and D, then
       P(ABCD) = P(A) P(B|A) P(C|AB) P(D|ABC)

       Above we compute P(B|A) P(C|AB) P(D|ABC) -- note P(B|A) is at the child of root
       and P(C|AB) P(D|ABC) is at root.

       Similarly if the children of the root are C, D, and (A,B), then
       P(ABCD) = P(C|D) P(A|B) P(AB|CD) P(D), and above we compute that except for P(D)

       So we need to multiply by P(A) = 0.25, so we pay log(4) at each position
       (if ungapped). Each gapped position in any sequence reduces the payment by log(4)

       For JTT or GTR, we are computing P(A & B) and the posterior profiles are scaled to take
       the prior into account, so we do not need any correction.
       codeFreq[NOCODE] is scaled x higher so that P(-) = 1 not P(-)=1/nCodes, so gaps
       do not need to be corrected either.
     */

    if (options.nCodes == 4 && !transmat) {
        int64_t nGaps = 0;
        double logNCodes = deterministic_log((double) options.nCodes);
        for (int64_t i = 0; i < nPos; i++) {
            int nGapsThisPos = 0;
            for (int64_t node = 0; node < (int64_t) nSeqs; node++) {
                auto &codes = profiles[node].codes;
                if (codes[i] == NOCODE) {
                    nGapsThisPos++;
                }
            }
            nGaps += nGapsThisPos;
            if (site_loglk != nullptr) {
                site_loglk[i] += nGapsThisPos * logNCodes;
                if (options.nCodes == 4 && !transmat) {
                    site_loglk[i] -= logNCodes;
                }
            }
        }
        loglk -= nPos * logNCodes;
        loglk += nGaps * logNCodes;    /* do not pay for gaps -- only Jukes-Cantor */
    }
    return loglk;
}

AbsNeighbourJoining(double)::gammaLogLk(Siteratelk &s, double gamma_loglk_sites[]) {
    const int64_t nRates = (int64_t) rates.rates.size();
    std::vector<double> dRate(options.nRateCats);
    for (int64_t iRate = 0; iRate < (int64_t) dRate.size(); iRate++) {
        /* The probability density for each rate is approximated by the total
           density between the midpoints */
        double pMin = iRate == 0 ? 0.0 : pGamma(s.mult * (s.rates[iRate - 1] + s.rates[iRate]) / 2.0, s.alpha);
        double pMax = iRate == (nRates - 1) ? 1.0 :
                      pGamma(s.mult * (s.rates[iRate] + s.rates[iRate + 1]) / 2.0, s.alpha);
        dRate[iRate] = pMax - pMin;
    }

    if (s.exp_rel != nullptr && s.unique_out != nullptr && s.n_unique > 0) {
        const int64_t nUnique = s.n_unique;
        const double *dRatePtr = dRate.data();
        auto evalRange = [&](int64_t begin, int64_t end) {
            for (int64_t u = begin; u < end; ++u) {
                const double *row = s.exp_rel + u * nRates;
                double rellk = 0.0;
                for (int64_t r = 0; r < nRates; ++r) {
                    rellk += row[r] * dRatePtr[r];
                }
                s.unique_out[u] = rellk;
            }
            if (op_t::ALIGNMENT >= 32) {
                deterministic_log_batch(s.unique_out + begin, s.unique_out + begin, end - begin);
            } else {
                for (int64_t u = begin; u < end; ++u) {
                    s.unique_out[u] = deterministic_log(s.unique_out[u]);
                }
            }
            for (int64_t u = begin; u < end; ++u) {
                s.unique_out[u] += s.max_loglk[u];
            }
        };
        if (options.threads > 1 && nUnique * nRates >= 16384 && !omp_in_parallel()) {
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num(), tm = omp_get_num_threads();
                evalRange(nUnique * tid / tm, nUnique * (tid + 1) / tm);
            }
        } else {
            evalRange(0, nUnique);
        }
        const bool compact = (nUnique != nPos && columns && columns->repeated());
        double loglk = 0.0;
        if (compact) {
            const int *colId = columns->id.data();
            for (int64_t iPos = 0; iPos < nPos; ++iPos) {
                const double v = s.unique_out[colId[iPos]];
                loglk += v;
                if (gamma_loglk_sites != nullptr) gamma_loglk_sites[iPos] = v;
            }
        } else {
            for (int64_t iPos = 0; iPos < nPos; ++iPos) {
                const double v = s.unique_out[iPos];
                loglk += v;
                if (gamma_loglk_sites != nullptr) gamma_loglk_sites[iPos] = v;
            }
        }
        return loglk;
    }

    double loglk = 0.0;
    for (int64_t iPos = 0; iPos < nPos; iPos++) {
        /* Prevent underflow on large trees by comparing to maximum loglk */
        double maxloglk = -1e20;
        for (int64_t iRate = 0; iRate < nRates; iRate++) {
            double site_loglk = s.site_loglk[nPos * iRate + iPos];
            if (site_loglk > maxloglk)
                maxloglk = site_loglk;
        }
        double rellk = 0; /* likelihood scaled by exp(maxloglk) */
        for (int64_t iRate = 0; iRate < nRates; iRate++) {
            double lk = deterministic_exp(s.site_loglk[nPos * iRate + iPos] - maxloglk);
            rellk += lk * dRate[iRate];
        }
        double loglk_site = maxloglk + deterministic_log(rellk);
        loglk += loglk_site;
        if (gamma_loglk_sites != nullptr) {
            gamma_loglk_sites[iPos] = loglk_site;
        }
    }
    return loglk;
}

AbsNeighbourJoining(double)::
rescaleGammaLogLk(std::vector<numeric_t, typename op_t::Allocator> &rates, std::vector<double> &site_loglk) {
    PhaseTimer timer(timing.gamma);
    Siteratelk s = { /*mult*/1.0, /*alpha*/1.0, rates.data(), site_loglk.data(), nullptr, nullptr, nullptr, 0};
    const int64_t nRates = (int64_t) this->rates.rates.size();
    const bool compact = (columns && columns->repeated());
    const int64_t nUnique = compact ? (int64_t) columns->first.size() : nPos;
    std::vector<double> maxLogLk, expRel, uniqueOut;
    if (nPos > 0 && nRates > 0) {
        maxLogLk.resize(nUnique);
        expRel.resize(nUnique * nRates);
        uniqueOut.resize(nUnique);
        const int *firstPos = compact ? columns->first.data() : nullptr;
        const double *src = site_loglk.data();
        #pragma omp parallel for schedule(static) if(options.threads > 1 && nUnique * nRates >= 8192 && !omp_in_parallel())
        for (int64_t u = 0; u < nUnique; ++u) {
            const int64_t iPos = compact ? firstPos[u] : u;
            double mx = -1e20;
            for (int64_t r = 0; r < nRates; ++r) {
                const double val = src[nPos * r + iPos];
                if (val > mx) mx = val;
            }
            maxLogLk[u] = mx;
            double *dst = expRel.data() + u * nRates;
            for (int64_t r = 0; r < nRates; ++r) {
                dst[r] = deterministic_exp(src[nPos * r + iPos] - mx);
            }
        }
        s.max_loglk = maxLogLk.data();
        s.exp_rel = expRel.data();
        s.unique_out = uniqueOut.data();
        s.n_unique = nUnique;
    }
    double fx, f2x;
    int i;
    fx = -gammaLogLk(s, nullptr);
    if (options.verbose > 2) {
        log << strformat("Optimizing alpha, starting at loglk %.3f", -fx) << std::endl;
    }
    for (i = 0; i < 10; i++) {
        progressReport.print("Optimizing alpha round %" PRId64, i + 1);
        double start = fx;
        s.alpha = onedimenmin(
                0.01, s.alpha, 10.0,
                [this](double alpha, Siteratelk &s) {/* OptAlpha */
                    s.alpha = alpha;
                    return (-gammaLogLk(s, nullptr));
                },
                s, 0.001, 0.001, fx, f2x);
        if (options.verbose > 2) {
            log << strformat("Optimize alpha round %d to %.3f lk %.3f", i + 1, s.alpha, -fx) << std::endl;
        }
        s.mult = onedimenmin(
                0.01, s.mult, 10.0,
                [this](double mult, Siteratelk &s) {/* OptMult */
                    s.mult = mult;
                    return (-gammaLogLk(s, nullptr));
                },
                s, 0.001, 0.001, fx, f2x);
        if (options.verbose > 2) {
            log << strformat("Optimize mult round %d to %.3f lk %.3f", i + 1, s.mult, -fx) << std::endl;
        }
        if (fx > start - 0.001) {
            if (options.verbose > 2) {
                log << "Optimizing alpha & mult converged" << std::endl;
            }
            break;
        }
    }

    std::vector<double> gamma_loglk_sites(nPos);
    double _gammaLogLk = gammaLogLk(s, /*OUT*/gamma_loglk_sites.data());
    if (options.verbose > 0) {
        log << strformat("Gamma(%d) LogLk = %.3f alpha = %.3f rescaling lengths by %.3f",
                         options.nRateCats, _gammaLogLk, s.alpha, 1 / s.mult) << std::endl;
    }
    if (!options.logFileName.empty()) {
        log << strformat("Gamma%dLogLk\t%.3f\tApproximate\tAlpha\t%.3f\tRescale\t%.3f",
                         options.nRateCats, _gammaLogLk, s.alpha, 1 / s.mult) << std::endl;
        log << strformat("Gamma%d\tSite\tLogLk", options.nRateCats);
        for (int64_t iRate = 0; iRate < options.nRateCats; iRate++) {
            log << strformat("\tr=%.3f", rates[iRate] / s.mult);
        }
        log << std::endl;

        for (int64_t iPos = 0; iPos < nPos; iPos++) {
            log << strformat("Gamma%d\t%" PRId64 "\t%.3f", options.nRateCats, iPos, gamma_loglk_sites[iPos]);
            for (int64_t iRate = 0; iRate < options.nRateCats; iRate++) {
                log << strformat("\t%.3f", site_loglk[nPos * iRate + iPos]);
            }
            log << std::endl;
        }
    }
    return (1.0 / s.mult);
}


AbsNeighbourJoining(double)::pGamma(double x, double alpha) {
    /* scale = 1/alpha */
    return incompleteGamma(x * alpha, alpha, lnGamma(alpha));
}

AbsNeighbourJoining(void)::MLSiteRates(std::vector<numeric_t, typename op_t::Allocator> &_rates) {
    _rates.resize(options.nRateCats);
    if (options.nRateCats == 1) {
        _rates[0] = 1.0;
        return;
    }
    /* Even spacing from 1/nRate to nRate */
    double logNCat = deterministic_log((double) options.nRateCats);
    double logMinRate = -logNCat;
    double logMaxRate = logNCat;
    double logd = (logMaxRate - logMinRate) / (double) (options.nRateCats - 1);

    for (int64_t i = 0; i < options.nRateCats; i++) {
        _rates[i] = deterministic_exp(logMinRate + logd * (double) i);
    }
}


AbsNeighbourJoining(void)::MLSiteLikelihoodsByRate(std::vector<numeric_t, typename op_t::Allocator> &_rates,
                                                   std::vector<double> &site_loglk) {
    PhaseTimer timer(timing.site_lk);
#if USE_CUDA
    if (cudaSweep(_rates, site_loglk)) return;
#endif
    site_loglk.resize(nPos * options.nRateCats);
    /* save the original rates */
    assert(!rates.rates.empty());

    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);

    if (transmat && options.nCodes == 20 && options.verbose <= 1 && !options.diskComputing && nSeqs >= 2) {
#if USE_CUDA
        deviceML = false;
#endif
        const bool compact = (columns && columns->repeated());
        const int64_t nUnique = compact ? (int64_t) columns->first.size() : nPos;
        const int *firstPos = compact ? columns->first.data() : nullptr;
        std::vector<double> compactOut(compact ? size_t(options.nRateCats) * nUnique : 0);
        double *destBase = compact ? compactOut.data() : site_loglk.data();
        const int64_t destStride = nUnique;

        struct NodeStep {
            int64_t node;
            int nChild;
            int64_t ch[3];
            int chSlot[3];
            int outSlot;
        };
        std::vector<int> nodeSlot(maxnodes, -1), freeSlots;
        std::vector<NodeStep> steps(work.nodes.size());
        int numTileSlots = 0;
        for (size_t idx = 0; idx < work.nodes.size(); ++idx) {
            const int64_t u = work.nodes[idx];
            NodeStep &st = steps[idx];
            st.node = u;
            st.nChild = child[u].nChild;
            for (int m = 0; m < st.nChild; ++m) {
                const int64_t c = child[u].child[m];
                st.ch[m] = c;
                st.chSlot[m] = c < nSeqs ? -1 : nodeSlot[c];
            }
            if (u != root || st.nChild == 3) {
                if (freeSlots.empty()) freeSlots.push_back(numTileSlots++);
                st.outSlot = freeSlots.back();
                freeSlots.pop_back();
                if (u != root) nodeSlot[u] = st.outSlot;
            } else {
                st.outSlot = -1;
            }
            for (int m = 0; m < st.nChild; ++m) {
                if (st.chSlot[m] >= 0) {
                    freeSlots.push_back(st.chSlot[m]);
                    nodeSlot[st.ch[m]] = -1;
                }
            }
            if (u == root && st.outSlot >= 0) {
                freeSlots.push_back(st.outSlot);
            }
        }

        const int tileWidth = numTileSlots > 512 ? 16 : 64;
        const int64_t nTiles = (nUnique + tileWidth - 1) / tileWidth;
        const int64_t nSteps = (int64_t) steps.size();
        const size_t vecsPerRate = size_t(maxnode) + size_t(nSteps) + 1;
        const size_t bytesPerRate = vecsPerRate * 20 * sizeof(numeric_t);
        const int64_t rateBatch = std::min<int64_t>(options.nRateCats,
            std::max<int64_t>(1, (size_t(64) << 20) / std::max<size_t>(1, bytesPerRate)));

        auto fillEigenOne = [&](double len, numeric_t rateVal, numeric_t *row) {
            double relLen = len * rateVal;
            if (relLen < options.MLMinRelBranchLength) relLen = options.MLMinRelBranchLength;
            if (options.fastexp == 0 && sizeof(numeric_t) == sizeof(double)) {
                if (op_t::ALIGNMENT >= 32) {
                    deterministic_exp20(relLen, reinterpret_cast<const double *>(transmat.eigenval),
                                        reinterpret_cast<double *>(row));
                } else {
                    for (int j = 0; j < 20; ++j)
                        row[j] = deterministic_exp(relLen * transmat.eigenval[j]);
                }
            } else {
                operations.vector_multiply_by(transmat.eigenval, relLen, 20, row);
                operations.fastexp(row, 20, options.fastexp);
            }
        };

        std::vector<numeric_t, typename op_t::Allocator> eigenArena(size_t(rateBatch) * vecsPerRate * 20);
        std::atomic<bool> sweepOk(true);

        for (int64_t rFirst = 0; rFirst < options.nRateCats && sweepOk.load(std::memory_order_relaxed); rFirst += rateBatch) {
            const int64_t rCount = std::min<int64_t>(rateBatch, options.nRateCats - rFirst);
            #pragma omp parallel for schedule(static) if(options.threads > 1 && rCount * vecsPerRate >= 256)
            for (int64_t rb = 0; rb < rCount; ++rb) {
                const numeric_t rateVal = _rates[rFirst + rb];
                numeric_t *base = eigenArena.data() + size_t(rb) * vecsPerRate * 20;
                for (int64_t v = 0; v < maxnode; ++v) {
                    double cl = branchlength[v];
                    if (cl < options.MLMinBranchLength) cl = options.MLMinBranchLength;
                    fillEigenOne(cl, rateVal, base + size_t(v) * 20);
                }
                numeric_t *pairBase = base + size_t(maxnode) * 20;
                for (int64_t idx = 0; idx < nSteps; ++idx) {
                    const auto &st = steps[idx];
                    fillEigenOne(branchlength[st.ch[0]] + branchlength[st.ch[1]], rateVal,
                                 pairBase + size_t(idx) * 20);
                }
                if (child[root].nChild == 3) {
                    fillEigenOne(branchlength[child[root].child[2]], rateVal,
                                 pairBase + size_t(nSteps) * 20);
                }
            }

            const int64_t totalTasks = rCount * nTiles;
            #pragma omp parallel if(options.threads > 1 && totalTasks > 1 && nUnique * nSteps >= 512)
            {
                std::vector<numeric_t, typename op_t::Allocator> slotVecs(size_t(std::max(1, numTileSlots)) * tileWidth * 20);
                std::vector<uint8_t> slotNonGap(size_t(std::max(1, numTileSlots)) * tileWidth);
                alignas(64) numeric_t proj1[MAXCODES + 1][20], proj2[MAXCODES + 1][20];
                alignas(64) numeric_t scaled[20], left[20], right[20], fPost[20];
                alignas(64) double prod[64], accLogLk[64], logProd[64];
                int colPos[64];

                #pragma omp for schedule(dynamic, 1)
                for (int64_t task = 0; task < totalTasks; ++task) {
                    if (!sweepOk.load(std::memory_order_relaxed)) continue;
                    const int64_t rb = task / nTiles;
                    const int64_t tile = task % nTiles;
                    const int64_t uBegin = tile * tileWidth;
                    const int tileLen = (int) std::min<int64_t>(tileWidth, nUnique - uBegin);
                    for (int s = 0; s < tileLen; ++s) {
                        colPos[s] = compact ? firstPos[uBegin + s] : int(uBegin + s);
                        prod[s] = 1.0;
                        accLogLk[s] = 0.0;
                    }

                    const numeric_t *clampedBase = eigenArena.data() + size_t(rb) * vecsPerRate * 20;
                    const numeric_t *pairBase = clampedBase + size_t(maxnode) * 20;

                    auto evalPair = [&](int64_t c0, int s0, int64_t c1, int s1,
                                        const numeric_t *eigenPair, bool rescaleUnderflow) -> bool {
                        const char *codes0 = s0 < 0 ? profiles[c0].codes : nullptr;
                        const char *codes1 = s1 < 0 ? profiles[c1].codes : nullptr;
                        const numeric_t *vecs0 = s0 >= 0 ? slotVecs.data() + size_t(s0) * tileWidth * 20 : nullptr;
                        const numeric_t *vecs1 = s1 >= 0 ? slotVecs.data() + size_t(s1) * tileWidth * 20 : nullptr;
                        const uint8_t *ng0 = s0 >= 0 ? slotNonGap.data() + size_t(s0) * tileWidth : nullptr;
                        const uint8_t *ng1 = s1 >= 0 ? slotNonGap.data() + size_t(s1) * tileWidth : nullptr;

                        for (int s = 0; s < tileLen; ++s) {
                            const int pos = colPos[s];
                            const int code0 = s0 < 0 ? (int) codes0[pos] : NOCODE;
                            const int code1 = s1 < 0 ? (int) codes1[pos] : NOCODE;
                            const bool gap0 = s0 < 0 ? (code0 == NOCODE) : !ng0[s];
                            const bool gap1 = s1 < 0 ? (code1 == NOCODE) : !ng1[s];
                            if (gap0 && gap1) continue;
                            const numeric_t *fA = (!gap0 && s0 >= 0) ? (vecs0 + s * 20) : transmat.codeFreq[code0];
                            const numeric_t *fB = (!gap1 && s1 >= 0) ? (vecs1 + s * 20) : transmat.codeFreq[code1];
                            const numeric_t lkAB = operations.vector_multiply3_sum(
                                const_cast<numeric_t *>(eigenPair),
                                const_cast<numeric_t *>(fA),
                                const_cast<numeric_t *>(fB), 20);
                            if (!(lkAB > 0)) return false;
                            prod[s] *= lkAB;
                            if (rescaleUnderflow) {
                                while (prod[s] < Constants::LkUnderflow) {
                                    prod[s] *= Constants::LkUnderflowInv;
                                    accLogLk[s] -= Constants::LogLkUnderflow;
                                }
                            }
                        }
                        return true;
                    };

                    auto evalPosterior = [&](int64_t c0, int s0, int64_t c1, int s1, int outS) {
                        const char *codes0 = s0 < 0 ? profiles[c0].codes : nullptr;
                        const char *codes1 = s1 < 0 ? profiles[c1].codes : nullptr;
                        const numeric_t *vecs0 = s0 >= 0 ? slotVecs.data() + size_t(s0) * tileWidth * 20 : nullptr;
                        const numeric_t *vecs1 = s1 >= 0 ? slotVecs.data() + size_t(s1) * tileWidth * 20 : nullptr;
                        const uint8_t *ng0 = s0 >= 0 ? slotNonGap.data() + size_t(s0) * tileWidth : nullptr;
                        const uint8_t *ng1 = s1 >= 0 ? slotNonGap.data() + size_t(s1) * tileWidth : nullptr;
                        numeric_t *outVecs = slotVecs.data() + size_t(outS) * tileWidth * 20;
                        uint8_t *outNg = slotNonGap.data() + size_t(outS) * tileWidth;
                        const numeric_t *e0 = clampedBase + size_t(c0) * 20;
                        const numeric_t *e1 = clampedBase + size_t(c1) * 20;
                        uint32_t mask1 = 0, mask2 = 0;

                        for (int s = 0; s < tileLen; ++s) {
                            const int pos = colPos[s];
                            const int code0 = s0 < 0 ? (int) codes0[pos] : NOCODE;
                            const int code1 = s1 < 0 ? (int) codes1[pos] : NOCODE;
                            const bool gap0 = s0 < 0 ? (code0 == NOCODE) : !ng0[s];
                            const bool gap1 = s1 < 0 ? (code1 == NOCODE) : !ng1[s];
                            if (gap0 && gap1) {
                                outNg[s] = 0;
                                continue;
                            }
                            outNg[s] = 1;
                            const numeric_t *a;
                            if (!gap0 && s0 >= 0) {
                                operations.vector_multiply(const_cast<numeric_t *>(vecs0 + s * 20),
                                                           const_cast<numeric_t *>(e0), 20, scaled);
                                transmat.rotate20(scaled, transmat.codeFreqT, left);
                                a = left;
                            } else {
                                const int key = code0 == NOCODE ? MAXCODES : code0;
                                if (!(mask1 & (1u << key))) {
                                    mask1 |= (1u << key);
                                    operations.vector_multiply(transmat.codeFreq[code0],
                                                               const_cast<numeric_t *>(e0), 20, scaled);
                                    transmat.rotate20(scaled, transmat.codeFreqT, proj1[key]);
                                }
                                a = proj1[key];
                            }
                            const numeric_t *b;
                            if (!gap1 && s1 >= 0) {
                                operations.vector_multiply(const_cast<numeric_t *>(vecs1 + s * 20),
                                                           const_cast<numeric_t *>(e1), 20, scaled);
                                transmat.rotate20(scaled, transmat.codeFreqT, right);
                                b = right;
                            } else {
                                const int key = code1 == NOCODE ? MAXCODES : code1;
                                if (!(mask2 & (1u << key))) {
                                    mask2 |= (1u << key);
                                    operations.vector_multiply(transmat.codeFreq[code1],
                                                               const_cast<numeric_t *>(e1), 20, scaled);
                                    transmat.rotate20(scaled, transmat.codeFreqT, proj2[key]);
                                }
                                b = proj2[key];
                            }

                            #pragma omp simd
                            for (int j = 0; j < 20; ++j) {
                                numeric_t value = (a[j] * b[j]) * transmat.statinv[j];
                                fPost[j] = value >= 0 ? value : 0;
                            }
                            double fPostTot = operations.vector_sum(fPost, 20);
                            double fPostInv = 1.0 / fPostTot;
                            operations.vector_multiply_by(fPost, fPostInv, 20, fPost);
                            int64_t ch = -1;
                            if (!options.exactML) {
                                for (int j = 0; j < 20; j++) {
                                    if (fPost[j] >= Constants::approxMLminf) {
                                        ch = j;
                                        break;
                                    }
                                }
                            }
                            double w = 0;
                            if (ch >= 0) {
                                w = (fPost[ch] - transmat.nearP[ch][ch]) / (1.0 - transmat.nearP[ch][ch]);
                                for (int j = 0; j < 20; j++) {
                                    if (j != ch) {
                                        double fRough = (1.0 - w) * transmat.nearP[ch][j];
                                        if (fRough < fPost[j] * Constants::approxMLminratio) {
                                            ch = -1;
                                            break;
                                        }
                                    }
                                }
                            }
                            numeric_t *fOut = outVecs + s * 20;
                            if (ch >= 0) {
                                double wInvStat = w * transmat.statinv[ch];
                                for (int j = 0; j < 20; j++) {
                                    fOut[j] = wInvStat * transmat.codeFreq[ch][j] + (1.0 - w) * transmat.nearFreq[ch][j];
                                }
                            } else {
                                transmat.rotate20(fPost, transmat.eigeninvT, fOut);
                            }
                        }
                    };

                    bool tileOk = true;
                    for (int64_t idx = 0; idx < nSteps; ++idx) {
                        const auto &st = steps[idx];
                        if (!evalPair(st.ch[0], st.chSlot[0], st.ch[1], st.chSlot[1],
                                      pairBase + size_t(idx) * 20, true)) {
                            tileOk = false;
                            break;
                        }
                        if (st.node != root) {
                            evalPosterior(st.ch[0], st.chSlot[0], st.ch[1], st.chSlot[1], st.outSlot);
                        } else if (st.nChild == 3) {
                            evalPosterior(st.ch[0], st.chSlot[0], st.ch[1], st.chSlot[1], st.outSlot);
                            if (!evalPair(st.node, st.outSlot, st.ch[2], st.chSlot[2],
                                          pairBase + size_t(nSteps) * 20, false)) {
                                tileOk = false;
                                break;
                            }
                        }
                    }
                    if (!tileOk) {
                        sweepOk.store(false, std::memory_order_relaxed);
                        continue;
                    }

                    if (op_t::ALIGNMENT >= 32) {
                        deterministic_log_batch(prod, logProd, tileLen);
                    } else {
                        for (int s = 0; s < tileLen; ++s) logProd[s] = deterministic_log(prod[s]);
                    }
                    double *dst = destBase + size_t(rFirst + rb) * destStride + uBegin;
                    for (int s = 0; s < tileLen; ++s) {
                        dst[s] = accLogLk[s] + logProd[s];
                    }
                }
            }
            progressReport.print("Site likelihoods with rate category %" PRId64 " of %d",
                                 rFirst + rCount, options.nRateCats);
        }

        if (sweepOk.load(std::memory_order_relaxed)) {
            if (compact) {
                const int *colId = columns->id.data();
                #pragma omp parallel for schedule(static) if(options.threads > 1 && options.nRateCats * nPos >= 16384)
                for (int c = 0; c < options.nRateCats; ++c) {
                    const double *src = compactOut.data() + size_t(c) * nUnique;
                    double *dst = site_loglk.data() + size_t(c) * nPos;
                    for (int64_t p = 0; p < nPos; ++p) dst[p] = src[colId[p]];
                }
            }
            return;
        }
    }

    // During a rate sweep every site has the same rate. Use one table for all
    // positions, then restore the full model and its per-site assignments.
    Rates oldRates = std::move(rates);
    rates.reset(1, nPos);

    for (int64_t iRate = 0; iRate < options.nRateCats; iRate++) {
        rates.rates[0] = _rates[iRate];
        recomputeMLProfiles(work);
        double loglk = treeLogLk(&site_loglk[nPos * iRate], work);
        progressReport.print("Site likelihoods with rate category %" PRId64 " of %d", iRate + 1, options.nRateCats);
        if (options.verbose > 2) {
            log << strformat("Rate %.3f Loglk %.3f SiteLogLk", _rates[iRate], loglk);
            for (int64_t iPos = 0; iPos < nPos; iPos++) {
                log << strformat("\t%.3f", site_loglk[nPos * iRate + iPos]);
            }
            log << std::endl;
        }
    }

    // CAT assignment replaces these profiles. The Gamma output pass is terminal.
    rates = std::move(oldRates);
}

AbsNeighbourJoining(double)::MLQuartetLogLk(Profile &pA, Profile &pB, Profile &pC, Profile &pD, double branchLengths[5],
                                            double siteLikelihoods[]) {
    auto &work = mlScratch();
    Profile &pAB = work.ab;
    Profile &pCD = work.cd;

    posteriorProfile(pAB, pA, pB, branchLengths[0], branchLengths[1]);
    posteriorProfile(pCD, pC, pD, branchLengths[2], branchLengths[3]);
    if (siteLikelihoods != nullptr) {
        for (int64_t i = 0; i < nPos; i++) {
            siteLikelihoods[i] = 1.0;
        }
    }
    /* Roughly, P(A,B,C,D) = P(A) P(B|A) P(D|C) P(AB | CD) */
    return pairLogLk(pA, pB, branchLengths[0] + branchLengths[1], siteLikelihoods)
           + pairLogLk(pC, pD, branchLengths[2] + branchLengths[3], siteLikelihoods)
           + pairLogLk(pAB, pCD, branchLengths[4], siteLikelihoods);

}

AbsNeighbourJoining(void)::setMLRates() {
    for (auto &worker : mlWorkers) {
        if (worker) {
            std::fill_n(worker->length, MLScratch::slots, -1.0);
        }
    }
    assert(options.nRateCats > 0);
    rates.reset(1, nPos);

    if (options.nRateCats == 1) {
        recomputeMLProfiles();
        return;
    }
    std::vector<numeric_t, typename op_t::Allocator> _rates;
    std::vector<double> site_loglk;

    MLSiteRates(_rates);
    MLSiteLikelihoodsByRate(_rates, site_loglk);

    /* Select best rate for each site, correcting for the prior
       For a prior, use a gamma distribution with shape parameter 3, scale 1/3, so
       Prior(rate) ~ rate**2 * exp(-3*rate)
       log Prior(rate) = C + 2 * log(rate) - 3 * rate
    */
    double sumRates = 0;
    for (int64_t iPos = 0; iPos < nPos; iPos++) {
        int64_t iBest = -1;
        double dBest = -1e20;
        for (int64_t iRate = 0; iRate < options.nRateCats; iRate++) {
            double site_loglk_with_prior = site_loglk[nPos * iRate + iPos]
                                           + 2.0 * deterministic_log(_rates[iRate]) - 3.0 * _rates[iRate];
            if (site_loglk_with_prior > dBest) {
                iBest = iRate;
                dBest = site_loglk_with_prior;
            }
        }
        if (options.verbose > 2) {
            log << strformat("Selected rate category %" PRId64 " rate %.3f for position %" PRId64,
                             iBest, _rates[iBest], iPos + 1) << std::endl;
        }
        rates.ratecat[iPos] = iBest;
        sumRates += _rates[iBest];
    }

    /* Force the rates to average to 1 */
    double avgRate = sumRates / nPos;
    for (int64_t iRate = 0; iRate < options.nRateCats; iRate++) {
        _rates[iRate] /= avgRate;
    }

    /* Save the rates */
    rates.rates = std::move(_rates);
    std::vector<ibool> used(options.nRateCats, false);
    for (int64_t category : rates.ratecat) {
        used[category] = true;
    }
    rates.active.clear();
    for (int64_t iRate = 0; iRate < options.nRateCats; ++iRate) {
        if (used[iRate]) {
            rates.active.push_back(iRate);
        }
    }

    /* Update profiles based on rates */
    recomputeMLProfiles();

    if (options.verbose) {
        log << strformat("Switched to using %d rate categories (CAT approximation)", options.nRateCats) << std::endl;
        log << strformat("Rate categories were divided by %.3f so that average rate = 1.0", avgRate) << std::endl;
        log << strformat("CAT-based log-likelihoods may not be comparable across runs") << std::endl;
        if (!options.gammaLogLk) {
            log << strformat("Use -gamma for approximate but comparable Gamma(20) log-likelihoods") << std::endl;
        }
    }
}

AbsNeighbourJoining(void)::readTreeError(const std::string &err, const std::string &token) {
    throw std::invalid_argument(strformat("Tree parse error: unexpected token '%s' -- %s",
                                          token.empty() ? "(End of file)" : token.c_str(),
                                          err.c_str()
    ));
}

AbsNeighbourJoining(void)::logMLRates() {
    if (!options.logFileName.empty()) {
        log << "NCategories" << rates.rates.size() << std::endl;
        log << "Rates";

        assert(!rates.rates.empty());
        for (int64_t iRate = 0; iRate < (int64_t) rates.rates.size(); iRate++) {
            log << strformat(" %f", rates.rates[iRate]);
        }
        log << std::endl;
        log << "SiteCategories";
        for (int64_t iPos = 0; iPos < nPos; iPos++) {
            int64_t iRate = rates.ratecat[iPos];
            log << " " << iRate + 1;
        }
        log << std::endl;
    }
}

AbsNeighbourJoining(void)::logTree(const std::string &format, int64_t i, std::vector<std::string> &names,
                                   Uniquify &unique) {
    if (!options.logFileName.empty()) {
        log << strformat(format, i) << "\t";
        printNJ(log, names, unique,/*support*/false);
    }
}


AbsNeighbourJoining(void)::printVisualTree(int node, bool isFirst, const std::string &prefix) {
    log << prefix << (isFirst ? "├──" : "└──") << node << std::endl;

    if (child[node].nChild > 0) {
        printVisualTree(child[node].child[0], child[node].nChild > 1, prefix + (isFirst ? "│  " : "   "));
        if (child[node].nChild > 1) {
            printVisualTree(child[node].child[1], child[node].nChild > 2, prefix + (isFirst ? "│  " : "   "));
            if (child[node].nChild > 2) {
                printVisualTree(child[node].child[2], false, prefix + (isFirst ? "│  " : "   "));
            }
        }
    }

}

AbsNeighbourJoining(std::vector<int64_t>)::treePartitioning(int penalty) {
    // Count nodes at least 'penalty' edges below each prospective cut.
    // Credit each node to its ancestor at that distance, then sum in postorder.
    std::vector<int64_t> weights(maxnode, 0);
    std::vector<int64_t> path{root};
    std::vector<int> nextChild(maxnode, 0);
    while (!path.empty()) {
        int64_t node = path.back();
        if (nextChild[node] < child[node].nChild) {
            path.push_back(child[node].child[nextChild[node]++]);
        } else {
            if (path.size() > (size_t) penalty) {
                ++weights[path[path.size() - 1 - penalty]];
            }
            path.pop_back();
            if (!path.empty()) {
                weights[path.back()] += weights[node];
            }
        }
    }

    // The cut controls which profiles a move can see, so it is part of the
    // numerical algorithm. Scale with tree size, never the worker count.
    const int planningWidth = (int) std::min<int64_t>(256, std::max<int64_t>(64, maxnode / 512));
    std::vector<int64_t> frontier, best;
    auto heavier = [&](int64_t a, int64_t b) {
        return weights[a] != weights[b] ? weights[a] > weights[b] : a < b;
    };
    auto split = [&](int64_t node) {
        for (int i = 0; i < child[node].nChild; ++i) {
            int64_t branch = child[node].child[i];
            if (weights[branch] > 0) {
                frontier.insert(std::lower_bound(frontier.begin(), frontier.end(), branch, heavier), branch);
            }
        }
    };
    auto cost = [&](const std::vector<int64_t> &cuts, int width) {
        std::vector<int64_t> work(width, 0);
        int64_t serial = maxnode;
        for (int64_t node : cuts) {
            *std::min_element(work.begin(), work.end()) += weights[node];
            serial -= weights[node];
        }
        return serial + *std::max_element(work.begin(), work.end());
    };

    // Refine the largest remaining branch first. Bound the additional search
    // by the tendency window, including for highly unbalanced trees.
    split(root);
    int64_t bestCost = maxnode;
    const int64_t budget = (int64_t) planningWidth + options.particioningTendencyWindow;
    for (int64_t step = 0; !frontier.empty() && step < budget; ++step) {
        int64_t candidate = cost(frontier, planningWidth);
        if (candidate < bestCost) {
            bestCost = candidate;
            best = frontier;
        }
        int64_t first = frontier.front();
        frontier.erase(frontier.begin());
        split(first);
    }
    if (options.verbose > 0) {
        if (options.threadsVerbose) {
            log << "The tree has " << maxnode << " nodes and " << best.size() << " independent subtrees";
            for (int64_t node : best) {
                log << " " << node << "(" << weights[node] << ")";
            }
            log << std::endl;
        }
        double speedup = (double) maxnode / cost(best, options.threads);
        progressReport.print("Tree partitioned theoretical speedup %.2f of %d", speedup, options.threads);
    }
    return best;
}

AbsNeighbourJoining(std::list<std::vector<int64_t>>)::parallelTraverse() {
    std::list<std::vector<int64_t>> stack;
    stack.push_back({root});
    while (!stack.front().empty()) {
        auto &parents = stack.front();
        stack.emplace_front();
        for (int64_t node: parents) {
            for (int i = 0; i < child[node].nChild; i++) {
                stack.front().push_back(child[node].child[i]);
            }
        }
    }
    return stack;
}

AbsNeighbourJoining(void)::forEachSubtree(
        const std::vector<int64_t> &subtrees,
        const std::function<void(int64_t, std::unique_ptr<Profile> *)> &visit) {
    // Each cut owns its descendants. Mutating passes leave the cut root
    // unchanged, so the path above it reads only frozen profiles and edges.
    // A cache entry shared between tasks could otherwise depend on which
    // task finished first. The serial collar starts with its own empty cache.
    #pragma omp parallel if(options.verbose <= 1 && subtrees.size() > 1 && !parallelSites())
    {
        std::vector<std::unique_ptr<Profile>> localUp(maxnodes);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t s = 0; s < (int64_t) subtrees.size(); ++s) {
            int64_t node = subtrees[s];
            visit(node, localUp.data());
            for (int64_t ancestor = node; ancestor >= 0; ancestor = parent[ancestor]) {
                localUp[ancestor].reset();
            }
        }
    }
}

#ifdef __GNUC__ //disable multiple false warning in gcc 8+
    #pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

AbsNeighbourJoining(void)::applyNNI(int64_t node, const int64_t ids[4], NNI choice, bool useML,
                                     numeric_t newlength[5], const double criteria[3], std::vector<NNIStats> &stats,
                                     int64_t &nNNIThisRound, double &dMaxDelta) {
    const int64_t nodeA = ids[0], nodeB = ids[1], nodeC = ids[2], nodeD = ids[3];
    const double supportThreshold = useML ? Constants::treeLogLkDelta : options.MEMinDelta;
    if (choice == ACvsBD) {
        /* swap B and C */
        replaceChild(node, nodeB, nodeC);
        replaceChild(parent[node], nodeC, nodeB);
    } else if (choice == ADvsBC) {
        /* swap A and C */
        replaceChild(node, nodeA, nodeC);
        replaceChild(parent[node], nodeC, nodeA);
    }

    if (useML) {
        /* update branch length for the internal branch, and of any
       branches that lead to leaves, b/c those will not are not
       the internal branch for NNI and would not otherwise be set.
        */
        if (choice == ADvsBC) {
            /* For ADvsBC, MLQuartetNNI swaps B with D, but we swap A with C */
            double length2[5] = {newlength[LEN_C], newlength[LEN_D],
                                 newlength[LEN_A], newlength[LEN_B],
                                 newlength[LEN_I]};

            for (int i = 0; i < 5; i++) {
                newlength[i] = length2[i];
            }
            /* and swap A and C */
            double tmp = newlength[LEN_A];
            newlength[LEN_A] = newlength[LEN_C];
            newlength[LEN_C] = tmp;
        } else if (choice == ACvsBD) {
            /* swap B and C */
            double tmp = newlength[LEN_B];
            newlength[LEN_B] = newlength[LEN_C];
            newlength[LEN_C] = tmp;
        }

        branchlength[node] = newlength[LEN_I];
        branchlength[nodeA] = newlength[LEN_A];
        branchlength[nodeB] = newlength[LEN_B];
        branchlength[nodeC] = newlength[LEN_C];
        branchlength[nodeD] = newlength[LEN_D];
    }

    if (options.verbose > 2 && (choice != ABvsCD || options.verbose > 2)) {
        log << strformat("NNI around %" PRId64 ": Swap A=%" PRId64 " B=%" PRId64 " C=%" PRId64
                         " D=out(C) -- choose %s %s %.4f",
                         node, nodeA, nodeB, nodeC,
                         choice == ACvsBD ? "AC|BD" : (choice == ABvsCD ? "AB|CD" : "AD|BC"),
                         useML ? "delta-loglk" : "-deltaLen",
                         criteria[choice] - criteria[ABvsCD]) << std::endl;
    }
    if (options.verbose >= 3 && options.slow && useML) {
        log << strformat("Old tree lk -- %.4f\n", treeLogLk(/*site_likelihoods*/nullptr)) << std::endl;
    }

    /* update stats, *dMaxDelta, etc. */
    if (choice == ABvsCD) {
        stats[node].age++;
    } else {
        if (useML) {
            debug().nML_NNI++;
        } else {
            debug().nNNI++;
        }
        nNNIThisRound++;
        stats[node].age = 0;
        stats[nodeA].age = 0;
        stats[nodeB].age = 0;
        stats[nodeC].age = 0;
        stats[nodeD].age = 0;
    }
    stats[node].delta = criteria[choice] - criteria[ABvsCD]; /* 0 if ABvsCD */
    if (stats[node].delta > dMaxDelta) {
        dMaxDelta = stats[node].delta;
    }

    /* support is improvement of score for self over better of alternatives */
    stats[node].support = 1e20;
    for (int i = 0; i < 3; i++) {
        if (choice != i && criteria[choice] - criteria[i] < stats[node].support) {
            stats[node].support = criteria[choice] - criteria[i];
        }
    }

    /* subtreeAge is the number of rounds since self or descendent had a significant improvement */
    if (stats[node].delta > supportThreshold) {
        stats[node].subtreeAge = 0;
    } else {
        stats[node].subtreeAge++;
        for (int i = 0; i < 2; i++) {
            int64_t ichild = child[node].child[i];
            if (stats[node].subtreeAge > stats[ichild].subtreeAge) {
                stats[node].subtreeAge = stats[ichild].subtreeAge;
            }
        }
    }
}

AbsNeighbourJoining(inline void)::traverseNNI(int64_t &iDone, int64_t iRound, int64_t nRounds, int64_t &nNNIThisRound,
                                              bool useML, std::vector<NNIStats> &stats, double &dMaxDelta, int64_t node,
                                              std::unique_ptr<Profile> upProfiles[], std::vector<ibool> &traversal,
                                              const std::function<void()> &showlog) {
    const bool parallel = omp_in_parallel();
    int64_t branchRoot = node;
    bool bUp;
    while ((node = traversePostorder(node, traversal, &bUp, branchRoot)) >= 0) {//level-2
        if (node < (int64_t) nSeqs || node == root) {
            continue; /* nothing to do for leaves or root */
        }
        if (bUp) {
            if (options.verbose > 2) {
                log << "Going up back to node " << node << std::endl;
            }
            /* No longer needed */
            for (int64_t i = 0; i < child[node].nChild; i++) {
                upProfiles[child[node].child[i]].reset();
            }
            upProfiles[node].reset();
            recomputeProfile(upProfiles, node, useML);
            continue;
        }
        if ((iDone % 100) == 0) {
            if (!parallel || options.verbose > 0) {
                showlog();
            }
        }
        iDone++;

        Profile *profiles4[4] = {nullptr, nullptr, nullptr, nullptr};
        int64_t nodeABCD[4];
        /* Note -- during the first round of ML NNIs, we use the min-evo-based branch lengths,
           which may be suboptimal */
        setupABCD(node, profiles4, upProfiles, nodeABCD, useML);

        /* Given our 4 profiles, consider doing a swap */
        int64_t nodeA = nodeABCD[0];
        int64_t nodeB = nodeABCD[1];
        int64_t nodeC = nodeABCD[2];
        int64_t nodeD = nodeABCD[3];

        auto choice = ABvsCD;

        if (options.verbose > 2) {
            log << strformat("Considering NNI around %" PRId64 ": Swap A=%" PRId64 " B=%" PRId64 " C=%" PRId64
                             " D=up(%" PRId64 ") or parent %" PRId64,
                             node, nodeA, nodeB, nodeC, nodeD, parent[node]) << std::endl;
        }
        if (options.verbose > 3 && useML) {
            double len[5] = {branchlength[nodeA], branchlength[nodeB], branchlength[nodeC],
                             branchlength[nodeD],
                             branchlength[node]};
            for (int i = 0; i < 5; i++) {
                if (len[i] < options.MLMinBranchLength)
                    len[i] = options.MLMinBranchLength;
            }
            log << strformat("Starting quartet likelihood %.3f len %.3f %.3f %.3f %.3f %.3f",
                             MLQuartetLogLk(*profiles4[0], *profiles4[1], *profiles4[2], *profiles4[3], len, /*site_lk*/
                                            nullptr),
                             len[0], len[1], len[2], len[3], len[4]) << std::endl;
        }

        numeric_t newlength[5];
        double criteria[3];
        if (useML) {
            for (int i = 0; i < 4; i++) {
                newlength[i] = branchlength[nodeABCD[i]];
            }
            newlength[4] = branchlength[node];
            bool bFast = options.mlAccuracy < 2 && stats[node].age > 0;
            double votes[3];
            gapScores(node, nodeABCD, votes);
            choice = MLQuartetNNI(profiles4, criteria, newlength, bFast, votes);
        } else {
            choice = chooseNNI(profiles4, criteria);
            /* invert criteria so that higher is better, as in ML case, to simplify code below */
            for (int i = 0; i < 3; i++)
                criteria[i] = -criteria[i];
        }

        applyNNI(node, nodeABCD, choice, useML, newlength, criteria, stats, nNNIThisRound, dMaxDelta);

        /* update profiles and free up unneeded up-profiles */
        if (choice == ABvsCD) {
            /* No longer needed */
            upProfiles[nodeA].reset();
            upProfiles[nodeB].reset();
            upProfiles[nodeC].reset();
            recomputeProfile(upProfiles, node, useML);
            if (options.slow && useML) {
                updateForNNI(node, upProfiles, useML);
            }
        } else {
            updateForNNI(node, upProfiles, useML);
        }
        if (options.verbose > 2 && options.slow && useML) {
            /* Note we recomputed profiles back up to root already if slow */
            printNJInternal(log, /*useLen*/true);
            log << strformat("New tree lk -- %.4f\n", treeLogLk(/*site_likelihoods*/nullptr));
        }
    }
    // Flush the last integer counts and maximum even when progress is quiet.
    showlog();
}

AbsNeighbourJoining(int64_t)::DoNNI(int64_t iRound, int64_t nRounds, bool useML, std::vector<NNIStats> &stats,
                                    double &dMaxDelta) {
    PhaseTimer timer(useML ? timing.ml_nni : timing.me_nni);
/* For each non-root node N, with children A,B, sibling C, and uncle D,
     we compare the current topology AB|CD to the alternate topologies
     AC|BD and AD|BC, by using the 4 relevant profiles.

     If useML is true, it uses quartet maximum likelihood, and it
     updates branch lengths as it goes.

     If useML is false, it uses the minimum-evolution criterion with
     log-corrected distances on profiles.  (If logdist is false, then
     the log correction is not done.) If useML is false, then NNI()
     does NOT modify the branch lengths.

     Regardless of whether it changes the topology, it recomputes the
     profile for the node, using the pairwise distances and BIONJ-like
     weightings (if bionj is set). The parent's profile has changed,
     but recomputing it is not necessary because we will visit it
     before we need it (we use postorder, so we may visit the sibling
     and its children before we visit the parent, but we never
     consider an ancestor's profile, so that is OK). When we change
     the parent's profile, this alters the uncle's up-profile, so we
     remove that.  Finally, if the topology has changed, we remove the
     up-profiles of the nodes.

     If we do an NNI during post-order traversal, the result is a bit
     tricky. E.g. if we are at node N, and have visited its children A
     and B but not its uncle C, and we do an NNI that swaps B & C,
     then the post-order traversal will visit C, and its children, but
     then on the way back up, it will skip N, as it has already
     visited it.  So, the profile of N will not be recomputed: any
     changes beneath C will not be reflected in the profile of N, and
     the profile of N will be slightly stale. This will be corrected
     on the next round of NNIs.
  */
    double supportThreshold = useML ? Constants::treeLogLkDelta : options.MEMinDelta;
    int64_t nNNIThisRound = 0;
    dMaxDelta = 0.0;

    if (nSeqs <= 3) {
        return 0;            /* nothing to do */
    }
    if (options.verbose > 2) {
        log << strformat("Beginning round %" PRId64 " of NNIs with ml? %d", iRound, useML ? 1 : 0) << std::endl;
        printNJInternal(log, /*useLen*/useML && iRound > 0 ? true : false);
    }

    /* For each node the upProfile or NULL */
    std::vector<ibool> traversal(maxnodes, false);


    // The shared snapshot stays immutable while independent subtrees change.
    if (useML && options.nCodes == 20 && !nCons && rates.rates.size() > 1) gapProfiles();

    /* Identify nodes we can skip traversing into */
    if (options.fastNNI) {
        for (int64_t node = 0; node < maxnode; node++) {
            if (node != root
                && node >= (int64_t) nSeqs
                && stats[node].age >= 2
                && stats[node].subtreeAge >= 2
                && stats[node].support > supportThreshold) {
                int64_t nodeABCD[4];
                setupABCD(node, nullptr, nullptr, nodeABCD, useML);
                int i;
                for (i = 0; i < 4; i++) {
                    if (stats[nodeABCD[i]].age == 0 && stats[nodeABCD[i]].support > supportThreshold) {
                        break;
                    }
                }
                if (i == 4) {
                    traversal[node] = true;
                    if (options.verbose > 2) {
                        log << strformat("Skipping subtree at %" PRId64 ": child %" PRId64 " %" PRId64
                                         " parent %" PRId64 " age %" PRId64 " subtreeAge %" PRId64 " support %.3f",
                                         node, nodeABCD[0], nodeABCD[1], parent[node],
                                         stats[node].age, stats[node].subtreeAge, stats[node].support) << std::endl;
                    }
                }
            }
        }
    }

    int64_t iDone = 0;
    std::string buf = useML ? "ML" : "ME";
    buf += " NNI round %" PRId64 " of %" PRId64 ", %" PRId64 " splits";
    progressReport.print(buf, iRound + 1, nRounds, (int64_t) (maxnode - nSeqs));

    auto showlog = [&](int64_t &iDone2, int64_t &nNNIThisRound2, double &dMaxDelta2) {
        #pragma omp critical
        {
            iDone += iDone2;
            iDone2 = 0;
            if (dMaxDelta2 > dMaxDelta) {
                dMaxDelta = dMaxDelta2;
            }
            nNNIThisRound += nNNIThisRound2;
            nNNIThisRound2 = 0;

            std::string buf;
            buf.reserve(100);
            buf += useML ? "ML" : "ME";
            buf += " NNI round %" PRId64 " of %" PRId64 ", %" PRId64 " of %" PRId64 " splits";
            if (iDone > 0) {
                buf += strformat(", %" PRId64 " changes", nNNIThisRound);
            }
            if (nNNIThisRound > 0) {
                buf += strformat(" (max delta %.3f)", dMaxDelta);
            }
            progressReport.print(buf, iRound + 1, nRounds, iDone + 1, (int64_t) (maxnode - nSeqs));
        }
    };

    auto visitBranch = [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
        int64_t done = 0, changes = 0;
        double maxDelta = 0.0;
        traverseNNI(done, iRound, nRounds, changes, useML, stats, maxDelta, node, localUp, traversal,
                    [&]() { showlog(done, changes, maxDelta); });
    };

    // Slow updates propagate all the way to the root. Otherwise an NNI
    // modifies at most the parent, so start two edges below each cut.
    if (!options.slow && options.threadsLevel > 1) {
        const auto cuts = treePartitioning(2);
#if USE_CUDA
        if (!cudaWaves(cuts, traversal, useML, &stats, iDone, nNNIThisRound, dMaxDelta)) {
            if (useML) hostML();
#endif
            forEachSubtree(cuts, [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
                for (int j = 0; j < child[node].nChild; ++j) {
                    int64_t directChild = child[node].child[j];
                    for (int k = 0; k < child[directChild].nChild; ++k) {
                        visitBranch(child[directChild].child[k], localUp);
                    }
                }
            });
#if USE_CUDA
        }
    } else if (useML) {
        hostML();
#endif
    }

    std::vector<std::unique_ptr<Profile>> upProfiles(maxnodes);
    visitBranch(root, upProfiles.data());
#if USE_CUDA
    if (useML) publishCollar();
#endif

    if (options.verbose >= 2) {
        int nUp = 0;
        for (int64_t i = 0; i < maxnodes; i++) {
            if (upProfiles[i]) {
                nUp++;
            }
        }
        log << "N up profiles at end of NNI:  " << nUp << std::endl;
    }
    return nNNIThisRound;
}

// Earlier swaps may have brought this candidate closer to the cut since
// postorder was recorded. Keep even the last pivot and its parent below it.
AbsNeighbourJoining(bool)::insideSPR(int64_t move, int64_t cut) {
    for (int depth = 0; depth < options.maxSPRLength + 2; ++depth) {
        if (move == cut) return false;
        move = parent[move];
    }
    return true;
}

// Even a rejected SPR can change profiles: undoing an upward swap refreshes
// only its pivot and parent. A higher ancestor can retain a temporary average.
// Preserve the swap and invalidation order within each independent subtree.
AbsNeighbourJoining(void)::balancedSPR(int64_t iRound, int64_t nRounds,
                                       const std::vector<int64_t> &order,
                                       std::unique_ptr<Profile> upProfiles[], int64_t cut,
                                       std::vector<ibool> &finished, SPRWorkspace &work) {
    // A negative reference denotes a profile at the last commit.
    // Each update records the two input versions, so that a subsequent swap
    // cannot change an earlier average. Evaluate only versions read by a
    // quartet or still visible after rolling back a chain's rejected suffix.
    struct Average {
        int64_t node, left, right;
        uint64_t id;
        std::unique_ptr<Profile> value;
    };
    // IDs denote the contents of a profile, independently of its current
    // node or storage slot. Compare both operands on every lookup.
    // Eviction assigns a fresh ID and costs only a missed reuse.
    struct Identity {
        uint64_t left = 0, right = 0, id = 0;
    };
    const auto hashPair = [](uint64_t a, uint64_t b) {
        return (a * 0x9e3779b97f4a7c15ULL) ^ (b * 0xbf58476d1ce4e5b9ULL);
    };
    std::vector<Identity> averages(4096);
    // A worker processes several disjoint cuts. Initialize the four
    // node-indexed arrays once per worker, then restore changed IDs.
    auto &nodeID = work.nodeID;
    auto &upID = work.upID;
    auto &version = work.version;
    auto &slot = work.slot;
    if (nodeID.empty()) {
        nodeID.resize(maxnode);
        upID.resize(maxnode);
        version.resize(maxnode);
        slot.resize(maxnode);
        for (int64_t i = 0; i < maxnode; ++i) {
            version[i] = -i - 1;
            nodeID[i] = i + 1;
        }
    }
    auto publish = [&](int64_t node, uint64_t key) {
        if (nodeID[node] <= uint64_t(maxnode)) work.changed.push_back(node);
        nodeID[node] = key;
    };
    uint64_t nextID = maxnode;
    // The two matrix contributions have the same 0.5 coefficient. A swap
    // reverses the operands of one addition, with no reassociation.
    const bool matrix = distanceMatrix;
    auto averageID = [&](uint64_t a, uint64_t b) {
        if (matrix && a > b) std::swap(a, b);
        Identity &entry = averages[hashPair(a, b) % averages.size()];
        if (entry.left != a || entry.right != b) {
            entry.left = a;
            entry.right = b;
            entry.id = ++nextID;
        }
        return entry.id;
    };
    const size_t profileBytes = nPos * nCodeSize * sizeof(numeric_t);
    const int64_t cacheSize = std::min<size_t>(128, 1 + (8 << 20) / (profileBytes + 1));
    // Each step and its possible rollback change at most two averages each.
    std::vector<Average> edits(cacheSize + 4 * options.maxSPRLength);
#if USE_CUDA
    // For an unpartitioned wide sweep the live downward tree and all
    // transient versions fit together. Keep the existing version graph,
    // including its rollback order. A pooled profile keeps its device
    // slot for its entire lifetime even when ownership changes.
    std::unique_ptr<CudaMinimum> walk;
    std::unordered_map<Profile *,int> address;
    int nextSlot=0;
    const int64_t scratch=nSeqs+cacheSize+edits.size();
    if (cut==root && int64_t(order.size())==maxnode-1 && options.extension=="CUDA" &&
        sizeof(numeric_t)==sizeof(double) && options.nCodes==20 && matrix && !nCons &&
        !options.diskComputing && CudaMinimum::fitsWalk(nSeqs,nPos,scratch)) {
        std::vector<const char *> leaves;
        for (int i=0; i<nSeqs; ++i) leaves.push_back(profiles[i].codes);
        for (int i=0; i<maxnode; ++i) address.emplace(&profiles[i],i);
        walk.reset(new CudaMinimum(nSeqs,nPos,cudaDistanceMatrix(),leaves,6,scratch));
        transferMinimum(*walk,true);
    }
#endif
    auto id = [&](int64_t ref) { return ref < 0 ? nodeID[-ref - 1] : edits[ref].id; };
    // Rejected SPR chains often restore an average constructed earlier in
    // this same batch. Reuse its immutable inputs and any materialized data.
    // The full ID and owner must still match when a slot is reused at commit.
    std::vector<size_t> pendingEdit(2 * edits.size());
    int64_t used = 0;
    auto defer = [&](int64_t node) {
        if (node == root) {
            return;
        }
        const int64_t a = version[child[node].child[0]], b = version[child[node].child[1]];
        const uint64_t key = averageID(id(a), id(b));
        if (key == nodeID[node]) {
            version[node] = -node - 1;
            return;
        }
        auto &prior = pendingEdit[key % pendingEdit.size()];
        if (prior < size_t(used) && edits[prior].id == key && edits[prior].node == node) {
            version[node] = prior;
            return;
        }
        prior = used;
        Average &edit = edits[used];
        edit.node = node;
        edit.left = a;
        edit.right = b;
        edit.id = key;
        version[node] = used++;
    };
    // Keep a small working set of released averages. A slot has exactly
    // one owner as it moves between the cache, the pool and a live profile.
    struct Saved {
        uint64_t id = 0;
        std::unique_ptr<Profile> value;
    };
    std::vector<Saved> saved(cacheSize);
    std::vector<std::unique_ptr<Profile>> pool;
    auto recycle = [&](uint64_t key, std::unique_ptr<Profile> &value) {
        Saved &entry = saved[key % saved.size()];
        if (entry.value) {
            pool.push_back(std::move(entry.value));
        }
        entry.id = key;
        entry.value = std::move(value);
    };
    auto acquire = [&](uint64_t key, std::unique_ptr<Profile> &value) {
        Saved &entry = saved[key % saved.size()];
        if (entry.id == key && entry.value) {
            value = std::move(entry.value);
            return true;
        }
        if (pool.empty()) {
#if USE_CUDA
            if (walk) {
                value=make_unique2<Profile>(0,0);
                address.emplace(value.get(),--nextSlot);
                return false;
            }
#endif
            value = make_unique2<Profile>(nPos, nCons, nPos * nCodeSize);
        } else {
            value = std::move(pool.back());
            pool.pop_back();
        }
        return false;
    };
    auto average = [&](Profile &out, Profile &x, Profile &y) {
#if USE_CUDA
        if (walk) {
            walk->averagePair(address.at(&out),address.at(&x),address.at(&y));
            return;
        }
#endif
        if (!distanceMatrix || options.nCodes != 20 || nCons || parallelSites()) {
            averageProfile(out, x, y, 0.5);
            return;
        }
        // Scratch profiles reserve one vector per site. Pack and normalize
        // while decoding each input once, retaining the canonical dot order.
        int64_t ix = 0, iy = 0, count = 0;
        for (int64_t i = 0; i < nPos; ++i) {
            const numeric_t wx = x.weights[i], wy = y.weights[i];
            const int cx = x.codes[i], cy = y.codes[i];
            const double a = wx * 0.5, b = wy * 0.5;
            const int64_t jx = ix, jy = iy;
            ix += (wx > 0) & (cx == NOCODE);
            iy += (wy > 0) & (cy == NOCODE);
            out.weights[i] = a + b;
            out.codes[i] = NOCODE;
            if (out.weights[i] <= 0) {
                continue;
            }
            out.codes[i] = wx <= 0 ? cy : (wy <= 0 || cx == cy ? cx : NOCODE);
            if (out.codes[i] != NOCODE) {
                continue;
            }
            averageSite20(out.vectors + nCodeSize * count++, x, y, i, jx, jy, a, b, distanceMatrix);
        }
        out.nVectors = count;
        out.nGaps = 0;
        auto &stats = debug();
        stats.nProfileFreqAlloc += count;
        stats.nProfileFreqAvoid += nPos - count;
        ++stats.profileAvgOps;
    };
    std::function<Profile *(int64_t)> read = [&](int64_t ref) -> Profile * {
        if (ref < 0) {
            return &profiles[-ref - 1];
        }
        Average &edit = edits[ref];
        if (!edit.value && !acquire(edit.id, edit.value)) {
            average(*edit.value, *read(edit.left), *read(edit.right));
        }
        return edit.value.get();
    };
    auto commit = [&]() {
        // First consume all old inputs, then write the surviving versions.
        for (int64_t i = 0; i < used; ++i) {
            const int64_t node = edits[i].node;
            if (version[node] == i) {
                read(i);
            }
        }
        for (int64_t i = 0; i < used; ++i) {
            Average &edit = edits[i];
            const int64_t node = edit.node;
            if (version[node] == i) {
#if USE_CUDA
                if (walk) walk->publish(node,address.at(edit.value.get()));
                else
#endif
                {
                    Profile &out = profiles[node], &in = *edit.value;
                    out.nVectors = in.nVectors;
                    out.nGaps = in.nGaps;
                    if (out.codeDistSize) {
                        out.setCodeDistSize(0);
                    }
                    const size_t size = out.nVectors * nCodeSize;
                    if (out.storeLevel == 2 || out.vectorsSize != size) {
                        out.allocateVectors(size,true);
                    }
                    std::copy_n(in.weights, nPos, out.weights);
                    std::copy_n(in.codes, nPos, out.codes);
                    std::copy_n(in.vectors, size, out.vectors);
                    if (nCons) {
                        std::copy_n(in.nOn, nCons, out.nOn);
                        std::copy_n(in.nOff, nCons, out.nOff);
                    }
                }
                publish(node, edit.id);
            }
            if (edit.value) {
                recycle(edit.id, edit.value);
            }
        }
        for (int64_t i = 0; i < used; ++i) {
            version[edits[i].node] = -edits[i].node - 1;
        }
        used = 0;
    };

    // Invalidate exactly the neighborhood used by updateForNNI. Track only
    // cached up-profiles so that accepted moves never scan the whole tree.
    std::vector<int64_t> active, path;
    auto discard = [&](int64_t node) {
        if (node >= 0 && upProfiles[node]) {
            recycle(upID[node], upProfiles[node]);
            active[slot[node]] = active.back();
            slot[active.back()] = slot[node];
            active.pop_back();
        }
    };
    auto up = [&](int64_t node) {
        if (upProfiles[node]) {
            return upProfiles[node].get();
        }
        // getUpProfile fills every hole on a miss, even those above an
        // already cached ancestor. Later swaps can observe those versions.
        path.clear();
        for (int64_t p = node; p != root; p = parent[p]) {
            if (!upProfiles[p]) {
                path.push_back(p);
            }
        }
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            const int64_t p = *it;
            slot[p] = (int64_t) active.size();
            active.push_back(p);
            if (parent[p] == root) {
                int64_t sibs[2];
                rootSiblings(p, sibs);
                const int64_t a = version[sibs[0]], b = version[sibs[1]];
                upID[p] = averageID(id(a), id(b));
                if (!acquire(upID[p], upProfiles[p])) {
                    average(*upProfiles[p], *read(a), *read(b));
                }
            } else {
                const int64_t a = version[sibling(p)];
                upID[p] = averageID(id(a), upID[parent[p]]);
                if (!acquire(upID[p], upProfiles[p])) {
                    average(*upProfiles[p], *read(a), *upProfiles[parent[p]]);
                }
            }
        }
        return upProfiles[node].get();
    };
    auto swap = [&](int64_t x, int64_t c) {
        const int64_t node = parent[x], above = parent[c];
        replaceChild(node, x, c);
        replaceChild(above, c, x);
        discard(node);
        discard(child[node].child[0]);
        discard(child[node].child[1]);
        if (above == root) {
            int64_t sibs[2];
            rootSiblings(node, sibs);
            discard(sibs[0]);
            discard(sibs[1]);
        } else {
            discard(above);
            discard(x);
        }
        discard(sibling(above));
        defer(node);
        defer(above);
    };

    // A vector term is (x*y)*eigen. Reversed distances can share a slot
    // only when the direct code lookups also agree exactly. Custom matrices
    // accepted by setupDistanceMatrix may have small asymmetries.
    bool symmetric = matrix;
    if (matrix) {
        for (int i = 0; i < options.nCodes; ++i) {
            for (int j = 0; j < i; ++j) {
                symmetric &= distanceMatrix.distances[i][j] == distanceMatrix.distances[j][i];
            }
        }
    }
    struct Distance {
        uint64_t left = 0, right = 0;
        numeric_t weight, dist;
    };
    std::vector<Distance> distances(8192);
    Profile *q[4];
    uint64_t keys[4], left[6], right[6];
    const int a[6] = {0, 0, 0, 1, 1, 2}, b[6] = {1, 2, 3, 2, 3, 3};
    Besthit hits[6];
    int todo[6], pending = 0;
    auto measure = [&](int j) {
        const int k = todo[j];
        profileDist(*q[a[k]], *q[b[k]], hits[k]);
    };
    auto measureQuartet = [&](const int64_t ids[4], bool atRoot) {
        pending = 0;
        // Constraint scoring reads all four profiles. Otherwise only
        // materialize the inputs of distances missing from the cache.
        unsigned needed = nCons ? 15 : 0;
        for (int k = 0; k < 6; ++k) {
            left[k] = keys[a[k]];
            right[k] = keys[b[k]];
            if (symmetric && left[k] > right[k]) std::swap(left[k], right[k]);
            const Distance &entry = distances[hashPair(left[k], right[k]) % distances.size()];
            if (entry.left == left[k] && entry.right == right[k]) {
                hits[k].weight = entry.weight;
                hits[k].dist = entry.dist;
            } else {
                todo[pending++] = k;
                needed |= (1u << a[k]) | (1u << b[k]);
            }
        }
        for (int j = 0; j < (atRoot ? 4 : 3); ++j) {
            q[j] = (needed & (1u << j)) ? read(version[ids[j]]) : nullptr;
        }
        // No nested teams inside cuts, and no workers waiting through swaps
        // and cache hits. Only split long batches of misses in the root pass.
#if USE_CUDA
        if (walk && pending) {
            for (int j=0; j<pending; ++j) {
                auto *pair=walk->jobs()[j].node;
                pair[0]=address.at(q[a[todo[j]]]);
                pair[1]=address.at(q[b[todo[j]]]);
            }
            const auto *terms=walk->pairTerms(pending);
            #pragma omp parallel for schedule(static) if(pending > 1 && int64_t(pending) * nPos >= 32768)
            for (int j=0; j<pending; ++j) {
                double top=0., weight=0.;
                const auto *row=terms+j*nPos;
                for (int64_t i=0; i<nPos; ++i) {
                    top+=row[i].top;
                    weight+=row[i].weight;
                }
                hits[todo[j]].weight=weight>0 ? weight : .01;
                hits[todo[j]].dist=weight>0 ? top/weight : 1.;
            }
        } else
#endif
        if (cut == root && !parallelSites() && pending > 1 && int64_t(pending) * nPos >= 32768 && options.threads > 1) {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < pending; ++j) measure(j);
        } else {
            for (int j = 0; j < pending; ++j) measure(j);
        }
        for (int j = 0; j < pending; ++j) {
            const int k = todo[j];
            Distance &entry = distances[hashPair(left[k], right[k]) % distances.size()];
            entry.left = left[k];
            entry.right = right[k];
            entry.weight = hits[k].weight;
            entry.dist = hits[k].dist;
        }
    };
    std::vector<SprStep> steps(options.maxSPRLength);
    int64_t done = maxnode - (int64_t) order.size() - 1;
    for (int64_t move : order) {
        if (cut != root) {
            if (!insideSPR(move, cut)) continue;
            finished[move] = true;
        } else if (++done % 100 == 0) {
            progressReport.print("SPR round %3" PRId64 " of %3" PRId64 ", %" PRId64 " of %" PRId64 " nodes",
                                 iRound + 1, nRounds, done, maxnode);
        }
        int64_t starts[2] = {parent[move], sibling(move)};
        if (parent[move] == root) {
            rootSiblings(move, starts);
        }
        for (int trial = 0; trial < 4; ++trial) {
            int64_t pivot = starts[trial / 2], best = 0, length = 0;
            double bestDelta = 0.0, total = 0.0;
            while (length < options.maxSPRLength && child[pivot].nChild == 2) {
                int64_t ids[4];
                setupABCD(pivot, nullptr, nullptr, ids, false);
                for (int j = 0; j < 3; ++j) {
                    keys[j] = id(version[ids[j]]);
                }
                const bool atRoot = parent[pivot] == root;
                if (!atRoot) q[3] = up(ids[3]);
                keys[3] = atRoot ? id(version[ids[3]]) : upID[ids[3]];
                measureQuartet(ids, atRoot);
                double d[6], score[3];
                finishPairDistances(hits, 4, d);
                scoreNNI(q, d, score);
                const int x = length == 0 ? trial % 2 : score[ACvsBD] < score[ADvsBC];
                SprStep &step = steps[length++];
                step.nodes[0] = ids[x];
                step.nodes[1] = ids[2];
                total += score[x ? ACvsBD : ADvsBC] - score[ABvsCD];
                if (total < bestDelta) {
                    bestDelta = total;
                    best = length;
                }
                swap(step.nodes[0], step.nodes[1]);
                int64_t next[2] = {parent[move], sibling(move)};
                if (parent[move] == root) {
                    rootSiblings(move, next);
                }
                pivot = next[next[0] == pivot];
            }
            while (length > best) {
                SprStep &step = steps[--length];
                swap(step.nodes[1], step.nodes[0]);
            }
            // Rejected trials often overwrite each other's surviving
            // averages before anyone reads them. Keep them lazy until
            // an accepted move or the next full trial needs space.
            if (best > 0 || used > cacheSize) {
                commit();
            }
            if (best > 0) {
                ++debug().nSPR;
                while (!active.empty()) {
                    discard(active.back());
                }
                for (int64_t p = parent[move]; p != cut; p = parent[p]) {
                    const uint64_t key = averageID(nodeID[child[p].child[0]], nodeID[child[p].child[1]]);
                    if (key != nodeID[p]) {
#if USE_CUDA
                        if (walk) walk->averagePair(p,child[p].child[0],child[p].child[1]);
                        else
#endif
                            recomputeProfile(upProfiles, p, false);
                        publish(p, key);
                    }
                }
                break;
            }
        }
    }
    commit();
#if USE_CUDA
    if (walk) transferMinimum(*walk,false);
#endif
    for (int64_t p : active) upProfiles[p].reset();
    for (int64_t p : work.changed) nodeID[p] = p + 1;
    work.changed.clear();
}

AbsNeighbourJoining(void)::SPR(int64_t iRound, int64_t nRounds) {
    PhaseTimer timer(timing.me_spr);
    /* Given a non-root node N with children A,B, sibling C, and uncle D,
       we can try to move A by doing three types of moves (4 choices):
       "down" -- swap A with a child of B (if B is not a leaf) [2 choices]
       "over" -- swap B with C
       "up" -- swap A with D
       We follow down moves with down moves, over moves with down moves, and
       up moves with either up or over moves. (Other choices are just backing
       up and hence useless.)

       As with NNIs, we keep track of up-profiles as we go. However, some of the regular
       profiles may also become "stale" so it is a bit trickier.

       We store the traversal before we do SPRs to avoid any possible infinite loop
    */
    if (nSeqs <= 3 || options.maxSPRLength < 1) {
        return;
    }

    std::vector<ibool> traversal(maxnodes, false);
    std::vector<std::unique_ptr<Profile>> cache(maxnodes);
    std::unique_ptr<Profile> *upProfiles = cache.data();
    std::vector<int64_t> nodeList;
    nodeList.reserve(maxnode - 1);
    int64_t node = root;
    while ((node = traversePostorder(node, traversal, nullptr, root)) >= 0 && node != root) {
        nodeList.push_back(node);
    }
    // BIONJ weights depend on neighboring profiles, even after a rejected
    // chain is unwound. Slow mode also re-evaluates the entire tree.
    std::vector<ibool> finished(maxnode, false);
    if (options.slow || options.bionj) {
        serialSPR(iRound, nRounds, nodeList, upProfiles, root, finished);
        return;
    }

    const bool parallel = options.threadsLevel >= 4 && options.verbose <= 1;
    std::vector<SPRWorkspace> workers(parallel ? options.threads : 0);
    const auto cuts = treePartitioning(options.maxSPRLength + 2);
    if (!cuts.empty()) {
        std::fill(traversal.begin(), traversal.end(), false);
        auto visit = [&](int64_t cut, std::unique_ptr<Profile> localUp[]) {
            std::vector<int64_t> order;
            int64_t p = cut;
            while ((p = traversePostorder(p, traversal, nullptr, cut)) != cut) {
                order.push_back(p);
            }
            if (parallel) {
                balancedSPR(iRound, nRounds, order, localUp, cut, finished, workers[omp_get_thread_num()]);
            } else {
                serialSPR(iRound, nRounds, order, localUp, cut, finished);
            }
        };
        if (parallel) {
            forEachSubtree(cuts, visit);
        } else {
            // The serial reference follows the same cuts and frozen boundary.
            for (int64_t cut : cuts) visit(cut, upProfiles);
        }
        // The roots stayed frozen while workers read their outside profiles.
        // Refresh each path once in postorder before visiting the collar.
        std::fill(traversal.begin(), traversal.end(), false);
        for (int64_t cut : cuts) traversal[cut] = true;
        for (int64_t p : nodeList) {
            if (traversal[p]) {
                recomputeProfile(upProfiles, p, false);
                traversal[parent[p]] = true;
            }
        }
        nodeList.erase(std::remove_if(nodeList.begin(), nodeList.end(),
                                      [&](int64_t p) { return finished[p]; }), nodeList.end());
    }
    if (parallel) {
        balancedSPR(iRound, nRounds, nodeList, upProfiles, root, finished, workers.front());
    } else {
        serialSPR(iRound, nRounds, nodeList, upProfiles, root, finished);
    }
}

AbsNeighbourJoining(void)::serialSPR(int64_t iRound, int64_t nRounds, const std::vector<int64_t> &order,
                                     std::unique_ptr<Profile> upProfiles[], int64_t cut,
                                     std::vector<ibool> &finished) {
    double last_tot_len = options.slow ? treeLength(/*recomputeLengths*/true) : 0;
    std::vector<SprStep> steps(options.maxSPRLength);
    int64_t done = maxnode - (int64_t) order.size() - 1;
    for (int64_t node : order) {
        if (cut != root) {
            if (!insideSPR(node, cut)) continue;
            finished[node] = true;
        } else if (++done % 100 == 0) {
            progressReport.print("SPR round %3" PRId64 " of %3" PRId64 ", %" PRId64 " of %" PRId64 " nodes",
                                 iRound + 1, nRounds, done, maxnode);
        }
        /* The nodes to NNI around */
        int64_t nodeAround[2] = {parent[node], sibling(node)};
        if (parent[node] == root) {
            /* NNI around both siblings instead */
            rootSiblings(node, /*OUT*/nodeAround);
        }
        bool bChanged = false;
        for (int64_t iAround = 0; iAround < 2 && bChanged == false; iAround++) {
            for (int ACFirst = 0; ACFirst < 2 && bChanged == false; ACFirst++) {
                if (options.verbose > 3) {
                    printNJInternal(log, /*useLen*/false);
                }
                int64_t chainLength = findSPRSteps(node, nodeAround[iAround], upProfiles, steps.data(), (bool) ACFirst);
                double dMinDelta = 0.0;
                int64_t iCBest = -1;
                double dTotDelta = 0.0;
                for (int64_t iC = 0; iC < chainLength; iC++) {
                    dTotDelta += steps[iC].deltaLength;
                    if (dTotDelta < dMinDelta) {
                        dMinDelta = dTotDelta;
                        iCBest = iC;
                    }
                }

                if (options.verbose > 3) {
                    log << strformat("SPR %s %" PRId64 " around %" PRId64 " chainLength %" PRId64 " of %" PRId64
                                     " deltaLength %.5f swaps:",
                                     iCBest >= 0 ? "move" : "abandoned",
                                     node, nodeAround[iAround], iCBest + 1, chainLength, dMinDelta);
                    for (int64_t iC = 0; iC < chainLength; iC++) {
                        log << strformat(" (%" PRId64 ",%" PRId64 ")%.4f", steps[iC].nodes[0], steps[iC].nodes[1],
                                         steps[iC].deltaLength);
                    }
                    log << std::endl;
                }
                for (int64_t iC = chainLength - 1; iC > iCBest; iC--) {
                    unwindSPRStep(steps[iC], upProfiles);
                }
                if (options.verbose > 3) {
                    printNJInternal(log, /*useLen*/false);
                }
                while (options.slow && iCBest >= 0) {
                    double expected_tot_len = last_tot_len + dMinDelta;
                    double new_tot_len = treeLength(/*recompute*/true);
                    if (options.verbose > 2) {
                        log << strformat("Total branch-length is now %.4f was %.4f expected %.4f",
                                         new_tot_len, last_tot_len, expected_tot_len) << std::endl;
                    }
                    if (new_tot_len < last_tot_len) {
                        last_tot_len = new_tot_len;
                        break;        /* no rewinding necessary */
                    }
                    if (options.verbose > 2) {
                        log << strformat("Rewinding SPR to %" PRId64, iCBest) << std::endl;
                    }
                    unwindSPRStep(steps[iCBest], upProfiles);
                    dMinDelta -= steps[iCBest].deltaLength;
                    iCBest--;
                }
                if (iCBest >= 0) {
                    bChanged = true;
                }
            }    /* loop over which step to take at 1st NNI */
        } /* loop over which node to pivot around */

        if (bChanged) {
            debug().nSPR++;        /* the SPR move is OK */
            /* make sure all the profiles are OK */
            for (int64_t j = 0; j < maxnodes; j++) {
                upProfiles[j].reset();
            }
            for (int64_t ancestor = parent[node]; ancestor != cut; ancestor = parent[ancestor]) {
                recomputeProfile(upProfiles, ancestor, /*useML*/false);
            }
        }
    }
    if (cut != root) {
        for (int64_t i = 0; i < maxnode; ++i) upProfiles[i].reset();
    } else {
        progressReport.print("SPR round %3" PRId64 " of %3" PRId64 ", %" PRId64 " of %" PRId64 " nodes",
                             iRound + 1, nRounds, maxnode, maxnode);
    }
}

AbsNeighbourJoining(double)::GTRNegLogLk(double x, GtrOpt &gtr) {
    assert(options.nCodes == 4);
    assert(gtr.iRate >= 0 && gtr.iRate < 6);
    assert(x > 0);

    double _rates[6];
    for (int i = 0; i < 6; i++) {
        _rates[i] = gtr.rates[i];
    }
    _rates[gtr.iRate] = x;

    if (options.verbose > 2) {
        log << strformat("GTR_Opt\tfreq %.5f %.5f %.5f %.5f rates %.5f %.5f %.5f %.5f %.5f %.5f",
                         gtr.freq[0], gtr.freq[1], gtr.freq[2], gtr.freq[3],
                         _rates[0], _rates[1], _rates[2], _rates[3], _rates[4], _rates[5]) << std::endl;
    }

    transmat.createGTR(options, _rates, gtr.freq); /*transmat is restored by GTRNegLogLk caller */
    recomputeMLProfiles();
    double loglk = treeLogLk(/*site_loglk*/nullptr);

    /* Do not recompute profiles -- assume the caller will do that */
    if (options.verbose > 2) {
        log << strformat("GTR LogLk(%.5f %.5f %.5f %.5f %.5f %.5f) = %f",
                         _rates[0], _rates[1], _rates[2], _rates[3], _rates[4], _rates[5], loglk) << std::endl;
    }
    return (-loglk);
}

AbsNeighbourJoining(void)::setMLGtr(double freq_in[]) {
    assert(options.nCodes == 4);
    GtrOpt gtr;
    if (freq_in != nullptr) {
        for (int i = 0; i < 4; i++) {
            gtr.freq[i] = freq_in[i];
        }
    } else {
        /* n[] and sum were int in FastTree 2.1.9 and earlier -- this
           caused gtr analyses to fail on analyses with >2e9 positions */
        int64_t n[4] = {1, 1, 1, 1};    /* pseudocounts */
        for (int64_t i = 0; i < (int64_t) nSeqs; i++) {
            auto &codes = profiles[i].codes;
            for (int64_t iPos = 0; iPos < nPos; iPos++)
                if (codes[iPos] < 4) {
                    n[(int) codes[iPos]]++;
                }
        }
        int64_t sum = n[0] + n[1] + n[2] + n[3];
        for (int i = 0; i < 4; i++) {
            gtr.freq[i] = n[i] / (double) sum;
        }
    }
    for (int i = 0; i < 6; i++) {
        gtr.rates[i] = 1.0;
    }
    int64_t nRounds = options.mlAccuracy < 2 ? 2 : options.mlAccuracy;

    /*GTRNegLogLk change the transition matrix, to avoid allocate new memory and swap them multiple times,
     * the transition matrix is copied and restore at the end */
    auto transmatCpy = transmat;

    for (int64_t i = 0; i < nRounds; i++) {
        for (gtr.iRate = 0; gtr.iRate < 6; gtr.iRate++) {
            progressReport.print("Optimizing GTR model, step %" PRId64 " of %d", i * 6 + gtr.iRate + 1, 12);
            double negloglk, f2x;
            gtr.rates[gtr.iRate] = onedimenmin(/*xmin*/0.05,
                    /*xguess*/gtr.rates[gtr.iRate],
                    /*xmax*/20.0,
                    /*func*/[this](double x, GtrOpt &qo) { return GTRNegLogLk(x, qo); },
                    /*data*/gtr,
                    /*ftol*/0.001,
                    /*atol*/0.0001,
                    /*OUT*/negloglk,
                    /*OUT*/f2x);
        }
    }
    transmat = transmatCpy;

    /* normalize gtr so last rate is 1 -- specifying that rate separately is useful for optimization only */
    for (int i = 0; i < 5; i++) {
        gtr.rates[i] /= gtr.rates[5];
    }
    gtr.rates[5] = 1.0;
    if (options.verbose) {
        log << strformat("GTR Frequencies: %.4f %.4f %.4f %.4f", gtr.freq[0], gtr.freq[1], gtr.freq[2], gtr.freq[3])
            << std::endl;
        log << strformat("GTR rates(ac ag at cg ct gt) %.4f %.4f %.4f %.4f %.4f %.4f",
                         gtr.rates[0], gtr.rates[1], gtr.rates[2], gtr.rates[3], gtr.rates[4], gtr.rates[5])
            << std::endl;
    }
    transmat.createGTR(options, gtr.rates, gtr.freq);
    recomputeMLProfiles();
    optimizeAllBranchLengths();
}

/* Recomputes all branch lengths

   For internal branches such as (A,B) vs. (C,D), uses the formula

   length(AB|CD) = (d(A,C)+d(A,D)+d(B,C)+d(B,D))/4 - d(A,B)/2 - d(C,D)/2

   (where all distances are profile distances - diameters).

   For external branches (e.g. to leaves) A vs. (B,C), use the formula

   length(A|BC) = (d(A,B)+d(A,C)-d(B,C))/2
*/
AbsNeighbourJoining(inline void)::traverseUpdateBranchLengths(int64_t node, std::unique_ptr<Profile> upProfiles[],
                                                              std::vector<ibool> &traversal) {
    int64_t branchRoot = node;
    while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, branchRoot)) >= 0) {
        /* reset branch length of node (distance to its parent) */
        if (node == root) {
            return; /* no branch length to set */
        }
        if (node < (int64_t) nSeqs) { /* a leaf */
            Profile *profileA = &profiles[node];
            Profile *profileB = nullptr;
            Profile *profileC = nullptr;

            int64_t sib = sibling(node);
            if (sib == -1) { /* at root, have 2 siblings */
                int64_t sibs[2];
                rootSiblings(node, /*OUT*/sibs);
                profileB = &profiles[sibs[0]];
                profileC = &profiles[sibs[1]];
            } else {
                profileB = &profiles[sib];
                profileC = getUpProfile(upProfiles, parent[node], /*useML*/false);
            }
            Profile *profiles3[3] = {profileA, profileB, profileC};
            double d[3]; /*AB,AC,BC*/
            correctedPairDistances(profiles3, 3, /*OUT*/d);
            /* d(A,BC) = (dAB+dAC-dBC)/2 */
            branchlength[node] = (d[0] + d[1] - d[2]) / 2.0;
        } else {
            Profile *profiles4[4];
            int64_t nodeABCD[4];
            setupABCD(node, profiles4, upProfiles, nodeABCD, false);
            double d[6];
            correctedPairDistances(profiles4, 4, d);
            branchlength[node] = (d[qAC] + d[qAD] + d[qBC] + d[qBD]) / 4.0 - (d[qAB] + d[qCD]) / 2.0;

            /* no longer needed */
            upProfiles[nodeABCD[0]].reset();
            upProfiles[nodeABCD[1]].reset();
        }
    }
}


AbsNeighbourJoining(void)::updateBranchLengths() {
    if (nSeqs < 2) {
        return;
    } else if (nSeqs == 2) {
        int64_t nodeA = child[root].child[0];
        int64_t nodeB = child[root].child[1];
        Besthit h;
        profileDist(profiles[nodeA], profiles[nodeB], h);
        if (options.logdist) {
            h.dist = logCorrect(h.dist);
        }
        branchlength[nodeA] = h.dist / 2.0;
        branchlength[nodeB] = h.dist / 2.0;
        return;
    }

    std::vector<ibool> traversal(maxnodes, false);
    std::vector<std::unique_ptr<Profile>> upProfiles(maxnodes);
    if (options.threadsLevel > 0) {
        forEachSubtree(treePartitioning(0), [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
            traverseUpdateBranchLengths(node, localUp, traversal);
        });
    }

    traverseUpdateBranchLengths(root, upProfiles.data(), traversal);
}

AbsNeighbourJoining(inline void)::traverseTreeLength(int64_t node) {
    /* nothing to do for leaves or root */
    if (node >= (int64_t) nSeqs && node != root) {
        setProfile(node, /*noweight*/-1.0);
    }
}

AbsNeighbourJoining(double)::treeLength(bool recomputeProfiles) {
    if (recomputeProfiles) {
        if (!omp_in_parallel() && options.threadsLevel > 0) { //level-1
            auto traverse = parallelTraverse();

            #pragma omp parallel if(options.verbose <= 1)
            {
                for (auto &level: traverse) {
                    #pragma omp for schedule(static, 1)
                    for (int64_t i = 0; i < (int64_t) level.size(); i++) {
                        int64_t node = level[i];
                        traverseTreeLength(node);
                    }
                }
            }
        } else {
            std::vector<ibool> traversal(maxnodes, false);
            int64_t node = root;
            while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, root)) >= 0) {
                traverseTreeLength(node);
            }

        }
    }
    updateBranchLengths();
    double total_len = 0;
    for (int64_t iNode = 0; iNode < maxnode; iNode++) {
        total_len += branchlength[iNode];
    }
    return total_len;
}

AbsNeighbourJoining(inline void)::traverseTestSplitsMinEvo(int64_t node, SplitCount &splitcount,
                                                           std::unique_ptr<Profile> upProfiles[],
                                                           std::vector<ibool> &traversal) {
    int64_t branchRoot = node;
    while ((node = traversePostorder(node, traversal, /*pUp*/nullptr, branchRoot)) >= 0) {
        const double tolerance = 1e-6;

        if (node < (int64_t) nSeqs || node == root) {
            continue; /* nothing to do for leaves or root */
        }

        Profile *profiles4[4];
        int64_t nodeABCD[4];
        setupABCD(node, /*OUT*/profiles4, /*IN/OUT*/upProfiles, /*OUT*/nodeABCD, /*useML*/false);

        if (options.verbose > 2) {
            log << strformat("Testing Split around %" PRId64 ": A=%" PRId64 " B=%" PRId64 " C=%" PRId64
                             " D=up(%" PRId64 ") or node parent %" PRId64,
                             node, nodeABCD[0], nodeABCD[1], nodeABCD[2], nodeABCD[3], parent[node]) << std::endl;
        }

        double d[6];        /* distances, perhaps log-corrected distances, no constraint penalties */
        correctedPairDistances(profiles4, 4, /*OUT*/d);

        /* alignment-based scores for each split (lower is better) */
        double sABvsCD = d[qAB] + d[qCD];
        double sACvsBD = d[qAC] + d[qBD];
        double sADvsBC = d[qAD] + d[qBC];

        /* constraint penalties, indexed by nni_t (lower is better) */
        double p[3];
        quartetConstraintPenalties(profiles4, /*OUT*/p);

        int64_t nConstraintsViolated = 0;
        for (int64_t iC = 0; iC < nCons; iC++) {
            if (splitViolatesConstraint(profiles4, iC)) {
                nConstraintsViolated++;
                if (options.verbose > 2) {
                    double penalty[3] = {0.0, 0.0, 0.0};
                    quartetConstraintPenaltiesPiece(profiles4, iC, /*OUT*/penalty);
                    log << strformat("Violate constraint %" PRId64 " at %" PRId64 " (children %" PRId64 " %" PRId64
                                     ") penalties %.3f %.3f %.3f %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64
                                     " %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64,
                                     iC, node, child[node].child[0], child[node].child[1],
                                     penalty[ABvsCD], penalty[ACvsBD], penalty[ADvsBC],
                                     profiles4[0]->nOn[iC], profiles4[0]->nOff[iC],
                                     profiles4[1]->nOn[iC], profiles4[1]->nOff[iC],
                                     profiles4[2]->nOn[iC], profiles4[2]->nOff[iC],
                                     profiles4[3]->nOn[iC], profiles4[3]->nOff[iC]) << std::endl;
                }
            }
        }

        double delta = sABvsCD - std::min(sACvsBD, sADvsBC);
        bool bBadDist = delta > tolerance;
        bool bBadConstr = p[ABvsCD] > p[ACvsBD] + tolerance || p[ABvsCD] > p[ADvsBC] + tolerance;

        splitcount.nSplits++;
        if (bBadDist) {
            auto choice = sACvsBD < sADvsBC ? ACvsBD : ADvsBC;
            /* If ABvsCD is favored over the shorter NNI by constraints,
           then this is probably a bad split because of the constraint */
            if (p[choice] > p[ABvsCD] + tolerance)
                splitcount.dWorstDeltaConstrained = std::max(delta, splitcount.dWorstDeltaConstrained);
            else
                splitcount.dWorstDeltaUnconstrained = std::max(delta, splitcount.dWorstDeltaUnconstrained);
        }

        if (nConstraintsViolated > 0)
            splitcount.nConstraintViolations++; /* count splits with any violations, not #constraints in a splits */
        if (bBadDist)
            splitcount.nBadSplits++;
        if (bBadDist && bBadConstr)
            splitcount.nBadBoth++;
        if (bBadConstr && options.verbose > 2) {
            /* Which NNI would be better */
            double dist_advantage = 0;
            double constraint_penalty = 0;
            if (p[ACvsBD] < p[ADvsBC]) {
                dist_advantage = sACvsBD - sABvsCD;
                constraint_penalty = p[ABvsCD] - p[ACvsBD];
            } else {
                dist_advantage = sADvsBC - sABvsCD;
                constraint_penalty = p[ABvsCD] - p[ADvsBC];
            }
            log << strformat("Violate constraints %" PRId64 " distance_advantage %.3f constraint_penalty %.3f "
                             "(children %" PRId64 " %" PRId64 "):",
                             node, dist_advantage, constraint_penalty,
                             child[node].child[0], child[node].child[1]);
            /* list the constraints with a penalty, meaning that ABCD all have non-zero
               values and that AB|CD worse than others */
            for (int64_t iC = 0; iC < nCons; iC++) {
                double ppart[3];
                if (quartetConstraintPenaltiesPiece(profiles4, iC, /*OUT*/ppart)) {
                    if (ppart[ABvsCD] > ppart[ADvsBC] + tolerance
                        || ppart[ABvsCD] > ppart[ACvsBD] + tolerance) {
                        log << strformat(" %" PRId64 " (%" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64
                                         " %" PRId64 "/%" PRId64 " %" PRId64 "/%" PRId64 ")",
                                         iC,
                                         profiles4[0]->nOn[iC], profiles4[0]->nOff[iC],
                                         profiles4[1]->nOn[iC], profiles4[1]->nOff[iC],
                                         profiles4[2]->nOn[iC], profiles4[2]->nOff[iC],
                                         profiles4[3]->nOn[iC], profiles4[3]->nOff[iC]);
                    }
                }
            }
            log << std::endl;
        }
        /* no longer needed */
        upProfiles[nodeABCD[0]].reset();
        upProfiles[nodeABCD[1]].reset();
    }
}

AbsNeighbourJoining(void)::mergeSplitCounts(SplitCount &total, const SplitCount &part) {
    #pragma omp critical
    {
        total.nSplits += part.nSplits;
        total.nConstraintViolations += part.nConstraintViolations;
        total.nBadSplits += part.nBadSplits;
        total.nBadBoth += part.nBadBoth;
        total.dWorstDeltaConstrained = std::max(total.dWorstDeltaConstrained, part.dWorstDeltaConstrained);
        total.dWorstDeltaUnconstrained = std::max(total.dWorstDeltaUnconstrained, part.dWorstDeltaUnconstrained);
    }
}

AbsNeighbourJoining(void)::testSplitsMinEvo(SplitCount &splitcount) {
    splitcount = {};
    std::vector<ibool> traversal(maxnodes, false);
    std::vector<std::unique_ptr<Profile>> upProfiles(maxnodes);
    if (options.threadsLevel > 0) {
        forEachSubtree(treePartitioning(0), [&](int64_t node, std::unique_ptr<Profile> localUp[]) {
            SplitCount part = {};
            traverseTestSplitsMinEvo(node, part, localUp, traversal);
            mergeSplitCounts(splitcount, part);
        });
    }

    traverseTestSplitsMinEvo(root, splitcount, upProfiles.data(), traversal);
}

AbsNeighbourJoining(void)::testSplitsML(SplitCount &splitcount) {
    PhaseTimer timer(timing.support);
    splitcount = {};
    std::vector<double> bootCounts;
    if (options.nBootstrap > 0) {
        std::vector<int64_t> col;
        resampleColumns(col);
        // A final partial SIMD tile can read through the end of the last row.
        bootCounts.assign(nPos * options.nBootstrap + 7, 0.0);
        for (int64_t b = 0; b < options.nBootstrap; ++b) {
            for (int64_t p = 0; p < nPos; ++p) {
                ++bootCounts[col[b * nPos + p] * options.nBootstrap + b];
            }
        }
    }

    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    if (work.nodes.size() <= 1) {
        return;
    }
    const int64_t total = work.nodes.size() - 1;
    std::vector<int64_t> sizes(maxnode), depth(maxnode);
    std::vector<int> consumers(maxnode);
    for (int64_t node : work.nodes) {
        if (node != root) {
            ++sizes[node];
            sizes[parent[node]] += sizes[node];
            ++consumers[parent[node]];
        }
    }

    // Process the smaller branch first. Only logarithmically many ancestors
    // can have an outstanding sibling across batch boundaries, even on a comb.
    // Limit the dense up-profile storage of a batch to roughly 64 MiB.
    const int64_t bytes = nPos * ((nCodeSize + 1) * sizeof(numeric_t) + sizeof(char));
    const int64_t capacity = std::min<int64_t>(std::min<int64_t>(total, 1024),
                                               std::max<int64_t>(1, (64 << 20) / bytes));
    double *gpuRows = nullptr;
#if USE_CUDA
    std::unique_ptr<CudaSupport> gpuSupport;
    CudaQuartets *quartets = nullptr;
    std::vector<int> slots, freeSlots;
    if (options.extension == "CUDA" && options.nBootstrap > 0) {
        gpuSupport.reset(new CudaSupport(bootCounts.data(), nPos, options.nBootstrap, capacity));
        // Only the two rate tables must fit in shared memory.
        if (sizeof(numeric_t) == sizeof(double) && options.nCodes == 20 && transmat && !options.fastexp
            && nCons == 0 && options.verbose <= 1 && rates.rates.size() <= CudaQuartets::maxRateCategories) {
            // Smaller-first traversal carries at most one unfinished sibling
            // per bit of the subtree size across a batch boundary.
            const int upCapacity = capacity + 8 * sizeof(total);
            slots.resize(maxnode);
            for (int i = 1; i <= upCapacity; ++i) {
                freeSlots.push_back(-i);
            }
            quartets = &cudaQuartets(capacity, upCapacity);
        } else {
            gpuRows = gpuSupport->rows();
        }
    }
    if (!quartets) hostML();
#endif

    std::vector<std::unique_ptr<Profile>> up(maxnode);
    std::vector<int64_t> stack, nodes;
    for (int i = 0; i < child[root].nChild; ++i) {
        const int64_t node = child[root].child[i];
        if (sizes[node]) {
            stack.push_back(node);
        }
    }
    const bool parallel = options.threadsLevel > 0 && options.threads > 1 && options.verbose <= 1;
    while (!stack.empty()) {
        nodes.clear();
        std::vector<std::vector<int64_t>> levels;
        while (!stack.empty() && (int64_t) nodes.size() < capacity) {
            const int64_t node = stack.back();
            stack.pop_back();
            nodes.push_back(node);
            if (consumers[node] == 0) {
                continue;
            }
            const int64_t level = depth[parent[node]];
            if ((int64_t) levels.size() == level) {
                levels.emplace_back();
            }
            levels[level].push_back(node);
            depth[node] = level + 1;
            int64_t a = child[node].child[0], b = child[node].child[1];
            if (sizes[a] < sizes[b]) {
                std::swap(a, b);
            }
            stack.push_back(a);
            if (sizes[b]) {
                stack.push_back(b);
            }
        }
        const int64_t count = nodes.size();
#if USE_CUDA
        if (quartets) {
            CudaQuartet *jobs = quartets->jobs();
            auto describe = [&](int64_t node, CudaQuartet &q) {
                int64_t ids[4];
                setupABCD(node, nullptr, nullptr, ids, true);
                for (int j = 0; j < 4; ++j) {
                    q.node[j] = ids[j];
                    q.length[j] = branchlength[ids[j]];
                }
                if (parent[node] != root) {
                    q.node[3] = slots[parent[node]];
                }
                q.length[4] = branchlength[node];
            };
            for (const auto &level : levels) {
                for (size_t j = 0; j < level.size(); ++j) {
                    const int64_t node = level[j];
                    describe(node, jobs[j]);
                    slots[node] = jobs[j].node[0] = freeSlots.back();
                    freeSlots.pop_back();
                }
                quartets->prepareUp(level.size());
            }
            for (int64_t i = 0; i < count; ++i) {
                describe(nodes[i], jobs[i]);
            }
            const int *votes = quartets->testSplits(count, *gpuSupport);
            for (int64_t i = 0; i < count; ++i) {
                recordSplitML(splitcount, jobs[i].loglk, nullptr);
                support[nodes[i]] = votes[i] / (double) options.nBootstrap;
            }
        } else
#endif
        {
            #pragma omp parallel if(parallel)
            {
                // Every parent profile becomes read-only at the barrier after its
                // level. The expensive quartet searches then form one flat batch.
                for (const auto &level : levels) {
                    #pragma omp for schedule(static)
                    for (int64_t i = 0; i < (int64_t) level.size(); ++i) {
                        const int64_t node = level[i];
                        Profile *q[4];
                        int64_t ids[4];
                        setupABCD(node, q, up.data(), ids, true);
                        up[node] = make_unique2<Profile>(nPos, nCons);
                        posteriorProfile(*up[node], *q[2], *q[3], branchlength[ids[2]], branchlength[ids[3]]);
                    }
                }

                SplitCount local = {};
                auto &scratch = mlScratch().sites;
                const int64_t stride = 3 + 3 * nPos;
                if (!gpuRows) {
                    scratch.resize(stride);
                }
                #pragma omp for schedule(dynamic, 1) nowait
                for (int64_t i = 0; i < count; ++i) {
                    const int64_t node = nodes[i];
                    double *row = gpuRows ? gpuRows + i * stride : scratch.data();
                    testSplitML(node, local, up.data(), row, row + 3);
                    if (options.nBootstrap > 0 && !gpuRows) {
                        support[node] = SHSupport(bootCounts.data(), row, row + 3);
                    }
                }
                mergeSplitCounts(splitcount, local);
            }
#if USE_CUDA
            if (gpuSupport) {
                const int *votes = gpuSupport->evaluate(count);
                for (int64_t i = 0; i < count; ++i) {
                    support[nodes[i]] = votes[i] / (double) options.nBootstrap;
                }
            }
#endif
        }
        for (int64_t node : nodes) {
            depth[node] = 0;
            const int64_t p = parent[node];
            if (--consumers[p] == 0) {
#if USE_CUDA
                if (quartets && p != root) {
                    freeSlots.push_back(slots[p]);
                }
#endif
                up[p].reset();
            }
        }
        progressReport.print("ML split tests for %6" PRId64 " of %6" PRId64 " internal splits",
                             splitcount.nSplits, total);
    }
}

AbsNeighbourJoining(void)::testSplitML(int64_t node, SplitCount &splitcount, std::unique_ptr<Profile> upProfiles[],
                                       double loglk[3], double *site_likelihoods) {
    Profile *profiles4[4];
    int64_t nodeABCD[4];
    setupABCD(node, /*OUT*/profiles4, /*IN/OUT*/upProfiles, /*OUT*/nodeABCD, /*useML*/true);
    double len[5];
    for (int i = 0; i < 4; i++) {
        len[i] = branchlength[nodeABCD[i]];
    }
    len[4] = branchlength[node];
    double lenABvsCD[5] = {len[LEN_A], len[LEN_B], len[LEN_C], len[LEN_D], len[LEN_I]};
    double lenACvsBD[5] = {len[LEN_A], len[LEN_C], len[LEN_B], len[LEN_D], len[LEN_I]};   /* Swap B & C */
    double lenADvsBC[5] = {len[LEN_A], len[LEN_D], len[LEN_C], len[LEN_B], len[LEN_I]};   /* Swap B & D */

    /* Lengths are already optimized for ABvsCD */
    loglk[ABvsCD] = MLQuartetLogLk(*profiles4[0], *profiles4[1], *profiles4[2], *profiles4[3],
                                   lenABvsCD, &site_likelihoods[ABvsCD * nPos]);
    loglk[ACvsBD] = MLQuartetOptimize(*profiles4[0], *profiles4[2], *profiles4[1], *profiles4[3],
                                      lenACvsBD, /*pStarTest*/nullptr,
                                      &site_likelihoods[ACvsBD * nPos]);
    loglk[ADvsBC] = MLQuartetOptimize(*profiles4[0], *profiles4[3], *profiles4[2], *profiles4[1],
                                      lenADvsBC, /*pStarTest*/nullptr,
                                      &site_likelihoods[ADvsBC * nPos]);

    /* do a second pass on the better alternative if it is close */
    if (loglk[ACvsBD] > loglk[ADvsBC]) {
        if (options.mlAccuracy > 1 || loglk[ACvsBD] > loglk[ABvsCD] - Constants::closeLogLkLimit) {
            loglk[ACvsBD] = MLQuartetOptimize(*profiles4[0], *profiles4[2], *profiles4[1], *profiles4[3],
                                              lenACvsBD, /*pStarTest*/ nullptr,
                                              &site_likelihoods[ACvsBD * nPos]);
        }
    } else {
        if (options.mlAccuracy > 1 || loglk[ADvsBC] > loglk[ABvsCD] - Constants::closeLogLkLimit) {
            loglk[ADvsBC] = MLQuartetOptimize(*profiles4[0], *profiles4[3], *profiles4[2], *profiles4[1],
                                              lenADvsBC, /*pStarTest*/ nullptr,
                                              &site_likelihoods[ADvsBC * nPos]);
        }
    }

    recordSplitML(splitcount, loglk, profiles4);
}

AbsNeighbourJoining(void)::recordSplitML(SplitCount &splitcount, const double loglk[3], Profile *profiles4[4]) {
    const double tolerance = 1e-6;
    int choice;
    if (loglk[ABvsCD] >= loglk[ACvsBD] && loglk[ABvsCD] >= loglk[ADvsBC]) {
        choice = ABvsCD;
    } else if (loglk[ACvsBD] >= loglk[ABvsCD] && loglk[ACvsBD] >= loglk[ADvsBC]) {
        choice = ACvsBD;
    } else {
        choice = ADvsBC;
    }
    /* ignore small changes in likelihood */
    bool badSplit = loglk[choice] > loglk[ABvsCD] + Constants::treeLogLkDelta;

    /* constraint penalties, indexed by nni_t (lower is better) */
    double p[3] = {};
    if (nCons) {
        quartetConstraintPenalties(profiles4, p);
    }
    bool bBadConstr = p[ABvsCD] > p[ACvsBD] + tolerance || p[ABvsCD] > p[ADvsBC] + tolerance;
    bool violateConstraint = false;

    for (int64_t iC = 0; iC < nCons; iC++) {
        if (splitViolatesConstraint(profiles4, iC)) {
            violateConstraint = true;
            break;
        }
    }
    splitcount.nSplits++;
    if (violateConstraint) {
        splitcount.nConstraintViolations++;
    }
    if (badSplit) {
        splitcount.nBadSplits++;
    }
    if (badSplit && bBadConstr) {
        splitcount.nBadBoth++;
    }
    if (badSplit) {
        double delta = loglk[choice] - loglk[ABvsCD];
        /* If ABvsCD is favored over the more likely NNI by constraints,
       then this is probably a bad split because of the constraint */
        if (p[choice] > p[ABvsCD] + tolerance) {
            splitcount.dWorstDeltaConstrained = std::max(delta, splitcount.dWorstDeltaConstrained);
        } else {
            splitcount.dWorstDeltaUnconstrained = std::max(delta, splitcount.dWorstDeltaUnconstrained);
        }
    }
}

AbsNeighbourJoining(void)::initNNIStats(std::vector<NNIStats> &stats) {
    stats.resize(maxnode);
    const int64_t LargeAge = 1000000;
    for (int64_t i = 0; i < maxnode; i++) {
        stats[i].delta = 0;
        stats[i].support = 0;
        if (i == root || i < (int64_t) nSeqs) {
            stats[i].age = LargeAge;
            stats[i].subtreeAge = LargeAge;
        } else {
            stats[i].age = 0;
            stats[i].subtreeAge = 0;
        }
    }
}

/* one-dimensional minimization - as input a lower and an upper limit and a trial
  value for the minimum is needed: xmin < xguess < xmax
  the function and a fractional tolerance has to be specified
  onedimenmin returns the optimal x value and the value of the function
  and its second derivative at this point
  */
AbsNeighbourJoining(template<typename Function, typename Data> double)::
onedimenmin(double xmin, double xguess, double xmax, Function f, Data &data, double ftol, double atol, double &fx,
            double &f2x) {
    const branch_search::Bracket bracket(xmin, xguess, xmax);
    if (options.verbose > 4) {
        log << strformat("onedimenmin lo %.4f guess %.4f hi %.4f range %.4f %.4f",
                         bracket.ax, bracket.bx, bracket.cx, xmin, xmax) << std::endl;
    }
    const double optx = branch_search::minimize(xmin, bracket, xmax, f, data, ftol, atol, fx, f2x);
    if (options.verbose > 4) {
        log << strformat("onedimenmin reaches optimum f(%.4f) = %.4f f2x %.4f", optx, fx, f2x) << std::endl;
    }
    return optx;
}

/* Numerical code for the gamma distribution is modified from the PhyML 3 code
   (GNU public license) of Stephane Guindon
*/

AbsNeighbourJoining(double)::lnGamma(double alpha) {
/* returns ln(gamma(alpha)) for alpha>0, accurate to 10 decimal places.
   Stirling's formula is used for the central polynomial part of the procedure.
   Pike MC & Hill ID (1966) Algorithm 291: Logarithm of the gamma function.
   Communications of the Association for Computing Machinery, 9:684
*/
    double x = alpha, f = 0, z;
    if (x < 7) {
        f = 1;
        z = x - 1;
        while (++z < 7) f *= z;
        x = z;
        f = -(double) deterministic_log(f);
    }
    z = 1 / (x * x);
    return f + (x - 0.5) * (double) deterministic_log(x) - x + .918938533204673
           + (((-.000595238095238 * z + .000793650793651) * z - .002777777777778) * z
              + .083333333333333) / x;
}

AbsNeighbourJoining(double)::incompleteGamma(double x, double alpha, double ln_gamma_alpha) {
/* returns the incomplete gamma ratio I(x,alpha) where x is the upper
	   limit of the integration and alpha is the shape parameter.
   returns (-1) if in error
   ln_gamma_alpha = ln(Gamma(alpha)), is almost redundant.
   (1) series expansion     if (alpha>x || x<=1)
   (2) continued fraction   otherwise
   RATNEST FORTRAN by
   Bhattacharjee GP (1970) The incomplete gamma integral.  Applied Statistics,
   19: 285-287 (AS32)
*/
    int i;
    double p = alpha, g = ln_gamma_alpha;
    double accurate = 1e-8, overflow = 1e30;
    double factor, gin = 0, rn = 0, a = 0, b = 0, an = 0, dif = 0, term = 0, pn[6];

    if (x == 0) return (0);
    if (x < 0 || p <= 0) return (-1);

    factor = (double) deterministic_exp(p * (double) deterministic_log(x) - x - g);
    if (x > 1 && x >= p) goto l30;
    /* (1) series expansion */
    gin = 1;
    term = 1;
    rn = p;
    l20:
    rn++;
    term *= x / rn;
    gin += term;

    if (term > accurate) goto l20;
    gin *= factor / p;
    goto l50;
    l30:
    /* (2) continued fraction */
    a = 1 - p;
    b = a + x + 1;
    term = 0;
    pn[0] = 1;
    pn[1] = x;
    pn[2] = x + 1;
    pn[3] = x * b;
    gin = pn[2] / pn[3];
    l32:
    a++;
    b += 2;
    term++;
    an = a * term;
    for (i = 0; i < 2; i++) pn[i + 4] = b * pn[i + 2] - an * pn[i];
    if (pn[5] == 0) goto l35;
    rn = pn[4] / pn[5];
    dif = fabs(gin - rn);
    if (dif > accurate) goto l34;
    if (dif <= accurate * rn) goto l42;
    l34:
    gin = rn;
    l35:
    for (i = 0; i < 4; i++) pn[i] = pn[i + 2];
    if (fabs(pn[4]) < overflow) goto l32;
    for (i = 0; i < 4; i++) pn[i] /= overflow;
    goto l32;
    l42:
    gin = 1 - factor * gin;

    l50:
    return (gin);
}

AbsNeighbourJoining()::CompareSeeds::CompareSeeds(
        const std::vector<numeric_t, typename op_t::Allocator> &outDistances,
        const std::vector<int64_t> &compareSeedGaps) :
        outDistances(outDistances), compareSeedGaps(compareSeedGaps) {}

AbsNeighbourJoining(bool)::CompareSeeds::operator()(int64_t seed1, int64_t seed2) const {
    return std::tie(compareSeedGaps[seed1], outDistances[seed1], seed1)
         < std::tie(compareSeedGaps[seed2], outDistances[seed2], seed2);
}

AbsNeighbourJoining(bool)::CompareHitsByCriterion::operator()(const Besthit &hit1, const Besthit &hit2) const {
    return std::tie(hit1.criterion, hit1.i, hit1.j, hit1.dist, hit1.weight)
         < std::tie(hit2.criterion, hit2.i, hit2.j, hit2.dist, hit2.weight);
}

AbsNeighbourJoining(bool)::CompareHitsByIJ::operator()(const Besthit &hit1, const Besthit &hit2) const {
    return std::tie(hit1.i, hit1.j, hit1.criterion, hit1.dist, hit1.weight)
         < std::tie(hit2.i, hit2.j, hit2.criterion, hit2.dist, hit2.weight);
}

#include "MLRefinement.tcc"

#if USE_CUDA
#include "CudaJoining.tcc"
#include "CudaLikelihood.tcc"
#include "CudaWaves.tcc"
#endif
#undef AbsNeighbourJoining
