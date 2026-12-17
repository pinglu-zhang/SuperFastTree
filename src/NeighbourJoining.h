
#ifndef VERYFASTTREE_NEIGHBOURJOINING_H
#define VERYFASTTREE_NEIGHBOURJOINING_H

#include "DistanceMatrix.h"
#include "TransitionMatrix.h"
#include "HashTable.h"
#include "GammaTree.h"
#include "Alignment.h"
#include <atomic>
#include <chrono>
#include "operations/CudaJoining.h"
#if USE_CUDA
#include "operations/CudaMinimum.h"
#include "operations/CudaLikelihood.h"
#endif
#include <cstdint>
#include <functional>
#include <vector>
#include <list>
#include <iostream>
#include <mutex>
#include "Knuth.h"


namespace veryfasttree {

    template<typename Precision, template<class> class Operations>
    class NeighbourJoining {
    public:
        typedef Operations<Precision> op_t;

        NeighbourJoining(Options &options, std::ostream &log, ProgressReport &progressReport,
                         std::vector<std::string> &seqs, int64_t nPos,
                         std::vector<std::string> &constraintSeqs, int64_t nConstraints,
                         DistanceMatrix<Precision, op_t::ALIGNMENT> &distanceMatrix,
                         TransitionMatrix<Precision, op_t::ALIGNMENT> &transmat,
                         std::unique_ptr<DiskMemory> &seq_disk, std::unique_ptr<DiskMemory> &cons_disk);

        void reportTimings() {
            auto report = [&](const char *name, double seconds) {
                log << "SFT timing " << name << " " << std::to_string(seconds) << '\n';
            };
            report("top_hits", timing.top_hits);
            report("nj", timing.nj - timing.top_hits);
            report("me_nni", timing.me_nni);
            report("me_spr", timing.me_spr);
            report("ml_len", timing.ml_len);
            report("ml_nni", timing.ml_nni);
            report("site_lk", timing.site_lk);
            report("support", timing.support);
            report("gamma", timing.gamma);
        }

        Debug statistics() const {
            Debug total;
            for (const auto &worker : counters) {
                total.add(worker);
            }
            return total;
        }

        void printDistances(std::vector<std::string> &names, std::ostream &out);

        /* ReadTree ignores non-unique leaves after the first instance.
           At the end, it prunes the tree to ignore empty children and it
           unroots the tree if necessary.
        */
        void readTree(Uniquify &unique, HashTable &hashnames, std::istream &fpInTree);

        void printNJ(std::ostream &out, std::vector<std::string> &names, Uniquify &unique, bool bShowSupport);

        /* Searches the visible set */
        void fastNJ();

        void reliabilityNJ();      /* Estimates the reliability of the joins */

        void logMLRates();

        void logTree(const std::string &format, int64_t i, std::vector<std::string> &names, Uniquify &unique);

        /* nni_stats_t is meaningless for leaves and root, so all of those entries
           will just be high (for age) or 0 (for delta)
        */
        struct NNIStats {
            int64_t age;        /* number of rounds since this node was modified by an NNI */
            int64_t subtreeAge; /* number of rounds since self or descendent had a significant improvement */
            double delta;        /* improvement in score for this node (or 0 if no change) */
            double support;     /* improvement of score for self over better of alternatives */
        };

        struct SplitCount {
            int64_t nBadSplits;
            int64_t nConstraintViolations;
            int64_t nBadBoth;
            int64_t nSplits;
            /* How much length would be reduce or likelihood would be increased by the
               best NNI we find (the worst "miss") */
            double dWorstDeltaUnconstrained;
            double dWorstDeltaConstrained;
        };

        /* One round of nearest-neighbor interchanges according to the
           minimum-evolution or approximate maximum-likelihood criterion.
           If doing maximum likelihood then this modifies the branch lengths.
           age is the # of rounds since a node was NNId
           Returns the # of topological changes performed
        */
        int64_t
        DoNNI(int64_t iRound, int64_t nRounds, bool useML, std::vector<NNIStats> &stats, double &maxDeltaCriterion);

        /* Recomputes all branch lengths by minimum evolution criterion*/
        void updateBranchLengths();

        /* Recomputes all branch lengths and, optionally, internal profiles */
        double treeLength(bool recomputeProfiles);

        void testSplitsMinEvo(SplitCount &splitcount);

        /* Sets SH-like support values if nBootstrap>0 */
        void testSplitsML(SplitCount &splitcount);

        // Try disjoint path moves on weak protein splits before the final NNI pass.
        void tryMLReattachments(const std::vector<NNIStats> &stats);

        void initNNIStats(std::vector<NNIStats> &stats);

        /* Recompute profiles going up from the leaves, using the provided distance matrix
           and unweighted joins
        */
        void recomputeProfiles(DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        /* One round of subtree-prune-regraft moves (minimum evolution) */
        void SPR(int64_t iRound, int64_t nRounds);

        /* Given a topology and branch lengths, optimize GTR rates and quickly reoptimize branch lengths
           If gtrfreq is NULL, then empirical frequencies are used
        */
        void setMLGtr(double gtrfreq[]);

        void optimizeAllBranchLengths();

        double treeLogLk(double site_loglk[]);

        /* Given a topology and branch lengths, estimate rates & recompute profiles */
        void indexColumns();
        void setMLRates();

        double totalLen();

        bool useGammaSearch() const;
        void refineGamma(int rounds, SplitCount &splits);
        void branchlengthScale();

        const std::vector<Precision, typename op_t::Allocator> &getBranchlength();

        int64_t getMaxnode();

        int64_t getRateCategories();

    private:
        typedef Precision numeric_t;

        struct Profile {
            int64_t storeLevel;
            /* alignment profile */
            numeric_t *weights;
            size_t weightsSize = 0;
            char *codes;
            /* empty if no non-constant positions, e.g. for leaves */
            numeric_t *vectors;
            size_t vectorsSize = 0;
            bool scratch = false; // worker-owned dense storage survives reset() and resizeVector()

            void allocateVectors(size_t n, bool fixed);
            void setVectorSize(size_t n, numeric_t val, bool fixed = true);

            void resizeVector(size_t n);

            int64_t nVectors;
            /* Optional -- distance to each code at each position */
            numeric_t *codeDist;
            size_t codeDistSize;
            bool codeDistDirty = false;

            void setCodeDistSize(size_t n);

            /* constraint profile */
            int64_t *nOn;
            int64_t *nOff;

            int64_t nGaps; /*precalculated in construction*/

            Profile(int64_t nPos, int64_t nConstraints, size_t reserve = 0);

            Profile(int64_t nPos, int64_t nConstraints, uintptr_t &mem, uintptr_t vmen, bool test = false);

            Profile(const Profile &ref);

            ~Profile();

            void reset();
        };

        // One quartet needs two pair posteriors and at most one triplet at a time.
        // pairLogLk and posteriorProfile share rate tables only within a worker.
        struct MLScratch {
            std::vector<int64_t> rateOffsets;
            std::vector<numeric_t> terms;
            std::vector<numeric_t, typename op_t::Allocator> products;
            std::vector<numeric_t, typename op_t::Allocator> projections;
            std::vector<char> projected;
            // Exact branch lengths recur across neighboring quartet searches.
            // A direct-mapped table bounds the storage and avoids per-row allocations.
            enum { slots = 128 };
            double length[slots];
            std::vector<numeric_t, typename op_t::Allocator> multipliers;
            Profile ab, cd, triplet;
            std::vector<numeric_t, typename op_t::Allocator> eigen1, eigen2;
            std::vector<double> same1, diff1, same2, diff2, sites;

            MLScratch(int64_t nPos, int64_t stride)
                    : ab(nPos, 0, nPos * stride), cd(nPos, 0, nPos * stride),
                      triplet(nPos, 0, nPos * stride) {
                std::fill_n(length, slots, -1.0);
            }
        };

        MLScratch &mlScratch() {
            auto &worker = mlWorkers[omp_get_thread_num()];
            if (!worker) {
                worker = make_unique2<MLScratch>(nPos, nCodeSize);
            }
            return *worker;
        }

        struct Rates {
            std::vector<numeric_t, typename op_t::Allocator> rates;    /* 1 per rate category */
            std::vector<int64_t> active;     /* only categories assigned to a position */
            std::vector<int64_t> ratecat;    /* 1 category per position */

            /* Allocate or reallocate the rate categories, and set every position
               to category 0 and every category's rate to 1.0
               If nRateCategories=0, just deallocate
            */
            Rates(int64_t nRateCategories, int64_t nPos);

            void reset(int64_t nRateCategories, int64_t nPos);
        };

        struct Children {
            int nChild = 0;
            int64_t child[3];
        };

        /* A visible node is a pair of nodes i, j such that j is the best hit of i,
           using the neighbor-joining criterion, at the time the comparison was made,
           or approximately so since then.

           Note that variance = dist because in BIONJ, constant factors of variance do not matter,
           and because we weight ungapped sequences higher naturally when averaging profiles,
           so we do not take this into account in the computation of "lambda" for BIONJ.

           For the top-hit list heuristic, if the top hit list becomes "too short",
           we store invalid entries with i=j=-1 and dist/criterion very high.
        */
        struct Besthit {
            int64_t i, j;
            numeric_t weight;        /* Total product of weights (maximum value is nPos)
                                           This is needed for weighted joins and for pseudocounts,
                                           but not in most other places.
                                           For example, it is not maintained by the top hits code */
            numeric_t dist;            /* The uncorrected distance (includes diameter correction) */
            numeric_t criterion;    /* changes when we update the out-profile or change nActive */
        };

        /* A list of these describes a chain of NNI moves in a rooted tree,
           making up, in total, an SPR move
        */
        struct SprStep {
            int64_t nodes[2];
            double deltaLength;        /* change in tree length for this step (lower is better) */
        };

        /* Keep track of hits for the top-hits heuristic without wasting memory
           j = -1 means empty
           If j is an inactive node, this may be replaced by that node's parent (and dist recomputed)
         */
        struct Hit {
            int64_t j;
            numeric_t dist;
        };

        struct TopHitsList {
            std::vector<Hit> hits;  /* the allocated and desired size; some of them may be empty */
            int64_t hitSource;        /* where to refresh hits from if a 2nd-level top-hit list, or -1 */
            int64_t age;                /* number of joins since a refresh */
        };

        enum { leafTileSize = 16 };
        struct LeafSite {
            int64_t pos;
            const double *row;
        };

        struct HitWorkspace {
            std::vector<Besthit> combined, unique;
            std::vector<LeafSite> sites;
            std::vector<int> index;
        };

        struct TopHits {
            int64_t m;             /* size of a full top hits list, usually sqrt(N) */
            int64_t q;             /* size of a 2nd-level top hits, usually sqrt(m) */
            int64_t maxnodes;
            std::vector<TopHitsList> topHitsLists; /* one per node */
            // One candidate per active ancestor, retained in original hit-list order.
            std::vector<ibool> seen;
            std::vector<Besthit> candidates, scan;
            std::vector<int64_t> inVisible;
            std::vector<HitWorkspace> workers;
            std::vector<Hit> visible;        /* the "visible" (very best) hit for each node */

            /* The top-visible set is a subset, usually of size m, of the visible set --
               it is the set of joins to select from
               Each entry is either a node whose visible set entry has a good (low) criterion,
               or -1 for empty, or is an obsolete node (which is effectively the same).
               Whenever we update the visible set, should also call UpdateTopVisible()
               which ensures that none of the topvisible set are stale (that is, they
               all point to an active node).
            */
            std::vector<int64_t> topvisible; /* nTopVisible = m * topvisibleMult */

            int64_t topvisibleAge;        /* joins since the top-visible list was recomputed */

            TopHits(const Options &options, int64_t maxnodes, int64_t m);

            TopHits();

        };

        /* Describes which switch to do */
        enum NNI {
            ABvsCD, ACvsBD, ADvsBC
        };


        struct PhaseTimer {
            using Clock = std::chrono::steady_clock;
            Clock::time_point start = Clock::now();
            double &seconds;
            explicit PhaseTimer(double &t) : seconds(t) {}
            ~PhaseTimer() { seconds += std::chrono::duration<double>(Clock::now() - start).count(); }
        };
        struct {
            double top_hits, nj, me_nni, me_spr, ml_len, ml_nni, site_lk, support, gamma;
        } timing{};
#if USE_CUDA
        std::unique_ptr<CudaJoining> gpu;
        std::unique_ptr<CudaLikelihood> likelihood;
        CudaDistanceMatrix cudaDistanceMatrix() const;
        void transferMinimum(CudaMinimum &engine, bool upload);
        CudaModel cudaModel() const;
        CudaLikelihood &cudaLikelihood();
        CudaTree cudaTree();
        std::vector<CudaBranch> cudaBranches();
        bool cudaSweep(const std::vector<numeric_t, typename op_t::Allocator> &categories,
                       std::vector<double> &site_loglk);
        std::unique_ptr<CudaQuartets> waveSearch;
        bool deviceML = false;
        std::vector<ibool> staleML;
        std::vector<int> collarML;
        CudaQuartets &cudaQuartets(int capacity, int upCapacity);
        void transferML(const std::vector<int> &nodes, bool upload);
        void hostML();
        void fetchCollar(const std::vector<ibool> &traversal);
        void publishCollar();
        bool cudaRecomputeML();
        void runCudaCuts(const std::vector<int64_t> &cuts, std::vector<ibool> &traversal, bool ml,
                         std::vector<NNIStats> *stats, int64_t &done, int64_t &changes, double &maxDelta,
                         int maxActive = 0);
        bool cudaWaves(const std::vector<int64_t> &cuts, std::vector<ibool> &traversal, bool ml,
                       std::vector<NNIStats> *stats, int64_t &done, int64_t &changes, double &maxDelta);
        void finishCudaHit(Besthit &hit, const CudaDistance &distance, int64_t active);
        void finishCudaOut(int node, const CudaDistance &distance, int64_t active);
        bool batchCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly);
        bool queueCandidates(const std::vector<Besthit> &hits, int64_t active, bool changedOnly);
        void finishCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly);
        void refreshDistances(int64_t node, int64_t active, std::vector<Besthit> &all);
#endif
        Operations<Precision> operations;
        std::ostream &log;
        Options &options;
        ProgressReport &progressReport;
        std::vector<Debug> counters;
        std::vector<std::unique_ptr<MLScratch>> mlWorkers;
        // Split a streaming row only when each worker has at least a
        // cache-sized range. Never nest a team inside a subtree worker.
        bool parallelSites() const {
            constexpr size_t blockBytes=2<<20;
            return options.threads>1 && size_t(nPos)*nCodeSize*sizeof(numeric_t)>=
                   size_t(options.threads)*blockBytes && !omp_in_parallel();
        }
        std::vector<double> distanceTerms, distanceWeights;
        std::unique_ptr<SitePatterns> columns;
        Debug &debug() { return counters[omp_get_thread_num()]; }
        /* The input */
        int64_t nSeqs;
        int64_t nPos;
        int64_t nCodeSize;

        // One job uses 16 dense protein profiles, including all three trial
        // topologies. Retain at least one job for a wider-than-budget row.
        int quartetBatchLimit() const {
            return int(std::max<int64_t>(1, (1LL << 30) / (16 * 20 * sizeof(double) * nPos)));
        }
        DistanceMatrix<Precision, op_t::ALIGNMENT> &distanceMatrix; /* a ref, not set if using %identity distance */
        TransitionMatrix<Precision, op_t::ALIGNMENT> &transmat; /* a ref, not set for Jukes-Cantor */
        /* Topological constraints are represented for each sequence as binary characters
           with values of '0', '1', or '-' (for missing data)
           Sequences that have no constraint may have a NULL string
        */
        int64_t nCons;

        /* The profile data structures */
        int64_t maxnode;            /* The next index to allocate */
        int64_t maxnodes;            /* Space allocated in data structures below */
        std::unique_ptr<DiskMemory> diskProfiles;
        std::vector<DynDiskMemory> diskProfileVectors;
        std::vector<Profile> profiles; /* Profiles of leaves and intermediate nodes */
        std::vector<numeric_t, typename op_t::Allocator> diameter;    /* To correct for distance "up" from children (if any) */
        std::vector<numeric_t, typename op_t::Allocator> varDiameter; /* To correct variances for distance "up" */
        std::vector<numeric_t, typename op_t::Allocator> selfdist;    /* Saved for use in some formulas */
        std::vector<numeric_t, typename op_t::Allocator> selfweight;  /* Saved for use in some formulas */

        /* Average profile of all active nodes, the "outprofile"
         * If all inputs are ungapped, this has weight 1 (not nSequences) at each position
         * The frequencies all sum to one (or that is implied by the eigen-representation)
         */
        Profile outprofile;
        // Raw distances for BIONJ have the same lifetime as outDistances.
        struct OutHit { numeric_t dist, weight; };
        std::vector<OutHit> outHits;
        double totdiam;

        /* We sometimes use stale out-distances, so we remember what nActive was  */
        std::vector<numeric_t, typename op_t::Allocator> outDistances;        /* Sum of distances to other active (parent==-1) nodes */
        std::vector<int64_t> nOutDistActive;        /* What nActive was when this outDistance was computed */

        /* the inferred tree */
        int64_t root;                   /* index of the root. Unlike other internal nodes, it has 3 children */
        std::vector<int64_t> parent;    /* -1 or index of parent */
        std::vector<Children> child;
        std::vector<numeric_t, typename op_t::Allocator> branchlength;   /* Distance to parent */
        std::vector<numeric_t, typename op_t::Allocator> support;        /* 1 for high-confidence nodes */

        /* auxilliary data for maximum likelihood (defaults to 1 category of rate=1.0) */
        Rates rates;

        double logCorrect(double dist);

        /* Print topology using node indices as node names */
        void printNJInternal(std::ostream &out, bool useLen);

        void seqsToProfiles(std::vector<std::string> &seqs, std::vector<std::string> &constraintSeqs,
                            std::unique_ptr<DiskMemory> &seq_disk, std::unique_ptr<DiskMemory> &cons_disk);

        /* This recomputes the criterion, or returns false if the visible node
           is no longer active.
        */
        bool getVisible(int64_t nActive, TopHits &tophits, int64_t iNode, Besthit &visible);

        int64_t activeAncestor(int64_t iNode);

        /* Compute the constraint penalty for a join. This is added to the "distance"
           by SetCriterion */
        int64_t joinConstraintPenalty(int64_t node1, int64_t node2);

        int64_t joinConstraintPenaltyPiece(int64_t node1, int64_t node2, int64_t iConstraint);

        /* Helper function for computing the number of constraints violated by
           a split, represented as counts of on and off on each side */
        int64_t splitConstraintPenalty(int64_t nOn1, int64_t nOff1, int64_t nOn2, int64_t nOff2);

        /* Reports the (min. evo.) support for the (1,2) vs. (3,4) split
           col[iBoot*nPos+j] is column j for bootstrap iBoot
        */
        double splitSupport(Profile &p1, Profile &p2, Profile &p3, Profile &p4, const std::vector<int64_t> &col);

        /* Pick columns for resampling, stored as returned_vector[iBoot*nPos + j] */
        void resampleColumns(std::vector<int64_t> &col);

        /* outProfile() computes the out-profile,
         * Profile_t can be Profile or Profile*
         * */
        template<typename Profile_t>
        void outProfile(Profile &out, std::vector<Profile_t> &_profiles, int64_t nProfiles);

        void updateOutProfile(Profile &out, Profile &old1, Profile &old2, Profile &_new, int64_t nActiveOld);

        /* Use out-profile and NJ->totdiam to recompute out-distance for node iNode
           Only does this computation if the out-distance is "stale" (nOutDistActive[iNode] != nActive)
           Note "IN/UPDATE" for NJ always means that we may update out-distances but otherwise
           make no changes.
        */
        void setOutDistance(int64_t iNode, int64_t nActive);
        void finishOutDistance(int64_t iNode, int64_t nActive, const Besthit &dist);

        /* Always sets join->criterion; may update NJ->outDistance and NJ->nOutDistActive,
           assumes join's weight and distance are already set,
           and that the constraint penalty (if any) is included in the distance
        */
        void setCriterion(int64_t nActive, Besthit &join);

        /* Computes weight and distance (which includes the constraint penalty)
           and then sets the criterion (maybe update out-distances)
        */
        void setDistCriterion(int64_t nActive, Besthit &join);

        /* If join->i or join->j are inactive nodes, replaces them with their active ancestors.
           After doing this, if i == j, or either is -1, sets weight to 0 and dist and criterion to 1e20
              and returns false (not a valid join)
           Otherwise, if i or j changed, recomputes the distance and criterion.
           Note that if i and j are unchanged then the criterion could be stale
           If bUpdateDist is false, and i or j change, then it just sets dist to a negative number
        */
        bool updateBestHit(int64_t nActive, Besthit &join, bool bUpdateDist);

        /* Returns the resulting log likelihood. Optionally returns whether other
           topologies should be abandoned, based on the difference between AB|CD and
           the "star topology" (AB|CD with a branch length of MLMinBranchLength) exceeding
           closeLogLkLimit.
           If bStarTest is passed in, it only optimized the internal branch if
           the star test is true. Otherwise, it optimized all 5 branch lengths
           in turn.
         */
        double MLQuartetOptimize(Profile &pA, Profile &pB, Profile &pC, Profile &pD, double branch_lengths[5],
                                 bool *pStarTest, double *site_likelihoods);

        /* Returns the resulting log likelihood */
        double MLPairOptimize(Profile &pA, Profile &pB, double *branch_length);

        /* Returns the number of steps considered, with the actual steps in steps[]
           Modifies the tree by this chain of NNIs
        */
        int64_t findSPRSteps(int64_t node, int64_t parent, /* sibling or parent of node to NNI to start the chain */
                             std::unique_ptr<Profile> upProfiles[], SprStep steps[], bool bFirstAC);

        /* Undo a single NNI */
        void unwindSPRStep(SprStep &step, std::unique_ptr<Profile> upProfiles[]);

        /* Update the profile of node and its ancestor, and delete nearby out-profiles */
        void updateForNNI(int64_t node, std::unique_ptr<Profile> upProfiles[], bool useML);

        /* Sets NJ->parent[newchild] and replaces oldchild with newchild
           in the list of children of parent
        */
        void replaceChild(int64_t parent, int64_t oldchild, int64_t newchild);

        /* only handles leaf sequences */
        int64_t nGaps(int64_t i);

        /* node is the parent of AB, sibling of C
           node cannot be root or a leaf
           If node is the child of root, then D is the other sibling of node,
           and the 4th profile is D's profile.
           Otherwise, D is the parent of node, and we use its upprofile
           Call this with profiles=NULL to get the nodes, without fetching or
           computing profiles
        */
        void setupABCD(int64_t node, Profile *profiles4[4], std::unique_ptr<Profile> upProfiles[], int64_t nodeABCD[4],
                       bool useML);

        int64_t sibling(int64_t node); /* At root, no unique sibling so returns -1 */
        void rootSiblings(int64_t node, /*OUT*/int64_t sibs[2]);

        /* JC probability of nucleotide not changing, for each rate category */
        void pSameVector(double length, std::vector<double> &pSame);

        /* JC probability of nucleotide not changing, for each rate category */
        void pDiffVector(std::vector<double> &pSame, std::vector<double> &pDiff);

        /* expeigen[iRate*nCodes + j] = exp(length * rate iRate * eigenvalue j) */
        void expEigenRates(double length, std::vector<numeric_t, typename op_t::Allocator> &expeigenRates);
        numeric_t *cachedEigenRates(MLScratch &work, double length);
        void fillEigenRates(double length, numeric_t *expeigenRates);

        /* E.g. GET_FREQ(profile,iPos,iVector)
           Gets the next element of the vectors (and updates iVector), or
           returns NULL if we didn't store a vector
        */
        inline numeric_t *getFreq(Profile &p, int64_t &i, int64_t &ivector);

        /* Adds (or subtracts, if weight is negative) fIn/codeIn from fOut
           fOut is assumed to exist (as from an outprofile)
           do not call unless weight of input profile > 0
         */
        void addToFreq(numeric_t fOut[], double weight, int64_t codeIn, numeric_t fIn[]);

        void addToFreq(numeric_t fOut[], double weight, int64_t codeIn, numeric_t fIn[],
                       DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        /* Divide the vector (of length nCodes) by a constant
           so that the total (unrotated) frequency is 1.0
        */
        void normalizeFreq(numeric_t freq[]);

        void normalizeFreq(numeric_t freq[], DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        // The out-profile has one dense vector per site.
        void setCodeDist(Profile &profile, int64_t site);
        void codeDistances(numeric_t *f, numeric_t *dist);
        struct ScanSite {
            numeric_t *freq;
            const numeric_t *scores;
            numeric_t weight;
            int64_t pos;
        };
        struct ScanRow {
            std::vector<ScanSite> sites;
            std::vector<numeric_t> scores;
        };
        void prepareScan(int64_t node, int64_t count, ScanRow &scan);
        void scanDistance(int64_t nActive, Besthit &hit, const ScanRow &scan);

        void scanFour(int64_t nActive, Besthit *const hits[4], const ScanRow &scan);
        void finishScan(int64_t nActive, Besthit &hit, double sum, double total);
        void prepareOutDistances(int64_t queries);

        int64_t packedOffset(const Profile &profile, int64_t begin) const;

        void averageSite20(numeric_t *out, const Profile &x, const Profile &y, int64_t i,
                           int64_t jx, int64_t jy, double a, double b,
                           DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        /* f1 can be NULL if code1 != NOCODE, and similarly for f2
           Or, if (say) weight1 was 0, then can have code1==NOCODE *and* f1==NULL
           In that case, returns an arbitrary large number.
        */
        double profileDistPiece(int64_t code1, int64_t code2, numeric_t f1[], numeric_t f2[], numeric_t codeDist2[]);

        // Each row of the multiplicity table contains one count per replicate.
        double SHSupport(const double *bootCounts, const double loglk[3], double *site_likelihoods);

        /* ProfileDist and SeqDist only set the dist and weight fields
           If using an outprofile, use the second argument of ProfileDist
           for better performance.

           These produce uncorrected distances.
        */
        void profileDist(Profile &profile1, Profile &profile2, Besthit &hit);

        /* P(A & B | len) = P(B | A, len) * P(A)
           If site_likelihoods is present, multiplies those values by the site likelihood at each point
           (Note it does not handle underflow)
         */
        double pairLogLk(Profile &p1, Profile &p2, double length, double site_likelihoods[]);

        /* Computes all pairs of profile distances, applies pseudocounts
           if pseudoWeight > 0, and applies log-correction if logdist is true.
           The lower index is compared to the higher index, e.g. for profiles
           A,B,C,D the comparison will be as in quartet_pair_t
        */
        enum QuartetPair {
            qAB, qAC, qAD, qBC, qBD, qCD
        };

        struct QuartetOpt {
            int64_t nEval = 0;
            Profile *pair1, *pair2;
            MLScratch *prepared;
        };

        void preparePair(QuartetOpt &qo, Profile &a, Profile &b);
        double preparedPairLogLk(QuartetOpt &qo, double length);

        double pairNegLogLk(double x, QuartetOpt &qo);

        struct GtrOpt {
            double freq[4];
            double rates[6];
            int64_t iRate;            /* which rate to set x from */
        };

        /* Returns -log_likelihood for the tree with the given rates
           data must be a gtr_opt_t and x is used to set rate iRate
           Does not recompute profiles -- assumes that the caller will
        */
        double GTRNegLogLk(double x, GtrOpt &data);

        /* Branch lengths for 4-taxon tree ((A,B),C,D); I means internal */
        enum QuartetLength {
            LEN_A, LEN_B, LEN_C, LEN_D, LEN_I
        };

        void correctedPairDistances(Profile *profiles[], int nProfiles, double distances[6]);

        void finishPairDistances(const Besthit hit[], int nProfiles, double distances[6]);

        /* output is indexed by nni_t
           To ensure good behavior while evaluating a subtree-prune-regraft move as a series
           of nearest-neighbor interchanges, this uses a distance-ish model of constraints,
           as given by PairConstraintDistance(), rather than
           counting the number of violated splits (which is what VeryFastTree does
           during neighbor-joining).
           Thus, penalty values may well be >0 even if no constraints are violated, but the
           relative scores for the three NNIs will be correct.
         */
        void quartetConstraintPenalties(Profile *profiles[4], double penalty[3]);

        double pairConstraintDistance(int64_t nOn1, int64_t nOff1, int64_t nOn2, int64_t nOff2);

        /* the split is consistent with the constraint if any of the profiles have no data
           or if three of the profiles have the same uniform value (all on or all off)
           or if AB|CD = 00|11 or 11|00 (all uniform)
         */
        bool splitViolatesConstraint(Profile *profiles[4], int64_t iConstraint);

        /* If false, no values were set because this constraint was not relevant.
           output is for the 3 splits
        */
        bool quartetConstraintPenaltiesPiece(Profile *profiles[4], int64_t iConstraint, double piece[3]);

        void seqDist(char codes1[], char codes2[], Besthit &hit);


        /* Set a node's profile from its children.
           Deletes the previous profile if it exists
           Use -1.0 for a balanced join
           Fails unless the node has two children (e.g., no leaves or root)
        */
        void setProfile(int64_t node, double weight1);

        /* AverageProfile is used to do a weighted combination of nodes
           when doing a join. If weight is negative, then the value is ignored and the profiles
           are averaged. The weight is *not* adjusted for the gap content of the nodes.
           Also, the weight does not affect the representation of the constraints
        */
        void averageProfile(Profile &out, Profile &profile1, Profile &profile2, double weight1);

        void averageProfile(Profile &out, Profile &profile1, Profile &profile2, double weight1,
                            DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        /* PosteriorProfile() is like AverageProfile() but it computes posterior probabilities
           rather than an average
        */
        void posteriorProfile(Profile &out, Profile &profile1, Profile &profile2, double len1, double len2);

        void readTreeRemove(std::vector<int64_t> &parents, std::vector<Children> &children, int64_t node);

        /* A token is one of ():;, or an alphanumeric string without whitespace
            Any whitespace between tokens is ignored */
        bool readTreeToken(std::istream &fpInTree, std::string &buf);

        void
        readTreeAddChild(int64_t parent, int64_t child, std::vector<int64_t> &parents, std::vector<Children> &children);

        void readTreeMaybeAddLeaf(int64_t parent, std::string &name, HashTable &hashnames, Uniquify &unique,
                                  std::vector<int64_t> &parents, std::vector<Children> &children);

        void readTreeError(const std::string &err, const std::string &token);

        /* returns new node, or -1 if nothing left to do. Use root for the first call.
           Will return every node and then root.
           Uses postorder tree traversal (depth-first search going down to leaves first)
           Keeps track of which nodes are visited, so even after an NNI that swaps a
           visited child with an unvisited uncle, the next call will visit the
           was-uncle-now-child. (However, after SPR moves, there is no such guarantee.)

           If pUp is not NULL, then, if going "back up" through a previously visited node
           (presumably due to an NNI), then it will return the node another time,
           with *pUp = true.
        */
        int64_t traversePostorder(int64_t lastnode, std::vector<ibool> &traversal, bool *pUp, int64_t branchRoot);

        Profile *getUpProfile(std::unique_ptr<Profile> upProfiles[], int64_t outnode, bool useML);

        /* Recomputes the profile for a node, presumably to reflect topology changes
           If bionj is set, does a weighted join -- which requires using upProfiles
           If useML is set, computes the posterior probability instead of averaging
         */
        void recomputeProfile(std::unique_ptr<Profile> upProfiles[], int64_t node, int64_t useML);

        // Bit positions mark unambiguous states in a round's Fitch reconstruction.
        struct GapBlock {
            uint64_t boundary, match;
        };
        std::vector<GapBlock> gapDown, gapUp;
        void gapProfiles();
        void gapScores(int64_t node, const int64_t ids[4], double votes[3]) const;

        // Reused only while a site-rate sweep holds the topology fixed.
        struct TreeLikelihoodWork {
            std::vector<int64_t> nodes, ready;
            std::unique_ptr<std::atomic<int>[]> pending;
            std::vector<double> rows, contributions, product;
        };

        double treeLogLk(double site_loglk[], TreeLikelihoodWork &work);

        void recomputeMLProfiles();

        void collectLikelihoodNodes(TreeLikelihoodWork &work);

        void recomputeMLProfiles(TreeLikelihoodWork &work);

        /* If bionj is set, computes the weight to be given to A when computing the
           profile for the ancestor of A and B. C and D are the other profiles in the quartet
           If bionj is not set, returns -1 (which means unweighted in AverageProfile).
           (A and B are the first two profiles in the array)
        */
        double quartetWeight(Profile *profiles[4]);

        /* Returns a list of nodes, starting with node and ending with root */
        void pathToRoot(int64_t node, std::vector<int64_t> &path);

        /* The allhits list contains the distances of the node to all other active nodes
           This is useful for the "reset" improvement to the visible set
           Note that the following routines do not handle the tophits heuristic
           and assume that out-distances are up to date.
        */
        void setBestHit(int64_t node, int64_t nActive, Besthit &bestjoin, Besthit allhits[]);

        void exhaustiveNJSearch(int64_t nActive, Besthit &bestjoin);

        /* Searches the visible set */
        void fastNJSearch(int64_t nActive, std::vector<Besthit> &visible, Besthit &bestjoin);

        /* Subroutines for handling the tophits heuristic */

        void compactLeaf(int64_t node, const double lookup[][NOCODE + 1], std::vector<LeafSite> &sites);
        void finishLeafHit(int64_t seed, int64_t other, double top, int64_t used, Besthit &hit);
        void scoreLeaf(int64_t seed, int64_t other, const std::vector<LeafSite> &sites, Besthit &hit);
        void scanLeafTile(int64_t seed, int64_t first, const char *tile,
                          const std::vector<LeafSite> &sites, Besthit hits[],
                          const Besthit *targets = nullptr, int64_t limit = 0);

        /* Before we do any joins -- sets tophits and visible
           NJ may be modified by setting out-distances
         */
        void setAllLeafTopHits(TopHits &tophits);

        /* Find the best join to do. */
        void topHitNJSearch(int64_t nActive, TopHits &tophits, Besthit &bestjoin);

        /* Returns the best hit within top hits
           NJ may be modified because it updates out-distances if they are too stale
           Does *not* update visible set
        */
        void getBestFromTopHits(int64_t iNode, int64_t nActive, TopHits &tophits, Besthit &bestjoin);

        /* visible set is modifiable so that we can reset it more globally when we do
           a "refresh", but we also set the visible set for newnode and do any
           "reset" updates too. And, we update many outdistances.
         */
        void prepareJoinedHits(int64_t newnode, int64_t nActive, TopHits &tophits);
        void topHitJoin(int64_t newnode, int64_t nActive, TopHits &tophits);

        /* Sort the input besthits by criterion
           and save the best nOut hits as a new array in top_hits_lists
           Does not update criterion or out-distances
           Ignores (silently removes) hit to self
           Saved list may be shorter than requested if there are insufficient entries
        */
        void sortSaveBestHits(int64_t iNode, std::vector<Besthit> &besthits, int64_t nIn, int64_t nOut,
                              TopHits &tophits, bool sort = true);

        /* Given candidate hits from one node, "transfer" them to another node:
           Stores them in a new place in the same order
           searches up to active nodes if hits involve non-active nodes
           If a compact leaf is supplied, this recomputes distance and criterion
           (and ensures that out-distances are updated); otherwise
           it sets dist to -1e20 and criterion to 1e20

         */
        void transferBestHits(int64_t nActive, int64_t iNode, std::vector<Besthit> &oldhits, int64_t nOldHits,
                              Besthit newhits[], const std::vector<LeafSite> *sites);

        /* Create best hit objects from 1 or more hits. Do not update out-distances or set criteria */
        void hitsToBestHits(std::vector<Hit> &hits, int64_t iNode, Besthit newhits[]);

        void hitToBestHit(int64_t i, Hit &hit, Besthit &out);

        /* Given a set of besthit entries,
           look for improvements to the visible set of the j entries.
           Updates out-distances as it goes.
           Also replaces stale nodes with this node, because a join is usually
           how this happens (i.e. it does not need to walk up to ancestors).
           Note this calls UpdateTopVisible() on any change
        */
        void updateVisible(int64_t nActive, std::vector<Besthit> &tophitsNode, TopHits &tophits);

        /* Update the top-visible list to perhaps include this hit (O(sqrt(N)) time) */
        void updateTopVisible(int64_t nActive, int64_t iNode, Hit &hit, TopHits &tophits);

        /* Recompute the top-visible subset of the visible set */
        void resetTopVisible(int64_t nActive, TopHits &tophits);

        /* Make a shorter list with only unique entries.
           Replaces any "dead" hits to nodes that have parents with their active ancestors
           and ignores any that become dead.
           scoreBestHits updates the criteria after deduplication.
           work.index is a worker-private map from active partner to unique entry.
        */
        void uniqueBestHits(int64_t nActive, HitWorkspace &work);
        void scoreBestHits(int64_t nActive, std::vector<Besthit> &out, const CudaDistance *row = nullptr);

        /* The three internal branch lengths or log likelihoods*/
        enum NNI chooseNNI(Profile *profiles[4], double criteria[3]);

        NNI scoreNNI(Profile *profiles[4], const double d[6], double criteria[3]);

        /* length[] is ordered as described by quartet_length_t, but after we do the swap
           of B with C (to give AC|BD) or B with D (to get AD|BC), if that is the returned choice
           bFast means do not consider NNIs if AB|CD is noticeably better than the star topology
           (as implemented by MLQuartetOptimize).
           If there are constraints, then the constraint penalty is included in criteria[]
        */
        enum NNI
        MLQuartetNNI(Profile *profiles[4], double criteria[3], /* The three potential quartet log-likelihoods */
                     numeric_t length[5], bool bFast, const double votes[3]);

        double MLQuartetLogLk(Profile &pA, Profile &pB, Profile &pC, Profile &pD, double branchLengths[5],
                              double siteLikelihoods[]);

        struct Siteratelk {
            double mult;            /* multiplier for the rates / divisor for the tree-length */
            double alpha;
            numeric_t *rates;
            double *site_loglk;
            const double *max_loglk;
            const double *exp_rel;
            double *unique_out;
            int64_t n_unique;
        };

        double gammaLogLk(Siteratelk &s, double gamma_loglk_sites[]);

        /* Input site_loglk must be for each rate. Note that VeryFastTree does not reoptimize
           the branch lengths under the Gamma model -- it optimizes the overall scale.
           Reports the gamma log likelihhod (and logs site likelihoods if fpLog is set),
           and reports the rescaling value.
        */
        double
        rescaleGammaLogLk(std::vector<numeric_t, typename op_t::Allocator> &rates, std::vector<double> &site_loglk);

        /* P(value<=x) for the gamma distribution with shape parameter alpha and scale 1/alpha */
        double pGamma(double x, double alpha);

        double incompleteGamma(double x, double alpha, double ln_gamma_alpha);

        double lnGamma(double alpha);

        /* Returns a set of nRateCategories potential rates; the caller must free it */
        void MLSiteRates(std::vector<numeric_t, typename op_t::Allocator> &rates);

        // Returns log likelihoods in rate-major order. Overwrites internal profiles.
        // setMLRates rebuilds them under CAT. The final Gamma sweep needs no further profiles.
        void MLSiteLikelihoodsByRate(std::vector<numeric_t, typename op_t::Allocator> &rates,
                                     std::vector<double> &site_loglk);

        /*
         * Splits the tree in partitions to perform a parallel computing
         *
         *  readTree                    level-1     parallelTraverse
         *  reliabilityNJ               level-1     treePartitioning(0)
         *  recomputeProfiles           level-1     parallelTraverse
         *  recomputeMLProfiles         level-1     bottom-up node dependencies
         *  optimizeAllBranchLengths    level-3     treePartitioning(1)
         *  treeLogLk                   level-3     postorder batches
         *  DoNNI                       level-2     treePartitioning(2)
         *  SPR                         level-4     treePartitioning(options.maxSPRLength + 2)
         *  updateBranchLengths         level-1     treePartitioning(0)
         *  treeLength                  level-1     parallelTraverse
         *  testSplitsMinEvo            level-1     treePartitioning(0)
         *  testSplitsML                level-1     bounded top-down batches
        */
        std::vector<int64_t> treePartitioning(int penalty);

        std::list<std::vector<int64_t>> parallelTraverse();

        void forEachSubtree(const std::vector<int64_t> &subtrees,
                            const std::function<void(int64_t, std::unique_ptr<Profile> *)> &visit);

        void mergeSplitCounts(SplitCount &total, const SplitCount &part);

        void printVisualTree(int node, bool isFirst = false, const std::string &prefix = "");


        void applyNNI(int64_t node, const int64_t ids[4], NNI choice, bool useML, numeric_t newlength[5],
                      const double criteria[3], std::vector<NNIStats> &stats, int64_t &nNNIThisRound,
                      double &dMaxDelta);
        inline void traverseNNI(int64_t &iDone, int64_t iRound, int64_t nRounds, int64_t &nNNIThisRound, bool useML,
                                std::vector<NNIStats> &stats, double &dMaxDelta, int64_t node,
                                std::unique_ptr<Profile> upProfiles[], std::vector<ibool> &traversal,
                                const std::function<void()> &showlog);

        bool insideSPR(int64_t move, int64_t cut);
        struct SPRWorkspace {
            std::vector<uint64_t> nodeID, upID;
            std::vector<int64_t> version, slot, changed;
        };
        void balancedSPR(int64_t iRound, int64_t nRounds, const std::vector<int64_t> &order,
                         std::unique_ptr<Profile> upProfiles[], int64_t cut, std::vector<ibool> &finished,
                         SPRWorkspace &work);
        void serialSPR(int64_t iRound, int64_t nRounds, const std::vector<int64_t> &order,
                       std::unique_ptr<Profile> upProfiles[], int64_t cut, std::vector<ibool> &finished);

        inline void traverseRecomputeProfiles(int64_t node, DistanceMatrix<Precision, op_t::ALIGNMENT> &dmat);

        inline void traverseRecomputeMLProfiles(int64_t node);

        inline double traverseTreeLogLk(int64_t node, double *site_likelihood);

        void testSplitML(int64_t node, SplitCount &splitcount, std::unique_ptr<Profile> upProfiles[],
                         double loglk[3], double *site_likelihoods);
        void recordSplitML(SplitCount &splitcount, const double loglk[3], Profile *profiles4[4]);

        inline void traverseOptimizeAllBranchLengths(int64_t &iDone, int64_t &iDoneT, int64_t node,
                                                     std::unique_ptr<Profile> upProfiles[],
                                                     std::vector<ibool> &traversal);

        inline void traverseTreeLength(int64_t node);

        inline void traverseUpdateBranchLengths(int64_t node, std::unique_ptr<Profile> upProfiles[],
                                                std::vector<ibool> &traversal);

        inline void traverseTestSplitsMinEvo(int64_t node, SplitCount &splitcount,
                                             std::unique_ptr<Profile> upProfiles[], std::vector<ibool> &traversal);

        inline void traverseReliabilityNJ(int64_t &iDone, int64_t &iDoneT, int64_t node,
                                          const std::vector<int64_t> &col, std::unique_ptr<Profile> upProfiles[],
                                          std::vector<ibool> &traversal);

        /* One-dimensional minimization using brent's function, with
        a fractional and an absolute tolerance */
        template<typename Function, typename Data>
        double onedimenmin(double xmin, double xguess, double xmax, Function f, Data &data, double ftol, double atol,
                           double &fx, double &f2x);

        /************************Sort comparators************************/

        /* Helper function for sorting in SetAllLeafTopHits,
           and the global variables it needs
        */
        struct CompareSeeds {
            const std::vector<numeric_t, typename op_t::Allocator> &outDistances;
            const std::vector<int64_t> &compareSeedGaps;

            CompareSeeds(const std::vector<numeric_t, typename op_t::Allocator> &outDistances,
                         const std::vector<int64_t> &compareSeedGaps);

            bool operator()(int64_t seed1, int64_t seed2) const;
        };

        struct CompareHitsByCriterion {
            bool operator()(const Besthit &hit1, const Besthit &hit2) const;
        };

        struct CompareHitsByIJ {
            bool operator()(const Besthit &hit1, const Besthit &hit2) const;
        };

    };
}

#include "NeighbourJoining.tcc"

#endif
