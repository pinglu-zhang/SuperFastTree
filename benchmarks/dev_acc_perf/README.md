# 5K accuracy and performance on dev

**2026-12-15 · RVMT-Twin and LucaProt-Twin v2.1 · 22 paired alignments**

TreeAcc rose on all 14 development alignments and all 8 held-out alignments.
Mean TreeAcc went from **76.640% to 77.923%** on r1 and from **73.828% to
74.954%** on r2. Across all 22 alignments the mean increase was **1.226
percentage points**. Each alignment gets equal weight. Two r2 alignments
per quadrant give limited evidence about other replicates.

* [Complete tables](results.md) include every accuracy metric, Gamma20 log
  likelihood, process wall time and quadrant means. The [baseline](baseline.tsv)
  and [dev](final.tsv) records include exact input, binary and tree hashes.
* [Screen summary](screens.tsv) and [100 development runs](ablations.tsv)
  cover the 22 experimental variants. [Independent patches](trials.tar.gz)
  reproduce their changes against the pre-change source tree.
* [Timing and profile comparisons](timing.md), [parity checks](parity.tsv)
  and [test logs](tests.txt) document the performance and correctness checks.
  [Reproduction instructions](REPRODUCE.md) describe both hosts.

## Accuracy and tradeoffs

The primary endpoint is the fraction of true nontrivial splits recovered.
The evaluator uses the smaller side of each split to assign the three
size bands. On both suites T denotes `true_msa_f90.afa` and S denotes
`sm_none0_gap90.afa`. The scorer uses the staged metadata only after tree
inference finishes. RVMT has Phylum F1 and LucaProt has the Backbone and
Boundary metrics.

Shallow recall rose in every case. Mid recall rose in 17 of 22. Gamma20
log likelihood improved in 21 of 22. The largest loss in deep recall occurred
on LucaProt standard r2 TrueMSA, which recovered 10 of 31 deep splits
after recovering 16 at baseline. That same alignment lost four backbone
splits and 65.458 Gamma log-likelihood units. LucaProt SuperMUSCLE
recovered zero deep splits on both builds. A better overall tree score
does not establish better recovery of every large clade.

## Selection on r1

The common starting tree was `82c6cf3b3ee98bf41d7a76817cedc112dd364640`,
at commit `efe0433` locally and `7c62370` on gpu1. The implementation commits
`abafc7d` locally and `0140a77` on gpu1 share Git tree
`8de0d5d99a3e3073f5e0047f2c8086679137b98d`. The 22 baseline cases
were scored first. Development used only r1. Two-case screens covered
LucaProt standard, four-case screens added RVMT L2 and eight-case screens
also included LucaProt hard and stress. Each setting included both sources.
Two combinations ran on all 14 development alignments. The last four
numeric columns in [screens.tsv](screens.tsv) are mean TreeAcc changes
from baseline in percentage points for the tested subset. Blank cells
mean that the screen did not cover that quadrant. Screen timings span
different machines, thread counts and overlapping jobs.

1. Early CAT after one uniform length pass helped both RVMT inputs.
   Direct estimation from ME lengths, rate refresh after round two or
   before the final pass, a Gamma shape of 1.5 and the quantized posterior
   mean did not consistently improve those results. The retained model
   keeps the original category spacing and prior.
2. We tested stationary-normalized LG distances, an ME pseudocount,
   NJ overlap shrinkage, variance-weighted joining, alternate partition
   penalties and an additional rate-weighted ME-SPR pass. Some helped
   individual cases. The LG distance combination lost ground on both
   RVMT L2 inputs relative to the selected combination. The BIONJ screen
   covered joining only because full variance weighting changes the SPR
   execution path. The retained build leaves NJ, ME and SPR weighting
   unchanged. Partitioned passes already revisit the upper tree.
3. A full parsimony step per gap opening gained 1.196 and 3.582 points
   on the two true alignments but lost 0.324 and 0.240 on SuperMUSCLE.
   Counting both ends and bounding the vote preserved gains on noisy inputs.
   On all of r1, the bounded combination raised the LucaProt TrueMSA gain
   from 0.264 to 0.689 points relative to early CAT with two-edge moves.
   The RVMT SuperMUSCLE gain changed from 1.091 to 1.076 points.
4. The selected combination was `symtieescape`. Its 14 development trees
   matched the frozen CUDA release exactly. The binary SHA-256 was
   `6a3d08cbbf31264946085a30fa83da08ebb8545c5773b34158e6bebd124e61bb`.
   Validation used that build without further parameter or model selection.
   These screens compare a finite set of candidates and do not establish
   a global optimum.

## Retained algorithm

The usual `-lg -gamma -double-precision -threads T -out TREE MSA` invocation
runs these changes automatically. There are no additional options.

* Protein CAT refinement fits uniform-rate lengths on the ME topology,
  calls `setMLRates` and refits lengths before the first ML-NNI round.
  The rate sweep skips a redundant restoration of internal profiles.
  CAT assignment already rebuilds the profiles and the Gamma sweep ends
  the likelihood calculation.
* For unconstrained, multirate proteins, a bit-packed Fitch reconstruction
  records both boundaries of each internal gap. Terminal missing sequence,
  gap extensions and ambiguous Fitch sets abstain. Each 2:2 character
  votes for a split. A topology with v votes receives a bonus of
  `treeLogLkDelta * v / (1 + v)` after fitting lengths. This bounds the
  change in ranking to below 0.1 log-likelihood units. The same values
  reach the SIMD and CUDA quartet comparisons. Reported likelihoods
  exclude these bonuses. The reconstruction is a round-start snapshot,
  so an earlier swap can leave local evidence stale until the next round.
  The input parser treats unknown residues like gaps. The 22 alignments
  contain the 20 standard residues and gaps only.
* Before the final ML-NNI reset, adjacent weak splits are candidates for
  a radius-two move. The stronger edge must have support at most 5 and
  the weaker at most 0.1 in local log-likelihood units. Three collapsed
  pairs per target use the pair likelihood and the existing optimized
  quartet scorer. Proposals must beat the current topology and evaluated
  single swaps by more than 0.1. Deterministic ordering resolves conflicts.
  A full-tree CAT likelihood check accepts or rolls back the disjoint
  **batch**. It does not refit the entire tree separately for each move.
  Across [22 passes](moves.tsv) the search examined 7,021 candidate pairs
  and kept 347 moves. All 22 batches improved fixed-rate tree likelihood.

## Determinism and testing

The matrix covers CUDA, AUTO, AVX-512, AVX2 and NONE at 1, 4, 8, 16 and
32 threads, with AVX-512 at 1 and 16 repeated on the other host.
All 108 outputs matched exactly within input. This includes every one
of the 48 specifically requested configurations. The runner hashes the
unmodified Newick bytes with `sha256sum`, cross-checks with Python's
SHA-256 and verifies the banner, thread count and Gamma likelihood.
AUTO selected CUDA on gpu1. The ordinary command without `-ext` selected
AVX-512 on the CPU-only WSL build.

| r1 input | SHA-256 of dev Newick |
| --- | --- |
| LucaProt standard TrueMSA | `91ad6420e795850b3f3c5a4541c6ea3bb75ffe4c9a060b0cdafe9ad1127946fa` |
| LucaProt standard SuperMUSCLE | `0811334864c4d5da492dc6c61142b55cad8b1e0c2c44f82291ae14b98c0cdb2e` |
| RVMT L2 TrueMSA | `3e8fcc8e4707e4370e81e628a941de025d4f4c8f35ecdbb1c70d5ac822150f0e` |
| RVMT L2 SuperMUSCLE | `3e543538a4697d34cd64eee16d60305eb239eca539e682699f4606ac7477051b` |

All 8 gpu1 and 3 WSL release CTest executions passed. The CPU tests
also passed under ASan and UBSan. A full 5K LucaProt standard r1
SuperMUSCLE run with those sanitizers and leak detection at 12 threads
finished without diagnostics and matched the release hash. The three
CPU tests appear in both release builds. The sanitizer check covers host
code. CUDA correctness used backend comparisons and the CUDA tests.

## Performance and limits

The four-input, serial 16-thread comparison on the RTX PRO 6000 and Xeon
Platinum 8558P favored CUDA on every input. The dev totals were 68.13 s
on CUDA and 81.50 s on AVX-512, a 1.20× speedup. Relative to the
corresponding baseline totals, wall time rose 6.6% and 13.3%. WSL on
the Ryzen 9 7940HX took 127.84 s versus 122.23 s at baseline, up 4.6%.
The one-thread parity runs also favored CUDA on all four inputs, with
a 1.39× ratio of aggregate times.

In the four paired CUDA runs the ML length timer increased by 2.74 s
and ML-NNI by 1.11 s. The original 22-case sweeps overlapped different
workloads, including other benchmark jobs. [Serial pairs](serial.tsv)
give a closer comparison across all inputs. Other processes continued
using gpu1, so these timings cannot establish idle-device latency or
a universal speedup. The load readings sample the start of each run.
The CPU load field in [paired.tsv](paired.tsv) sums the lifetime-average
percentages from `ps` and is a rough indicator of activity.

* [CPU samples](perf.tsv) show posterior profiles (39.58%), 20-state
  rotations (21.48%) and prepared pair likelihoods (10.80%) remain the
  largest sources of work. Gap scoring and reconstruction together account
  for about 0.02% of self samples. The reattachment search calls existing
  profile and likelihood functions, so self samples understate its total cost.
* [CUPTI kernel records](kernels.tsv) show split tests (29.91%), the main
  likelihood level kernel (21.81%) and profile pairs (13.73%) lead.
  The cherry kernel takes 0.10% of measured kernel time. The existing
  quartet NNI kernel takes 9.22%, including the new search. The wave
  scheduler still uses host SIMD for narrow frontiers. There were no
  lost perf samples or dropped CUPTI records. CPU and GPU profiles
  measure separate runs and omit waiting time on the other processor.
