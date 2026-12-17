# Stage 5 evaluation of SuperFastTree

The development baseline is `e625f07` on `dev`. The CLI comparison uses
`5a59c85` on `master`. All measurements were made on the three Linux
workers, with one GPU per worker. No inference was run on Windows or on
the CPU reference server.

## Main findings

The final CUDA build finished **189,801-taxon bac120 in 4,937.384 s**
(82 min 17 s). This was **4.11× faster** than the archived VeryFastTree
4.0.5 run on the reference server. The observed host peak fell from
225.40 to **112.50 GiB**. The GPU process reached **79.46 GiB** out
of the 97,887 MiB reported by the driver. The differences in host
hardware and CPU contention are described below.

| Panel | Reference or earlier result | Final result |
|---|---|---|
| bac120 against GTDB | VFT nRF 0.188113, 154,092 shared | **0.099012**, 171,003 shared |
| ar53 against GTDB | Stage 4 nRF 0.125803, 8,846 shared | **0.124716**, 8,857 shared |
| RVMT 77.5K TrueMSA | Stage 4 TreeAcc 98.196% | **98.278%** in 303.25 s on CUDA |
| RVMT 77.5K SuperMUSCLE | Stage 4 TreeAcc 96.159% | **96.360%** in 321.30 s on CUDA |
| Four viral 5K alignments | Stage 4 CAT search | TreeAcc gains of 0.588 to 1.621 percentage points |
| Published AA matrices | Stage 4 mean nRF 0.06550035 | **0.05770153** across 10 available references |
| 90 single genes against IQ-TREE | Stage 4 mean nRF 0.24145167 | **0.22868077** |
| XiD4 DNA | Stage 4 nRF 0 | **0** against all three references |

For bac120 the alignment, GTDB tree, both predictions and the taxonomy
all contained exactly 189,801 names, including `GB_GCA_021813335.1`.
No taxon was dropped. Swapping the test and reference inputs reproduced
both shared-split counts and nRF values exactly. Both inferred trees
have 189,792 nontrivial unrooted splits. GTDB has 189,798.
Each prediction contains two unresolved groups of three leaves and
one group of six. These account for the six-split difference from
the fully resolved reference. All 379,593 branch lengths in the
final Newick file are finite.

The final tree shares 16,911 more splits with GTDB than VFT, a 47.37%
relative decrease in nRF. All five taxonomic monophyly counts rose.
The native WAG+G4 likelihood is **−151,685,390.371**, with shape
1.35679006. The native Gamma(20) likelihood is **−150,954,416.228**.
The archived VFT run reported a nonfinite Gamma(20) score.

When the same procedure refitted both serialized bac120 trees, every
one of their 189,792 internal splits survived. The refitted G4 score
was −151,687,609.283 for the Stage 5 tree and −152,170,375.086 for
the VFT tree. The difference was **482,765.803** log-likelihood units
in favor of Stage 5. Refitting time is excluded from inference time
for both trees. The equivalent ar53 check retained all 10,119 splits
and favored Stage 5 by 23,990.94 units.

The two ML stages have different resource demands. On bac120, joining
and ME reached 38.59 and 42.01 GiB respectively. The host peak occurred
during CAT length and rate fitting. After the G4 patterns were built,
the remaining search and final reporting peaked at 60.11 GiB. The
[phase trace](bac_timing.tsv) puts the final CAT length fit at
2,809.85 s and the last G4 score at 4,816.47 s. At most 9,597,188
vertices were visited in one SPR sweep, below the 40,992,264 visits
available to the shared long-stem extension pool alone.

### Trade-offs and limits

* The single-rotation experiment recovered 248 more bac120 reference
  splits than the selected schedule. It missed both ar53 accuracy
  targets. Adding the second rotation improved bac120 G4 by 13,684.42
  units and brought ar53 within both targets. The much longer search
  reached a higher bac120 G4 score but recovered 5,256 fewer GTDB
  splits than the selected schedule. Optimizing marginal likelihood
  does not guarantee higher split recovery.
* All six viral CUDA runs beat the archived VFT times. They took
  longer than the earlier CAT-only runs. On 77.5K, the full G4 search
  also used more host memory than Stage 4. The 77.5K native Gamma(20)
  reporting scores were lower than Stage 4 on both alignments.
* Every previously exact supermatrix comparison remained exact.
  KatzA10 had no published reference. Its nRF against IQ-TREE rose
  from 0.250941 to 0.258469 and against RAxML from 0.237139 to
  0.254705. Mean single-gene nRF fell from 0.241452 to 0.228681.
* The four 20-cell determinism grids produced one tree per input across
  all 80 runs. All ten additional 16-thread CPU and GPU pairs agreed.
  The full bac120 inference was measured on CUDA at 16 threads.
  No full CPU rerun or smaller physical GPU was used for that tree.
  The test suite forces small arenas on the available hardware.

The bac120 output SHA-256 is
`a03529314839d869fbc4a6b2efb44acbd1bdb874a7c3d84ebd95046f55de2ce7`.
The [run ledger](runs.tsv) contains all 120 panel cells and the
[grid ledger](grid.tsv) contains the 80 backend and thread combinations.
The offline [verification script](verify.py) passed 116 checks. It
compares all 68 CLI declarations with `5a59c85`. Stage 5 changes the
description of `-gamma` and adds no options. The four iterative parser
tests, ten release tests, three instrumented tests and all CLI and CUDA
sanitizer runs passed.

## What changed

The search now retains the requested ME-SPR rounds and starts the
four-category mixture search from the CAT topology and per-edge ML
lengths. A fixed-topology length request goes directly to G4. The old
alignment length, total tree length, tip count budget, `-fastest` and
profile storage exclusions have been removed from the decision to
run G4. Constant rates, constrained ML and trees without a quartet
retain their existing semantics. The current G4 optimizer has no
constraint penalty. Every eligible search evaluates four categories on
every distinct column before returning a score.

The existing cubic-work limit determines whether SPR enumerates
all cuts or distributes cuts across three partitions. It never selects
a likelihood model. When cuts rotate, each ordinary vertex belongs to
one partition. The three partitions share weak edges and long stems.
The first rotation interleaves NNI, SPR and joint length updates. The
second follows a five-edge NNI fit so that changed neighborhoods can
be explored again. Each accepted batch must improve the likelihood
on all columns. Screening and candidate length proposals can still
use pattern subsets. The rotation count is independent of GPU memory,
worker count and backend. An explicit smaller ML round count limits
the number of partitions visited in a rotation.

Exhaustive walks retain the earlier climb, perturbation and full-data
refinement scheme. The optimizer can start with a pilot alignment on
this path. The earlier exploratory schedule also used a pilot to
modify large trees. On bac120, fitting on every second group of eight
patterns before repeating the climb on all patterns made the search
expensive. The rotating search now starts directly from the full-data
CAT solution. A fixed-topology fit does not make any topology moves.

Branch lengths enter the fit at the ML minimum instead of one expected
substitution per alignment. The fit still uses eight-pair L-BFGS in
square-root lengths and log shape. Its diagonal scaling uses the
short-edge Poisson information, with a length correction, and weights
shape by the information of the four conditional means over the tree.
This approximation and the iteration limit do not certify
coordinate-wise convergence. During exhaustive search, subsequent
five-edge fits revisit affected neighborhoods before returning to
the full list. In the rotating search, one five-edge fit is followed
by a second rotation of SPR proposals.

CPU pruning reuses temporary slots after the last dependent operation.
The CPU permits up to 2 GiB for cached full-tree messages or 16 GiB for
a factored local boundary. If a plan exceeds that storage, it recomputes
messages as each tile passes through. The search visits the same
candidates in either case.

During large CAT sweeps, the CUDA tree keeps a device-resident prefix
and allocates its mapped tail only for random access. Once uploaded,
the spilled tree releases its duplicate vector storage. Independent
cuts run with a frozen boundary. The search fetches only the profiles
needed on the remaining serial traversal. The G4 handoff releases
internal vectors, the outward profile, the CAT workspace and the
quartet queue. Leaf codes survive. The final Gamma(20) reporting sweep
constructs fresh likelihoods.

A sampled SPR sweep budgets two directions for each of the three
ports on each internal vertex. Each direction can visit up to twice
the base-two logarithm of the tip count, rounded up. Long stems can
draw from a second pool of the same total size. This bounds the number
of visited vertices by O(N log N) even on a ladder. The frontier uses
a priority queue, so this visit bound does not imply the same wall-time
bound. The pool is independent of thread count, the backend and VRAM.
The recorded maximum visits per sweep are compared with the extra
pool alone. If that entire count is smaller than the pool, the
additional bound could not have shortened a walk.

The G4 device budget is five sixths of free memory after the tip codes
and pattern multiplicities are allocated. Matrix, derivative and
contrast storage take priority over temporary directional messages.
A complete plan runs on the GPU when it fits. The CPU executes the
same plan if even eight patterns cannot fit. Each tile forms a
left-to-right sum of eight patterns. A 64-pattern group can span
multiple kernel launches. The last group can use eight-pattern
padding when that permits the entire prefix to fit. Only completed
groups enter the ordered final sum. The candidate list, scoring
precision and summation order are independent of arena size.

SH-like support retains paired contrasts in device memory or uses
64 MiB host bands. A second 64 MiB budget covers pattern histograms
and replicate sums. These bounds describe the large contrast and
resampling arrays, excluding the tree, plans, ordinary pruning
workspace and output. For roughly 190,000 distinct sequences and 5,010
patterns the old double contrast matrix alone would occupy about
14.17 GiB. A saved Knuth state replays exactly the same draws for each
band and advances the global stream once. Resamples use pattern order
on both devices.

## Why the 5K regression happened

The diagnostic builds start from the same Stage 4 source. Each row
shows recovered RVMT TrueMSA splits out of 4,997. The raw build forces
G4 after one ME-SPR round. The other changes are cumulative.

| Initialization | Start | After climb | After five-edge refinement | Selected output |
|---|---:|---:|---:|---:|
| Raw ME | 3,861 | 4,393 | 4,418 | 4,439 |
| Both ME-SPR rounds | 3,864 | 4,401 | 4,420 | 4,432 |
| ML lower bound | 3,864 | 4,403 | 4,430 | 4,445 |
| Converged CAT lengths and topology | 4,479 | 4,495 | 4,512 | 4,518 |

The clean one-round reproduction reached 88.83%. The earlier 87.05%
value was not reproduced. Stage 4 CAT recovered 4,479 splits. Simply
restoring the second ME-SPR round lost seven final hits in this
diagnostic, and replacing the one-site floor recovered thirteen.
The largest gain came from retaining the CAT search before G4.
The extended Stage 5 search recovered 4,530 splits. The final
rotating search recovered 4,514. A single rotation recovered 4,503.
These last comparisons change both fitting and local refinement.
They do not isolate a separate effect for either change.

The raw RVMT 5K perturbation recovered 21 additional true splits.
In the raw 77.5K runs it gained 69 on TrueMSA and lost seven on
SuperMUSCLE. An increase in marginal likelihood can accompany a
decrease in split recovery. [Phase scores](diagnostics.tsv) include
the four 5K inputs for all four initializers and the two 77.5K
inputs for the raw initializer. The 77.5K comparisons with Stage 5
combine multiple changes.

The [fixed-tree shape trials](shapes.tsv) reset the input tree before
each twelve-iteration fit. On RVMT 77.5K SuperMUSCLE, seeds 0.5 and
1 converged near shape 1.38 while seeds 2 and 4 reached approximately
2.52. The latter fits improved log likelihood by about 64,000 units.
The extended search found a lower-scoring solution on this input.
The fixed-tree probes start from serialized, Gamma(20)-rescaled branch
lengths, so they are diagnostics of multiple optima. They cannot be
substituted for the likelihoods recorded during inference.

On the extended search, the [method-of-moments initializer](moments.py) used
the reciprocal variance of the normalized CAT site assignments. It
lost 3, 4, 18 and 4 correct splits on RVMT TrueMSA, RVMT SuperMUSCLE,
LucaProt TrueMSA and LucaProt SuperMUSCLE at 5K. On RVMT 77.5K
SuperMUSCLE it improved the G4 score from −43,688,589.90 to
−43,620,063.98 yet recovered only one additional true split. Its
Gamma(20) score fell from −43,542,695.10 to −43,548,016.78. The
[six-case ablation](moments.tsv) also found five extra true splits on
77.5K TrueMSA and one fewer deep split. The release candidate therefore
retains the common initial shape of one.

## Nucleotide model correction

On XiD4 the first CAT-to-G4 implementation estimated the GTR rates
twice, once during CAT and once during the handoff. The second fit
also reoptimized branch lengths. It changed the A–G exchangeability
from 2.8915 to 3.4112 relative to G–T and lost two published splits.
The revised code estimates exchangeabilities once and reuses the fitted
matrix in G4. A fixed-topology request still fits GTR at the handoff.
The [comparison](gtr.tsv) shows 0.046512 nRF before the correction
and zero afterward against each of the three references. The corrected
fit has lower native likelihood than the twice-fitted model. The two
models have different exchangeabilities, so the RF improvement does
not imply that likelihood rose. The CPU and GPU produced the same
corrected Newick file. The CLI tests check for exactly one GTR fit
on both paths.

## Which revision produced each result

All main results use the final source, including the end-to-end
bac120 run. The executable is named `s9` in worker scratch. The
[source manifest](source.sha256) identifies the code. The release
binary on each worker was byte-identical before and after the
linkage fix for the sanitizer build. Paths in each build can give
the three workers different executable digests. These digests and
the output digests are recorded separately.

[The extended search](extended/runs.tsv) is an earlier comparison.
Its primary build `s3` used the CAT warm start and repeated G4
climbs. The nucleotide row uses the later GTR correction. This
change is shown separately in [gtr.tsv](gtr.tsv). The next builds
added a CPU fallback for very small arenas, enabled fast joining
and disk storage modes, bounded total visits on long stems and
changed padding on the last CUDA group. The [108 repeated cells](extended/repeats.tsv)
and the [119-cell replay](extended/final_runs.tsv) reproduced those
earlier trees and both logged scores. The extended bac120 measurement
comes from `s3` alone. The [extended schedule](extended.py) reconstructs
the G4 implementation after those changes.

The [single rotation](rotation.tsv) replaces the repeated climb with
one rotation of the cuts and a single five-edge fit. On ar53, that
reduced AVX512 wall time to 301.98 seconds but missed the nRF and
G4 targets. The [two-rotation prototype](second.tsv) revisited the
cuts after the five-edge fit. It recovered 16 more GTDB splits and
improved G4 by 500.59 units. This was the basis for the final schedule.
The same schedule applies to every search with rotating cuts.

## How to read the comparisons

The [input manifest](inputs.tsv) lists alignment, truth-tree and GTDB
hashes. Both GTDB panels have identical leaf sets across the reference,
alignment and predictions, with full coverage in the taxonomy file.
An iterative parser treats a token after a closing parenthesis as
metadata, even when it contains quoted ranks, colons or support values.
It orients both trees away from the same leaf and matches nontrivial
splits exactly as contiguous intervals in test-tree traversal order.
The reference split count uses its own traversal. Duplicate edges
introduced by projection or a bifurcating root count once.
Normalized RF is `1 − 2 × shared / (test + reference)`.
Monophyly requires that the group or its complement be an exact split.
Counts exclude unassigned ranks, singletons and groups with fewer than
two leaves outside them.

Native G4 is the full-data score before Gamma(20) length rescaling.
The VFT records retain the original nonfinite Gamma(20) values.
The [fixed-topology scores](fixed.tsv) come from SuperFastTree with
`-nome -mllen -nosupport -intree`. The collector compares all the
splits before and after refitting. The r232 archive and an earlier
Stage 4 VFT run have different ar53 trees. Only the requested r232
archive is used for the VFT GTDB rows.

The main comparisons use 16 CPU threads and double precision. Simulation
scores use the repository's formal-panel scorer. The historical
baseline rows come from the Stage 4 archive. The viral VFT memory
replays use the same archived executable, whose SHA-256 is checked.
A replay may produce a different topology, so separate measurements
are retained for its tree, RSS and elapsed time.

These are end-to-end elapsed times. Several jobs shared the CPU quota.
A pre-existing workload also used GPU 1 during part of the experiment.
The staged VFT GTDB runs used a different server. Runtime ratios
describe these measurements, with no correction for contention or
hardware differences. The 100 ms VRAM sampler reports per-process
peaks. The RSS column uses `wait4`. Phase peaks for the long run use
200 ms sampling and boundaries from the inference log.

See [reproduction instructions](REPRODUCE.md), [raw completed cells](runs.tsv),
[phase timers](phases.tsv), [viral scores](viral.tsv),
[GTDB scores](gtdb.tsv), [memory traces by phase](bac_memory.tsv),
[supermatrices](matrices.tsv), [genes](genes.tsv) and
[determinism cells](grid.tsv). The `ml_nni` timer includes the G4 search
and support. The `site_lk` timer includes uniform-rate sweeps. Neither
timer isolates branch fitting by itself.

## Measured results

### GTDB r232

All times are seconds. Memory is in GiB. The VFT rows use a separate fixed-topology G4 fit. The other rows show native G4. The Gamma(20) column is the native value for each method.

| Case | Build | Backend | Wall | RSS | VRAM | WAG+G4 | Gamma(20) | nRF | Shared / reference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ar53 | VFT-4.0.5 | AUTO-CPU | 862.72 | 10.20 | 0.00 | -12,425,902.64 | -nan | 0.200514 | 8090 / 10119 |
| ar53 | e625f07 | AVX512 | 723.76 | 20.01 | 0.00 | -12,402,121.93 | -12,347,848.31 | 0.125803 | 8846 / 10119 |
| ar53 | e625f07 | CUDA | 234.45 | 9.68 | 22.36 | -12,402,121.93 | -12,347,848.31 | 0.125803 | 8846 / 10119 |
| ar53 | stage5 | AVX512 | 338.01 | 26.21 | 0.00 | -12,401,911.69 | -12,347,630.09 | 0.124716 | 8857 / 10119 |
| ar53 | stage5 | CUDA | 167.92 | 10.46 | 79.20 | -12,401,911.69 | -12,347,630.09 | 0.124716 | 8857 / 10119 |
| bac120 | VFT-4.0.5 | AUTO-CPU | 20,274.82 | 225.40 | 0.00 | -152,170,375.09 | -nan | 0.188113 | 154092 / 189798 |
| bac120 | stage5 | CUDA | 4,937.38 | 112.50 | 79.46 | -151,685,390.37 | -150,954,416.23 | 0.099012 | 171003 / 189798 |

Monophyletic groups are shown over eligible groups. Only one row is shown per topology.

| Case | Build | Test splits | Phylum | Class | Order | Family | Genus |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar53 | VFT-4.0.5 | 10119 | 21/23 | 58/62 | 139/142 | 442/458 | 1309/1322 |
| ar53 | e625f07 | 10119 | 21/23 | 59/62 | 140/142 | 449/458 | 1318/1322 |
| ar53 | stage5 | 10119 | 21/23 | 59/62 | 140/142 | 452/458 | 1319/1322 |
| bac120 | VFT-4.0.5 | 189792 | 148/154 | 470/479 | 1615/1634 | 4169/4207 | 17149/17294 |
| bac120 | stage5 | 189792 | 151/154 | 476/479 | 1618/1634 | 4185/4207 | 17227/17294 |

For the matched fixed-topology comparison, the same fitting procedure was applied to each serialized tree. Every original internal split was retained. The branch rescaling between inference and serialization can change the next fit.

| Case | Source | Retained splits | Refit s | WAG+G4 | Gamma(20) after refit |
|---|---:|---:|---:|---:|---:|
| ar53 | VFT-4.0.5 | 10,119 | 29.68 | -12,425,902.64 | -12,371,401.06 |
| ar53 | stage5 | 10,119 | 27.41 | -12,401,911.70 | -12,347,630.23 |
| bac120 | VFT-4.0.5 | 189,792 | 672.09 | -152,170,375.09 | -151,434,745.95 |
| bac120 | stage5 | 189,792 | 846.42 | -151,687,609.28 | -150,956,415.55 |

The guarded Stage 4 bac120 attempt stopped during ML length fitting. The monitor terminated that child at 1,069.48 s after its RSS reached 179.16 GiB. It left no complete tree. Those numbers are a censored observation.

| Build | bac120 phase | Start (s) | End (s) | Peak sampled RSS (GiB) |
|---|---:|---:|---:|---:|
| e625f07 | joining | 0.00 | 592.37 | 38.64 |
| e625f07 | ME | 592.37 | 951.68 | 42.33 |
| e625f07 | ML lengths and rates | 951.68 | 1,069.28 | 179.16 |
| stage5 | joining | 0.00 | 602.60 | 38.59 |
| stage5 | ME | 602.60 | 994.93 | 42.01 |
| stage5 | ML lengths and rates | 994.93 | 1,407.00 | 112.50 |
| stage5 | CAT NNI and final length fit | 1,407.00 | 2,809.85 | 111.55 |
| stage5 | CAT release and pattern setup | 2,809.85 | 2,837.82 | 109.14 |
| stage5 | G4 and reporting | 2,837.82 | 4,937.22 | 60.11 |

The next table gives calculated storage for AA support, separate from sampled process RSS. Tips count distinct sequences after collapsing exact duplicates. The full prefix holds one incoming vector per internal half-edge at the minimum eight-pattern padding. The GPU can use fewer columns. The contrast columns show the old dense allocation and the current peak CPU band plus its counts and replicate sums. The last column bounds the host counts and sums if the GPU stores the entire contrast matrix. It excludes general pruning workspaces and tree storage.

| Case | Tips | Patterns | Prefix GiB | Dense GiB | CPU bands | CPU MiB | GPU host MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar53 | 10,122 | 4,369 | 83.15 | 0.66 | 11 | 65.00 | 5.47 |
| bac120 | 189,781 | 5,010 | 1,787.30 | 14.17 | 227 | 64.66 | 61.21 |
| rvmt77S | 77,508 | 519 | 75.67 | 0.60 | 10 | 68.01 | 37.91 |
| rvmt77T | 77,508 | 534 | 78.00 | 0.62 | 10 | 67.90 | 37.91 |

### Simulated viral trees

T denotes TrueMSA and S denotes SuperMUSCLE. All accuracy metrics are percentages. VFT and Stage 4 use the archived scores. The new VFT replay series is in [vft_replay.tsv](vft_replay.tsv). All six replays produced different tree hashes. The archived LucaProt panel has no phylum labels.

| Input | VFT | Stage 4 | Stage 5 | Change (pp) | Shallow | Mid | Deep | Phylum F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rvmt5T | 86.352 | 89.634 | 90.334 | 0.700 | 90.610 | 87.823 | 81.944 | 100.000 |
| rvmt5S | 79.107 | 79.968 | 81.589 | 1.621 | 83.863 | 56.458 | 29.167 | 99.601 |
| lp5T | 76.647 | 77.600 | 78.451 | 0.851 | 78.571 | 85.211 | 29.032 | NA |
| lp5S | 66.836 | 67.809 | 68.397 | 0.588 | 70.042 | 28.169 | 0.000 | NA |
| rvmt77T | 97.874 | 98.196 | 98.278 | 0.081 | 98.376 | 95.915 | 91.618 | 100.000 |
| rvmt77S | 95.950 | 96.159 | 96.360 | 0.201 | 96.914 | 84.773 | 48.555 | 99.808 |

| Input | VFT s | S4 CPU s | S4 CUDA s | S5 CPU s | S5 CUDA s | S5 CPU RSS GiB | S5 CUDA RSS GiB | S5 VRAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rvmt5T | 46.88 | 14.36 | 13.98 | 41.71 | 27.30 | 4.40 | 1.82 | 16.83 |
| rvmt5S | 54.34 | 17.19 | 16.74 | 53.80 | 29.79 | 4.70 | 1.91 | 18.53 |
| lp5T | 25.82 | 9.42 | 8.96 | 34.34 | 18.52 | 3.21 | 1.47 | 10.54 |
| lp5S | 33.94 | 12.87 | 12.03 | 42.31 | 22.05 | 3.44 | 1.52 | 12.84 |
| rvmt77T | 729.58 | 174.56 | 123.37 | 746.54 | 303.25 | 49.55 | 19.56 | 79.21 |
| rvmt77S | 824.43 | 192.33 | 133.52 | 766.48 | 321.30 | 49.49 | 19.98 | 78.58 |

The original VFT viral archive lacks RSS. The following VFT rows pair each new memory measurement with the run that produced it. Four replays reported nonfinite Gamma(20) likelihoods.

| VFT replay | CPU s | RSS GiB | TreeAcc | Gamma(20) |
|---|---:|---:|---:|---:|
| rvmt5T | 53.06 | 0.69 | 86.152 | -3,518,647.16 |
| rvmt5S | 63.45 | 0.76 | 78.987 | -3,901,315.59 |
| lp5T | 34.98 | 0.35 | 76.971 | nan |
| lp5S | 43.94 | 0.36 | 67.038 | nan |
| rvmt77T | 942.62 | 9.33 | 97.941 | nan |
| rvmt77S | 803.91 | 9.84 | 95.991 | nan |

Each Stage 5 tree improved overall TreeAcc over both archived comparators. Shallow, mid and deep recovery and all available phylum F1 values matched or exceeded both archived controls. LucaProt SuperMUSCLE still recovered none of its 31 deep splits. The [full scores](viral.tsv) give band numerators and denominators for each Stage 5 run.

### Zhou 2018

The 10 AA matrices with a published reference have mean nRF 0.05770153, compared with 0.06550035 in Stage 4. KatzA10 has no published reference. XiD4 is reported separately as DNA. The 90 AA genes have mean IQ-TREE nRF 0.22868077. Their individual CUDA wall times sum to 132.70 s.

| Matrix | Sites | CUDA s | IQ-TREE | RAxML | Published | Stage 4 published |
|---|---:|---:|---:|---:|---:|---:|
| WhelA7 | 59,733 | 34.01 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| NagyA1 | 172,073 | 71.19 | 0.052632 | 0.000000 | 0.070175 | 0.070175 |
| BoroA6 | 384,981 | 127.17 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| WickA3 | 145,359 | 116.35 | 0.050000 | 0.050000 | 0.050000 | 0.050000 |
| KatzA10 | 36,346 | 129.65 | 0.258469 | 0.254705 | NA | NA |
| YangA8 | 504,850 | 399.18 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| HugA11 | 2,596 | 38.91 | 0.125649 | 0.124351 | 0.126948 | 0.128896 |
| StruA5 | 189,193 | 138.34 | 0.216495 | 0.237113 | 0.247423 | 0.309278 |
| ShenA9 | 609,899 | 495.76 | 0.043011 | 0.043011 | 0.043011 | 0.043011 |
| MisoA2 | 413,459 | 390.22 | 0.021277 | 0.042553 | 0.021277 | 0.035461 |
| ChenA4 | 1,806,035 | 987.58 | 0.000000 | 0.000000 | 0.018182 | 0.018182 |
| XiD4 | 239,763 | 55.05 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### Single-rotation experiment

The [alternative search](rotation.py) fits all columns from the outset. It interleaves three full-data NNI passes with the three SPR cut partitions, then does one five-edge refinement. It omits the perturbation trial. The [measurements](rotation.tsv) are separate from the primary panel. The accuracy column gives TreeAcc in percent for simulations and nRF for GTDB.

| Case | Backend | Wall s | RSS GiB | VRAM GiB | G4 | Gamma(20) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar53 | AVX512 | 301.98 | 25.55 | 0.00 | -12,402,412.27 | -12,348,114.73 | 0.126297 |
| ar53 | CUDA | 158.86 | 10.44 | 79.04 | -12,402,412.27 | -12,348,114.73 | 0.126297 |
| bac120 | CUDA | 4,645.64 | 112.42 | 79.46 | -151,699,074.79 | -150,968,021.34 | 0.097705 |
| lp5S | AVX512 | 44.74 | 3.40 | 0.00 | -1,464,111.09 | -1,461,379.96 | 68.214% |
| lp5S | CUDA | 19.36 | 1.53 | 12.83 | -1,464,111.09 | -1,461,379.96 | 68.214% |
| lp5T | AVX512 | 38.36 | 3.17 | 0.00 | -1,358,612.80 | -1,355,693.75 | 78.451% |
| lp5T | CUDA | 15.57 | 1.48 | 10.54 | -1,358,612.80 | -1,355,693.75 | 78.451% |
| rvmt5S | AVX512 | 65.56 | 4.62 | 0.00 | -3,910,727.37 | -3,900,478.04 | 81.549% |
| rvmt5S | CUDA | 26.61 | 1.88 | 18.54 | -3,910,727.37 | -3,900,478.04 | 81.549% |
| rvmt5T | AVX512 | 33.50 | 4.32 | 0.00 | -3,527,067.97 | -3,518,048.77 | 90.114% |
| rvmt5T | CUDA | 23.39 | 1.83 | 16.83 | -3,527,067.97 | -3,518,048.77 | 90.114% |
| rvmt77S | CUDA | 262.61 | 19.98 | 78.58 | -43,688,933.16 | -43,543,007.42 | 96.345% |
| rvmt77T | CUDA | 241.94 | 19.64 | 79.21 | -39,205,280.63 | -39,121,774.60 | 98.271% |

### Search schedules on the same inputs

All rows below use the CUDA backend and 16 CPU threads. Times are seconds. For GTDB, scores are nRF and lower is better. For the viral simulations, scores are TreeAcc in percent and higher is better. The [extended GTDB](extended/gtdb.tsv), [extended viral](extended/viral.tsv) and [single-rotation](rotation.tsv) records retain their own tree digests.

| Input | Extended s | One rotation s | Final s | Extended | One rotation | Final |
|---|---:|---:|---:|---:|---:|---:|
| bac120 | 10,966.09 | 4,645.64 | 4,937.38 | 0.126705 | 0.097705 | 0.099012 |
| ar53 | 297.75 | 158.86 | 167.92 | 0.122838 | 0.126297 | 0.124716 |
| rvmt5T | 41.91 | 23.39 | 27.30 | 90.654 | 90.114 | 90.334 |
| rvmt5S | 75.74 | 26.61 | 29.79 | 81.709 | 81.549 | 81.589 |
| lp5T | 39.45 | 15.57 | 18.52 | 78.593 | 78.451 | 78.451 |
| lp5S | 44.90 | 19.36 | 22.05 | 68.275 | 68.214 | 68.397 |
| rvmt77T | 395.42 | 241.94 | 303.25 | 98.258 | 98.271 | 98.278 |
| rvmt77S | 453.00 | 262.61 | 321.30 | 96.360 | 96.345 | 96.360 |

The [bac120 timeline](bac_timing.tsv) shows when the inference process logged major events. The extended search revisited the global five-edge candidate set after each local sequence of moves. The final schedule uses the second SPR rotation to revisit the altered neighborhoods. The extended and single-rotation searches differ in the initial fit, the use of pilot columns, the number of topology passes and perturbation. These measurements cannot assign a separate effect to each change.

### CPU and CUDA comparisons on the final source

The table lists the ten 16-thread pairs. Identity requires a matching Newick digest and both logged likelihoods. Times are elapsed seconds.

| Case | AVX512 s | CUDA s | CPU RSS GiB | CUDA RSS GiB | VRAM GiB | Identical |
|---|---:|---:|---:|---:|---:|---:|
| rvmt5T | 41.71 | 27.30 | 4.40 | 1.82 | 16.83 | yes |
| rvmt5S | 53.80 | 29.79 | 4.70 | 1.91 | 18.53 | yes |
| lp5T | 34.34 | 18.52 | 3.21 | 1.47 | 10.54 | yes |
| lp5S | 42.31 | 22.05 | 3.44 | 1.52 | 12.84 | yes |
| rvmt77T | 746.54 | 303.25 | 49.55 | 19.56 | 79.21 | yes |
| rvmt77S | 766.48 | 321.30 | 49.49 | 19.98 | 78.58 | yes |
| ar53 | 338.01 | 167.92 | 26.21 | 10.46 | 79.20 | yes |
| HugA11 | 61.49 | 38.91 | 5.58 | 2.40 | 26.44 | yes |
| KatzA10 | 158.27 | 129.65 | 9.59 | 8.05 | 79.22 | yes |
| XiD4 | 62.14 | 55.05 | 5.18 | 4.00 | 8.32 | yes |

### Byte comparisons and tests

The [final grid](grid.tsv) covers NONE, AVX2, AVX512, CUDA and AUTO at 1, 4, 16 and 32 threads. Checks compare raw G4 and Gamma(20) log likelihoods as well as Newick SHA-256. The extended search has its own [first grid](extended/grid.tsv), [capacity replay](extended/grid_capacity.tsv) and [GTR correction grid](extended/grid_final.tsv).

| Input | Cells | Distinct trees | SHA-256 |
|---|---:|---:|---:|
| WhelA7 | 20 | 1 | `08f6e18336e0e9ab572bd4a55f4d368f698660a1f95aaaa42a89c60ca3fc0606` |
| WhelA7__Gene_0975.aln | 20 | 1 | `37de4dd8b348f19d5b0ef1aea2363614fb6beba6d857db0e0506e62735c31af4` |
| nt | 20 | 1 | `b6acad11a5facda91dcae075d47003cbe9c71d55eb6a526bbdb9f01f60327aa6` |
| rvmt5T | 20 | 1 | `d58640c6cbf9d32786b6598d4373fce04207611ad11d4002f38218818f5a666d` |

The ten additional comparisons at 16 threads cover the six viral cases, ar53, HugA11, KatzA10 and XiD4. Their AVX512 and CUDA outputs agree byte for byte. The release suite passed 10/10 and the ASan+UBSan suite 3/3. Both full-search ASan+UBSan CLI outputs matched the release hashes. CUDA memcheck and synccheck each reported zero errors on G4 and CAT likelihood tests, a nucleotide CLI and a 220-sequence AA CLI that exercises rotating cuts. The G4 test forces widths 8, 16, 32, 64, 128, 144 and 192, checks a too-small arena, and compares contrast resampling and cached derivatives to scalar results. No physical 8 GiB GPU was available. [Test records](tests.tsv) and [source checksums](source.sha256) identify the verified code.
