# Phase 2 GPU and CPU benchmarks

**RVMT 77K finished in 388.509438 seconds (6 min 28.51 s) on gpu1.** The
two SPR rounds took 34.999850 seconds, meeting the 45-second goal. NJ took
142.701291 seconds, missing the 30-second goal. TreeAcc was 97.9524% and
Deep was 78.6127% (272/346). The sampled peak of 21,544 MiB was 21.04 GiB.

## RVMT 77K

One complete run used `-lg -gamma -double-precision -threads 16 -ext AUTO`.
The banner confirmed CUDA. The alignment had 77,510 rows, 77,508 unique
sequences and 534 sites. The program reported 386.61 internal seconds.
The wall time above includes startup and shutdown with CUPTI enabled.

| Phase | Seconds | Earlier diagnostic, seconds |
| --- | ---: | ---: |
| Top hits | 24.368722 | 25.0 |
| NJ | 142.701291 | 314.3 |
| ME NNI | 14.503417 | 6.5 for the first six rounds |
| ME SPR | 34.999850 | about 560 |
| ML lengths | 29.546533 | — |
| ML NNI | 115.241079 | — |
| Site likelihoods | 7.579328 | — |
| Support | 13.684024 | — |
| Gamma optimization | 0.001683 | — |
| Other process time | 5.883511 | — |
| **Wall** | **388.509438** | — |

The supplied diagnostic used eight threads. The measured ratios are 2.20×
for NJ and approximately 16× for SPR, with different thread counts and
shared load. ME NNI totals cover all groups of rounds between SPR passes.
The supplied 25–35 minute upstream estimate is 3.86–5.41 times the
measured wall time. These are historical comparisons.

The [preflight and samples](device.tsv) show 0 MiB in use and 97,250 MiB
free before launch. There were 3,851 memory samples for PID 1788461.
The shared cgroup reported throttling in all 3,979 periods between the
snapshots taken around the run. This statistic covers every process in
the group. It does not quantify time lost by this particular process.

The [trace](kernels.tsv) dropped zero records. All 77,505 joins ran
`joinProfile`. There were 102,988 `shortPairs` and 2,239 `profilePairs`
launches. Those two kernels, `joinProfile`, `updateOut` and `fillDistances`
sum to 26.219 s over the whole process. The NJ wall timer is much larger.
The host still selects candidates, maintains profiles and out-distances,
and can wait on dependent results. Kernel durations alone cannot
apportion that difference between CPU work, scheduling and transfers.

The NNI center, optimization and selection kernels each ran 8,694 times.
Together they accounted for 93.521 s, about 81.2% of ML NNI phase time.
The length kernel ran 2,442 times for 21.916 s, about 74.2% of ML length
time. These timings confirm dispatch and substantial GPU work. The trace
does not establish a 5–10× quartet or 10–20× distance-kernel speedup.

The 77K Newick has 3,313,961 bytes and SHA-256
`a6e6c59baf26aa1ecfe46e7d49cd305a6757d3a90ae4241b81ad319ee6adcdcd`.
There is one measured backend at this scale. No 161K or 510K run was
performed. The earlier 510,871 × 384 design point requires about 29.23 GiB
just for dense internal ML vectors. Including the rate rows, codes,
staging, scratch and an initial ancestor pool gives an estimated 31.8 GiB.
Ancestor growth, tree shape, alignment width and runtime allocations can
raise that estimate. A peak below 35 GiB has not been verified.

## Verification

**20 of 20 requested 5K trees matched byte for byte.** Each input has one
raw Newick output across two machines. The [run ledger](runs.tsv) records
the requested and selected backend, binary and input hashes, output byte
counts, wall seconds and process memory samples. Reproduction commands
are in [REPRODUCE.md](REPRODUCE.md).

| Input | Unique / total | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| LP 5K | 4,942 / 5,000 | 213,596 | `8c4242e8c82122ce0f759189b1edf573f3fdeec11e242d3b4633ba3bcc3155fc` |
| RVMT 5K | 5,000 / 5,000 | 213,881 | `06292c838e89102e7b8698e19adf9b3db38c9da68a39a4ec5cad694511a9cae4` |

Each 5K panel includes gpu1 CUDA at 1, 4 and 16 threads, AUTO at 16,
AVX512 at 1, 4 and 16, AVX2 and NONE at 16, plus WSL AVX512 at 16. AUTO
selected CUDA. The [separate synthetic alignment](waves.tsv) checks the
full 1, 4, 8, 16 and 32 thread grid on gpu1 and the three CPU backends on
WSL. All 40 trees share a single SHA-256. CUPTI recorded 64 length launches
and 158 NNI center launches for each of the ten CUDA and AUTO cases.

[Test logs](tests.txt) cover 8/8 CTest entries on gpu1, 3/3 on WSL and six
WSL ASan/UBSan smoke runs. The determinism suite includes the eagerly
recomputed serial SPR reference, sparse profiles, constraints, nucleotide
ties and BIONJ. The smoke tests compare NONE against AVX512 on protein,
sparse and multi-cut alignments. The float normalization change rounds the
nucleotide posterior to storage precision before accumulation, resolving
an observed GCC 11 backend difference.

## 5K process and phase times

The [sequential repeats](repeat.tsv) below are the preferred gpu1 time
comparison. The CPU runs finished before the CUDA runs began. No other
Phase 2 tests ran alongside them. All four raw trees also matched the
primary matrix. Other users' workloads remained on the host. Values are
seconds at 16 host threads.

| Input | Backend | Top hits | NJ | ME NNI | ME SPR | ML lengths | ML NNI | Site likelihoods | Support | Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP | gpu1 AVX512 | 0.18 | 4.00 | 0.55 | 4.18 | 1.38 | 6.49 | 2.55 | 1.69 | 21.38 |
| LP | gpu1 CUDA | 0.37 | 3.39 | 0.63 | 4.19 | 1.72 | 14.26 | 0.35 | 0.49 | 26.08 |
| RVMT | gpu1 AVX512 | 0.61 | 6.18 | 0.98 | 5.80 | 2.50 | 10.72 | 4.00 | 2.99 | 34.40 |
| RVMT | gpu1 CUDA | 1.10 | 5.29 | 0.91 | 5.89 | 4.45 | 29.90 | 0.58 | 0.96 | 49.80 |

The original parity matrix below includes WSL, the concurrent gpu1 runs
and the instrumented AUTO runs. [Full precision results](phases.tsv)
also include gamma optimization and the remaining uninstrumented time.

| Input | Machine and backend | Top hits | NJ | ME NNI | ME SPR | ML lengths | ML NNI | Site likelihoods | Support | Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP | WSL AVX512 | 1.22 | 4.54 | 0.80 | 5.10 | 1.08 | 5.17 | 1.85 | 1.20 | 21.35 |
| LP | gpu1 AVX512 | 0.32 | 6.12 | 0.90 | 6.58 | 1.93 | 9.27 | 3.47 | 2.21 | 31.41 |
| LP | gpu1 CUDA | 1.01 | 8.51 | 0.80 | 6.32 | 1.95 | 16.27 | 0.39 | 0.56 | 36.68 |
| LP | gpu1 AUTO with CUPTI | 0.60 | 5.70 | 0.93 | 6.77 | 2.32 | 17.26 | 0.40 | 0.58 | 35.20 |
| RVMT | WSL AVX512 | 2.99 | 7.59 | 1.15 | 6.41 | 2.01 | 8.49 | 2.90 | 2.12 | 34.26 |
| RVMT | gpu1 AVX512 | 1.00 | 9.70 | 1.38 | 8.13 | 3.65 | 15.09 | 5.37 | 3.81 | 49.10 |
| RVMT | gpu1 CUDA | 1.60 | 10.18 | 1.84 | 14.19 | 5.30 | 33.70 | 0.66 | 0.98 | 69.80 |
| RVMT | gpu1 AUTO with CUPTI | 1.63 | 8.95 | 1.24 | 9.16 | 5.55 | 34.78 | 0.63 | 0.99 | 64.11 |

AVX512 finished both gpu1 panels faster than CUDA. CUDA gained time on
site likelihoods and support but spent longer in ML NNI. In the profiled
AUTO runs, the NNI center, optimization and selection kernels alone sum
to 10.59 s on LP and 23.34 s on RVMT. These account for roughly 61% and
67% of the respective ML NNI timers. Other work includes ancestor
preparation, transfers, host scheduling, convergence and the serial collar.
[CUPTI durations](kernels.tsv) measure kernel execution, not SM occupancy.
No speed ratio here isolates one source change. The shared gpu1 host had
a 20-core CPU quota, other jobs and overlapping verification processes.

## Scoring

Percentages come from `score_tree_unified`. Dashes mark metrics the scorer
does not supply for that dataset. [Accuracy](accuracy.tsv) includes the
raw fractions for the small strata and [inputs](inputs.tsv) identifies
the exact scorer, taxonomy, alignment and reference tree.

| Input | TreeAcc | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 | Gamma20LogLk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP 5K | 76.6471 | 76.7857 | 84.5070 | 19.3548 | 69.1429 | 93.8202 | — | −1,356,093.829 |
| RVMT 5K | 85.9716 | 87.1723 | 72.6937 | 58.3333 | — | — | 99.9935 | −3,518,656.434 |
| RVMT 77K | 97.9524 | 98.1855 | 92.9434 | 78.6127 | — | — | 99.9817 | −39,113,509.601 |

Compared with the supplied 77K VeryFastTree 4.0.5 estimates, the changes
in percentage points are +0.0524 TreeAcc, −0.0966 Mid, +7.2227 Deep and
−0.0083 Phylum F1. The upstream comparison uses rounded values.

The supplied upstream estimates were 76.67% for LP and about 86% for RVMT.
The new 5K topology scores reproduce the [partitioned SPR trial](../stage_gpu/spr_experiment.tsv).
LP Deep is 6/31 and RVMT Deep is 42/72. The raw trees differ from the trial
and the [previous stage](../stage_gpu/accuracy.tsv). LP Gamma20LogLk changed
by +0.001 relative to the trial. Partitioning changes which profiles a
move sees, and repeated ML searches now form the left/right product first.
No independent upstream rerun or statistical equivalence test was performed.

## Execution choices

* NJ builds the new device profile from both child slots in stream order.
  The host builds its own packed profile and updates its out-profile while
  a queued candidate row runs. Small scans use SIMD. Large refreshes use
  one rectangular batch with deduplicated active IDs, followed by the
  existing criterion corrections and deterministic selection. Each lane
  in a large batch folds sites in order with a shared distance table.
  Profile uploads and the per-join copy event are gone. A large scan can
  still block when the host needs its results, as can periodic resets.
* SPR freezes the cut boundaries at the maximum move length plus two,
  processes independent interiors with separate caches, refreshes the
  cut roots and their ancestors in postorder, then processes remaining
  moves. The planning width scales from 64 to 256 independently of thread
  count. The number of cuts depends on tree shape. The inner loop in
  each subtree uses a single thread. Sparse-distance reuse and deferred
  averages remain in the balanced search.
* ML uses a GPU frontier from 16 cuts. Each of the three NNI topologies
  has its own block. The posterior workspace reuses live ancestor slots.
  The device tree survives eligible rounds, receives changed collar
  profiles and supplies missing boundary profiles to the host. The
  uniform-rate sweep reuses its storage and rebuilds CAT profiles when
  needed. A CPU fallback can require materializing stale host profiles.
  Repeated Brent evaluations cache the products on both CPU and GPU.
  The ordered likelihood fold and rescaling still have serial dependencies.

### SPR device comparison

Median microseconds per synthetic batch over [five trials](spr_wave.tsv)
of 200 iterations each follow. Every six-pair result matched bit for bit.

| Active cursors | AVX512, 2 misses | AVX512, 6 misses | CUDA, 6 pairs |
| ---: | ---: | ---: | ---: |
| 1 | 6.96 | 12.62 | 290.45 |
| 4 | 7.94 | 13.61 | 77.76 |
| 8 | 8.67 | 18.10 | 110.95 |
| 16 | 9.85 | 51.27 | 374.04 |
| 64 | 322.70 | 430.42 | 443.71 |
| 256 | 1409.10 | 1980.25 | 1066.96 |

CUDA won the dense 256-cursor case. At 64 and below the CPU had the lower
median. Timings varied substantially under host contention. Real SPR uses
sparse profiles and cached distances, and independent trials finish at
different times. The synthetic comparison excludes those effects and all
tree edits. Production uses CPU subtrees. An end-to-end lockstep CUDA SPR
implementation was not benchmarked.

## Build provenance

WSL used an AMD Ryzen 9 7940HX and GCC 13.3. gpu1 used a Xeon Platinum
8558P, GCC 11.4, CUDA 12.8.61 and driver 580.159.04. The driver reports
`NVIDIA RPBZZZ6`, compute capability 12.0 and 97,887 MiB total memory.
The source manifest covers 71 files in total, including `src`, `tests`,
`CMakeLists.txt` and `main.cpp`. The Windows workspace, WSL build copy and
gpu1 mirror had the same line-ending-normalized digest.

```
4180c7508527fa29950b0a68cf917f7bd8a7bc3a1ee5a8aed9198306de5da79c
```

For this digest, replace CRLF with LF in each file. In Python `Path` sort
order concatenate each file's lowercase SHA-256, two spaces, its relative
POSIX path and LF, then hash the resulting manifest with SHA-256.
