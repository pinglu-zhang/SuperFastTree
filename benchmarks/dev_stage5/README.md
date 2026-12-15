# Stage 5 on gpu3 and gpu1

The standard 510,871-sequence TrueMSA run took **720.82 s on CUDA and 1,319.63 s on AVX-512**, a **1.83× wall-time speedup** on gpu3 with 16 threads and double precision. CUDA used 29.43 GiB peak VRAM and 29.57 GiB peak RSS. AVX-512 used 37.37 GiB peak RSS. The complete Newick file matched the frozen Stage 4 release. Both release backends and the frozen binary recovered **437,726 of 510,706** scored splits, including 782 of 1,110 deep splits, 122 of 175 backbone splits and 165 of 178 boundary splits. The fitted Gamma20 log likelihood was −54,363,143.885.

* [Accuracy and resources](results.md) and [all measurements](results.tsv)
* [Scheduler comparison](balance.md) and [both builds](profiles/builds.tsv)
* [Timing and profiles](timing.md), [paired phase times](pairs.tsv) and [kernel activity](profiles/kernels.tsv)
* [SHA-256 checks](parity.tsv), [tests](tests.txt) and [logs](logs.tar.gz)
* [Replay instructions](REPRODUCE.md) and [the Stage 4 reference](../dev_stage4/)

## Release checks

All **374 release measurements on 22 alignments** matched the corresponding frozen Stage 4 prediction SHA-256, split counts and reported Gamma20 log likelihood. The 5K checks covered four alignments, five backends and five thread counts on each server, for 200 runs. The three 10K panels on gpu1 added 150 runs. The remaining 24 covered regression inputs, 17 dedicated formal runs and a separate profile. The first scheduler build and the controls are recorded separately. Absent phylum annotations are shown as dashes.

CUDA CTest passed 8/8 on both machines. The CPU-only and ASan/UBSan configurations each passed 3/3 on gpu1. Sanitized 5K inference with leak detection matched the frozen hash. CUDA memcheck reported zero errors in joining and quartet tests. A replay of the archived logs regenerated all 13 result tables and reports byte for byte.

CUDA reduced total time on all seven dedicated pairs, with gains ranging from 1.24× to 1.83×. AVX-512 was faster for the complete ML-NNI phase in all seven pairs. The main limits were pruned ML rounds and host profile scans. The standard command uses these changes automatically. No dataset identifiers, case-specific dispatch or new CLI options enter inference.

## 510,871 sequences

Every output below matched the full Newick file and the Gamma20 log likelihood from the frozen GPU build of Stage 4. S denotes SuperMUSCLE. The deepest splits remained difficult, particularly on the stress alignments. The release preserves the earlier topology.

| Alignment | CUDA s | Peak VRAM GiB | Peak RSS GiB | TreeAcc % | Deep | Backbone | Boundary |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard TrueMSA | 720.82 | 29.43 | 29.57 | 85.7100 | 782/1110 | 122/175 | 165/178 |
| Standard S | 838.86 | 34.74 | 31.00 | 60.5628 | 362/1110 | 5/175 | 87/178 |
| Stress TrueMSA | 706.96 | 29.71 | 29.33 | 81.3537 | 25/1110 | 20/175 | 85/178 |
| Stress S | 923.10 | 35.98 | 30.29 | 51.4776 | 0/1110 | 1/175 | 39/178 |

The [unprofiled replay comparisons](timing.md) on the last three inputs gave 1.41×, 1.46× and 1.57× speedups over the frozen binary. Standard TrueMSA has a matched instrumented comparison. The clean CUDA measurement reached the sub-25-second top-hits goal on both TrueMSA inputs. The two SuperMUSCLE runs took 31.96 and 35.60 s for top hits.

## What changed on 510K TrueMSA

The two profiled runs finished in 1,040.85 and 718.41 s, a 1.45× improvement. The separate formal measurement took 720.82 s. The matched profiles show that NJ and ML-NNI accounted for most of the saving. NJ fell from 485.47 to 365.71 s, while ML-NNI fell from 263.29 to 152.24 s. ME-SPR improved only slightly, from 52.41 to 50.16 s.

CUPTI measured 50,980 launches and 153.27 s inside `optimizeNNI` initially, then 28,462 and 83.28 s. The host performed more of the independent work. The count of `gatherInputs` launches fell from 41,369 to zero, removing 12.74 s of mapped-input gathering. The resident path still transfers profile updates. `profilePairs` decreased from 144.98 to 119.57 s with 8,542 launches in both builds. The short-row threshold increased `shortPairs` from 1,223,618 calls and 53.12 s to 1,400,280 calls and 58.33 s. Batching these dependencies remains an open optimization.

The [timing report](timing.md) includes each phase, sample windows, instrumented comparisons and historical context. The unprofiled CUDA run was 4.73× faster than the archived 3,407.7 s on shared gpu1. The 6.49× to 9.16× range against the supplied upstream timings also crosses environments. Only the adjacent CUDA and AVX-512 pairs measure backend differences on the same release.

## What limited the search

The standard 510K TrueMSA alignment has 321 sites after filtering and 505,967 unique leaves. SuperMUSCLE has 384 sites. The corresponding stress inputs have 320 and 396 sites. The memory footprint depends on both the number of unique leaves and the alignment width.

**Top hits.** The leaf kernel ran for 3.52 s of a 60.13 s phase in Stage 4 and 3.77 s of a 21.56 s phase in Stage 5. Sorting, heap maintenance and comparisons together accounted for about 46% of the host samples in the top-hits window. The existing transposed alignment already coalesced seed loads. Stage 5 shares a target across four query rows with a shared-memory gap-aware distance table. The larger saving comes from ranking the transferred rows in parallel and selecting a prefix before sorting. Each row has distinct partners and at most one self entry. Retaining one extra candidate before removing self preserves the same total order. CPU close-neighbor scans reuse the same 16-target tiles as the seed scan.

**Neighbor joining.** The initial trace contained 1,223,618 short distance launches and 8,542 wide ones. Their measured GPU times were 53.12 and 144.98 s. The host also spent substantial time maintaining lists and rebuilding the out-profile. Stage 5 stores codes, weights and frequency vectors separately. A symmetric matrix with an identical row and column prefix needs only one triangle of that prefix. Custom matrices with unequal direct distances retain both directions. A full reset now shares the normalized device out-profile with the host when there are no constraints. Active rows are compacted before selection and a reset clears only the reverse-pair entries that can be read.

The winning first endpoint can change the second endpoint of a hill-climb step. A single speculative batch across every bucket could publish stale distances for the wrong partners. The release keeps this dependency. It packs changed partners and stale out-distances together and lowers the device threshold from 32 to 12. Shorter rows still have a host path. The host also needs profile values for the two final join distances, self distances, the root and the next ME stage. The host and device therefore still maintain copies. Tiny batches and explicit transfers remain a cost.

**CPU distances and SPR.** Four compatible targets share query descriptors and the projected vector in the inner loop. The SIMD operations preserve the expression `(a[k] * b[k]) * eigen[k]` and the existing four-lane fold. Pre-scaling one operand by the eigenvalue could round differently. Sparse partners use their own packed offsets. A query without gaps avoids the walk over skipped positions. Balanced SPR already parallelized independent cuts. Stage 5 initializes its four full-length indexing arrays once per worker and restores changed identities between cuts. The ordered swap and rollback logic is unchanged.

**ML.** Stage 4 already prepared each site product once per branch search and used the same 128-lane reduction in both lengths and NNI. The two sweeps of three dependent lengths use the preceding fit at every step. Stage 5 retains these dependencies. It assigns longer independent subtrees to host workers while the GPU advances the other subtrees in waves. A frozen boundary separates the writes. Only missing inputs are fetched before the split, then the host publishes its owned descendants before the serial pass. Thin or heavily pruned rounds keep the existing dispatch. Ancestor depth buckets retain their storage across waves. The traversal count is a round-level check. Reattachment still uses the existing bounded search on the resident tree.

**Device memory.** Joining and likelihood banks can each use up to 75% of the free memory at their own allocation points. A single live NJ internal profile represents at least two leaves. Likelihood needs one slot per internal node. The uniform-rate sweep reuses the downward allocation, and the ancestor bank can grow within one quarter of the remaining free memory measured at its creation. Oversized inputs retain the mapped tail. The Stage 4 limits for the three banks were 20 GiB, 18 GiB and 1 GiB, respectively. Explicit small allocations in the CUDA tests still exercise the fallback. A fully resident bank still uses PCIe for job submission and transferring host-owned changes.

## Checks on exploratory choices

All three synthetic matrix variants returned the same raw output hash. The transposed neighborhood variant took about 35.2 ms on the mixed matrix against 35.0 ms for Stage 4. Its extra allocation was omitted. The four-row leaf experiment alone was slightly slower on that synthetic workload. The improvement in complete top-hit selection should be attributed to the phase as a whole.

An exploratory single-round ML run used the saved 77.5K SuperMUSCLE ME tree on gpu1. The shared-host ML-NNI times were 37.78 s for the device-only trial and 13.27 s with the initial hybrid scheduler. Both emitted the same SHA-256. That initial experiment used a device weight of 12 for NNI. The first full build used 24. The final comparison below supports a weight of 4 for NNI and 12 for branch lengths. The [dedicated results](timing.md) are the basis for speedup comparisons. The archive preserves the experimental logs, including the separate 22-second host sample late in the baseline NJ phase.

## CPU and GPU search checkpoints

The [15 checkpoint records](profiles/checkpoints.tsv) compare like-for-like outputs on 161,093 TrueMSA sequences. The four NJ checkpoints share SHA-256 `aea9ce419a9efcec019399fad7cbef43408cd91b42363ffc3e6dfcb25bfc28a1`. Both ME checkpoints and all nine ML checkpoints also matched within each phase. These runs start new processes at phase boundaries and use different instrumentation from the unprofiled full searches.

| Backend | Stage | Top hits s | NJ s | Sum s |
|---|---|---:|---:|---:|
| AVX-512 | 4 | 12.83 | 172.47 | 185.30 |
| AVX-512 | 5 | 12.29 | 165.18 | 177.47 |
| CUDA | 4 | 10.58 | 97.06 | 107.65 |
| CUDA | 5 | 5.58 | 81.27 | 86.85 |

The CPU gain was modest. Top hits plus NJ fell by 4.2% in one matched pair. The [AVX-512 perf recordings](profiles/avx161.tsv) show `scanDistance` and `profileDist` retaining 76.82% of sampled CPU time in the final build. The four-target loop accounted for 2.74%. The packed sparse cases and individual distance evaluations remain major costs. The tables combine methods from the exported perf reports, with a 0.2% per-symbol threshold. Neither recording lost samples.

## ML-NNI and workload balance

The [per-round records](profiles/ml_rounds.tsv) show the same swap counts, maximum deltas and reported likelihoods in every paired search. In standard 510K TrueMSA, the CUDA scheduler won both opening rounds and the full final pass. The following times use the printed start and end markers, rounded to hundredths of a second. The ML-NNI phase timer also includes setup and work between rounds.

| 510K TrueMSA | CUDA s | AVX-512 s |
|---|---:|---:|
| Round 1 | 24.65 | 29.26 |
| Round 2 | 21.63 | 26.60 |
| Round 3 | 30.99 | 14.58 |
| Round 4 | 16.71 | 6.01 |
| Round 5 | 8.67 | 2.95 |
| Gap before round 14, including reattachment | 18.59 | 27.67 |
| Round 14 | 21.56 | 23.55 |
| Complete ML-NNI timer | 152.15 | 133.51 |

The excess in rounds 3–5 alone was 32.83 s. The scheduler still leaves heavily pruned passes on the device to avoid republishing a dense tree. Narrower waves and residual host overhead warrant separate measurement before changing that decision. Both runs evaluated 88,154 reattachment targets, kept 1,397 moves and retained 29 beyond radius two.

The [checkpoint comparison](profiles/checkpoints.tsv) holds the serialized 161K TrueMSA ME tree fixed. Timings below are seconds for a single ML-NNI pass. The two concurrent columns measure elapsed time since the start of the parallel region. The overall timer includes downloads, publication, and processing the remaining top of the tree.

| Host cut count out of 307 | Host internal nodes | CPU work | GPU work | Download | Upload | ML-NNI | ML lengths |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45 | 62,282 | 1.92 | 9.73 | 0.001 | 0.38 | 11.25 | 16.33 |
| 71 | 89,870 | 2.58 | 7.64 | 0.26 | 0.40 | 9.39 | 16.44 |
| 102 | 115,364 | 3.29 | 5.29 | 0.45 | 0.38 | 7.23 | 16.30 |
| 123 | 127,471 | 3.58 | 4.24 | 0.35 | 0.48 | 6.14 | 14.51 |
| AVX-512 | all | — | — | — | — | 5.36 | 19.28 |

The first three runs used the same subdivision for lengths. The last CUDA run also assigned more length work to the CPU, bringing the concurrent times to 3.81 and 3.69 s for the first pass. All checkpoint files matched byte for byte. A separate full 77.5K SuperMUSCLE trial reduced total time from 154.85 to 136.12 s, with the same output. The released build kept the new subdivision and removed the timing instrumentation. Its 161K checkpoint measured 6.43 s for ML-NNI and 14.09 s for lengths. The frozen binary took 14.73 and 21.40 s respectively.

The compiled `optimizeNNI` uses 252 registers per thread in both releases. With 335 sites and 20 rate categories, 56,800 dynamic shared bytes per 128-thread block allow one resident block per multiprocessor. Restricting the on-chip products to two 128-site tiles reduced this to 44,160 bytes and raised the occupancy limit to two blocks. Its ML-NNI time increased from 10.88 to 11.97 s. The release keeps the full product cache where it fits. The archive includes the occupancy queries, verbose ptxas output and the SIMD disassembly. In the AVX-512 build, two ZMM loads and a YMM tail supply all four dense partner dot products.
