# SuperFastTree Stage 3

The development panel covers both alignments for SG019, SG006, SG018 and
RVMT 77K standard. A separate guard uses both alignments for one 5K case
from each suite. The search rule was fixed before scoring SG024, RVMT stress
or the global cases. Reference Newicks, taxonomy and supergroup metadata
are inputs to scoring only.

* [Accuracy, counts, likelihoods and memory](results.md) and [full observations](results.tsv)
* [Same-host comparisons and phase times](timing.md) and [machine-readable pairs](pairs.tsv)
* [Coverage by revision and alignment](coverage.tsv) and [output hashes](parity.tsv)
* [Ablations](ablations.tsv), [search activity](moves.tsv), [CPU samples](perf.tsv) and [GPU kernels](kernels.tsv)
* [Checks](tests.txt), [archived logs](logs.tar.gz) and [replay instructions](REPRODUCE.md)

Coverage counts are completed observations. Zero indicates missing data.
The 510K stress panel is optional. All reported accuracy changes compare the
same input bytes. Each alignment contributes once to the means below,
irrespective of the number of timing or parity runs.

## 510,871-sequence TrueMSA run

The CUDA 16-thread inference completed in **3,407.68 seconds** with a sampled
per-process peak of **18,738 MiB (18.30 GiB)** and a host RSS peak of
27.89 GiB. This meets the 25 GiB VRAM target for this run. There were 505,967
unique sequences. Joining took 1,875.29 s and ML-NNI took 813.39 s. The run
shared a GPU with other jobs and the per-process sampler ran every 50 ms.

TreeAcc was **85.7021%** (437,686/510,706). The 510K standard SuperMUSCLE
alignment, alternative builds and a 510K CPU comparison were outside the
resumed run list. No speed ratio, accuracy delta or cross-backend parity
can be inferred at this size. The actual 510K tree took 0.504 s to score in
the report pass. Five [additional invocations](score/gpu1_predictions.tsv)
had a median of 0.405 s. The 0.3 s goal remains open on this host.

## What changed

The CPU path precomputes amino-acid comparisons for a shared internal endpoint
in wide NJ searches. It skips empty sites and advances the other endpoint's
packed-vector index across intervening positions. It retains the original site
order and double-precision reduction. This removes repeated work within a row.
It leaves the number of candidate pairs, neighbor horizon and refresh logic intact.

[CUDA joining](joining/README.md) already recycled dead internal profiles on
Stage 2. The new kernel updates the out-profile while the parent is still in
registers. A warp per site handles full resets in active-node order. Short
batches use more threads per pair. Device slots are reused first. Excess
internal profiles can occupy mapped host memory.

The uniform-rate likelihood sweep reuses a dying child's vector only after both
children have contributed to the site score. Its live rows and ordered site
factors share the CAT allocation. Independent column tiles limit workspace.
CAT needs random access to all downward profiles. The resident bank is limited
to the smaller of 20 GiB and 75% of available device memory, with excess rows
in pinned host RAM. Ancestor storage has a separate 1 GiB device budget.
[The allocation checks](memory/README.md) count transient growth and expose
the host-memory cost. Mapping can make PCIe traffic expensive.

The ME path estimates the simultaneous upward, downward and growth allocations.
If the estimate exceeds 22 GiB or 75% of free VRAM, ME waves use the CPU.
Consequently the standard global cases take the CPU ME path even on CUDA.
The run logs show two full ME-SPR passes. The logarithmic count is the NNI
round budget. The radius-two search already had a resident GPU implementation.
For a wide enough frontier the revised wave selector keeps a resident ML tree
on the GPU through heavily pruned rounds. A genuinely narrow frontier can still
trigger a full transfer. The logs do not measure transfer bytes.

## Accuracy evidence

The Stage 2 CAT search considered adjacent edges when both local support
differences were at most 5 and at least one was at most 0.1. The additional
case requires all five flanking subtrees to be internal and the sum of the
two support differences to be at most 5. The existing likelihood check still
decides whether to keep the batch. This uses the existing thresholds and
adds no CLI options. The tests isolate the change in candidate selection,
without attributing missed splits to top hits, rate saturation or SPR radius.

| Development alignment | Δ all splits | Δ Shallow | Δ Mid | Δ Deep | Δ Gamma20LogLk |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG019 T | +2 | +2 | 0 | 0 | +3.902 |
| SG019 S | +1 | +1 | 0 | 0 | +11.172 |
| SG006 T | 0 | 0 | 0 | 0 | 0.000 |
| SG006 S | +2 | +1 | +1 | 0 | +6.040 |
| SG018 T | +7 | +7 | 0 | 0 | +77.036 |
| SG018 S | +24 | +23 | +1 | 0 | +153.751 |
| RVMT 77K standard T | +12 | +6 | +4 | +2 | +42.241 |
| RVMT 77K standard S | +11 | +10 | +1 | 0 | +64.366 |

Against Stage 2, TreeAcc increased on seven of eight development alignments
and tied once. The unweighted mean change was **+0.01827 percentage points**
(+0.45413 against 0662d11). Fifty of 59 additional splits were shallow.
Both extra Deep splits came from RVMT standard TrueMSA. On the 46.6K
SuperMUSCLE alignment, Mid increased from 488 to 489 of 814 and remained
below the 494 recovered by 0662d11. Deep remained at 11 of 93. The evidence
supports a small gain and leaves the main deep-recovery goal open.

The four 5K changes against Stage 2 were 0, +4, +3 and +3 recovered splits,
or +0.05029 percentage points on average. Gamma20LogLk increased on all four.
These four guards do not repeat the complete 22-alignment Stage 2 study.
On held-out SG024, TrueMSA gained six splits and SuperMUSCLE lost two.
The latter lost two shallow splits despite a 1.219-unit likelihood increase.

## Held-out results

| Alignment | TreeAcc | Δ Stage 2 (pp) | Mid | Deep | Backbone | Boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG024 T | 65.752% | +0.059 | 202/229 | 66/86 | — | — |
| SG024 S | 59.685% | −0.020 | 181/229 | 36/86 | — | — |
| RVMT stress T | 93.023% | — | 916/2154 | 2/346 | — | — |
| RVMT stress S | 89.385% | — | 633/2154 | 0/346 | — | — |
| Global 161K T | 98.352% | +0.011 | 2727/2997 | 265/414 | 125/175 | 172/178 |
| Global 161K S | 86.722% | +0.019 | 1993/2997 | 72/414 | 9/175 | 97/178 |
| Global 510K T | 85.702% | — | 8163/9073 | 777/1110 | 122/175 | 164/178 |

On global 161K T the candidate recovered 17 more splits than Stage 2, including
six Mid splits. Backbone recovery increased from 122 to 125. On S it recovered
30 more splits, including eight Mid. Neither alignment improved Deep or Boundary
over Stage 2. On S, all three builds recovered nine backbone splits. Master
recovered three more Deep splits than the candidate even though the latter
gained 261 splits overall. RVMT stress remains especially difficult. No change
was made to the search after reviewing these results.

## Performance evidence

The WSL Stage 2 CPU-clock samples during 46.6K NJ attributed 79.85% (T)
and 78.09% (S) of self time to profileDist. In the Stage 3 77K T sample,
profileDist and scanDistance accounted for 46.18% and 32.17%.
The inputs and sampling windows differ. These shares locate work and do
not establish an isolated speedup. In the Stage 2 77K T CUPTI trace,
optimizeNNI consumed 174.26 of 272.16 summed kernel seconds (64.03%).
The trace reported zero drops. Kernel duration shares exclude host work
and waiting.

All measurements were made under shared load. The gpu1 CPU cgroup has a
20-core quota shared with other workloads. The machines also ran multiple
benchmark processes. Each new run has a preflight GPU and CPU snapshot in
the log archive. The 46.6K gpu1 runs with the final executable were separated
in time. The WSL 46.6K T and gpu1 77K T comparisons ran CUDA followed by
AVX-512 in one sequence. The gpu1 77K S CUDA run followed AVX-512 and
overlapped 510K joining. Different CPU and GPU competition can reverse
a comparison. Phase ratios and Newick equality are recorded separately.

The 46.6K T and S gpu1 final-binary ratios were 1.203× and 1.454×. With
the earlier executable, CPU times of 139.21 and 158.47 seconds were faster
than the final CUDA times of 175.44 and 172.85. The intervening change was
in CUDA joining only. The earlier CPU observations stay in the ablation table.
The WSL 46.6K T pair took 325.52 and 266.46 seconds on AVX-512 and CUDA.
On gpu1 the 77K T CUDA run spent 240.73 of 525.33 seconds in ML-NNI.
On the 77K T pair, CUDA took 525.33 s against 678.80 s on AVX-512
(1.292×). On S, joining was faster on CUDA, 203.24 s versus 266.33 s.
ML-NNI took 329.83 s versus 102.53 s and total time was 718.86 s versus
697.57 s (0.970×). The archived 77K T GPU baseline took 388.51 s under
different load. The 161K timings are AVX-512 only. These results do not
establish a decisive overall advantage over master.

## Provenance and interpretation

The resumed study ran on gpu1, including compilation of the scorer, scoring
of every available gpu1 tree, aggregation and verification. In the TSVs,
`score_origin` distinguishes these per-run scores from the observations already
saved before the restart. The latter retain their original hashes and logs.
All 40 gpu1 predictions were scored again. The 31 with earlier saved scores agreed.
Three console-only observations are identified in [tests.txt](tests.txt).
They do not enter paired timings or deltas. The stress panels have no complete
baseline archive. No local workload was restarted.


* `scan` is a CPU-only common-endpoint ablation. `inner` adds the joint support
  rule on the 5K guards. `before_mapped_nj` identifies the earlier linked builds
  before mapped overflow in NJ. The final tables exclude these trials. Run
  names beginning with `repeat` are fresh measurements of the final executable.
* For the pooled 5K TrueMSA matrix, WSL ran CUDA and AUTO, and gpu1 ran AVX-512,
  AVX2 and NONE at 1, 4, 8, 16 and 32 threads. WSL also ran AVX-512 at 16.
  The 26 observations have one Newick SHA-256 and one printed Gamma20LogLk.
  A single observation in the parity table is a reference hash only.
* The [scorer](score/README.md) was checked field by field against the supplied
  Python harness at both band settings. Its global self-tests are independent of
  the inference results. Wall timings in the main tables exclude scoring.
* The [input digests](inputs.sha256) identify the large alignments and reference
  material. The executable digest is stored per run. The two source histories
  have distinct commit IDs and matching source trees. The master comparison
  uses Git objects from the dev history or verified archived observations.
  No checkout of the production branch or comparison against the live
  production executable is required.
