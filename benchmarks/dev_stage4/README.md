# Stage 4 on gpu1

* [Accuracy and resource use](results.md) and [machine-readable measurements](results.tsv)
* [Stage diagnosis](diagnosis.md), [stage snapshots](stage_diag.tsv), [all rounds](rounds.tsv), [column statistics](columns.tsv) and [exploratory comparisons](ablations.tsv)
* [Same-host speed comparisons](timing.md), [phase ratios](pairs.tsv), [wave counts](profiles/width.tsv) and [host profile](profiles/before77.report)
* [Cross-backend hashes](parity.tsv), [test output](tests.txt), [release digest](frozen.sha256) and [measurement logs](logs.tar.gz)
* [Replay instructions](REPRODUCE.md)

## What changed

The ordinary double-precision protein search activates the changes. Input names, sequence identifiers, reference trees, taxonomy and panel membership play no role in inference.

**Quartet optimization.** Both Stage 3 implementations already form the twenty products of a pair once per branch search. Each subsequent Brent step applies a length-dependent exponential table. The cost includes a dependent site product, five branch fits per full quartet and repeated posterior rotations. The original kernel kept all three topologies on the same block.

Stage 4 gives each of 128 lanes a fixed subsequence of sites. Extracting powers of two keeps every partial significand in [1, 2). A fixed tree of multiplies combines the lanes. AVX and scalar paths evaluate the same tree, including the original positions of gap sites. One-shot scores keep their previous order. The new grouping changes rounding relative to earlier releases. The numerical test uses an independent frexp implementation and also bounds the difference from the previous serial fold.

An initial CUDA block fits the original center and runs the star test. When an edge needs comparison, three blocks can fit the arrangements concurrently. The original arrangement reuses both center posteriors. A device selection step carries pruning decisions and winning lengths into the next iteration. The stream returns one answer per batch to the host. Separate trial scratch avoids copying temporary data during growth of the ancestor bank. Mapped inputs are gathered once per consuming job before repeated quartet work. Single-use operations and writes can still cross PCIe.

**Neighbor joining and SPR.** Candidate batches pack stale out-distances followed by changed endpoints, including unequal row lengths. Both kernel shapes consume this layout. CPU scans skip the packed-vector walk for dense partners. A rejected balanced SPR chain can reuse a pending average with the same immutable input identity and owner. The same host SPR code runs for AVX-512 and CUDA.

**Likelihood search.** The previous two-edge test still covers small, weakly resolved neighborhoods. A second search starts at a weak attachment and follows longer paths towards the root. It compares both choices of pruned child with the original path, including likelihoods of collapsed side branches. Longer trials require substantial groups on both sides. A well-supported edge in the remaining tree can lie between the attachment and its destination. This is a bounded, directional search. It does not enumerate every possible SPR.

The CPU and GPU use the same trial ordering and snapshot. Proposals must improve on competing local scores, pass the existing likelihood threshold, and avoid previously used nodes. The program restores the original topology and lengths if the full batch fails to increase the fixed-rate tree likelihood. An increase in that objective does not guarantee better reference splits or a larger fitted Gamma20 likelihood.

## Profiling details

Stage 3 on 46.6K S submitted 2,139 NNI waves of 190,134 quartets. The median width was 77 and 730 waves had fewer than 32 jobs. A total of 119,010 star exits avoided fitting alternative topologies. Counters recorded 2,247,209 calls to the block posterior routine, 1,554,145 branch searches and 17,387,568 objective evaluations. Length optimization submitted 1,106 waves and 138,460 jobs with 830,760 branch searches. Two sweeps of three lengths account for that count. The first NNI round alone submitted 394 dependent batches. The original 77.5K S run submitted 4,545 NNI batches and 61,960 separate ancestor or rebuild kernels over the full inference.

For 342 sites and 20 categories, Stage 3 used 60,664 dynamic shared bytes per block. The revised layout uses 57,920 bytes by overlaying one-shot terms on the product buffer. At 519 sites these values are 90,400 and 86,240 bytes. The 128-thread fit uses 252 registers per thread. Both layouts permit one shared-memory-resident block at a time on an SM for these sizes. The stack frame fell from 224 to 152 bytes, with zero reported register spills in both builds. All downward profiles and live ancestor slots in the 46.6K counter run fit on device. [Raw counters](profiles/waves.tsv.gz), [baseline assembly statistics](profiles/before.ptxas) and [release assembly statistics](profiles/final.ptxas) give the underlying measurements.

A 32-second AVX-512 NJ sample during the gap ablation on 46.6K S attributed 39.64% of self samples to scanDistance and 36.49% to profileDist. The ablation affects a later ML phase. The [CPU sample](profiles/njCPU.report) uses 99 Hz with DWARF stacks. The full CUDA baseline on 77.5K S used 101.29 s in NJ, of which the wide and short pair kernels accounted for 12.66 and 6.92 s of measured device time. Other work includes host scans, list updates, synchronization, GPU scheduling and transfers. The traces do not isolate each of those costs at 510.9K.

## Measurement cutoff

The gpu1 release queue ended after both 161.1K CUDA scores. The interrupted 161.1K AVX-512 run has no timing result. The dedicated gpu3 series in [Stage 5](../dev_stage5/) takes over the large paired runs, 510.9K validation and full-program profiling. The fixed-tree comparison here isolates the effect of Stage 4 on ML-NNI. The original gpu1 records and test outputs remain in the archive.
