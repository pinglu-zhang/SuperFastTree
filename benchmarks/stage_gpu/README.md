# CUDA and SIMD results on two 5K protein alignments

**All 64 accelerated runs passed raw byte comparison.** Every accelerated tree for a given alignment had the same SHA-256 on the Ryzen and the Xeon with the SM 120 GPU. All reported accuracy metrics matched Stage 2A on both panels. The old and new trees have different hashes. The reference here is commit `4eec615`, based on VeryFastTree 4.0.5. No separate upstream binary was benchmarked.

The workload was `-lg -gamma -double-precision` with the default search and 1,000 SH replicates on each `true_msa_f90.afa`. Only the two named 5K panels and synthetic units were run. The measurements establish parity on these inputs. Larger runs, other GPUs and arbitrary alignments remain unverified.

## Process wall times

| Host | Panel | Threads | Stage 2A AVX512 | AVX512 | CPU speedup | CUDA | CUDA speedup vs Stage 2A | CUDA speedup vs AVX512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WSL | LP | 16 | 22.695772 | 18.413515 | 1.233× | — | — | — |
| WSL | LP | 32 | 31.104840 | 18.964379 | 1.640× | — | — | — |
| WSL | RVMT | 16 | 38.251939 | 30.337694 | 1.261× | — | — | — |
| WSL | RVMT | 32 | 50.426965 | 31.801040 | 1.586× | — | — | — |
| gpu1 | LP | 16 | 56.370100 | 40.319380 | 1.398× | 34.197709 | 1.648× | 1.179× |
| gpu1 | RVMT | 16 | 77.100532 | 60.273769 | 1.279× | 63.671833 | 1.211× | 0.947× |

The first CUDA run was faster than AVX512 on LP and 5.6% slower on RVMT. A second 16-thread CUDA run after the AVX512 repeat took 46.896323 s on LP (0.860× vs AVX512) and 86.298851 s on RVMT (0.698× vs AVX512). CUDA did not consistently reduce end-to-end time relative to AVX512. In the repeat, CPU-side SPR alone took 11.316 s longer on LP and 23.487 s longer on RVMT. Site likelihoods and support each stayed within 0.02 s of the first run.

Every wall-time entry above is a single process measured in seconds with Python `time.perf_counter()`. Timing starts before process creation and ends after exit. Hashing and scoring are excluded. Each speedup divides the indicated reference time by the accelerated time at the same thread count on the same host.

* WSL used the Ryzen 9 7940HX with GCC 13.3 and native AVX-512. The paired runs used `GOMP_SPINCOUNT=20000` and alternated the original and accelerated builds at each thread count.
* gpu1 used a Xeon Platinum 8558P under a 20-CPU quota, GCC 11.4, CUDA 12.8.61, driver 580.159.04 and SM 120 with 97,887 MiB reported device memory. Another workload shared the host. The unprofiled 16-thread CUDA run, unmodified reference, timed reference and AVX512 repeat ran sequentially after the concurrent parity tests. Changes in host contention can shift wall times, particularly SPR. Cross-host times cannot isolate GPU speedup.
* The first 16-thread CUDA run recorded sampled memory maxima of 5,496 MiB for LP and 9,744 MiB for RVMT. Across all CUDA and AUTO measurements the largest sample was 9,974 MiB. Samples were per process every 100 ms and can miss short peaks.

## Phase breakdown on gpu1

| Panel | Build | Top hits | NJ | ME NNI | ME SPR | ML lengths | ML NNI | Site likelihoods | Support | Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP | Stage 2A + timers | 0.388148 | 6.017124 | 1.164081 | 14.914441 | 2.315478 | 12.693256 | 4.204732 | 3.102854 | 45.518505 |
| LP | AVX512 | 0.403432 | 6.392757 | 1.087458 | 11.000805 | 2.312416 | 11.529789 | 4.216691 | 2.682808 | 40.319380 |
| LP | CUDA | 0.576028 | 6.752927 | 0.886133 | 9.200212 | 2.282528 | 12.264045 | 0.507860 | 0.586206 | 34.197709 |
| LP | CUDA repeat | 0.595587 | 7.323033 | 1.087798 | 20.516250 | 2.335841 | 12.403303 | 0.511803 | 0.602218 | 46.896323 |
| RVMT | Stage 2A + timers | 0.972263 | 10.726689 | 1.518566 | 24.666814 | 4.594381 | 20.999150 | 7.196764 | 5.699427 | 77.486884 |
| RVMT | AVX512 | 1.201110 | 9.329175 | 1.370830 | 14.598020 | 4.306382 | 17.678987 | 6.027263 | 4.600660 | 60.273769 |
| RVMT | CUDA | 1.822190 | 11.287225 | 1.803417 | 18.899247 | 4.430300 | 21.309058 | 1.088853 | 1.074296 | 63.671833 |
| RVMT | CUDA repeat | 1.716980 | 11.668304 | 1.787098 | 42.385887 | 4.500376 | 20.449093 | 1.091485 | 1.083014 | 86.298851 |

These 16-thread durations are in seconds. The reference phase row comes from a separate copy of Stage 2A with the same steady-clock timers. Both of its trees matched the original release byte for byte. The unmodified release provides the wall baseline in the first table. `fastNJ` excludes top hits here. Site likelihoods include both CAT and Gamma sweeps. Support includes quartet optimization and SH bootstrapping. [phases.tsv](phases.tsv) also lists Gamma rescaling and the unclassified remainder, including startup, tree I/O and work between timed functions.

At 16 host threads the CUDA path uses the GPU for leaf and profile distance batches, out-profile updates, CAT recomputation, multi-rate likelihoods, split quartets and SH support. The short or pruned ME and ML frontiers use host SIMD. SPR, the initial fractional-profile length pass and standalone scalar tree likelihoods run on the host. ML NNI and SPR together took 62.8% and 63.1% of the first CUDA run’s wall time on LP and RVMT, respectively.

[CUPTI data](kernels.tsv) came from separate 8-thread CUDA runs, with zero dropped activity records. The device bootstrap kernels totaled 22.872 ms on LP and 23.961 ms on RVMT. These numbers exclude quartet searches, copies and host scheduling. A 480-row synthetic unit with one host thread additionally exercised 33 ML NNI launches and 32 length-optimization launches. Its output matched AVX512. Kernel times cannot be added to the wall measurements.

## Accuracy and identity

| Panel | TreeAcc | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 | Gamma20LogLk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP | 76.890330 | 77.058824 | 83.802817 | 19.354839 | 68.571429 | 93.820225 | — | −1356080.141 |
| RVMT | 85.871523 | 87.193812 | 71.955720 | 52.777778 | — | — | 99.981597 | −3518722.200 |

[Full scorer output](accuracy.tsv) gives both versions at the scorer's precision. Percentages above are rounded to six decimals. The printed likelihood has three decimal places. A dash indicates that the staged harness does not define the score for that panel.

| Alignment | Bytes | Accelerated Newick SHA-256 |
| --- | ---: | --- |
| `lp_5k_std_r1` | 213596 | `03c3e0b00838f005753c506ac7936903313ca48749734671fb5f057687d38f99` |
| `rvmt_5k_L2_r1` | 213881 | `0a0fba5a8d64db5b9ebbd26db3cc1d3280cc02c611aa13344df29086e294c9e3` |

[Exact split comparison](splits.tsv) found 4,970 of 4,975 LP internal splits shared with Stage 2A. The five replacements affected sides of at most 16 leaves and changed no true split. Of the shared LP splits, 26 changed their printed support. RVMT preserved all 4,997 splits and their support. Both trees changed printed branch lengths. The shared deterministic transcendental functions and site-ordered bootstrap accumulation change floating-point rounding relative to Stage 2A.

[runs.tsv](runs.tsv) records the binary and input digests, selected extension, raw tree hash, byte count, printed Gamma and memory peak. The 56 primary parity results cover the following combinations, followed by four WSL and four gpu1 repeats. Eight original or instrumented reference runs are separate. `matches_wsl` compares to the **accelerated** WSL tree, so reference rows have zero in that column.

| Host | Requested backend | Threads |
| --- | --- | --- |
| WSL | NONE, AVX2, AVX512 | 1, 4, 8, 16, 32 |
| gpu1 | CUDA | 1, 4, 8, 16, 32 |
| gpu1 | AUTO → CUDA | 1, 4, 16 |
| gpu1 | AVX512 | 1, 4, 16 |
| gpu1 | AVX2, NONE | 16 |

The 32-thread CUDA check used eight cores with passive OpenMP waiting to respect the shared CPU budget. The first AVX512-16 gpu1 parity run overlapped this check. The wall comparison uses the later repeat. Some other parity runs overlapped builds, tests or other parity jobs. The named run directories in the [reproduction procedure](REPRODUCE.md) distinguish these measurements.

## Implementation and limits

* `AUTO` checks for an available CUDA device and otherwise follows the compiled CPU priority. Explicit CUDA, AVX512, AVX2 and NONE share one binary. An omitted extension on the 97-row protein unit selected CUDA, and `CUDA_VISIBLE_DEVICES=""` selected AVX512. Both and explicit CUDA produced `85ebcca38427aa4373194dec1f2eb5fd1234cd63d0f370e2fe7cf86927ae37aa`.
* The CUDA backend retains host SIMD for short operations. Joining uses transposed byte codes, recycled internal slots, a resident out-profile and batched candidate scans. Likelihood work uses dependency levels, batches of rate categories sized from free memory and an ordered postorder product per column. CPU and GPU split testing use bounded batches of upward profiles and the same position-major bootstrap counts. Device buffers and pinned staging are reused within batches. The joining pool is released before refinement. Some wave and quartet workspaces are allocated at pass boundaries.
* Independent ME and ML waves preserve visit order inside each cut. The scheduler uses host work for narrow or heavily pruned rounds. The first length pass still has fractional weights. The GPU quartet model uses binary gaps. Diagnostic star-test counts can undercount GPU work because the GPU search does not increment the host debug counter.
* The proposed SPR partition at `maxSPRLength + 2` kept accepted moves inside the cut but changed the profiles visible to later candidates. [The trial](spr_experiment.tsv) lowered LP TreeAcc from 76.890330 to 76.647071 and Gamma20LogLk from −1356080.141 to −1356093.830. Shallow also fell on both panels. The release retains global move order with deferred averages, profile reuse and packed distances. [The one-thread diagnostic](spr_profile.tsv) reduced LP SPR time from 9.908 to 5.827 seconds under `-noml -nosupport` while preserving those diagnostic tree bytes. Subtree-parallel GPU SPR and its proposed speedup remain unachieved.
* Double-precision arithmetic disables FMA contraction in both compilers. CUDA uses the same four-lane reduction and Brent search ordering as the CPU. The bitwise CUDA unit checked one million random inputs for exp, log, weighted profile distance, posterior profiles and pair log likelihood, including ordered 64-site prefixes against scalar, AVX2 and AVX512 arithmetic. The [binary128 sample](quad_check.tsv) measures approximation error separately. These finite samples do not establish a universal worst-case ULP bound.

### Capacity estimates

For 510,871 distinct rows and 384 sites, the array dimensions give 196,174,464 bytes for one unpadded leaf-code array and about 16.08 GiB for the recycled joining pool. The optional dense ME down/up arrays together take about 64.31 GiB. A single ML rate needs about 29.23 GiB of internal vectors and 1.46 GiB of ordered likelihood terms. A full ML upward workspace can add another 29.23 GiB in the wave path. Split testing instead limits the number of simultaneously live upward vectors. The bootstrap counts occupy 3,072,000 bytes plus seven padding doubles. Joining, ME and ML have different lifetimes. These are array sizes calculated from the code. They exclude the CUDA context, transient storage, host-side tree profiles and all other allocations. No large-panel run or peak-memory guarantee is implied.

## Test evidence

The final WSL release passed all three CTest entries, including `determinism.py` at 1, 4, 8, 16 and 32 threads. The unified gpu1 build passed six numerical tests, including the four CUDA tests. An earlier WSL ASan and UBSan build passed all three CTest entries. After the last SPR and vector exponential edits, the sanitizer build passed both numerical tests and four end-to-end protein runs covering ordinary and sparse alignments under NONE and AVX512. No sanitizer diagnostics were reported. The two backends emitted identical bytes on each unit alignment.

Two additional WSL CPU builds with native optimization disabled selected SSE3 and AVX2 respectively when the extension was omitted. Their numerical tests passed and both produced the same 97-row protein unit hash as the CUDA build.

See [REPRODUCE.md](REPRODUCE.md) for commands, [inputs.sha256](inputs.sha256) for the input manifest and [spr_trial.patch](spr_trial.patch) for the isolated partition experiment.
