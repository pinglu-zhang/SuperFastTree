# Stage 2A CPU measurements

The reference is commit `8b8ea3c` running at the default level 3. The optimized binary defaults to level 4. Both used GCC 11.4.0 on gpu1 (Xeon Platinum 8558P), CMake `-DUSE_NATIVE=ON -DUSE_AVX512=ON`, `make -j 16`, `-O3` and `-ffp-contract=off`. The CPU quota was 2,000,000 microseconds per 100,000 microsecond period, equivalent to 20 fully occupied CPUs. This limits interpretation of the 32-thread measurements.

## Byte comparison and timed pairs

For each dataset, all 15 release combinations gave the same Newick bytes and score fields as the reference. The matrix covers 1, 4, 8, 16 and 32 threads on each of `NONE`, `AVX2` and `AVX512`. The sanitizer and paired runs reproduced the same respective bytes.

| Dataset | AVX-512 threads | Baseline (s) | Optimized (s) | Speedup | Wall reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lp_5k_std_r1` | 16 | 70.103 | 43.589 | 1.608× | 37.82% |
| `lp_5k_std_r1` | 32 | 52.898 | 37.578 | 1.408× | 28.96% |
| `rvmt_5k_L2_r1` | 16 | 98.704 | 57.483 | 1.717× | 41.76% |
| `rvmt_5k_L2_r1` | 32 | 109.072 | 70.311 | 1.551× | 35.54% |

- `lp_5k_std_r1` produced 213596 bytes with SHA-256 `fd046d96c7e1c7acbf6245d080c1aeb714934d77650c9eae51d521ae69943c1c`.
- `rvmt_5k_L2_r1` produced 213881 bytes with SHA-256 `40da96af5d4fa2fe1faba490b79891768b29e040fdc842e46e3beb47ee6361be`.

## Test procedure

Each process used the following command with the corresponding alignment from `eval_harness.py`.

```sh
superFastTree -lg -gamma -double-precision -threads "$threads" -ext "$ext" -out "$tree" "$msa"
```

The driver timed the process with Python `time.perf_counter()`, redirected standard error to a file and omitted `-log`. Hashing, byte comparison and scoring happened after the process exited. The same deployed `score_tree_unified` function scored each result. The SHA-256 of `eval_harness.py` was `b68ccfb10f81a60b1821ac805fa03cbd69ed7bb4646df3474572efafc588058b`.

[The run table](runs.tsv) lists wall times in seconds, raw byte counts, SHA-256 hashes of trees and executables, scores in percent, and log likelihoods at the program's printed precision. Blank score fields mean the harness does not define the metric for that dataset. `matches_baseline` is a direct byte comparison against the 16-thread AVX-512 reference. The two planner experiments intentionally tested different traversal orders.

- `before_5k` and `after` identify the release binaries. These rows cover the initial timings and the full 30-cell verification matrix. Some of the first baseline runs overlapped build or crash-diagnosis work. Some verification jobs shared the CPU quota.
- `paired_before` and `paired_after` compare release binaries in consecutive runs at each dataset and thread count. These pairs ran after the verification jobs, with no other work launched for this test in parallel. Each pair is a single observation on a shared host.
- `timingbefore` and `timingfinal` are separate builds with temporary timers in the double-precision AVX-512 translation unit. Both were linked with the other objects of the respective build. Their timings include the instrumentation overhead.
- `w16_5k` and `wsize_5k` are isolated Stage 1 builds with the planning width set to 16 or `min(64, max(1, maxnode / 768))`. Both changed the bytes of both trees. The adaptive width lowered LP TreeAcc from 76.890330 to 76.870059. The 16-way planner reduced LP Mid from 83.802817 to 81.690141 and Backbone from 68.571429 to 66.285714. The release retains width 64.
- `sanitized` covers the double-precision scalar path, application entry point and supporting C++ sources built with AddressSanitizer and UndefinedBehaviorSanitizer. Its runtime is diagnostic.

## Phase definitions

[The phase table](phases.tsv) reports seconds summed across calls to each function, measured with `std::chrono::steady_clock`. These are separate runs from the release wall measurements. The progress log is too sparse to measure every function boundary accurately.

| Column | Timed work |
| --- | --- |
| top_hits | `setAllLeafTopHits` |
| nj | `fastNJ` minus top_hits |
| me_nni, ml_nni | `DoNNI` grouped by `useML` |
| me_spr | `SPR` |
| ml_len | `optimizeAllBranchLengths` |
| site_lk | `MLSiteLikelihoodsByRate`, including both CAT and Gamma rate sweeps |
| support | `testSplitsML`, including bootstrapping |
| gamma | `rescaleGammaLogLk` |
| other | Process wall time minus the above durations |

## Allocation sample

A temporary WSL build counted calls to C++ allocation operators and wrapped `malloc` and `posix_memalign` in instrumented scopes on a synthetic 144 × 322 protein alignment. At one thread it recorded 12,195 calls to `pairLogLk`, 139 to `SHSupport`, 141 to `MLQuartetLogLk`, 6,390 to `traverseTreeLogLk`, 296 to `getBestFromTopHits` and 141 to `topHitJoin`, each with zero measured allocations. Across 154,382 prepared branch evaluations the exponent buffer allocated twice, once per model size. The enclosing `MLQuartetOptimize` scope included one of those allocations. At four threads the table allocated eight times. The 144 initial leaf hit lists owned persistent storage. These counts describe the sample and exclude allocations inside shared libraries.

