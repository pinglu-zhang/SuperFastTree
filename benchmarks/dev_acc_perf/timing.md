# Timing and hotspot checks

Each row covers the same 5K input on gpu1. The four combinations ran serially
at 16 threads, reversing order on alternate alignments. The ratios divide
dev AVX-512 seconds by dev CUDA seconds. Values above 1 favor CUDA.
One observation per cell cannot measure run-to-run variability.
See [paired.tsv](paired.tsv) for phases and GPU load at the start of each run.

| Alignment | Base CUDA (s) | Dev CUDA (s) | Base AVX-512 (s) | Dev AVX-512 (s) | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| t1_5k_std_r1 · SuperMUSCLE | 13.25 | 14.42 | 13.52 | 16.13 | 1.118× |
| t1_5k_std_r1 · TrueMSA | 10.31 | 11.26 | 12.02 | 12.80 | 1.137× |
| t2_L2_rvmt_r1 · SuperMUSCLE | 24.23 | 24.98 | 24.08 | 28.57 | 1.144× |
| t2_L2_rvmt_r1 · TrueMSA | 16.14 | 17.46 | 22.33 | 24.00 | 1.375× |
| Total | 63.93 | 68.13 | 71.95 | 81.50 | 1.196× |

Across all 22 [serial CUDA pairs](serial.tsv), total process time changed from 487.52 to 516.27 seconds (+5.9%). The serial runs supply the wall times in [results.md](results.md). The original sweeps overlapped different amounts of other work and their times remain in baseline.tsv and final.tsv.

## Phase totals in seconds

Process wall time also includes uninstrumented work and startup. Phase values
are the engine's own timers. The ML-NNI timer includes the two-edge search.

| Build and backend | top_hits | nj | me_nni | me_spr | ml_len | ml_nni | site_lk | support | gamma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-CUDA | 0.668 | 10.116 | 1.547 | 10.302 | 5.522 | 28.341 | 2.159 | 3.588 | 0.047 |
| dev-CUDA | 0.764 | 10.514 | 1.507 | 10.350 | 8.266 | 29.451 | 2.082 | 3.507 | 0.010 |
| base-AVX512 | 0.864 | 10.159 | 1.697 | 10.709 | 5.546 | 27.619 | 7.660 | 6.457 | 0.010 |
| dev-AVX512 | 0.947 | 10.402 | 1.713 | 11.348 | 8.629 | 32.670 | 7.495 | 6.921 | 0.010 |

## Other thread and host measurements

The single-thread comparison uses the gpu1 parity runs. The CUDA and
AVX-512 runs took place at different times with shared device load.
The WSL CPU comparison alternated the revision order for successive
inputs, using the default backend setting at 16 threads. Each cell
is a process wall time in seconds. See [parity.tsv](parity.tsv) and
[wsl-pair.tsv](wsl-pair.tsv) for the original records.

| Alignment | gpu1 dev CUDA 1 | gpu1 dev AVX-512 1 | WSL base AVX-512 16 | WSL dev AVX-512 16 |
| --- | ---: | ---: | ---: | ---: |
| t1_5k_std_r1 · SuperMUSCLE | 47.14 | 77.09 | 26.80 | 28.37 |
| t1_5k_std_r1 · TrueMSA | 35.53 | 66.27 | 22.86 | 23.46 |
| t2_L2_rvmt_r1 · SuperMUSCLE | 89.95 | 116.71 | 38.71 | 40.57 |
| t2_L2_rvmt_r1 · TrueMSA | 91.88 | 107.44 | 33.86 | 35.44 |
| Total | 264.50 | 367.51 | 122.23 | 127.84 |

## Profile shares

CPU shares use sampled user-space instruction pointers across four WSL runs.
GPU shares use the sum of CUPTI kernel durations across four gpu1 runs.
Neither includes time waiting for the other processor. These profiles
come from separate runs and include concurrent machine activity.
Shares are exclusive. A caller's row excludes work in its callees.

### WSL AVX-512

| Method | efe0433 | dev |
| --- | ---: | ---: |
| `posteriorProfile` | 38.790% | 39.578% |
| `rotate20` | 21.091% | 21.482% |
| `preparedPairLogLk` | 10.387% | 10.797% |
| `profileDist` | 9.087% | 8.573% |
| `pairLogLk` | 4.837% | 4.584% |
| `fillEigenRates` | 2.551% | 2.924% |
| `balancedSPR` | 2.851% | 2.690% |
| `preparePair` | 1.892% | 2.031% |
| `other` | 2.063% | 1.887% |
| `testSplitsML` | 1.679% | 1.409% |
| `gapProfiles` | 0.000% | 0.012% |
| `gapScores` | 0.000% | 0.007% |
| `tryMLReattachments` | 0.000% | 0.002% |

### gpu1 CUDA

| Kernel | efe0433 | dev |
| --- | ---: | ---: |
| `quartet::testSplits` | 40.026% | 29.907% |
| `level<true>` | 25.504% | 21.810% |
| `profilePairs` | 11.670% | 13.731% |
| `quartet::optimizeNNI` | 0.000% | 9.215% |
| `shortPairs` | 6.236% | 7.335% |
| `updateOut` | 6.320% | 6.927% |
| `level<false>` | 4.583% | 4.123% |
| `leafPairs` | 1.993% | 2.735% |
| `joinProfile` | 1.413% | 1.693% |
| `quartet::prepareUp` | 0.641% | 0.931% |
| `bootstrapSplits` | 1.150% | 0.919% |
| `quartet::scoreCherries` | 0.000% | 0.100% |
