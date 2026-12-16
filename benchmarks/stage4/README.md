# Stage 4 · Exact Gamma4 acceleration

All **286 release configurations on 110 inputs** reproduced the `dd9bcd5` Newick bytes and the printed likelihoods. This includes 80 cells across four backend and thread grids. On GTDB r232 ar53 the 16-thread runtime fell from 1,830.79 to 723.76 s on AVX512 (2.53×) and from 348.25 to 234.45 s on CUDA (1.49×).

## End-to-end measurements

Wall times include startup, tree construction, search, support and final scaling. All rows use 16 threads. The two ratios divide the corresponding baseline time by the Stage 4 time. VFT uses its default CPU backend. Dashes indicate unavailable or inapplicable values. These are single executions except for the historical Stage 2 viral medians and the `dd9bcd5` WhelA7 and BoroA6 CPU medians. [All three CPU measurements](repeats.tsv) are included for each of these two datasets. The first runs overlapped other work and BoroA6 had one unusually slow isolated replay. Small differences can reflect host load or run-to-run variation.

| Input | Backend | VFT 4.0.5 CPU (s) | d5e480d (s) | dd9bcd5 (s) | Stage 4 (s) | vs dd9bcd5 | vs VFT |
|---|---|---:|---:|---:|---:|---:|---:|
| ar53 | AVX512 | 605.58 | 129.41 | 1,830.79 | 723.76 | 2.53× | 0.84× |
| ar53 | CUDA | 605.58 | 115.06 | 348.25 | 234.45 | 1.49× | 2.58× |
| WhelA7 | AVX512 | 76.55 | 27.02 | 32.44 | 15.71 | 2.06× | 4.87× |
| WhelA7 | CUDA | 76.55 | 9.10 | 9.45 | 8.25 | 1.15× | 9.28× |
| NagyA1 | CUDA | 222.59 | 18.78 | 19.22 | 16.51 | 1.16× | 13.48× |
| BoroA6 | AVX512 | 403.89 | 80.74 | 118.54 | 55.13 | 2.15× | 7.33× |
| BoroA6 | CUDA | 403.89 | 35.15 | 36.60 | 33.77 | 1.08× | 11.96× |
| WickA3 | CUDA | 420.20 | 30.41 | 31.22 | 27.00 | 1.16× | 15.56× |
| KatzA10 | AVX512 | 535.53 | 390.74 | 370.52 | 178.94 | 2.07× | 2.99× |
| KatzA10 | CUDA | 535.53 | 149.62 | 143.96 | 103.50 | 1.39× | 5.17× |
| YangA8 | CUDA | 2,481.17 | 83.04 | 87.81 | 70.10 | 1.25× | 35.39× |
| HugA11 | AVX512 | 184.96 | 206.56 | 222.92 | 92.69 | 2.40× | 2.00× |
| HugA11 | CUDA | 184.96 | 42.02 | 54.30 | 38.59 | 1.41× | 4.79× |
| StruA5 | CUDA | 557.85 | 48.48 | 51.54 | 41.49 | 1.24× | 13.44× |
| ShenA9 | CUDA | 2,040.48 | 101.55 | 103.52 | 90.02 | 1.15× | 22.67× |
| MisoA2 | CUDA | 2,554.72 | 107.08 | 116.12 | 91.37 | 1.27× | 27.96× |
| ChenA4 | AVX512 | 2,810.92 | 513.14 | 494.55 | 352.46 | 1.40× | 7.97× |
| ChenA4 | CUDA | 2,810.92 | 187.54 | 196.34 | 168.25 | 1.17× | 16.71× |
| XiD4 | AVX512 | 118.98 | 27.74 | 28.69 | 25.33 | 1.13× | 4.70× |
| XiD4 | CUDA | 118.98 | 23.69 | 35.65 | 23.81 | 1.50× | 5.00× |

The ar53 targets were 360–480 s on AVX512 and 70–130 s on CUDA. The corresponding targets were 80–110 s and 15–25 s on HugA11, and 50–90 s on KatzA10 CUDA. HugA11 reached the CPU target. Both ar53 runs and the HugA11 and KatzA10 CUDA runs exceeded their target times. The ar53 CUDA run was 2.58× faster than VFT. The AVX512 run took 118.18 s longer than VFT and retained 740 more reference splits. No search rounds, candidates, resamples or line-search trials were removed to reach a timing goal.

### GTDB r232 ar53

The 10,122-taxon, 4,369-site alignment has 10,119 nontrivial reference splits. IQ-TREE 3 evaluated the output topologies with WAG+G4. The native search score and the independent fit use different branch optimizers. RAM is peak resident memory. VRAM is the largest per-process sample at 100 ms intervals. Both are in MiB. [Full ar53 records](ar53.tsv) include the complete output hashes.

| Version | Backend | s | RAM | VRAM | Native G4 | IQ WAG+G4 | Gamma(20) | Shared | nRF | p__ | c__ | o__ | f__ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VFT | AVX2 | 605.58 | 10,484 | 0 | — | -12,424,630.6536 | — | 8106 | 0.198933 | 21/23 | 59/62 | 139/142 | 443/458 |
| d5e480d | AVX512 | 129.41 | 10,026 | 0 | — | -12,427,090.5619 | -12,372,405.781 | 8045 | 0.204961 | 19/23 | 58/62 | 139/142 | 437/458 |
| d5e480d | CUDA | 115.06 | 10,084 | 8,526 | — | -12,427,090.5619 | -12,372,405.781 | 8045 | 0.204961 | 19/23 | 58/62 | 139/142 | 437/458 |
| dd9bcd5 | AVX512 | 1,830.79 | 13,378 | 0 | -12,402,121.9286 | -12,402,121.9288 | -12,347,848.314 | 8846 | 0.125803 | 21/23 | 59/62 | 140/142 | 449/458 |
| dd9bcd5 | CUDA | 348.25 | 4,758 | 18,574 | -12,402,121.9286 | -12,402,121.9288 | -12,347,848.314 | 8846 | 0.125803 | 21/23 | 59/62 | 140/142 | 449/458 |
| stage4 | AVX512 | 723.76 | 20,488 | 0 | -12,402,121.9286 | -12,402,121.9288 | -12,347,848.314 | 8846 | 0.125803 | 21/23 | 59/62 | 140/142 | 449/458 |
| stage4 | CUDA | 234.45 | 9,912 | 22,900 | -12,402,121.9286 | -12,402,121.9288 | -12,347,848.314 | 8846 | 0.125803 | 21/23 | 59/62 | 140/142 | 449/458 |

The AVX512 and CUDA trees for both `dd9bcd5` and Stage 4 have SHA-256 `7a6f8728b77b53e44337a2c3df6bce214a39520789ec270d543b118320bb5c7c`. Normalized RF is the size of the symmetric difference between unrooted split sets divided by their combined sizes. Each taxonomic fraction counts named, nonsingleton groups represented by a split, across phylum, class, order and family. All input tip sets were checked.

The first isolated VFT run printed a nonfinite Gamma(20) score and had a different split set from the previously cached IQ-TREE fit. The two isolated VFT runs produced different Newick hashes. The table uses a separate replay and a fresh fixed-tree IQ-TREE fit on the replayed tree. VFT again printed a nonfinite native Gamma(20), shown as missing. SuperFastTree `d5e480d` used CAT search on ar53. IQ-TREE topology reuse for `d5e480d` and `dd9bcd5` required equal unrooted split sets.

## Zhou et al. supermatrices

Native G4 comes from the search. IQ G4 is an independent fixed-topology LG+G4 score for AA and GTR+G4 for XiD4. [All four methods](matrices.tsv) include CPU and CUDA times where measured, likelihoods, nRF against each available reference, and SHA-256. Below are the Stage 4 results.

| Input | Taxa | Sites | IQ nRF | RAxML nRF | Published nRF | Native G4 | IQ G4 | Gamma(20) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WhelA7 | 70 | 59,733 | 0.00000 | 0.00000 | 0.00000 | -2,900,724.87573 | -2,900,724.9303 | -2,897,008.381 |
| NagyA1 | 60 | 172,073 | 0.05263 | 0.00000 | 0.07018 | -4,984,857.36263 | -4,984,856.8769 | -4,979,552.519 |
| BoroA6 | 36 | 384,981 | 0.00000 | 0.00000 | 0.00000 | -15,215,225.21530 | -15,215,238.3032 | -15,202,851.801 |
| WickA3 | 103 | 145,359 | 0.05000 | 0.05000 | 0.05000 | -8,512,245.51675 | -8,512,346.3317 | -8,496,689.232 |
| KatzA10 | 800 | 36,346 | 0.25094 | 0.23714 | — | -6,604,368.29812 | -6,604,261.3009 | -6,578,956.792 |
| YangA8 | 95 | 504,850 | 0.00000 | 0.00000 | 0.00000 | -20,065,856.48710 | -20,065,856.1898 | -20,023,378.758 |
| HugA11 | 3,083 | 2,596 | 0.13214 | 0.12435 | 0.12890 | -5,506,372.23835 | -5,506,276.3760 | -5,476,409.848 |
| StruA5 | 100 | 189,193 | 0.27835 | 0.29897 | 0.30928 | -5,036,159.74254 | -5,036,137.0297 | -5,019,041.881 |
| ShenA9 | 96 | 609,899 | 0.04301 | 0.04301 | 0.04301 | -53,494,588.22400 | -53,494,589.9246 | -53,354,948.451 |
| MisoA2 | 144 | 413,459 | 0.03546 | 0.05674 | 0.03546 | -30,776,683.88270 | -30,776,673.5007 | -30,674,087.238 |
| ChenA4 | 58 | 1,806,035 | 0.00000 | 0.00000 | 0.01818 | -40,940,602.18570 | -40,940,604.0605 | -40,859,552.030 |
| XiD4 | 46 | 239,763 | 0.00000 | 0.00000 | 0.00000 | -4,448,501.58032 | -4,442,102.5238 | -4,446,595.498 |

The mean published nRF is **0.06550035** across ten AA matrices. KatzA10 lacks a published reference. The result meets 0.068 and remains above the stretch goal of 0.060. XiD4 has identical trees from Stage 2 through Stage 4. WhelA7, BoroA6, YangA8 and ChenA4 retain zero RF against IQ-TREE and RAxML.

### Single-gene panel

The [360 individual records](genes.tsv) cover all 90 genes. Stage 4 and the baseline were each run on both AVX512 and CUDA, with equal SHA-256 on every gene. The mean nRF is unweighted. The summed IQ likelihood compares the same set of alignments across methods.

| Version | Genes | CPU total (s) | CUDA total (s) | Mean IQ nRF | Sum IQ LG+G4 |
|---|---:|---:|---:|---:|---:|
| VFT | 90 | 79.03 | — | 0.36720183 | -1,484,722.6103 |
| d5e480d | 90 | 79.75 | 104.27 | 0.24145167 | -1,481,341.8356 |
| dd9bcd5 | 90 | 91.75 | 115.24 | 0.24145167 | -1,481,341.8356 |
| stage4 | 90 | 61.06 | 100.47 | 0.24145167 | -1,481,341.8356 |

Stage 4 reproduced every `dd9bcd5` gene tree. All 90 IQ nRF and IQ LG+G4 values also agree with Stage 2 at the precision of the archived results. One gene, `StruA5__gene687_22568.aln`, has different Newick bytes between Stage 2 and `dd9bcd5`. Its independent IQ fit is unchanged. IQ-TREE resolved one and five additional splits, respectively, for the archived `ChenA4__Pro_ENSG00000151690.refined.fas` and `ChenA4__Pro_ENSG00000174010.refined.fas` fits. RF uses the original predicted splits.

### Simulation controls

The [four-way viral table](viral.tsv) contains all timings, metrics and tree hashes. These six cases follow the existing CAT path. All six AVX512 and CUDA outputs match Stage 2 and `dd9bcd5` byte for byte. Values below are percentages from the simulation scorer. T denotes the true alignment and S denotes the alternate alignment. The LucaProt panel has no phylum F1 value.

| Case | VFT (s) | d5e CPU / GPU (s) | dd9 CPU / GPU (s) | Stage 4 CPU / GPU (s) | TreeAcc | Shallow | Mid | Deep | Phylum F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rvmt5T | 46.88 | 14.98 / 14.73 | 17.80 / 15.77 | 14.36 / 13.98 | 89.6338 | 90.2879 | 83.0258 | 72.2222 | 100.0000 |
| rvmt5S | 54.34 | 18.13 / 17.48 | 19.07 / 19.12 | 17.18 / 16.74 | 79.9680 | 82.6386 | 49.0775 | 23.6111 | 99.5861 |
| lp5T | 25.82 | 9.19 / 8.88 | 10.05 / 9.64 | 9.42 / 8.96 | 77.5998 | 77.8361 | 82.3944 | 19.3548 | — |
| lp5S | 33.94 | 12.14 / 11.78 | 13.42 / 12.25 | 12.87 / 12.03 | 67.8086 | 69.4748 | 26.7606 | 0.0000 | — |
| rvmt77T | 729.58 | 172.40 / 120.37 | 196.11 / 124.55 | 174.56 / 123.37 | 98.1963 | 98.3708 | 94.6147 | 82.6590 | 99.9876 |
| rvmt77S | 824.43 | 190.60 / 134.80 | 201.49 / 134.43 | 192.33 / 133.52 | 96.1591 | 96.7590 | 83.1012 | 47.3988 | 99.7771 |

### Gamma4 versus end-to-end time

The built-in `ml_nni` timer wraps `refineGamma`, including support. The separate `site_lk` timer measures final site likelihoods. [Phase timings](phases.tsv) give both runs for every measured matrix and backend. The following are 16-thread release measurements in seconds.

| Case | Backend | dd9 G4 | Stage 4 G4 | G4 speedup | dd9 site likelihoods | Stage 4 site likelihoods |
|---|---|---:|---:|---:|---:|---:|
| ar53 | AVX512 | 1,781.44 | 675.33 | 2.64× | 11.65 | 11.33 |
| ar53 | CUDA | 295.51 | 189.57 | 1.56× | 4.44 | 4.24 |
| WhelA7 | AVX512 | 26.76 | 10.07 | 2.66× | 3.91 | 3.89 |
| WhelA7 | CUDA | 6.38 | 5.24 | 1.22× | 0.48 | 0.48 |
| BoroA6 | AVX512 | 86.82 | 27.49 | 3.16× | 20.27 | 17.78 |
| BoroA6 | CUDA | 23.57 | 19.46 | 1.21× | 1.06 | 1.07 |
| KatzA10 | AVX512 | 339.67 | 144.11 | 2.36× | 5.67 | 6.00 |
| KatzA10 | CUDA | 109.01 | 69.21 | 1.57× | 1.62 | 1.61 |
| HugA11 | AVX512 | 213.05 | 81.47 | 2.62× | 1.97 | 2.07 |
| HugA11 | CUDA | 42.54 | 28.02 | 1.52× | 1.21 | 1.21 |
| ChenA4 | AVX512 | 246.03 | 136.76 | 1.80× | 193.14 | 160.38 |
| ChenA4 | CUDA | 120.71 | 88.74 | 1.36× | 8.11 | 8.08 |

## What the profiler measured

The scratch profiler ran before the implementation changes on ar53, HugA11 and KatzA10 with both backends, and on ChenA4 with CUDA. The same seven profiles were repeated after the changes. The table gives elapsed seconds. The [wall-time table](profiles.tsv) also contains iteration counts, line-search rejections and the host part of screening. The [kernel table](kernels.tsv) separates evaluations by caller.

| Version | Case | Backend | Total | NJ | ME | prepare | fit | neighbors | screen | polish | refineSplits | support | Gamma20 | other |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dd9bcd5 | ar53 | AVX512 | 1,605.63 | 16.05 | 18.48 | 3.15 | 472.93 | 318.69 | 61.94 | 100.23 | 528.02 | 0.94 | 11.00 | 74.20 |
| dd9bcd5 | ar53 | CUDA | 344.77 | 21.14 | 21.47 | 4.41 | 85.11 | 56.40 | 13.09 | 18.06 | 104.50 | 0.55 | 4.47 | 15.56 |
| dd9bcd5 | HugA11 | AVX512 | 233.06 | 3.39 | 4.56 | 0.93 | 67.40 | 46.32 | 15.45 | 27.59 | 53.43 | 0.28 | 2.26 | 11.45 |
| dd9bcd5 | HugA11 | CUDA | 53.06 | 4.65 | 4.75 | 1.09 | 12.72 | 8.32 | 2.42 | 3.73 | 11.58 | 0.12 | 1.23 | 2.46 |
| dd9bcd5 | KatzA10 | AVX512 | 403.90 | 4.16 | 22.98 | 0.37 | 117.27 | 104.80 | 10.60 | 34.00 | 83.38 | 1.19 | 6.21 | 18.94 |
| dd9bcd5 | KatzA10 | CUDA | 142.10 | 7.67 | 23.23 | 0.35 | 36.22 | 27.51 | 1.83 | 10.20 | 24.97 | 0.68 | 1.89 | 7.56 |
| dd9bcd5 | ChenA4 | CUDA | 196.64 | 31.77 | 22.89 | 0.03 | 43.42 | 19.17 | 0.17 | 4.18 | 3.80 | 44.21 | 22.74 | 4.26 |
| stage4 | HugA11 | AVX512 | 92.24 | 3.12 | 4.34 | 0.79 | 36.34 | 17.06 | 5.95 | 5.87 | 13.41 | 0.18 | 2.01 | 3.15 |
| stage4 | ar53 | CUDA | 242.45 | 19.97 | 18.44 | 3.13 | 82.67 | 39.92 | 9.47 | 8.26 | 44.57 | 0.50 | 4.42 | 11.10 |
| stage4 | ar53 | AVX512 | 760.53 | 18.65 | 21.45 | 3.71 | 314.44 | 150.20 | 24.68 | 24.26 | 155.85 | 1.10 | 11.11 | 35.08 |
| stage4 | HugA11 | CUDA | 42.47 | 4.92 | 5.68 | 1.12 | 10.45 | 5.35 | 2.37 | 2.62 | 5.21 | 0.14 | 1.23 | 3.39 |
| stage4 | KatzA10 | AVX512 | 194.91 | 4.56 | 24.70 | 0.38 | 66.92 | 44.23 | 3.36 | 10.74 | 21.56 | 1.20 | 6.62 | 10.65 |
| stage4 | KatzA10 | CUDA | 104.41 | 7.92 | 24.75 | 0.40 | 27.18 | 19.57 | 1.55 | 4.88 | 9.76 | 0.64 | 1.96 | 5.81 |
| stage4 | ChenA4 | CUDA | 164.65 | 28.51 | 22.34 | 0.04 | 33.16 | 11.88 | 0.17 | 3.16 | 2.94 | 35.44 | 23.71 | 3.29 |

Each phase excludes nested named phases. Evaluation time is charged to the caller, including local fits under polish and split refinement. The final NNI evaluation inside support belongs to neighbors. Other includes acceptance checks, input, construction, output and residual overhead. The CPU kernel columns sum elapsed **worker seconds** over OpenMP threads. CUDA events measure device work in seconds, with copy covering the download interval. Upload, scheduling and synchronization overhead remain in wall time. Hybrid CPU and GPU intervals overlap. The post-change CPU evaluator interleaves sends, scores and derivatives, so its separate kernel columns are unavailable.

On ar53 a full directional prefix contains 30,360 sends. The original AVX512 run spent 29.5% of elapsed time in fitting, 19.8% in fixed-length NNI scoring and 32.9% in five-branch refinement. The 54 screening evaluations had zero CPU prefix hits and 16 CUDA hits. Host plan construction and other screening overhead took under 0.5 s per backend across all six sweeps. The initial run used 98 global objective evaluations with 21 backtracks. CUDA already grouped independent operations by dependency level. It launched 229,969 propagation grids, accounting for about 208 s of device time. On ChenA4, support alone took 44.2 s.

The [overlap measurements](overlap.tsv) record the elapsed host and device portions of each hybrid batch, aggregated by phase. The device column includes launch and transfer overhead. In the ar53 CUDA fit the host finished last in all 98 batches, with 82.24 s of host work and 63.32 s on the device. Global fitting remained a bottleneck at 82.67 s. Five-branch refinement fell from 104.50 s to 44.57 s, with prefix hits in 70 of 90 evaluations. On HugA11 AVX512 the number of screening evaluations fell from 48 to 6, and five-branch refinement from 53.43 to 13.41 s. On ar53 AVX512, five-branch refinement fell from 528.02 to 155.85 s and fixed-length NNI scoring fell from 318.69 to 150.20 s. All seven before-and-after profile pairs preserved the counts of global objective evaluations, fit calls, backtracks and screening sweeps.

## Implementation

- CPU matrix products keep four independent rows in flight on AVX512 or AVX2. Every state sum proceeds in the same order with separate multiply and add instructions. Tip columns use masked gathers on AVX512. The generic implementation retains the same arithmetic.
- The CPU schedule emits dependencies when a result row needs them and recycles a temporary slot after its last consumer. Large sampled screening batches reuse each prefix across more walks. Exhaustive walks retain their shortlist boundaries.
- Local fits extract the distinct, unscaled child products and incumbent inputs once when the cache budget permits. The host allows up to 16 GiB for these products and 2 GiB for ordinary prefixes. CUDA can retain fixed products across multiple slabs and reuse a single scratch region. Its message budget is the smaller of 20 GiB and one third of free memory. Peak process storage also includes matrices, raw scores and other workspaces.
- CUDA stages transition matrices in block shared memory and uploads only the variable tail when the fixed matrices are current. For sufficiently wide AA evaluations it runs on complete groups of 64 patterns concurrently with the host. The partition heuristic assigns the device the weight of 48 host workers and keeps batches with fewer than four host groups entirely on CUDA. Every backend reduces the same eight-lane tiles and folds the groups in ordinal order.
- Score-only preparation skips unused tip derivatives. Fixed-length NNI scores are reused only when the topology, ordered branches, lengths, shape and sampling stride match exactly. Bootstrap draws keep their original order and use contiguous histograms. Wide final scaling uses more independent likelihood rows per batch.

## Reproduction and checks

The two hosts have Xeon Platinum 8558P processors, 20 vCPUs of quota each and one CUDA device each. The Release binaries used GCC 11.4, CUDA 12.8, architecture 120, `-ffp-contract=off` and `--fmad=false`. There are no changes to the CLI in Stage 4. The Stage 4 implementation is commit `a14cef1`. The Stage 4 binary SHA-256 is `69bac77a6dc6938d189030c4657a42ce089c7c3b6e53442fabacad2f4796a8b0`. The [run ledger](runs.tsv) records tree and executable hashes, wall time, peak RSS and available VRAM samples. [Speed ratios](speed.tsv) use the uninstrumented binaries. Timings of simultaneous small grid jobs are for parity checks only. The single-gene grid and panel overlap at CUDA 16 threads. Both copies matched and the panel timing is listed once. Baseline and final results come from the same two machines, with some comparisons crossing hosts.

```sh
export LD_LIBRARY_PATH=/opt/conda/lib
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120
cmake --build "$BUILD"
ctest --test-dir "$BUILD" --output-on-failure
"$BUILD/superFastTree" -threads 16 -threads-level 4 -double-precision \
    -ext AVX512 -wag -gamma -out ar53.nwk "$DATA/gtdb_r232/ar53_msa_reps.faa"
python3 benchmarks/stage4/verify.py
```

Use `-lg` for the Zhou AA panel and simulations, and `-nt -gtr` for DNA. The synthetic nt alignment contains 36 sequences. A Python `random.Random(2018)` instance draws 187 characters per sequence from `AAGCTTGCCGA-T` with `choice`. Each sequence repeats its first 27 characters at the end and uses labels t0 through t35. For the simulations the T and S inputs are `true_msa_f90.afa` and `sm_none0_gap90.afa` respectively.

The grids use `NONE`, `AVX2`, `AVX512`, `CUDA` and `AUTO` at 1, 4, 16 and 32 threads for `WhelA7__Gene_0975.aln`, `nt`, `WhelA7` and `rvmt5T`. The Gamma translation unit uses the build ISA. A runtime extension alone does not restrict that ISA. Separate [portable builds](builds.tsv) also exercise the AVX2 and generic kernels with `USE_NATIVE=OFF`, `USE_AVX512=OFF`, `USE_CUDA=OFF` and `USE_AVX2` set to ON or OFF.

| Build on WhelA7 | dd9bcd5 (s) | Stage 4 (s) | Speedup |
|---|---:|---:|---:|
| AVX2 | 22.12 | 16.35 | 1.35× |
| NONE | 35.86 | 31.73 | 1.13× |

Release CUDA CTest passed 10/10. The generic CPU build, AVX2-only build and combined ASan+UBSan CPU build each passed 3/3. The sanitizer build used `-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie`, linked with `-no-pie`, with leak detection and halt on error enabled. The gene and nt smoke tests matched the reference trees under sanitizers. NVIDIA Compute Sanitizer reported zero errors in both memcheck and synccheck for `cuda_gamma`.

The Stage 2 and VFT timings and scores on AA and simulated inputs come from archived benchmark tables. The VFT AA timings were joined by complete tree hash to the [Zhou records](../zhou2018/README.md). The archived VFT 4.0.5 and `d5e480d` executables were run in isolation for ar53 and XiD4. VFT used 16 threads, its default parallel level, double precision and the corresponding model and gamma options. The `dd9bcd5` and Stage 4 rows were measured for this study. Independent IQ-TREE 3.1.4 scoring used `-te` with seed 1 for new trees. For the Zhou panel prior fits were reused only on equal SHA-256. New fits were needed for HugA11, KatzA10, XiD4 and one gene. The [reference map](../zhou2018/reference_map.tsv) lists the AA reference trees.

The [34 intermediate checks](checkpoints.tsv) list the smaller parity panels used during development, identified by scratch build and binary hash. They cover SIMD, scheduling, boundary packing and hybrid execution experiments, plus sanitizer and AVX2 smoke checks. The full benchmark panel applies to the final release binary.

The offline checker validates coverage and consistency among the committed records. The original predictions were hashed and scored on the benchmark hosts. Recomputing trees, RF distances and likelihoods requires the source alignments, reference trees and scoring software.
