# Dedicated timing and profiles

The gpu3 queue ran one benchmark at a time. CUDA and AVX-512 share one release executable, 16 threads, LG, Gamma20 and double precision. Speedup divides AVX-512 time by CUDA time. An equal hash covers the entire Newick file, including branch lengths and support.

| Input | CPU s | CUDA s | Wall speedup | CPU ML-NNI s | CUDA ML-NNI s | ML speedup | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| sg_rep_03_SG018 T | 72.53 | 57.81 | 1.25× | 16.68 | 17.18 | 0.97× | equal |
| sg_rep_03_SG018 S | 74.85 | 60.36 | 1.24× | 18.38 | 19.45 | 0.95× | equal |
| t1_77k_std T | 166.50 | 116.29 | 1.43× | 23.43 | 29.19 | 0.80× | equal |
| t1_77k_std S | 172.19 | 129.88 | 1.33× | 28.64 | 37.69 | 0.76× | equal |
| t3_global_species90_std T | 327.33 | 189.82 | 1.72× | 21.51 | 27.61 | 0.78× | equal |
| t3_global_species90_std S | 325.96 | 217.35 | 1.50× | 37.01 | 51.08 | 0.72× | equal |
| t3_global_510k_std T | 1319.63 | 720.82 | 1.83× | 133.51 | 152.15 | 0.88× | equal |

## Phase times in seconds

[Raw paired measurements and ratios](pairs.tsv) include the shared gpu1 regression pairs. Only the dedicated gpu3 formal series appears below. Wall time includes input, output and other work outside the nine timers.

| Input | Backend | Top hits | NJ | ME-NNI | ME-SPR | ML lengths | ML-NNI | Site LK | Support | Gamma |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sg_rep_03_SG018 T | CUDA | 0.34 | 13.73 | 1.28 | 13.44 | 4.25 | 17.18 | 3.76 | 2.70 | 0.001551 |
| sg_rep_03_SG018 T | AVX512 | 0.67 | 22.12 | 1.28 | 13.23 | 5.80 | 16.68 | 5.82 | 5.72 | 0.001464 |
| sg_rep_03_SG018 S | CUDA | 0.41 | 14.14 | 1.39 | 12.69 | 4.51 | 19.45 | 3.85 | 2.68 | 0.002851 |
| sg_rep_03_SG018 S | AVX512 | 0.63 | 22.62 | 1.39 | 12.49 | 6.02 | 18.38 | 6.15 | 5.87 | 0.002773 |
| t1_77k_std T | CUDA | 2.55 | 37.94 | 1.99 | 11.98 | 13.93 | 29.19 | 9.06 | 7.00 | 0.002116 |
| t1_77k_std T | AVX512 | 7.88 | 71.98 | 2.13 | 12.15 | 14.80 | 23.43 | 16.07 | 14.63 | 0.001596 |
| t1_77k_std S | CUDA | 2.90 | 40.10 | 2.34 | 13.29 | 14.35 | 37.69 | 9.34 | 7.00 | 0.002047 |
| t1_77k_std S | AVX512 | 7.30 | 71.31 | 2.34 | 13.07 | 14.72 | 28.64 | 16.55 | 14.29 | 0.002123 |
| t3_global_species90_std T | CUDA | 5.64 | 87.09 | 3.81 | 25.12 | 13.89 | 27.61 | 12.36 | 8.80 | 0.001289 |
| t3_global_species90_std T | AVX512 | 15.97 | 195.48 | 3.71 | 24.71 | 18.52 | 21.51 | 22.98 | 19.07 | 0.001219 |
| t3_global_species90_std S | CUDA | 6.57 | 84.78 | 5.21 | 22.37 | 17.56 | 51.08 | 13.96 | 11.11 | 0.002091 |
| t3_global_species90_std S | AVX512 | 18.33 | 170.68 | 5.35 | 22.39 | 20.75 | 37.01 | 23.33 | 21.83 | 0.001967 |
| t3_global_510k_std T | CUDA | 21.34 | 368.15 | 11.10 | 50.31 | 42.08 | 152.15 | 36.48 | 27.99 | 0.001256 |
| t3_global_510k_std T | AVX512 | 46.37 | 851.97 | 16.12 | 59.85 | 58.21 | 133.51 | 73.20 | 62.83 | 0.001579 |
| t3_global_510k_std S | CUDA | 31.96 | 403.82 | 14.47 | 53.72 | 53.66 | 195.34 | 40.42 | 30.42 | 0.001677 |
| t3_global_510k_stress T | CUDA | 23.34 | 342.18 | 12.31 | 47.98 | 43.31 | 162.45 | 35.15 | 28.09 | 0.001169 |
| t3_global_510k_stress S | CUDA | 35.60 | 363.33 | 14.85 | 51.11 | 86.30 | 277.79 | 43.09 | 36.98 | 0.001187 |

## 510,871 sequences on the standard TrueMSA

Both profiled runs use 149 Hz user-mode cpu-clock samples and CUPTI kernel activity. The formal run omits both profilers. The two samples of Stage 5 quantify run-to-run and instrumentation differences.

| Timer | S4 profiled s | S5 profiled s | S4 / S5 profiled | S5 formal s |
|---|---:|---:|---:|---:|
| wall_s | 1040.8530 | 718.4077 | 1.45× | 720.8188 |
| top_hits | 60.1325 | 21.5591 | 2.79× | 21.3372 |
| nj | 485.4655 | 365.7075 | 1.33× | 368.1508 |
| me_nni | 12.5958 | 11.2933 | 1.12× | 11.0977 |
| me_spr | 52.4095 | 50.1599 | 1.04× | 50.3093 |
| ml_len | 73.8503 | 42.1051 | 1.75× | 42.0798 |
| ml_nni | 263.2913 | 152.2380 | 1.73× | 152.1502 |
| site_lk | 36.5083 | 36.5058 | 1.00× | 36.4821 |
| support | 28.9424 | 28.0000 | 1.03× | 27.9854 |
| gamma | 0.0018 | 0.0012 | 1.44× | 0.0013 |

The Stage 5 CUDA wall time corresponds to 4.73× versus the [archived Stage 3 gpu1 result](../dev_largescale/results.tsv) of 3,407.7 s. The upstream range of 4,678 to 6,600 s supplied with the task implies 6.49× to 9.16×. The host load and measurement protocols differ. No upstream or production executable was run.

## GPU kernel activity

Totals combine all launches of each kernel. Device work can overlap host work. CUPTI reported zero dropped records in both traces.

| Kernel | S4 calls | S4 seconds | S5 calls | S5 seconds |
|---|---:|---:|---:|---:|
| profilePairs | 8542 | 144.983 | 8542 | 119.566 |
| optimizeNNI | 50980 | 153.266 | 28462 | 83.285 |
| shortPairs | 1223618 | 53.118 | 1400280 | 58.332 |
| optimizeLengths | 15384 | 49.774 | 9432 | 28.660 |
| prepareUp | 347914 | 44.258 | 184493 | 20.596 |
| testCenter | 50980 | 39.269 | 28462 | 21.255 |
| level<true> | 2900 | 26.190 | 2900 | 26.195 |
| testSplits | 495 | 25.048 | 495 | 25.054 |
| fold | 40 | 10.121 | 40 | 10.123 |
| branchLogLk | 17 | 17.454 | 17 | 0.828 |
| scoreCherries | 3952 | 14.783 | 3952 | 2.351 |
| joinProfile | 505964 | 7.841 | 505964 | 7.612 |
| resetOut | 245 | 7.340 | 245 | 6.801 |
| gatherInputs | 41369 | 12.736 | 0 | 0.000 |
| leafPairs | 7864 | 3.515 | 7864 | 3.773 |
| level<false> | 236 | 4.784 | 236 | 1.975 |
| bootstrapSplits | 495 | 1.366 | 495 | 1.367 |
| copyProfiles<true> | 1592 | 0.167 | 7871 | 0.123 |
| selectNNI | 50980 | 0.139 | 28462 | 0.075 |
| fillDistances | 20660 | 0.072 | 21191 | 0.074 |
| logSites | 495 | 0.027 | 495 | 0.027 |
| copyProfiles<false> | 41 | 0.013 | 2541 | 0.034 |

## CPU samples while running CUDA

Shares use sampled CPU time within each window. The boundaries come from progress messages. They are approximate and the windows contain other work. A dash indicates a symbol below the 0.1% export cutoff or absent. Unresolved addresses remain in the denominator. The archive includes the perf reports.

| Window | Symbol | S4 self % | S5 self % |
|---|---|---:|---:|
| top_hits | setAllLeafTopHits | 38.93 | 35.39 |
| top_hits | std::__adjust_heap | 12.75 | 16.61 |
| top_hits | sorting | 16.80 | 9.19 |
| top_hits | CompareHitsByCriterion | 16.68 | 0.53 |
| top_hits | sortSaveBestHits | 7.03 | 7.32 |
| top_hits | std::__heap_select | — | 13.37 |
| top_hits | [unknown] | 3.91 | 6.42 |
| nj | [unknown] | 19.74 | 28.70 |
| nj | profileDist | 11.67 | 15.74 |
| nj | setCriterion | 7.83 | 10.64 |
| nj | sorting | 12.53 | 5.60 |
| nj | uniqueBestHits | 6.81 | 9.72 |
| nj | sortSaveBestHits | 6.55 | 6.25 |
| nj | outProfile | 11.29 | — |
| me | profileDist | 49.30 | 50.43 |
| me | balancedSPR | 30.41 | 29.98 |
| me | averageProfile | 11.72 | 11.86 |
| me | [unknown] | 3.68 | 3.26 |
| me | Profile | 1.34 | 1.35 |
| me | treePartitioning | 0.76 | 0.74 |
| me | finishPairDistances | 0.36 | 0.35 |
| ml_nni | [unknown] | 94.26 | 13.59 |
| ml_nni | posteriorProfile | 1.31 | 44.57 |
| ml_nni | veryfasttree::TransitionMatrix | 0.57 | 24.31 |
| ml_nni | preparedPairLogLk | 0.24 | 10.46 |
| ml_nni | fillEigenRates | — | 2.04 |
| ml_nni | pairLogLk | — | 1.96 |
| ml_nni | preparePair | — | 1.69 |

## Full CUDA replays against the frozen binary

Both versions used 16 threads on gpu3. These three controls use the unchanged Stage 4 binary without profiling. The separate instrumented comparison above covers standard TrueMSA. All elapsed times below are seconds.

| Input | Phase | Stage 4 | Stage 5 | Speedup |
|---|---|---:|---:|---:|
| t3_global_510k_std S | wall_s | 1184.1769 | 838.8605 | 1.41× |
| t3_global_510k_std S | top_hits | 66.3639 | 31.9608 | 2.08× |
| t3_global_510k_std S | nj | 470.3615 | 403.8212 | 1.16× |
| t3_global_510k_std S | me_nni | 13.2099 | 14.4718 | 0.91× |
| t3_global_510k_std S | me_spr | 49.9446 | 53.7240 | 0.93× |
| t3_global_510k_std S | ml_len | 94.5058 | 53.6578 | 1.76× |
| t3_global_510k_std S | ml_nni | 374.0670 | 195.3358 | 1.91× |
| t3_global_510k_std S | site_lk | 40.3965 | 40.4250 | 1.00× |
| t3_global_510k_std S | support | 31.1022 | 30.4176 | 1.02× |
| t3_global_510k_std S | gamma | 0.0018 | 0.0017 | 1.08× |
| t3_global_510k_stress T | wall_s | 1030.6934 | 706.9634 | 1.46× |
| t3_global_510k_stress T | top_hits | 61.0493 | 23.3399 | 2.62× |
| t3_global_510k_stress T | nj | 418.7875 | 342.1797 | 1.22× |
| t3_global_510k_stress T | me_nni | 13.0457 | 12.3129 | 1.06× |
| t3_global_510k_stress T | me_spr | 48.8806 | 47.9771 | 1.02× |
| t3_global_510k_stress T | ml_len | 74.1404 | 43.3053 | 1.71× |
| t3_global_510k_stress T | ml_nni | 303.8277 | 162.4505 | 1.87× |
| t3_global_510k_stress T | site_lk | 35.1861 | 35.1499 | 1.00× |
| t3_global_510k_stress T | support | 28.6476 | 28.0882 | 1.02× |
| t3_global_510k_stress T | gamma | 0.0012 | 0.0012 | 1.02× |
| t3_global_510k_stress S | wall_s | 1450.2879 | 923.1001 | 1.57× |
| t3_global_510k_stress S | top_hits | 73.4180 | 35.6013 | 2.06× |
| t3_global_510k_stress S | nj | 426.3682 | 363.3314 | 1.17× |
| t3_global_510k_stress S | me_nni | 15.1776 | 14.8452 | 1.02× |
| t3_global_510k_stress S | me_spr | 51.0359 | 51.1150 | 1.00× |
| t3_global_510k_stress S | ml_len | 143.1648 | 86.3009 | 1.66× |
| t3_global_510k_stress S | ml_nni | 593.2559 | 277.7930 | 2.14× |
| t3_global_510k_stress S | site_lk | 43.0869 | 43.0920 | 1.00× |
| t3_global_510k_stress S | support | 37.8680 | 36.9822 | 1.02× |
| t3_global_510k_stress S | gamma | 0.0012 | 0.0012 | 0.98× |
