# CUDA and AVX-512 on gpu1

Each pair uses the same Stage 4 executable and 16 threads, with the two runs adjacent in the measurement queue. Speedup is AVX-512 wall time divided by CUDA wall time. All times are seconds. The machine was shared. The captured process and GPU snapshots are in [logs.tar.gz](logs.tar.gz).

| Input | Order | CPU ML-NNI | GPU ML-NNI | ML speedup | CPU wall | GPU wall | Wall speedup | Same SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| sg_rep_03_SG018 T | CUDA first | 24.14 | 22.78 | 1.06× | 97.07 | 69.28 | 1.40× | yes |
| sg_rep_03_SG018 S | AVX512 first | 26.25 | 25.26 | 1.04× | 100.24 | 72.93 | 1.37× | yes |
| t1_77k_std T | CUDA first | 47.86 | 65.62 | 0.73× | 320.75 | 181.85 | 1.76× | yes |
| t1_77k_std S | AVX512 first | 56.42 | 87.39 | 0.65× | 367.98 | 294.56 | 1.25× | yes |

## Phase ratios

Each cell is the ratio of CPU to CUDA time. ME-SPR executes on the host in both configurations. The [complete phase times](pairs.tsv) include the exact wall measurements.

| Input | Top hits | NJ | ME-NNI | ME-SPR | ML lengths | ML-NNI | Site likelihood | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sg_rep_03_SG018 T | 0.90× | 1.75× | 0.56× | 1.05× | 1.37× | 1.06× | 3.58× | 3.26× |
| sg_rep_03_SG018 S | 0.87× | 1.70× | 0.52× | 1.00× | 1.36× | 1.04× | 3.85× | 3.37× |
| t1_77k_std T | 2.98× | 2.76× | 0.65× | 1.54× | 1.43× | 0.73× | 3.49× | 3.64× |
| t1_77k_std S | 2.21× | 1.41× | 0.38× | 1.29× | 0.84× | 0.65× | 4.59× | 4.13× |

## Development profile on 77.5K SuperMUSCLE

The instrumented runs use CUPTI kernel activity and perf cpu-clock at 199 Hz. The Stage 3 diagnostic also wrote intermediate trees. Kernel durations can include interference from other GPU clients. The 174.26 s figure from the earlier kernel table carries the Stage 2 revision label. This comparison uses the measured Stage 3 diagnostic for the baseline.

## Fixed first ML round

A separate probe started from the saved Stage 3 ME tree for 46.6K SuperMUSCLE. It used the same single ML round in all three builds. These are instrumented measurements under changing load.

| Build | ML-NNI phase | NNI kernels |
|---|---:|---:|
| Stage 3 | 26.19 | 15.71 |
| Parallel product | 15.84 | 7.71 |
| Parallel product and concurrent trials | 12.62 | 4.50 |

Both new variants emitted the same SHA-256. The parallel product changes the arithmetic order relative to Stage 3. [Fixed-tree logs and hashes](profiles/latency.log) record the actual run order.
