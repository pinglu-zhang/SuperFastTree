# Scheduling experiments

All runs in the first build have a matching final record with the same input hash, prediction hash, reported Gamma20 log likelihood and split counts. The [paired records](profiles/builds.tsv) include both instrumented repeats and the correctness runs. The following table uses only uninstrumented CUDA runs on gpu3. The same hardware ran the two series at different times. NJ and the other phases also exhibit run-to-run variation.

| Input | First wall s | Release wall s | First lengths s | Release lengths s | First ML-NNI s | Release ML-NNI s | ML-NNI speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| t1_77k_std S | 154.85 | 129.88 | 17.81 | 14.35 | 57.49 | 37.69 | 1.53× |
| t1_77k_std T | 140.65 | 116.29 | 17.41 | 13.93 | 48.22 | 29.19 | 1.65× |
| t3_global_510k_std S | 895.78 | 838.86 | 64.71 | 53.66 | 258.29 | 195.34 | 1.32× |
| t3_global_510k_std T | 783.61 | 720.82 | 51.32 | 42.08 | 195.40 | 152.15 | 1.28× |
| t3_global_510k_stress S | 1167.15 | 923.10 | 109.68 | 86.30 | 467.63 | 277.79 | 1.68× |
| t3_global_510k_stress T | 795.82 | 706.96 | 52.38 | 43.31 | 223.39 | 162.45 | 1.38× |
| t3_global_species90_std S | 241.14 | 217.35 | 20.51 | 17.56 | 72.13 | 51.08 | 1.41× |
| t3_global_species90_std T | 199.23 | 189.82 | 15.94 | 13.89 | 42.83 | 27.61 | 1.55× |

## Instrumented scheduler trials

The first build assigned a device weight of 24 for both phases. The selected weights were 4 for NNI and 12 for length optimization. The host target fraction is the number of non-master threads divided by that number plus the device weight. The resulting boundary always lies between intact independent subtrees.

The 77.5K experiment used the first formal GPU timing as the control. The shared 10K tests used fresh eight-thread controls in alternating order. These data informed the choice of scheduler. The main report uses separate release measurements.

| Input | Server | Threads | Control wall s | Trial wall s | Control ML-NNI s | Trial ML-NNI s | SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| sg_rep_04_SG006 S | gpu1 | 8 | 20.98 | 18.83 | 11.60 | 9.53 | equal |
| sg_rep_04_SG006 T | gpu1 | 8 | 19.68 | 16.99 | 10.72 | 8.33 | equal |
| t1_77k_std S | gpu3 | 16 | 154.85 | 136.12 | 57.49 | 39.11 | equal |
