# Stage 4 accuracy and resource use

T denotes TrueMSA. S denotes SuperMUSCLE. Each delta is a percentage point difference from the same input and scoring denominator. The size classes use the unchanged Stage 3 scorer. An em dash means the result or annotation is unavailable.

The main table uses 16 threads and prefers CUDA among uninstrumented Stage 4 runs. The [TSV](results.tsv) contains every measured backend and all phase times. Baseline rows marked as archived retain their original host, thread count and resource fields. The timing comparison uses only new gpu1 measurements.

## 5K guard

| Input | Master % | Stage 3 % | Stage 4 % | Δ master | Δ S3 | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t1_5k_std_r1 T | 76.647 | 77.600 | 77.600 | +0.953 | +0.000 | 3705/4760 | 117/142 | 6/31 | 119/175 | 167/178 | — |
| t1_5k_std_r1 S | 67.160 | 67.788 | 67.809 | +0.649 | +0.020 | 3307/4760 | 38/142 | 0/31 | 31/175 | 120/178 | — |
| t2_L2_rvmt_r1 T | 85.972 | 89.574 | 89.634 | +3.662 | +0.060 | 4202/4654 | 225/271 | 52/72 | — | — | 100.00 |
| t2_L2_rvmt_r1 S | 78.707 | 79.968 | 79.968 | +1.261 | +0.000 | 3846/4654 | 133/271 | 17/72 | — | — | 99.59 |

| Input | Selected | Gamma20LogLk | Wall s | RSS GiB | VRAM GiB |
|---|---|---:|---:|---:|---:|
| t1_5k_std_r1 T | CUDA | -1356024.277 | 20.9 | 0.52 | 3.80 |
| t1_5k_std_r1 S | CUDA | -1461558.637 | 26.6 | 0.55 | 4.14 |
| t2_L2_rvmt_r1 T | CUDA | -3517984.955 | 27.0 | 0.93 | 6.05 |
| t2_L2_rvmt_r1 S | CUDA | -3900954.442 | 24.1 | 0.99 | 6.53 |

## Development

| Input | Master % | Stage 3 % | Stage 4 % | Δ master | Δ S3 | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sg_rep_02_SG019 T | 74.483 | 75.304 | 75.335 | +0.852 | +0.031 | 6981/9324 | 207/227 | 66/78 | — | — | — |
| sg_rep_02_SG019 S | 70.983 | 71.659 | 71.659 | +0.675 | +0.000 | 6722/9324 | 155/227 | 23/78 | — | — | — |
| sg_rep_04_SG006 T | 65.232 | 65.665 | 65.703 | +0.471 | +0.038 | 6720/10313 | 181/215 | 76/91 | — | — | — |
| sg_rep_04_SG006 S | 60.015 | 60.524 | 60.533 | +0.518 | +0.009 | 6323/10313 | 93/215 | 12/91 | — | — | — |
| sg_rep_03_SG018 T | 83.669 | 84.244 | 84.253 | +0.584 | +0.009 | 38477/45704 | 716/814 | 78/93 | — | — | — |
| sg_rep_03_SG018 S | 78.451 | 78.698 | 78.715 | +0.264 | +0.017 | 36188/45704 | 491/814 | 11/93 | — | — | — |
| t1_77k_std T | 97.952 | 98.190 | 98.196 | +0.244 | +0.006 | 73785/75007 | 2038/2154 | 286/346 | — | — | 99.99 |
| t1_77k_std S | 96.022 | 96.159 | 96.159 | +0.137 | +0.000 | 72576/75007 | 1790/2154 | 164/346 | — | — | 99.78 |

| Input | Selected | Gamma20LogLk | Wall s | RSS GiB | VRAM GiB |
|---|---|---:|---:|---:|---:|
| sg_rep_02_SG019 T | CUDA | -805220.816 | 27.0 | 0.81 | 7.16 |
| sg_rep_02_SG019 S | CUDA | -983246.403 | 33.1 | 0.86 | 7.28 |
| sg_rep_04_SG006 T | CUDA | -349339.901 | 24.9 | 0.69 | 5.85 |
| sg_rep_04_SG006 S | CUDA | -432689.014 | 23.8 | 0.75 | 6.46 |
| sg_rep_03_SG018 T | CUDA | -4967614.073 | 69.3 | 1.65 | 18.54 |
| sg_rep_03_SG018 S | CUDA | -6311991.437 | 72.9 | 1.85 | 18.77 |
| t1_77k_std T | CUDA | -39112313.883 | 181.9 | 4.82 | 18.76 |
| t1_77k_std S | CUDA | -43542247.459 | 294.6 | 5.18 | 18.26 |

## Held out

| Input | Master % | Stage 3 % | Stage 4 % | Δ master | Δ S3 | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sg_rep_06_SG024 T | 64.995 | 65.752 | 65.762 | +0.767 | +0.010 | 6420/9855 | 202/229 | 66/86 | — | — | — |
| sg_rep_06_SG024 S | 58.899 | 59.685 | 59.695 | +0.796 | +0.010 | 5854/9855 | 181/229 | 36/86 | — | — | — |
| t1_77k_stress T | 92.719 | 93.023 | 93.033 | +0.314 | +0.010 | 71182/75007 | 923/2154 | 2/346 | — | — | 99.81 |
| t1_77k_stress S | 89.198 | 89.385 | 89.387 | +0.188 | +0.001 | 68648/75007 | 633/2154 | 0/346 | — | — | 98.11 |
| t3_global_species90_std T | 98.302 | 98.352 | 98.354 | +0.052 | +0.001 | 155383/157617 | 2727/2997 | 267/414 | 127/175 | 172/178 | — |
| t3_global_species90_std S | 86.559 | 86.722 | 86.726 | +0.166 | +0.004 | 137583/157617 | 1998/2997 | 72/414 | 9/175 | 97/178 | — |

| Input | Selected | Gamma20LogLk | Wall s | RSS GiB | VRAM GiB |
|---|---|---:|---:|---:|---:|
| sg_rep_06_SG024 T | CUDA | -420211.721 | 28.9 | 0.87 | 7.75 |
| sg_rep_06_SG024 S | CUDA | -551704.301 | 28.5 | 0.92 | 7.99 |
| t1_77k_stress T | CUDA | -37252164.496 | 323.5 | 4.85 | 18.76 |
| t1_77k_stress S | CUDA | -41270101.437 | 326.7 | 5.19 | 17.65 |
| t3_global_species90_std T | CUDA | -34597052.786 | 289.6 | 6.54 | 19.36 |
| t3_global_species90_std S | CUDA | -40085251.425 | 286.4 | 7.35 | 17.42 |

## Changes in matching splits

The following differences are counts of recovered reference splits relative to Stage 3. They show whether a higher overall score coincides with a change on deeper edges.

| Input | All | Shallow | Mid | Deep | Backbone | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| t1_5k_std_r1 T | +0 | +0 | +0 | +0 | +0 | +0 |
| t1_5k_std_r1 S | +1 | +1 | +0 | +0 | +1 | +0 |
| t2_L2_rvmt_r1 T | +3 | +2 | +0 | +1 | — | — |
| t2_L2_rvmt_r1 S | +0 | +0 | +0 | +0 | — | — |
| sg_rep_02_SG019 T | +3 | +0 | +0 | +3 | — | — |
| sg_rep_02_SG019 S | +0 | +0 | +0 | +0 | — | — |
| sg_rep_04_SG006 T | +4 | +0 | +3 | +1 | — | — |
| sg_rep_04_SG006 S | +1 | +2 | -2 | +1 | — | — |
| sg_rep_03_SG018 T | +4 | +3 | +1 | +0 | — | — |
| sg_rep_03_SG018 S | +8 | +6 | +2 | +0 | — | — |
| t1_77k_std T | +5 | +1 | +1 | +3 | — | — |
| t1_77k_std S | +0 | -1 | +1 | +0 | — | — |
| sg_rep_06_SG024 T | +1 | +1 | +0 | +0 | — | — |
| sg_rep_06_SG024 S | +1 | +1 | +0 | +0 | — | — |
| t1_77k_stress T | +8 | +1 | +7 | +0 | — | — |
| t1_77k_stress S | +1 | +1 | +0 | +0 | — | — |
| t3_global_species90_std T | +2 | +0 | +0 | +2 | +2 | +0 |
| t3_global_species90_std S | +7 | +2 | +5 | +0 | +0 | +0 |
