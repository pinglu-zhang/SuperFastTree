# Stage 5 accuracy and memory

T denotes TrueMSA and S denotes SuperMUSCLE. Each row summarizes one alignment. A dash marks a missing taxonomy annotation. The counts use exactly the Stage 3 scoring rules.

The [individual runs](results.tsv) include all nine phase timers and per-process memory samples. The [hashes](parity.tsv) compare every release prediction against the other runs of that input and against available frozen Stage 4 predictions.

| Input | TreeAcc % | Correct splits | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % | Gamma20LogLk | S4 SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| t1_5k_std_r1 T | 77.5998 | 3828/4933 | 3705/4760 | 117/142 | 6/31 | 119/175 | 167/178 | — | -1356024.277 | equal |
| t1_5k_std_r1 S | 67.8086 | 3345/4933 | 3307/4760 | 38/142 | 0/31 | 31/175 | 120/178 | — | -1461558.637 | equal |
| t2_L2_rvmt_r1 T | 89.6338 | 4479/4997 | 4202/4654 | 225/271 | 52/72 | — | — | 100.0000 | -3517984.955 | equal |
| t2_L2_rvmt_r1 S | 79.9680 | 3996/4997 | 3846/4654 | 133/271 | 17/72 | — | — | 99.5861 | -3900954.442 | equal |
| sg_rep_02_SG019 T | 75.3349 | 7254/9629 | 6981/9324 | 207/227 | 66/78 | — | — | — | -805220.816 | equal |
| sg_rep_02_SG019 S | 71.6585 | 6900/9629 | 6722/9324 | 155/227 | 23/78 | — | — | — | -983246.403 | equal |
| sg_rep_04_SG006 T | 65.7030 | 6977/10619 | 6720/10313 | 181/215 | 76/91 | — | — | — | -349339.901 | equal |
| sg_rep_04_SG006 S | 60.5330 | 6428/10619 | 6323/10313 | 93/215 | 12/91 | — | — | — | -432689.014 | equal |
| sg_rep_03_SG018 T | 84.2526 | 39271/46611 | 38477/45704 | 716/814 | 78/93 | — | — | — | -4967614.073 | equal |
| sg_rep_03_SG018 S | 78.7153 | 36690/46611 | 36188/45704 | 491/814 | 11/93 | — | — | — | -6311991.437 | equal |
| t1_77k_std T | 98.1963 | 76109/77507 | 73785/75007 | 2038/2154 | 286/346 | — | — | 99.9876 | -39112313.883 | equal |
| t1_77k_std S | 96.1591 | 74530/77507 | 72576/75007 | 1790/2154 | 164/346 | — | — | 99.7771 | -43542247.459 | equal |
| sg_rep_06_SG024 T | 65.7620 | 6688/10170 | 6420/9855 | 202/229 | 66/86 | — | — | — | -420211.721 | equal |
| sg_rep_06_SG024 S | 59.6952 | 6071/10170 | 5854/9855 | 181/229 | 36/86 | — | — | — | -551704.301 | equal |
| t1_77k_stress T | 93.0329 | 72107/77507 | 71182/75007 | 923/2154 | 2/346 | — | — | 99.8122 | -37252164.496 | equal |
| t1_77k_stress S | 89.3868 | 69281/77507 | 68648/75007 | 633/2154 | 0/346 | — | — | 98.1100 | -41270101.437 | equal |
| t3_global_species90_std T | 98.3537 | 158377/161028 | 155383/157617 | 2727/2997 | 267/414 | 127/175 | 172/178 | — | -34597052.786 | equal |
| t3_global_species90_std S | 86.7259 | 139653/161028 | 137583/157617 | 1998/2997 | 72/414 | 9/175 | 97/178 | — | -40085251.425 | equal |
| t3_global_510k_std T | 85.7100 | 437726/510706 | 428770/500523 | 8174/9073 | 782/1110 | 122/175 | 165/178 | — | -54363143.885 | equal |
| t3_global_510k_std S | 60.5628 | 309298/510706 | 303040/500523 | 5896/9073 | 362/1110 | 5/175 | 87/178 | — | -75288926.190 | equal |
| t3_global_510k_stress T | 81.3537 | 415478/510706 | 411207/500523 | 4246/9073 | 25/1110 | 20/175 | 85/178 | — | -52094835.178 | equal |
| t3_global_510k_stress S | 51.4776 | 262899/510706 | 261989/500523 | 910/9073 | 0/1110 | 1/175 | 39/178 | — | -71239751.622 | equal |

## Resources

The gpu3 formal series used 16 threads per inference with no other benchmark running. The earlier and instrumented runs are labeled separately. RSS uses the child high-water mark. VRAM is sampled with NVML by PID every 50 ms and can miss short peaks.

| Input | Revision | Backend | Profiling | Wall s | RSS GiB | VRAM GiB |
|---|---|---|---|---:|---:|---:|
| sg_rep_03_SG018 T | stage5 | CUDA | off | 57.81 | 2.91 | 4.15 |
| sg_rep_03_SG018 T | stage5 | AVX512 | off | 72.53 | 3.50 | — |
| sg_rep_03_SG018 S | stage5 | CUDA | off | 60.36 | 3.18 | 4.16 |
| sg_rep_03_SG018 S | stage5 | AVX512 | off | 74.85 | 3.68 | — |
| t1_77k_std T | stage5 | CUDA | off | 116.29 | 9.21 | 7.95 |
| t1_77k_std T | stage5 | AVX512 | off | 166.50 | 10.36 | — |
| t1_77k_std S | stage5 | CUDA | off | 129.88 | 9.71 | 8.06 |
| t1_77k_std S | stage5 | AVX512 | off | 172.19 | 10.67 | — |
| t3_global_species90_std T | stage5 | CUDA | off | 189.82 | 11.10 | 9.71 |
| t3_global_species90_std T | stage5 | AVX512 | off | 327.33 | 12.44 | — |
| t3_global_species90_std S | stage5 | CUDA | off | 217.35 | 11.81 | 11.26 |
| t3_global_species90_std S | stage5 | AVX512 | off | 325.96 | 13.04 | — |
| t3_global_510k_std T | stage4 | CUDA | perf+CUPTI | 1040.85 | 26.36 | 20.55 |
| t3_global_510k_std T | stage5 | CUDA | off | 720.82 | 29.57 | 29.43 |
| t3_global_510k_std T | stage5 | CUDA | perf+CUPTI | 718.41 | 29.58 | 29.44 |
| t3_global_510k_std T | stage5 | AVX512 | off | 1319.63 | 37.37 | — |
| t3_global_510k_std S | stage4 | CUDA | off | 1184.18 | 34.57 | 20.58 |
| t3_global_510k_std S | stage5 | CUDA | off | 838.86 | 31.00 | 34.74 |
| t3_global_510k_stress T | stage4 | CUDA | off | 1030.69 | 26.64 | 20.54 |
| t3_global_510k_stress T | stage5 | CUDA | off | 706.96 | 29.33 | 29.71 |
| t3_global_510k_stress S | stage4 | CUDA | off | 1450.29 | 36.07 | 20.59 |
| t3_global_510k_stress S | stage5 | CUDA | off | 923.10 | 30.29 | 35.98 |
