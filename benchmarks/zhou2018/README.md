# Gamma4 topology search on the Zhou 2018 benchmark

The frozen candidate improved mean single-gene nRF and independently refitted LG+G4 likelihood in each of the nine gene families. On all 11 supermatrices it recovered more of the archived IQ-TREE splits than either comparator. The extra search has a substantial cost on short genes and on HugA11. The simulated panels use the existing large-tree search.

The baseline is `5a59c85`, the frozen candidate is `b1f83d8` and VFT is VeryFastTree 4.0.5. All measurements were made on gpu3 with 16 threads for predictions unless a parity row states otherwise. The VFT build reports AVX2. The SuperFastTree CPU results use AVX512. The algorithm and build were frozen before any held-out evaluation. There was no subsequent search tuning.

[Reproduction](REPRODUCE.md) · [Tests and comparator exceptions](VERIFICATION.md) · [Reference mapping](reference_map.tsv) · [Newick hashes](parity.tsv)

## Single genes

Each of 90 canonical IQ-TREE 3.1.4 searches used LG+G4, seed 1 and four workers. For each prediction IQ-TREE independently refitted branch lengths and alpha on its fixed topology with one worker. Δℓ is the refitted log likelihood minus the canonical search score. Larger is better. A canonical search is a reproducible estimate of the ML tree. It can be beaten by another topology. Lower normalized Robinson–Foulds distance (nRF) is better. The denominator is the sum of both trees’ nontrivial unrooted split counts.

Each average gives equal weight to each alignment. The wall column sums prediction time in seconds. Independent scoring time is excluded. Overlapping Zhou runs shared 20 vCPUs, so their wall times are descriptive and do not establish controlled speed ratios.

| Group | Method | Genes | Mean nRF | Median nRF | Mean Δℓ | Median Δℓ | Wall, s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | VFT | 50 | 0.3183 | 0.3267 | -33.295 | -20.891 | 35.33 |
| Development | Original | 50 | 0.3129 | 0.3274 | -41.492 | -19.853 | 19.25 |
| Development | Final | 50 | 0.2076 | 0.1607 | -6.067 | -1.456 | 164.52 |
| Held out | VFT | 40 | 0.4283 | 0.4428 | -61.864 | -48.111 | 43.69 |
| Held out | Original | 40 | 0.4027 | 0.4321 | -60.500 | -38.211 | 36.05 |
| Held out | Final | 40 | 0.3203 | 0.2760 | -15.922 | -4.494 | 300.31 |

The following counts are wins / ties / losses for the final build. They compare the same gene and use the precision reported by IQ-TREE.

| Group | nRF vs VFT | nRF vs original | LG+G4 vs VFT | LG+G4 vs original |
| --- | ---: | ---: | ---: | ---: |
| Development | 37/7/6 | 36/10/4 | 43/4/3 | 44/5/1 |
| Held out | 38/1/1 | 34/1/5 | 40/0/0 | 39/0/1 |

Supplementary Table S2 is a historical comparison. Each entry below is a mean difference between the independent LG+G4 score and the best recorded run for each S2 tool, using the single available run for FastTree. S2 includes scores computed under the original study conditions. Use the uniform IQ-TREE rescoring above to compare topologies under a common model. All 90 names matched within family, including ten multi-suffix ShenA9 names.

| Group | Method | S2 IQ-TREE | S2 RAxML | S2 PhyML | S2 FastTree |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | VFT | -137.279 | -137.381 | -136.952 | -111.677 |
| Development | Original | -145.476 | -145.578 | -145.149 | -119.874 |
| Development | Final | -110.051 | -110.153 | -109.724 | -84.449 |
| Held out | VFT | -111.858 | -112.700 | -110.641 | -218.234 |
| Held out | Original | -110.494 | -111.336 | -109.277 | -216.870 |
| Held out | Final | -65.917 | -66.758 | -64.700 | -172.293 |

See [all gene scores](single.tsv), [gene summaries](single_summary.tsv) and [family means](single_by_family.tsv). These include the raw Gamma(20) and fixed LG+G4 scores, paired reference scores and SHA-256 hashes. StruA5 remains difficult. Its mean gene nRF was 0.6094 even after improvement from 0.6260 for the original.

## Development ablations

The following intermediate builds were evaluated on the same 50 development genes. The rows describe successive search designs. Several changed both the search budget and the candidate set, so they do not isolate independent causal effects for each internal change. No extra runtime switches were added.

| Build | Change | Mean nRF | Mean Δℓ | Wall, s |
| --- | --- | ---: | ---: | ---: |
| `vft` | VeryFastTree 4.0.5 | 0.3183 | -33.295 | 35.33 |
| `base` | Original CAT search | 0.3129 | -41.492 | 19.25 |
| `nnionly` | G4 fit and NNI only | 0.3461 | -42.366 | 13.02 |
| `g4` | Add path-based SPR | 0.2956 | -24.549 | 19.53 |
| `extended` | Increase search rounds and seed coverage | 0.2670 | -14.472 | 73.92 |
| `bionj` | Try a model-distance BioNJ start as well | 0.2675 | -14.637 | 59.86 |
| `polish` | Use the ME start and fit three insertion branches | 0.2271 | -9.945 | 60.63 |
| `breadth` | Increase screening coverage and shortlist width | 0.2076 | -6.067 | 130.83 |
| `final` | Scale rounds by the directional likelihood workload | 0.2076 | -6.067 | 164.52 |

On the development genes, replacing CAT with a Gamma4 NNI-only fit increased mean nRF. SPR with local insertion fitting supplied the largest improvement over that run. The competing BioNJ seed gave slightly worse mean nRF and mean Δℓ than the extended search without it. The released build retains the existing BLOSUM45 protein joining distances, balanced joins, minimum-evolution refinement and top-hit rule. At the default multiplier, m is the nearest integer to √N. The existing joiner disables the list when m < 4 or 2m ≥ N.

On the six development supermatrices, Gamma4 NNI alone reached mean nRF 0.1462 against IQ-TREE and 0.1377 against RAxML or ExaML. The final search reached 0.1215 and 0.1129. For BoroA6 the two selected regrafts crossed five and three edges. Its IQ-TREE nRF fell from 0.3030 with G4 NNI alone to 0.2121 with the full search. Individual accepted moves are heuristically selected. The search does not certify global optimality.

## Supermatrices

The following means use six development or five held-out cases. The available Published counts are 5 and 5. The archive provides no Published counterpart for the 800-leaf KatzA10 alignment. The tree folders for KatzA10 and HugA11 are reversed in the archive. The evaluation verifies exact equality of the alignment, prediction and reference leaf sets before computing nRF. The 103-taxon WickA3 PHYLIP input and the ten FASTA supermatrices all passed.

IQ, RAx and Pub are nRF to the archived IQ-TREE, RAxML or ExaML, and Published trees. Γ20 is the tool’s reported Gamma(20) likelihood. LG+G4 is the independent fixed-tree IQ-TREE score with four workers. CPU and GPU times are seconds at 16 workers. Dashes indicate unavailable observations. VFT has no CUDA measurement. A failed original CUDA run is omitted from that timing mean. Grid-control times appear separately in [super.tsv](super.tsv).

| Group | Method | IQ | RAx | Pub | Mean Γ20 | Mean LG+G4 | CPU s | CUDA s | CUDA n |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | VFT | 0.1986 | 0.1884 | 0.1580 | -9,705,912.25 | -9,722,798.39 | 689.99 | — | 0 |
| Development | Original | 0.2405 | 0.2318 | 0.2098 | -9,707,057.20 | -9,724,041.45 | 367.85 | 223.52 | 5 |
| Development | Final | 0.1215 | 0.1129 | 0.0913 | -9,698,096.56 | -9,715,590.90 | 405.01 | 387.98 | 6 |
| Held out | VFT | 0.1842 | 0.1884 | 0.1900 | -32,482,932.12 | -27,158,537.33 | 1,629.79 | — | 0 |
| Held out | Original | 0.2009 | 0.2076 | 0.2050 | -27,084,667.11 | -27,159,941.75 | 1,193.09 | 415.18 | 3 |
| Held out | Final | 0.1178 | 0.1248 | 0.1281 | -27,077,248.44 | -27,151,339.54 | 856.85 | 837.46 | 5 |

VFT reported a nonfinite Γ20 value on HugA11. Its held-out Γ20 mean uses four cases. All three main methods have independent LG+G4 scores on all 11 alignments. The mean LG+G4 gain over the original was 8,450.56 units per development alignment and 8,602.20 per held-out alignment. All 11 paired differences were positive against both comparators. The topology and likelihood columns for SuperFastTree are from the CPU predictions. Every successful CUDA prediction matched the corresponding CPU hash. The three profile-copy controls also matched the original CPU predictions.

### Development cases

| Matrix | Method | IQ | RAx | Pub | Γ20 | LG+G4 | CPU s | CUDA s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WhelA7 | VFT | 0.0746 | 0.0746 | 0.0746 | -2,897,651.74 | -2,901,254.23 | 76.55 | — |
| WhelA7 | Original | 0.0896 | 0.0896 | 0.0896 | -2,897,638.24 | -2,901,254.53 | 46.95 | 73.63 |
| WhelA7 | Final | 0.0000 | 0.0000 | 0.0000 | -2,897,008.40 | -2,900,724.93 | 47.53 | 53.53 |
| NagyA1 | VFT | 0.1579 | 0.1053 | 0.1754 | -4,981,921.55 | -4,985,712.00 | 222.59 | — |
| NagyA1 | Original | 0.2281 | 0.1754 | 0.2456 | -4,984,140.13 | -4,988,020.69 | 159.47 | 210.73 |
| NagyA1 | Final | 0.1053 | 0.0526 | 0.1228 | -4,979,751.15 | -4,985,059.67 | 127.18 | 123.41 |
| BoroA6 | VFT | 0.3030 | 0.3030 | 0.3030 | -15,212,969.74 | -15,222,767.96 | 403.89 | — |
| BoroA6 | Original | 0.3636 | 0.3636 | 0.3636 | -15,214,254.64 | -15,224,253.47 | 264.37 | 346.41 |
| BoroA6 | Final | 0.2121 | 0.2121 | 0.2121 | -15,204,241.65 | -15,216,606.25 | 300.68 | 268.12 |
| WickA3 | VFT | 0.1500 | 0.1500 | 0.1500 | -8,500,725.37 | -8,515,594.42 | 420.20 | — |
| WickA3 | Original | 0.2200 | 0.2200 | 0.2200 | -8,502,871.15 | -8,517,873.24 | 175.63 | 269.72 |
| WickA3 | Final | 0.1000 | 0.1000 | 0.1000 | -8,496,873.77 | -8,512,545.77 | 272.93 | 228.85 |
| KatzA10 | VFT | 0.4191 | 0.4103 | — | -6,609,588.67 | -6,635,200.94 | 535.53 | — |
| KatzA10 | Original | 0.4115 | 0.4115 | — | -6,607,695.86 | -6,633,416.15 | 149.03 | 217.13 |
| KatzA10 | Final | 0.2898 | 0.2911 | — | -6,587,241.18 | -6,612,667.91 | 1,087.99 | 1,159.90 |
| YangA8 | VFT | 0.0870 | 0.0870 | 0.0870 | -20,032,616.45 | -20,076,260.79 | 2,481.17 | — |
| YangA8 | Original | 0.1304 | 0.1304 | 0.1304 | -20,035,743.19 | -20,079,430.65 | 1,411.62 | — |
| YangA8 | Final | 0.0217 | 0.0217 | 0.0217 | -20,023,463.19 | -20,065,940.84 | 593.75 | 494.04 |

### Held out cases

| Matrix | Method | IQ | RAx | Pub | Γ20 | LG+G4 | CPU s | CUDA s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HugA11 | VFT | 0.2383 | 0.2380 | 0.2442 | — | -5,515,119.90 | 184.96 | — |
| HugA11 | Original | 0.2390 | 0.2412 | 0.2471 | -5,485,668.47 | -5,515,560.00 | 31.86 | 31.77 |
| HugA11 | Final | 0.1429 | 0.1461 | 0.1451 | -5,477,722.17 | -5,507,622.70 | 2,124.42 | 2,255.85 |
| StruA5 | VFT | 0.4433 | 0.4433 | 0.4845 | -5,028,442.58 | -5,045,541.14 | 557.85 | — |
| StruA5 | Original | 0.4433 | 0.4536 | 0.4742 | -5,030,073.19 | -5,047,325.41 | 298.11 | 352.43 |
| StruA5 | Final | 0.3608 | 0.3711 | 0.3918 | -5,020,808.41 | -5,038,042.72 | 487.47 | 383.31 |
| ShenA9 | VFT | 0.0753 | 0.0753 | 0.0753 | -53,360,340.61 | -53,500,633.84 | 2,040.48 | — |
| ShenA9 | Original | 0.1075 | 0.1075 | 0.1075 | -53,362,058.00 | -53,502,439.63 | 1,524.60 | — |
| ShenA9 | Final | 0.0430 | 0.0430 | 0.0430 | -53,354,952.99 | -53,494,589.92 | 544.76 | 405.14 |
| MisoA2 | VFT | 0.1277 | 0.1489 | 0.1277 | -30,681,279.04 | -30,788,609.82 | 2,554.72 | — |
| MisoA2 | Original | 0.1418 | 0.1631 | 0.1418 | -30,681,858.14 | -30,789,540.42 | 2,042.46 | 861.33 |
| MisoA2 | Final | 0.0426 | 0.0638 | 0.0426 | -30,673,206.87 | -30,775,838.30 | 487.96 | 554.70 |
| ChenA4 | VFT | 0.0364 | 0.0364 | 0.0182 | -40,861,666.25 | -40,942,781.97 | 2,810.92 | — |
| ChenA4 | Original | 0.0727 | 0.0727 | 0.0545 | -40,863,677.77 | -40,944,843.27 | 2,068.41 | — |
| ChenA4 | Final | 0.0000 | 0.0000 | 0.0182 | -40,859,551.75 | -40,940,604.06 | 639.63 | 588.31 |

See [all supermatrix scores](super.tsv) and [means and denominators](super_summary.tsv) for additional precision, per-run pattern counts, alpha, move counts and raw hashes. The independent score is attached to a CUDA row only when the emitted Newick is byte-identical to an independently scored CPU prediction.

## Search and scaling

The new [Gamma4 search](../../src/GammaTree.cpp) follows joining and minimum-evolution refinement. It groups full encoded columns by exact equality in first-occurrence order, retaining multiplicities and a map from original sites to patterns. For each pattern, four conditional-mean rates from equal-probability Gamma intervals contribute to a single mixture likelihood. Its log is multiplied by the number of original copies. Support resampling draws original columns, then pools draws by pattern. The final reporting pass retains the earlier rate grid and global branch rescaling, so the internally fitted G4 score, the reported Γ20 score and independent LG+G4 are different quantities.

The search stores scaled directional conditional likelihoods for eight patterns at a time. Fixed reduction order makes totals independent of the worker schedule. A projected limited-memory BFGS fit uses analytic branch derivatives and a centered difference of the four rate means with respect to log shape. NNI candidates retain the incident lengths for screening. A batch of nonadjacent exchanges is accepted only after a joint fit over all patterns improves likelihood. If local exchanges stall, the search prunes directed subtrees, heals the attachment, updates the path to each candidate edge and optimizes three insertion lengths for a shortlist. Screening and the bounded insertion cache may use a deterministic subsample. Acceptance always evaluates the complete weighted data. The default SPR path limit is ten edges. SH-like support compares both neighboring topologies at the fitted lengths.

The [dispatch rule](../../src/NeighbourJoining.tcc) uses the number of unique sequences N, the site count L and the number of model states S. With ordinary ML rounds and `-gamma`, an unconstrained in-memory tree with N > 3, more than one rate category and N²/3 ≤ 4 S² L uses this search unless fastest mode was requested. This compares the scale of a full joining scan with four-class pruning work. The default number of rounds varies from one to four times the ordinary budget according to estimated directional likelihood volume. The heuristic retains the original bounded CAT search on the tested large simulated panels. It does not bound elapsed time on every tree shape. HugA11 selected Gamma4 and took over 2,100 seconds per backend, versus about 32 seconds for the original.

All extensions use the same host Gamma4 implementation. CUDA can accelerate the surrounding joining and likelihood passes. The [CUDA likelihood changes](../../src/operations/CudaLikelihood.cu) carry the ordered product across constant-sized site tiles, distribute level calculations over site strips, stage large quartet products off shared memory and split wide profile copies over the y and z grid dimensions. The release build still uses the generic CAT model description in the initial banner. The `G4 patterns` and `G4 final LogLk` lines identify a Gamma4 fit.

Pattern compression applies to this ML search. Joining, minimum evolution and terminal Γ20 reporting retain the original column order. The observed reduction in sites was small for most supermatrices. ChenA4 retained 1,547,914 of 1,806,035 sites. HugA11 retained all 2,596. A fivefold compression speedup is unsupported by these data.

## Simulated panels

The 104 timed predictions used alternating pairs on the otherwise idle server after all Zhou jobs finished. At 5K each revision ran five times per alignment and backend. At 77,510 leaves each ran three times. Each alignment produced exactly one SHA-256 across both versions, both backends and every repetition. All 24 scored predictions agreed with the independent `fast_tree_eval` split counts. The following percentages therefore apply to both versions and both backends. T means TrueMSA and S means SuperMUSCLE. The corresponding files are `true_msa_f90.afa` and `sm_none0_gap90.afa`. LucaProt has supergroup metadata in place of the RVMT phylum labels.

| Alignment | TreeAcc | Shallow | Mid | Deep | Phylum F1 | Split matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RVMT 5K T | 89.634 | 90.288 | 83.026 | 72.222 | 100.000 | 4479/4997 |
| RVMT 5K S | 79.968 | 82.639 | 49.077 | 23.611 | 99.586 | 3996/4997 |
| LucaProt 5K T | 77.600 | 77.836 | 82.394 | 19.355 | — | 3828/4933 |
| LucaProt 5K S | 67.809 | 69.475 | 26.761 | 0.000 | — | 3345/4933 |
| RVMT 77.5K T | 98.196 | 98.371 | 94.615 | 82.659 | 99.988 | 76109/77507 |
| RVMT 77.5K S | 96.159 | 96.759 | 83.101 | 47.399 | 99.777 | 74530/77507 |

Median prediction time in seconds. The relative change is 100 × (final / original − 1). A positive value indicates a slowdown.

| Alignment | AVX512 original | AVX512 final | Change | CUDA original | CUDA final | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RVMT 5K T | 15.292 | 15.560 | +1.75% | 14.726 | 14.481 | -1.67% |
| RVMT 5K S | 18.047 | 17.976 | -0.39% | 17.693 | 17.504 | -1.07% |
| LucaProt 5K T | 9.342 | 9.208 | -1.44% | 8.805 | 8.675 | -1.48% |
| LucaProt 5K S | 12.281 | 12.149 | -1.07% | 11.596 | 11.507 | -0.77% |
| RVMT 77.5K T | 182.532 | 174.659 | -4.31% | 119.878 | 118.577 | -1.08% |
| RVMT 77.5K S | 183.080 | 181.104 | -1.08% | 129.877 | 132.475 | +2.00% |

The geometric mean of the twelve final-to-original time ratios is 0.9910. The final median was lower in 10 of 12 comparisons. Across individual pairs it was faster in 30 of 52. The strict per-case wall-time guardrail was missed for 5K RVMT TrueMSA on AVX512 (+1.75%) and 77.5K SuperMUSCLE on CUDA (+2.00%). With three or five runs per configuration, the measurements do not resolve small timing effects reliably.

[Panel scores](viral.tsv) include hit counts, depth bins, phylum F1 where available, LucaProt backbone and boundary measures, and first-run times. [Paired timings](timings.tsv) include every repetition and the two hashes for each pair of methods. Scoring was outside all timing intervals.

## Determinism and tests

The complete 5 × 4 matrix uses NONE, AVX2, AVX512, CUDA and AUTO at 1, 4, 16 and 32 threads. Each of the four inputs produced one SHA-256 and one Gamma(20) log likelihood across 20 invocations. The hashes cover every byte of the original emitted Newick, including support and length formatting.

| Input | Runs | SHA-256 |
| --- | ---: | ---: |
| `WhelA7__Gene_0975.aln` | 20 | `d3ed5a585aed79597f33159aca45349f1bcde032e0d83d1d6da35ee529593368` |
| `WhelA7` | 20 | `936dde426efe5e318e3f52ce0951e0323738ec4e1a4abdd6dfba3acff6fac8c0` |
| `nt` | 20 | `57bb5547bdc6ec5dc99d4ddc6caa7e92607eceda3b4c8fa5ff40ce663256ca82` |
| `rvmt5T` | 20 | `82cd4c6ed4742d0e301bc0c12eadca864b99b7d6d01f748dd375f9e2b23dc05b` |

The full grids apply to the WhelA7 gene, the 59,733-site WhelA7 matrix, the synthetic nucleotide GTR alignment and RVMT 5K TrueMSA. The other supermatrices and both 77.5K panels were checked with AVX512 and CUDA at 16 threads. This verifies the measured configurations on gpu3. Other compiler builds, machines and untested combinations remain unverified. Release CTest passed 9/9. The CPU ASan + UBSan build passed its 3/3 tests and reproduced both end-to-end release hashes. See the [verification record](VERIFICATION.md) for model checks and the separate reduction tolerance diagnostic.
