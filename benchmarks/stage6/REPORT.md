# SuperFastTree Stage 6 performance and exactness

All 120 main-panel Newick hashes match the archive. The 80-cell determinism grid passed on both Stage 6 builds, and all ten requested 16-thread CPU/CUDA pairs match. **Performance improved unevenly.** ChenA4 ran 2.61× faster, and both 77K CUDA searches ran about 1.2× faster. The requested universal speedups and the bac120, 77K and ChenA4 time targets remain unmet. The largest speedups came from wide matrix work. The CPU changes use more memory on 77K.

Across the 30 main runs on GTDB, viral alignments and Zhou supermatrices, 19 of 20 CUDA cells and 8 of 10 AVX-512 cells ran faster. Summing those CUDA times gives 8,810.9 → 7,059.0 s, a reduction of 19.9%. The same sum for AVX-512 is 2,305.1 → 2,089.7 s, down 9.3%. Only 10 of 90 single-gene runs became faster. These sums give greater weight to long jobs and exclude the new 161K and 510K controls.

The baseline is `52c5e46`. The main panel, 161K and first grid used `f6d7862`. The last application change, `111f4d5`, adds on-demand tip derivatives for oversized CUDA plans. It was verified with the 510K retry, a second complete grid, all ten CPU/CUDA pairs, the paired wide CPU runs and another round of release and sanitizer checks. The 120 main cells were measured before that last CUDA change. No search parameters, CLI registrations, model choices or stopping conditions changed. The timed comparisons are single observations, so small differences may reflect scheduling, cache state and worker variation.

## End-to-end measurements

All times are elapsed seconds including inference startup and writing the tree. Speedup is Stage 5 time divided by Stage 6 time. RSS is peak process memory. VRAM is the largest sampled per-process allocation. Both are in GiB. A ratio below 1 indicates a slower run. The default reference is the corresponding [archived Stage 5 cell](../stage5/runs.tsv). The 161K and 510K references are new runs of verified Stage 5 binaries on a different worker. The [full table](runs.tsv) includes taxon and pattern counts, likelihoods, hashes and all 90 genes.

### GTDB and viral panels

| Data | Backend | Stage 5 s | Stage 6 s | Speedup | RSS GiB | VRAM GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bac120 | CUDA | 4,937.4 | 4,621.8 | 1.07× | 104.7 | 87.3 |
| ar53 | AVX512 | 338.0 | 296.7 | 1.14× | 28.6 | 0.0 |
| ar53 | CUDA | 167.9 | 170.8 | 0.98× | 9.8 | 79.2 |
| rvmt77T | AVX512 | 746.5 | 691.8 | 1.08× | 64.5 | 0.0 |
| rvmt77T | CUDA | 303.3 | 244.1 | 1.24× | 9.4 | 77.8 |
| rvmt77S | AVX512 | 766.5 | 662.5 | 1.16× | 64.4 | 0.0 |
| rvmt77S | CUDA | 321.3 | 262.8 | 1.22× | 9.9 | 78.6 |
| lp161 | CUDA | 469.4 | 340.7 | 1.38× | 11.3 | 79.5 |
| lp510 | CUDA | 2,476.9 | 1,910.6 | 1.30× | 32.3 | 79.9 |
| rvmt5T | AVX512 | 41.7 | 44.6 | 0.93× | 5.3 | 0.0 |
| rvmt5T | CUDA | 27.3 | 24.0 | 1.14× | 0.9 | 20.2 |
| rvmt5S | AVX512 | 53.8 | 47.4 | 1.13× | 5.7 | 0.0 |
| rvmt5S | CUDA | 29.8 | 27.8 | 1.07× | 1.0 | 22.3 |
| lp5T | AVX512 | 34.3 | 32.2 | 1.06× | 4.2 | 0.0 |
| lp5T | CUDA | 18.5 | 15.9 | 1.16× | 0.5 | 12.3 |
| lp5S | AVX512 | 42.3 | 38.8 | 1.09× | 4.4 | 0.0 |
| lp5S | CUDA | 22.0 | 19.6 | 1.12× | 0.5 | 14.4 |

On rvmt77T and rvmt77S the AVX-512 peak grew from about 49.5 GiB to 64.5 and 64.4 GiB, respectively. The wider CPU message tiles increase scratch storage per worker. The corresponding CUDA host peaks fell from 19.6 and 20.0 GiB to 9.4 and 9.9 GiB. In the main panel, ar53 CUDA, KatzA10 AVX-512 and rvmt5T AVX-512 took longer than their archived controls.

### Repeated 16-thread pairs

The next table shows the independent rerun using the final application revision `111f4d5`. The table retains both timings and uses the repeat for the speedup column. CPU means AVX-512 here. The [rerun ledger](pairs_after_qp.tsv) includes each backend's elapsed time, memory and tree hash.

| Dataset | CPU first s | CPU repeat s | CPU vs Stage 5 | CUDA first s | CUDA repeat s | CUDA vs Stage 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rvmt77T | 691.8 | 695.6 | 1.07× | 244.1 | 240.9 | 1.26× |
| rvmt77S | 662.5 | 673.4 | 1.14× | 262.8 | 262.0 | 1.23× |
| ar53 | 296.7 | 285.8 | 1.18× | 170.8 | 163.3 | 1.03× |
| HugA11 | 61.4 | 58.9 | 1.04× | 36.1 | 36.1 | 1.08× |
| KatzA10 | 160.7 | 154.6 | 1.02× | 127.3 | 125.9 | 1.03× |
| XiD4 | 53.5 | 52.0 | 1.19× | 52.7 | 51.5 | 1.07× |
| rvmt5T | 44.6 | 48.3 | 0.86× | 24.0 | 24.5 | 1.11× |
| rvmt5S | 47.4 | 54.6 | 0.98× | 27.8 | 28.6 | 1.04× |
| lp5T | 32.2 | 36.8 | 0.93× | 15.9 | 15.9 | 1.17× |
| lp5S | 38.8 | 44.3 | 0.96× | 19.6 | 21.7 | 1.02× |

In the repeated pairs, all ten CUDA times and six of ten AVX-512 times were below their Stage 5 references. The four slower CPU cells were the four 5K cases. On ar53, the two CUDA observations bracket the archived 167.9 s. The measurements do not establish a consistent ar53 CUDA speedup.

### Zhou matrices

| Data | Backend | Stage 5 s | Stage 6 s | Speedup | RSS GiB | VRAM GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ChenA4 | CUDA | 987.6 | 377.7 | 2.61× | 27.9 | 79.3 |
| ShenA9 | CUDA | 495.8 | 220.3 | 2.25× | 14.8 | 79.3 |
| MisoA2 | CUDA | 390.2 | 332.5 | 1.17× | 13.5 | 79.3 |
| YangA8 | CUDA | 399.2 | 187.4 | 2.13× | 12.6 | 79.3 |
| NagyA1 | CUDA | 71.2 | 62.0 | 1.15× | 8.6 | 34.8 |
| BoroA6 | CUDA | 127.2 | 60.7 | 2.09× | 4.0 | 59.2 |
| WickA3 | CUDA | 116.4 | 96.4 | 1.21× | 13.8 | 52.5 |
| StruA5 | CUDA | 138.3 | 88.3 | 1.57× | 4.5 | 61.1 |
| WhelA7 | CUDA | 34.0 | 30.9 | 1.10× | 4.3 | 16.1 |
| HugA11 | AVX512 | 61.5 | 61.4 | 1.00× | 6.4 | 0.0 |
| HugA11 | CUDA | 38.9 | 36.1 | 1.08× | 2.3 | 26.9 |
| KatzA10 | AVX512 | 158.3 | 160.7 | 0.98× | 10.1 | 0.0 |
| KatzA10 | CUDA | 129.7 | 127.3 | 1.02× | 8.1 | 79.2 |
| XiD4 | AVX512 | 62.1 | 53.5 | 1.16× | 5.0 | 0.0 |
| XiD4 | CUDA | 55.1 | 52.7 | 1.05× | 4.1 | 8.3 |

Across the 90 individual amino-acid genes, elapsed time summed to **153.287 s versus 132.698 s**. The aggregate NJ timer rose from 11.46 to 19.50 s and `ml_nni` rose from 76.29 to 80.13 s. The end-to-end sum includes 90 separate process startups. Every individual gene still matched its Stage 5 tree and reference score.

### Paired CPU checks

| Data | Backend | Stage 5 s | Stage 6 s | Speedup | Stage 5 ml_len s | Stage 6 ml_len s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BoroA6 | AVX512 | 204.48 | 129.95 | 1.57× | 50.05 | 14.75 |
| BoroA6 | AVX2 | 185.64 | 120.69 | 1.54× | 46.98 | 14.66 |

BoroA6 peak host RSS fell from 8.4 to 3.7 GiB on AVX-512 and from 7.2 to 3.2 GiB on AVX2. All four G4 traces match. These additional wide CPU measurements used the same 36-taxon, 384,981-site BoroA6 alignment and the complete LG plus gamma search on gpu3. [wide_cpu.tsv](wide_cpu.tsv) includes the phase breakdown for each run. The `-ext AVX2` and `-ext AVX512` labels select runtime extensions in the native release binary. The G4 translation unit is compiled for the build ISA. The separate non-native AVX2 build exercises its AVX2-only code path in the unit and smoke checks.

For rvmt5T on gpu3, AVX-512 took 44.638 s compared with 41.714 s archived and 48.823 s for a fresh Stage 5 control. For 161K on gpu3 the earlier `4282ef4` trial took 370.939 s versus 469.409 s for the same-worker Stage 5 control. Both output hashes matched the corresponding final runs. [controls.tsv](controls.tsv) identifies trial revisions separately from the main results.

## Where the time went

The entries below show Stage 5 → Stage 6 in seconds. NJ excludes top hits. ME combines both NNI and SPR. The `ml_nni` timer covers the CAT topology work and the G4 search. The timers do not sum to the complete process time. See [Stage 5 phases](../stage5/phases.tsv) and [Stage 6 phases](phases.tsv) for every counter.

| Data | Backend | NJ | ME | ml_len | ml_nni | site_lk |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bac120 | CUDA | 574.4 → 568.6 | 381.6 → 357.9 | 443.3 → 430.8 | 3,134.6 → 2,876.3 | 161.6 → 153.6 |
| ar53 | AVX512 | 15.4 → 16.0 | 34.2 → 37.4 | 21.5 → 20.9 | 240.8 → 196.5 | 21.9 → 21.7 |
| ar53 | CUDA | 19.0 → 19.8 | 33.5 → 40.9 | 21.4 → 21.5 | 82.2 → 76.5 | 8.5 → 8.5 |
| rvmt77T | AVX512 | 73.4 → 90.0 | 15.1 → 16.4 | 15.9 → 15.1 | 611.4 → 539.2 | 17.4 → 17.0 |
| rvmt77T | CUDA | 39.6 → 39.8 | 14.8 → 16.5 | 14.1 → 14.0 | 219.8 → 158.7 | 9.1 → 9.1 |
| rvmt77S | AVX512 | 92.5 → 84.8 | 18.9 → 17.3 | 16.0 → 14.9 | 604.2 → 514.6 | 19.6 → 17.2 |
| rvmt77S | CUDA | 41.3 → 42.5 | 16.2 → 17.8 | 14.6 → 14.4 | 233.7 → 172.3 | 9.5 → 9.5 |
| lp161 | CUDA | 84.0 → 78.7 | 28.8 → 28.3 | 13.7 → 13.3 | 320.7 → 199.0 | 12.6 → 12.1 |
| lp510 | CUDA | 359.9 → 395.5 | 61.6 → 65.8 | 41.6 → 42.9 | 1,943.9 → 1,334.7 | 36.6 → 37.4 |
| ChenA4 | CUDA | 18.5 → 12.1 | 153.7 → 47.4 | 450.2 → 103.3 | 319.2 → 164.2 | 16.1 → 14.0 |
| ShenA9 | CUDA | 12.5 → 9.0 | 119.3 → 31.3 | 185.5 → 65.0 | 155.1 → 87.8 | 9.5 → 8.4 |
| YangA8 | CUDA | 8.8 → 6.0 | 81.8 → 24.8 | 157.2 → 54.2 | 132.7 → 78.1 | 7.6 → 7.1 |
| MisoA2 | CUDA | 12.1 → 8.5 | 101.5 → 119.6 | 120.6 → 71.6 | 136.1 → 108.1 | 9.0 → 8.9 |

In the main panel, AVX-512 NJ took 16.5 s longer on rvmt77T and 7.7 s less on rvmt77S. CUDA NJ on bac120 saved 5.8 s out of 574.4 s. Its top-hit timer barely changed, from 21.97 to 21.90 s. ME-SPR on bac120 took 293.4 s, slightly above 289.6 s in Stage 5. None of these changes establishes a large general improvement for NJ. The ar53 CUDA run saved 5.6 s in `ml_nni` but spent 6.9 s more in ME-SPR.

### bac120

The main-panel CUDA search at `f6d7862` took **4,621.8 s (77.0 min)**. That is 1.07× the Stage 5 speed and 4.39× the archived VFT 4.0.5 speed (20,274.8 s). Peak host RSS was 104.7 GiB versus 112.5 GiB in Stage 5. The 120 GiB limit held. Peak RSS exceeded the 70 GiB stretch goal, and elapsed time exceeded the requested 1,500–2,400 s range. The earlier [trial on gpu1](trial_landmarks.tsv) took 4,627.8 s with 104.6 GiB peak RSS.

The first [G4 landmark](landmarks.tsv) appeared at about 2,748 s, after the upper wall-time target had already passed. From the pattern count through the final G4 likelihood took about 1,758 s, down from 1,979 s in the [Stage 5 event trace](../stage5/bac_timing.tsv). All 21 G4 event lines matched, including the candidate counts, likelihoods and final shape. The [five-second samples](activity.tsv) in this portion averaged 98.9% GPU activity and 1.01 CPU cores over 348 observations. GPU activity measures time with work in flight. It gives no direct measurement of SM occupancy or FP64 throughput.

### LucaProt scaling

On these mounts, the `t3_global_species90_std` and `t3_global_510k_std` directories were directly under `lucaprot-twin-sim-v2.1/data/`. The [input hashes](truth.tsv) cover both alignments, both reference trees, leaf metadata and backbone splits.

The 161,093-taxon run fell from 469.4 to 340.7 s. RSS fell from 26.9 to 11.3 GiB. The 510,871-taxon alignment had 505,967 unique sequences across 321 sites. The successful search took **1,910.6 s (31.8 min)** against 2,476.9 s for its verified control. Peak RSS changed from 145.9 GiB to 32.3 GiB and sampled VRAM peaked at 79.9 GiB. Both completed runs stayed under the 200 GiB worker memory limit.

The [510K events](events510.tsv) place the five-branch fit between approximately 1,247.5 and 1,428.0 s. The 36 [activity samples](activity510.tsv) in that interval averaged 95.5% GPU activity and 1.05 CPU cores. The first activity sample is at 116.79 s. The independent memory monitor covers the full search. The Stage 5 control and this retry had identical G4 trace hashes and Newick SHA-256 `4d8081243c4d9a77aa16bf454d420ddf57cb23c42807e64e1f689c1198ead9f5`.

## Equivalence and accuracy

Both GTDB alignments retain all reference leaves. The split counts and the phylum, class, order, family and genus monophyly counts match the archived Stage 5 results. [gtdb.tsv](gtdb.tsv) gives the exact comparisons.

| Data | Common leaves | Shared splits | nRF | Phylum | Class | Order | Family | Genus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bac120 | 189,801 | 171,003 | 0.099012091994 | 151/154 | 476/479 | 1,618/1,634 | 4,185/4,207 | 17,227/17,294 |
| ar53 | 10,122 | 8,857 | 0.124715881016 | 21/23 | 59/62 | 140/142 | 452/458 | 1,319/1,322 |

The bac120 nRF rounds to 0.099012 and exceeds a strict 0.099012 ceiling by about 9.20 × 10⁻⁸. It also exceeds 0.099. The ar53 score meets 0.124716. These are the unmodified Stage 5 topologies.

| Data | TreeAcc | Deep | Backbone | Boundary |
| --- | ---: | ---: | ---: | ---: |
| rvmt77T | 98.2776 | 91.6185 | — | — |
| rvmt77S | 96.3603 | 48.5549 | — | — |
| lp161 | 98.4351 | 72.4638 | 71.4286 | 97.7528 |
| lp510 | 85.8985 | 76.3063 | 73.7143 | 94.3820 |
| rvmt5T | 90.3342 | 81.9444 | — | — |
| rvmt5S | 81.5890 | 29.1667 | — | — |
| lp5T | 78.4512 | 29.0323 | 72.0000 | 94.9438 |
| lp5S | 68.3965 | 0.0000 | 17.7143 | 67.9775 |

All scores in the table are percentages. The [viral ledger](viral.tsv) includes exact hit fractions, shallow and mid bands, and Phy-F1 where defined. Both 77K TreeAcc scores clear the stated 98.27% and 96.35% floors. The preserved rvmt77S deep score is 168/346 or 48.554913%, which rounds to 48.55% at two decimals. The rounded 48.56% in the request is slightly higher.

The mean published-tree nRF for the ten amino-acid matrices with a published reference was **0.057701533757**. It meets 0.058 and rounds to 0.0577 but exceeds 0.057700000000. KatzA10 has no published comparison. The separate DNA matrix is excluded from the amino-acid mean. The 90-gene IQ-TREE mean was **0.228680767782**, below 0.2287. WhelA7, BoroA6, YangA8 and XiD4 retain zero nRF against all three references. NagyA1 retains zero against RAxML. ChenA4 retains zero against IQ-TREE and RAxML and 0.018181818182 against the published tree. [zhou.tsv](zhou.tsv) lists every score. All archived zero comparisons were verified individually.


## What changed

### G4 evaluation and hardware placement

The requested `workers + 48` split is absent from the file returned by `git show 52c5e46:src/GammaTree.cpp`. At `52c5e46`, `Search::evaluate` already returns on a successful device evaluation. It streams the whole plan on the CPU only when CUDA cannot run it. The CAT subtree scheduler in `CudaWaves.tcc` has a different policy. I kept the G4 device-first decision. No new timing-dependent branch controls the search.

For each branch the host evaluates the same 80 binary64 `expm1` results for a 20-state model and four rates. [CudaGamma.cu](../../src/operations/CudaGamma.cu) expands the transition matrix from those coefficients and the model, corrects the diagonal in state order and forms QP for required tips. The transfer for a 20-state branch changes from 1,600 doubles for P alone to 80 doubles and a tip marker with padding for a newly prepared spectrum. At 379,559 branches that is about 4.52 GiB versus 235 MiB. The reduction in bytes does not translate directly into a wall-time ratio. Device expansion still performs the ordered matrix products. The host retains the same libm rounding, including for the CPU fallback.

Canonical messages are indexed by directed half-edge. With a retained compatible arena the evaluator compares shape, incoming slots, tip identity and actual length. Dirty inputs make a dependent output dirty. A root-only pass invalidates unavailable directions. Packed local fits use a separate generation. This mechanism saves work only when the necessary data fit. A rescaled global fit generally has to rebuild the messages.

### 510K memory limit

The [first attempt](memory_stop.tsv) reached 349,706 five-branch candidates. A dense derivative bank would have displaced the smallest device slab. Falling back to the CPU expanded the transition and derivative tables along with per-thread message storage. The monitor stopped the run at its 179 GiB guard before it produced a tree. That attempt contributes no timing ratio or score.

The final implementation checks the bytes needed by the optional derivative table and a minimum slab. When that combination exceeds the device budget, it computes the observed column of QP in the derivative kernel using the existing P matrix. It uses the same state order and treats missing tips identically. The fit keeps every candidate, rate category and gradient row. A forced-capacity unit test compares the column implementation, precomputed QP and independently expanded dense matrices for both alphabets. A plan still needs enough space for P and one slab to run on CUDA.

### SPR and vector arithmetic

A sampled SPR walk now stores two adjacent depths on CUDA. The executor preserves the order within each walk and restores the original candidate rows before ranking. It can end a full pass on a partial eight-pattern tile. Every geometry uses the same eight-pattern sums, ordered groups of 64, and left fold of complete groups. CPU code processes two adjacent tiles through shared AVX-512 or AVX2 matrix loads while keeping each eight-pattern reduction separate. Category exponent minima and powers of two use integer SIMD operations. The scalar build retains the same arithmetic order.

### CAT and memory

[SitePatterns](../../src/GammaTree.cpp) hashes columns in row order and checks every leaf on a candidate match. Equal columns share their first occurrence. Prepared amino-acid branch likelihoods compute the distinct terms once and replay their original positions into the 128 product lanes. Uniform-rate CUDA sweeps use the representatives and restore site order. G4 uses the same index. Gap boundaries, varying-rate posterior construction and the full sequence of topology updates retain the raw positions. Wide posterior construction, prepared terms and applicable distance scans can partition sites across CPU workers without nesting a second team inside a subtree worker.

ChenA4 has 1,547,914 distinct columns out of 1,806,035. ShenA9 has 573,199 out of 609,899. The largest possible direct savings from removing whole-column duplicates in those terms are about 14.3% and 6.0%. Both GTDB alignments and both 77K alignments have no whole-column duplicates. On ChenA4, `ml_len` fell from 450.2 to 103.3 s. ME-SPR fell from 127.5 to 20.0 s. Parallel site work and the CUDA SPR implementation also benefit positions that occur only once.

The existing random-access CAT bank now budgets up to five sixths of free device memory and releases superseded ME buffers during the initial import. Consecutive resident rows can be copied directly. Uniform-rate sweeps tile sites, but a random-access tree that exceeds the bank still uses a mapped host tail. Full two-band residency for all CAT length and NNI operations was not implemented. A complete dense bac120 downward bank alone would require roughly 142 GiB. The 569,337 canonical G4 messages for its 189,781 unique tips, 5,010 sites and 84 doubles per site would require about 1.74 TiB before scratch space. Observed high GPU memory use cannot imply that this whole prefix was cached.

### NJ and minimum evolution

Short CUDA candidate rows can read IDs and publish distances through mapped storage, removing the separate upload and download around that launch. The join decision still depends on that result. This leaves the short-kernel launch and synchronization cost. Mixed CPU groups maintain four independent cursors over packed vectors, including the skipped query positions, and reuse the ordered SIMD dot products. NJ results were mixed.

The CUDA path for wide, unpartitioned balanced SPR sweeps keeps immutable average-profile versions and their rollback history on device. Its eligibility depends on whether there is a block per SM and whether the workspace fits. The GPU computes up to six missing pair terms together. The host folds positions in the original order before selecting a move. The timed intermediate build without this path took 139.73 s for ChenA4 ME-SPR and 108.75 s for ShenA9 ME-SPR. The combined build took 19.99 s and 12.39 s respectively. Partitioned sweeps and other ineligible cases still use the host path.


## Validation and evidence

* The [first grid](grid.tsv) and [second grid](grid_after_qp.tsv) cover WhelA7 Gene 0975, the seeded nt alignment, WhelA7 and rvmt5T. All five extensions and four thread counts (1, 4, 16, 32) agree with each other and Stage 5. The log confirms that AUTO selected CUDA on these workers.
* The 16-thread AVX-512 and CUDA runs agree on both revisions for rvmt77T, rvmt77S, ar53, HugA11, KatzA10, XiD4 and the four 5K alignments. Both LucaProt runs agree with the fresh CUDA controls. The full grid was run on the four specified inputs. The larger datasets have the specific coverage listed in the tables.
* [Initial validation](tests.tsv) and [validation after the QP change](tests_after_qp.tsv) each record 10/10 CUDA release CTests, 3/3 ASan plus UBSan CTests, 3/3 non-native AVX2 CTests and six sanitized or AVX2 CLI checks. All four split-scorer tests passed. Memcheck and synccheck each reported zero errors for four CUDA unit executables and two CLI searches. The CUDA unit tests compare forced narrow slabs with direct evaluation, including reordered walks, tip QP and interior derivatives.
* [Nsight Compute results](kernels.tsv) compare `52c5e46` with `f6d7862` and use the first matching kernel launch on the 95-site gene. The derivative stack fell from 176 to 16 bytes per thread while register count remained 92. Active warps were 6.24% on both versions, and measured load sectors increased. Propagation used 80 registers. Expansion used 48. Uncontrolled clocks, launch size and profiling overhead limit timing interpretation. These probes do not establish throughput or occupancy at 190K tips. The optimization retains explicit per-level launches. The probes predate the 510K memory fix.
* The 315 completed [records](records.jsonl) contain worker IDs and executable digests, actual backend selection, input and Newick digests, scores, reported G4 shape parameters, walk counts and phase timings. The exporter checks successful termination and rehashes the files. [verify.py](verify.py) checks the archived comparisons, exact metrics and tables. Use [REPRODUCE.md](REPRODUCE.md) for commands and input layout.
* `git diff 52c5e46..dev -- src/Options.h main.cpp` is empty and the ordered list of 68 CLI registrations is identical. All builds, inference, profiling and validation took place on the three GPU workers. The local repository receives the verified Git bundle on `dev` only. The local `master` is `52c5e46`. The remote checkout has an older `master` at `5a59c85` with pre-existing differences in help text and handling of the existing `-sprlength` option. All three refs register the same 68 options. No master ref is moved.
