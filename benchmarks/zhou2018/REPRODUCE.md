# Replaying the Zhou and cross-scale measurements

These scripts are benchmark drivers for the isolated gpu3 layout. The production tree and installed SuperFastTree executables are outside the experiment. All binaries, predictions, IQ-TREE prefixes, checkpoint files and compiler outputs belong to scratch. Use a fresh workspace for an independent replay. Completed prefixes are reused only when the recorded command matches. Run with Python assertions enabled.

## Build and inputs

The baseline is `5a59c85`. The candidate is `b1f83d8`, built before the blind evaluation. Both use Release, GCC 11.4, native host instructions, OpenMP, CUDA architecture 120 and the repository's contraction settings (`-ffp-contract=off` and `--fmad=false`). These are the build commands for each revision in the isolated clone, with distinct build directories. Run them on the respective clean revision. The two executables are named `base` and `final` in scratch.

```sh
export LD_LIBRARY_PATH=/opt/conda/lib OMP_WAIT_POLICY=PASSIVE
export TMPDIR=/dev/shm/sft_zhou_run
mkdir -p "$TMPDIR" /dev/shm/sft_zhou_ref_l2
# Set name=base at 5a59c85, then name=final at b1f83d8.
b=/dev/shm/sft_zhou_$name
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120
cmake --build "$b" -j 10
cp "$b/superFastTree" "$TMPDIR/$name"
```

For the candidate, run `ctest --test-dir "$b" --output-on-failure`. Build the independent panel scorer from the repository root.

```sh
g++ -O3 -std=c++17 -pthread benchmarks/dev_largescale/score/fast_score_unified.cpp -o "$TMPDIR/score"
```

The separate CPU sanitizer build used `-DUSE_NATIVE=OFF -DUSE_AVX512=OFF -DUSE_CUDA=OFF`, C++ flags `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie`, Release flags `-O1 -g1 -DNDEBUG` and executable linker flags `-fsanitize=address,undefined -no-pie`. ASan leak detection and halt-on-error and UBSan halt-on-error were enabled. In addition to CTest, run the first WhelA7 gene and `nt.fa` from `parity.py` with `-ext NONE -threads 4 -double-precision -gamma` and respectively `-lg` or `-nt -gtr`.

The benchmark expects a private copy of VeryFastTree 4.0.5 named `vft` in scratch. That build reports AVX2 at 16 threads. The IQ-TREE 3.1.4 and fast_tree_eval paths, the AA manifest, and the two family lists are in [run.py](run.py) and [viral.py](viral.py). The 5K and 77.5K input panels are read from `/dev/shm/sft_5k_panel` and `/dev/shm/sft_large_panel`.

## Empirical runs

Use the directory containing these Python files. Arguments to `run.py` are family group, manifest layer, binary name, backend, threads, concurrent cases, fixed-tree scoring indicator, and optional individual case IDs. They control the experiment harness. All three predictors use `-lg -gamma -double-precision -threads 16 -out TREE ALIGNMENT` with `-ext` only for SuperFastTree. The extra development variants in the tables were separate exploratory builds, described in the report. They are never used on the blind partition.

```sh
python run.py dev 2 ref default 4 4 0
python run.py dev 2 vft default 16 1 1
python run.py dev 2 base AVX512 16 1 1
python run.py dev 2 final AVX512 16 1 1
python run.py dev 1 vft default 16 1 0
python run.py dev 1 base AVX512 16 1 0
python run.py dev 1 final AVX512 16 1 0
python run.py dev 1 final CUDA 16 1 0
python score1.py dev base_AVX512_16 vft_default_16 final_AVX512_16
```

The CPU and GPU supermatrix predictions are separate runs. Each successful GPU tree can reuse the CPU's independent score only if their full SHA-256 values match. Score the original CUDA baseline one case at a time with `python run.py dev 1 base CUDA 16 1 0 CASE_ID`. On a failed launch the old binary can repeatedly print nonfinite likelihoods. Stop that child if it does so. Preserve the failure separately. The `control_CUDA_16` rows are a diagnostic build of the baseline with only the transfer grid correction. In `src/operations/CudaLikelihood.cu` take just the two hunks in `copyProfiles` and `CudaLikelihood::transfer` from `b1f83d8`. This maps the flat profile block index onto y and z. Run that build as `control` only for failed cases.

After completing development and fixing the candidate, record the freeze once. For a new independent study, keep the second group closed until this point.

```sh
(sha256sum "$TMPDIR/final" && git rev-parse HEAD HEAD:src && date -Iseconds) > "$TMPDIR/freeze"
python run.py blind 2 ref default 4 2 0
```

Repeat the three gene predictions, the supermatrix predictions and `score1.py` above with `blind` in place of `dev`, including the separate CUDA baseline procedure. The archived experiment overlapped independent jobs subject to host memory and GPU availability. The commands above give the dependencies in sequential order.

Reference searches use `iqtree3 -s ALIGNMENT -m LG+G4 -nt 4 -seed 1 -pre PREFIX` once per gene. Fixed-tree scoring uses `-te TREE` with one worker for genes and four for concatenations. IQ-TREE could not infer the alphabet of StruA5 and MisoA2. Those inputs were scored with `-st AA` after the format error. The replay driver declares the AA manifest type on all new supermatrix scores. The prediction's original Newick is left unchanged. Read the line beginning `Log-likelihood of the tree` in the IQ-TREE report. [metrics.py](metrics.py) compares leaf sets, extracts unrooted nontrivial splits and matches Supplementary Table S2 within family using the longest gene name followed by a period or end of name. This also handles the multi-part suffix on ShenA9 genes.

## Determinism and simulated panels

After the empirical jobs finish, reserve the machine for paired timings. Start with empty timing prefixes. The first timed predictions for RVMT 5K TrueMSA at 16 threads on AVX512 and CUDA also supply two cells of the parity matrix. Run the grid after the paired measurements to avoid pre-populating those prefixes.

```sh
export OMP_NUM_THREADS=16
python pairs.py measure
python viral.py score base final
python parity.py final
python report.py dev blind
python pairs.py summary
```

[parity.py](parity.py) builds a deterministic nucleotide test with 36 rows and 214 sites, including 27 repeated columns. Each comparison uses all bytes of the emitted tree, including supports and branch lengths. [pairs.py](pairs.py) alternates run order and checks the exact hash of every repetition. The panel timings exclude scoring. The first run is included in the median. [viral.py](viral.py) checks the matched split count from the repository scorer against the sum of `true_match` in the branch table from `fast_tree_eval`. The scorer bins splits by the size of their smaller side. The two cut points are 50 and 250 at 5K, or 100 and 1,000 at 77.5K. For RVMT it averages the best F1 for each represented phylum. The LucaProt panel uses its own group and backbone metadata.

Tables go to `/dev/shm/sft_zhou_run/report`. They include actual command wall times, the hashes of output trees, the canonical gene reference hashes, raw likelihoods and all denominators. A missing score is `NA`. The report script can also read partial results during a run.
