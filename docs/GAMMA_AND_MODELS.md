# Gamma4 Search, Substitution Models & Determinism

Model selection and search settings affect both topology and branch lengths.

---

## 1. Substitution Models

### Protein Alignments (Default)
- **`-lg`** *(recommended)*: Le & Gascuel (2008) empirical protein matrix.
- **`-wag`**: Whelan & Goldman (2001) empirical protein matrix.
- **Default (no flag)**: Jones–Taylor–Thornton (1992) (`JTT`) matrix.
- **`-trans <file>`**: Custom tab-delimited `20 × 21` amino acid transition matrix (columns `ARNDCQEGHILKMFPSTWYV*`, where `*` is the stationary distribution; use with `-double-precision`).

### Nucleotide Alignments (`-nt`)
- **`-nt -gtr`** *(recommended)*: Generalized Time-Reversible model. Optionally fix rates/frequencies with `-gtrrates ac ag at cg ct gt` and `-gtrfreq A C G T`.
- **`-nt` (no `-gtr`)**: Jukes–Cantor model.

---

## 2. CAT20 vs. Discrete Gamma4 Search (`-gamma`)

In stock FastTree-2 / VeryFastTree, `-gamma` only rescales branch lengths and reports a final Gamma20 log-likelihood on a CAT-optimized topology.

With ML enabled (`MLnniToDo > 0` or `-mllen`), `useGammaSearch()` tests `gammaLogLk && nRateCats > 1 && !nCons && nSeqs > 3`. This requires `-gamma`, more than one rate category, no active constraint columns and at least four unique sequences. The fixed-topology path skips the initial CAT topology search and Gamma topology moves. During ML processing, final gamma scaling is separately gated by `-gamma` and multiple rate categories.

For an eligible topology search, the implementation in `src/GammaTree.cpp` performs the following steps.
1. Compresses alignment columns into unique site patterns (`G4 patterns U/L`).
2. Optimizes the discrete Gamma4 shape parameter (`alpha`) and branch lengths.
3. Performs Gamma4 NNI passes, adaptive-radius SPR sweeps (complete search on smaller trees, rotating cut-partition search on ultra-large trees), five-branch split refinement, and controlled perturbation escapes.
4. Computes SH-like local support values directly under Gamma4 and reports the final rescaled Gamma likelihood on the CAT rate grid.

`-nome` disables ME NNIs and SPRs. Support uses ML when ML is active, otherwise minimum evolution. Use `-nosupport` to omit it.

---

## 3. Deterministic Parallel Execution

On an AVX512 host, build with `-DUSE_AVX512=ON` and run `python3 tests/determinism.py build-avx512/superFastTree 1 2 4`. The script compares Newick bytes and Gamma summaries on seeded fixtures. Run `ctest --test-dir build-avx512 --output-on-failure` for the configured tests, including `tests/deterministic_math.cpp`. The portable CPU configuration does not register the AVX512 determinism test. Save the version, flags, thread counts, hashes and test output with each comparison.

- For a fixed input, build, precision (`-double-precision`), `-seed`, and `-threads-level`, running with `-threads 1`, `4`, `8`, `16`, or `32` uses a **common search order and floating-point reduction order**.
- **`-threads-level <0..4>`** (default `4`):
  - `0`: Parallelizes neighbor joining (`TopHits`, `NJ`).
  - `1`: Adds profile updates and split tests.
  - `2`: Adds partitioned NNI.
  - `3`: Adds ML branch-length optimization and tree likelihoods.
  - `4` *(default)*: Adds parallel pairwise distance evaluation in balanced SPR quartets.
  - Hold `-threads-level` fixed when comparing different `-threads` counts, since each level defines a specific deterministic traversal order.
- **`-threads-mode <0|1>`**: Retained for VeryFastTree CLI compatibility; both values execute deterministically.
- **`-seed <n>`** (default `314159`): Sets the Knuth RNG stream for SH-like bootstrap resamples.

---

## 4. Fast Exponential Approximation (`-fastexp`)

- `-fastexp 0` (default) uses deterministic exponential kernels for eligible double-precision computations, including the 20-state paths in `src/NeighbourJoining.tcc` and `src/operations/DeterministicExp20.h`.
- **`-fastexp 1`**: Single-precision `libm` `expf()` (avoid with `-double-precision`).
- **`-fastexp 2` / `3`**: Fast polynomial approximations (double / single precision) for extra CPU speed when exact `libm` parity is not required.

---

## 5. Local Support Values & Deep Mega-Tree Caution

By default, `superFastTree` computes **SH-like local support values** (`1,000` site-likelihood resamples per split, ranging from `0` to `1`; adjust with `-boot N` or disable with `-nosupport`).

Local support compares nearby rearrangements on one alignment. To measure sensitivity to alignment changes, compare splits across replicate trees with [SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo).
