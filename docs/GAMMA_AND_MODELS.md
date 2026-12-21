# Gamma4 Search, Substitution Models & Determinism

Model selection and search settings affect both topology and branch lengths.

---

## 1. Substitution Models

### Protein Alignments (Default)
- `-lg` uses the Le & Gascuel (2008) empirical protein matrix.
- **`-wag`**: Whelan & Goldman (2001) empirical protein matrix.
- **Default (no flag)**: Jones–Taylor–Thornton (1992) (`JTT`) matrix.
- **`-trans <file>`**: Custom tab-delimited `20 × 21` amino acid transition matrix (columns `ARNDCQEGHILKMFPSTWYV*`, where `*` is the stationary distribution; use with `-double-precision`).

### Nucleotide Alignments (`-nt`)
- `-nt -gtr` selects the Generalized Time-Reversible model. Optionally fix rates and frequencies with `-gtrrates ac ag at cg ct gt` and `-gtrfreq A C G T`.
- **`-nt` (no `-gtr`)**: Jukes–Cantor model.

---

## 2. CAT20 vs. Discrete Gamma4 Search (`-gamma`)

In SuperFastTree, `-gamma` can affect topology, branch lengths and the reported likelihood.
The examples in the [user guide](USER_GUIDE.md) use double precision and Gamma rate heterogeneity.

With ML enabled (`MLnniToDo > 0` or `-mllen`), `useGammaSearch()` tests `gammaLogLk && nRateCats > 1 && !nCons && nSeqs > 3`. This requires `-gamma`, more than one rate category, no active constraint columns and at least four unique sequences. The fixed-topology path skips the initial CAT topology search and Gamma topology moves. During ML processing, final gamma scaling is separately gated by `-gamma` and multiple rate categories.

For an eligible topology search, the implementation in `src/GammaTree.cpp` performs the following steps.
1. Compresses alignment columns into unique site patterns (`G4 patterns U/L`).
2. Optimizes the discrete Gamma4 shape parameter (`alpha`) and branch lengths.
3. Performs Gamma4 NNI passes, adaptive-radius SPR sweeps (complete search on smaller trees, rotating cut-partition search on larger trees), five-branch split refinement and perturbation search.
4. Computes SH-like local support values directly under Gamma4 and reports the final rescaled Gamma likelihood on the CAT rate grid.

`-nome` disables ME NNIs and SPRs. Support uses ML when ML is active, otherwise minimum evolution. Use `-nosupport` to omit it.

---

## 3. Deterministic Parallel Execution

For a fixed build and search configuration, thread-count comparisons use the same traversal order. Hold the input, model, backend, precision, `-seed` and `-threads-level` fixed. See the [AVX512 comparison](VALIDATION.md) for test conditions.

- **`-threads-level <0..4>`** (default `4`):
  - `0`: Parallelizes neighbor joining (`TopHits`, `NJ`).
  - `1`: Adds profile updates and split tests.
  - `2`: Adds partitioned NNI.
  - `3`: Adds ML branch-length optimization and tree likelihoods.
  - `4` *(default)*: Adds parallel pairwise distance evaluation in balanced SPR quartets.
  - Hold `-threads-level` fixed when comparing different `-threads` counts, since each level defines a specific deterministic traversal order.
- `-threads-mode <0|1>` is accepted for VeryFastTree CLI compatibility.
- **`-seed <n>`** (default `314159`): Sets the Knuth RNG stream for SH-like bootstrap resamples.

---

## 4. Fast Exponential Approximation (`-fastexp`)

- `-fastexp 0` (default) uses deterministic exponential kernels for eligible double-precision computations, including the 20-state paths in `src/NeighbourJoining.tcc` and `src/operations/DeterministicExp20.h`.
- **`-fastexp 1`**: Single-precision `libm` `expf()` (avoid with `-double-precision`).
- `-fastexp 2` and `3` use polynomial approximations in double and single precision, respectively. Changing the mode can affect numerical results.

---

## 5. Local branch support

The default ML run computes SH-like local support from 1,000 site-likelihood resamples per split. Values range from 0 to 1. Adjust the count with `-boot N` or disable support with `-nosupport`.

Local support compares nearby rearrangements on one alignment. To measure sensitivity to alignment changes, compare splits across replicate trees with [SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo).
