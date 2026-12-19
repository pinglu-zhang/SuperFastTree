# Gamma4 Search, Substitution Models & Determinism

This guide explains the statistical models, discrete Gamma4 topology search, deterministic parallelism guarantees, and support values in **superFastTree**.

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

In **superFastTree**, passing **`-gamma`** on unconstrained ML trees enables **full discrete Gamma4 topology and branch-length refinement** (`src/GammaTree.cpp` / `src/operations/CudaGamma.cu`) after the initial CAT search:
1. Compresses alignment columns into unique site patterns (`G4 patterns U/L`).
2. Optimizes the discrete Gamma4 shape parameter (`alpha`) and branch lengths.
3. Performs Gamma4 NNI passes, adaptive-radius SPR sweeps (complete search on smaller trees, rotating cut-partition search on ultra-large trees), five-branch split refinement, and controlled perturbation escapes.
4. Computes SH-like local support values directly under Gamma4 and reports the final rescaled Gamma likelihood on the CAT rate grid.

> **Recommendation**: For publication-grade phylogenies, always combine `-lg -gamma -double-precision` (protein) or `-nt -gtr -gamma -double-precision` (nucleotide).

---

## 3. Deterministic Parallel Execution

Unlike OpenMP builds of FastTree-2 (where thread scheduling races alter search order and produce different trees across runs), **superFastTree is deterministic across thread counts**:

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

- **`-fastexp 0`** *(default)*: Exact `libm` double-precision `exp()`. Recommended for `-double-precision` and bit-exact CPU/GPU parity.
- **`-fastexp 1`**: Single-precision `libm` `expf()` (avoid with `-double-precision`).
- **`-fastexp 2` / `3`**: Fast polynomial approximations (double / single precision) for extra CPU speed when exact `libm` parity is not required.

---

## 5. Local Support Values & Deep Mega-Tree Caution

By default, `superFastTree` computes **SH-like local support values** (`1,000` site-likelihood resamples per split, ranging from `0` to `1`; adjust with `-boot N` or disable with `-nosupport`).

> **Important methodological note for large trees (`> 10,000` sequences)**: SH-like local support tests only local NNI rearrangements on a *fixed* alignment and can be strongly overconfident on deep backbone splits (minor clade size `≥ 5%` of leaves). For rigorous deep-branch confidence assessment and consensus reconstruction across 25 alignment perturbations, pair `superFastTree` with **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** (`SuperMUSCLE` + `superFastTree` + `SuperMRE` + depth-stratified `EBC` diagnostics).
