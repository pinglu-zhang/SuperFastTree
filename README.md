# superFastTree

superFastTree infers maximum-likelihood trees from aligned sequences. It derives from [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/) under GNU GPL v3.0.

It supports discrete Gamma4 refinement, OpenMP and optional NVIDIA CUDA acceleration.

---

## Key Features

- **Discrete Gamma4 Topology & Branch-Length Search (`-gamma`)**: Goes beyond CAT-only topology search with full Gamma4 NNI, adaptive SPR sweeps (complete and rotating cut-partition search), five-branch split refinement, perturbation escapes, and Gamma4 SH-like local supports on both CPU and CUDA.
- Compare thread counts under fixed build and model settings with `tests/determinism.py`.
- CUDA tests cover joining, likelihoods and Gamma refinement. See [GPU tests](docs/GPU_GUIDE.md).
- **Ultra-Large-Scale Memory & Format Support**: Reads FASTA, FASTQ, NEXUS, and interleaved PHYLIP (plain, `.gz`, `.bz2`), with optional `-fastest` heuristics and `-disk-computing` profile spilling.
- **Drop-In CLI Compatibility**: Same arguments as FastTree-2 / VeryFastTree (`-lg`, `-wag`, `-gtr`, `-gamma`, `-double-precision`, `-intree`, `-nome -mllen`, `-constraints`, `-quiet`, `-log`, plus `--version`).

---

## Quick Start

### 1. Build from Source (CMake)

Use a C++11 compiler with OpenMP and CMake. Dependencies are bundled in `libs/`.

```bash
# Native CPU build (fastest for current machine)
cmake -B build-cpu && cmake --build build-cpu -j"$(nproc)"

# Portable CPU build (HPC clusters / distribution: -march=x86-64-v3)
cmake -B build-portable -DPORTABLE=ON && cmake --build build-portable -j"$(nproc)"

# Unified CPU + CUDA GPU build (set CUDA_ARCH to your GPU SM, e.g. 80=A100, 89=L40S, 90=H100, 120=Blackwell)
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80 && cmake --build build-cuda -j"$(nproc)"

cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON
cmake --build build-cuda-portable -j"$(nproc)"

# Install one configuration. This example selects the native CPU build.
cmake --install build-cpu --prefix "$HOME/.local"
```

A multi-stage [`Dockerfile`](Dockerfile) is also provided for CPU and CUDA container builds.

### 2. Verify with Built-In Tests

```bash
./build-cpu/superFastTree --version
ctest --test-dir build-cpu --output-on-failure
```

### 3. Run Tree Inference

```bash
# High-accuracy protein tree (LG + Gamma4 + double precision)
./build-cpu/superFastTree -lg -gamma -double-precision -threads 16 -out tree.nwk protein_aln.afa

# High-accuracy nucleotide tree (GTR + Gamma4 + double precision)
./build-cpu/superFastTree -nt -gtr -gamma -double-precision -threads 16 -out tree.nwk dna_aln.afa

# Explicit CUDA GPU execution (auto-selected by default when built with USE_CUDA=ON)
CUDA_VISIBLE_DEVICES=0 ./build-cuda/superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out tree.nwk protein_aln.afa

# Optimize ML branch lengths on a fixed topology (e.g., SuperMRE consensus)
./build-cpu/superFastTree -nome -mllen -intree consensus.nwk -lg -gamma -double-precision -threads 16 -out consensus_mllen.nwk protein_aln.afa
```

Run `./build-cpu/superFastTree -h` for common options or `./build-cpu/superFastTree -expert` for the complete flag reference.

---

## Documentation

Detailed guides are available in [`docs/`](docs/README.md):

- [**Installation & Build Guide**](docs/INSTALLATION.md) — CMake options (`PORTABLE`, `USE_CUDA`, `CUDA_ARCH`, SIMD flags), installation, Docker, and CTest verification
- [**User Guide**](docs/USER_GUIDE.md) — Protein/nucleotide workflows, fixed-topology branch-length refitting, ultra-large tree memory options, quiet/log control, and CLI option reference
- [**Gamma4 Search, Models & Determinism**](docs/GAMMA_AND_MODELS.md) — Substitution models, discrete Gamma4 search, deterministic `-threads` / `-threads-level`, `-fastexp`, and SH-like support notes
- [**CUDA GPU Guide**](docs/GPU_GUIDE.md) — `-ext AUTO` vs `-ext CUDA`, multi-arch builds, multi-GPU ensemble scheduling, and CUDA parity CTest suite
- [**Troubleshooting & FAQ**](docs/TROUBLESHOOTING.md) — HPC portability, `vm.max_map_count`, quoted sequence names, and common warnings
- [**Helper Tools**](tools/README.md) — Tree RF comparison (`treecmp.py`), memory/CPU profiler (`prof`), and log summarizers

---

## Ecosystem

- **[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE)**: Million-scale sparse-graph perturbation alignment engine (CPU and optional CUDA).
- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)**: End-to-end perturbation-ensemble phylogenetics (`SuperMUSCLE` + `superFastTree` + `SuperMRE` + depth-stratified `EBC` diagnostics & iTOL export).

---

## License & Citation

`superFastTree` is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md)), derived from VeryFastTree 4.0.5 and FastTree-2.

If you use **superFastTree**, please also cite the foundational works it builds upon:

- **FastTree-2**: Morgan N. Price, Paramvir S. Dehal, and Adam P. Arkin. *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments*. PLoS ONE, **5**(3): e9490, 2010. https://doi.org/10.1371/journal.pone.0009490
- **VeryFastTree 4.0**: César Piñeiro and Juan C. Pichel. *Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa*. GigaScience, **13**, 1–12, 2024. https://doi.org/10.1093/gigascience/giae055
- **VeryFastTree**: César Piñeiro, José M. Abuín, and Juan C. Pichel. *VeryFastTree: speeding up the estimation of phylogenies for large alignments through parallelization and vectorization strategies*. Bioinformatics, **36**(17): 4658–4659, 2020. https://doi.org/10.1093/bioinformatics/btaa582
