# superFastTree

**superFastTree** is a deterministic, SIMD- and CUDA-accelerated maximum-likelihood phylogenetic tree inference engine tailored for large and ultra-large alignments (**100K–500K+ sequences**), derived from [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/) under the GNU GPL v3.0 license.

It preserves drop-in command-line compatibility with FastTree-2 and VeryFastTree while introducing **discrete Gamma4 topology & branch-length refinement (`-gamma`)**, **deterministic multi-core parallelism**, and a **bit-exact, memory-bounded NVIDIA CUDA backend**.

---

## Key Features

- **Discrete Gamma4 Topology & Branch-Length Search (`-gamma`)**: Goes beyond CAT-only topology search with full Gamma4 NNI, adaptive SPR sweeps (complete and rotating cut-partition search), five-branch split refinement, perturbation escapes, and Gamma4 SH-like local supports on both CPU and CUDA.
- **Deterministic Multi-Core Execution**: Produces reproducible search order and floating-point reductions across `-threads` counts for fixed build, precision, `-seed`, and `-threads-level`.
- **Bit-Exact NVIDIA CUDA Acceleration (`-ext CUDA` / `-ext AUTO`)**: Accelerates neighbor joining, top-hits, ML likelihoods, ordered quartets, SH-like supports, and Gamma4 refinement with on-demand tip derivatives and G4 slab management, verified through 510K-taxon runs and a built-in CTest CUDA parity suite.
- **Ultra-Large-Scale Memory & Format Support**: Reads FASTA, FASTQ, NEXUS, and interleaved PHYLIP (plain, `.gz`, `.bz2`), with optional `-fastest` heuristics and `-disk-computing` profile spilling.
- **Drop-In CLI Compatibility**: Same arguments as FastTree-2 / VeryFastTree (`-lg`, `-wag`, `-gtr`, `-gamma`, `-double-precision`, `-intree`, `-nome -mllen`, `-constraints`, `-quiet`, `-log`, plus `--version`).

---

## Quick Start

### 1. Build from Source (CMake)

All core dependencies are bundled in `libs/`:

```bash
# Native CPU build (fastest for current machine)
cmake -B build && cmake --build build -j"$(nproc)"

# Portable CPU build (HPC clusters / distribution: -march=x86-64-v3)
cmake -B build -DPORTABLE=ON && cmake --build build -j"$(nproc)"

# Unified CPU + CUDA GPU build (set CUDA_ARCH to your GPU SM, e.g. 80=A100, 89=L40S, 90=H100, 120=Blackwell)
cmake -B build_gpu -DUSE_CUDA=ON -DCUDA_ARCH=80 && cmake --build build_gpu -j"$(nproc)"

# Optional: install binary and manpage
sudo cmake --install build --prefix /usr/local
```

A multi-stage [`Dockerfile`](Dockerfile) is also provided for CPU and CUDA container builds.

### 2. Verify with Built-In Tests

```bash
./build/superFastTree --version
ctest --test-dir build --output-on-failure
```

### 3. Run Tree Inference

```bash
# High-accuracy protein tree (LG + Gamma4 + double precision)
./build/superFastTree -lg -gamma -double-precision -threads 16 -out tree.nwk protein_aln.afa

# High-accuracy nucleotide tree (GTR + Gamma4 + double precision)
./build/superFastTree -nt -gtr -gamma -double-precision -threads 16 -out tree.nwk dna_aln.afa

# Explicit CUDA GPU execution (auto-selected by default when built with USE_CUDA=ON)
CUDA_VISIBLE_DEVICES=0 ./build_gpu/superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out tree.nwk protein_aln.afa

# Optimize ML branch lengths on a fixed topology (e.g., SuperMRE consensus)
./build/superFastTree -nome -mllen -intree consensus.nwk -lg -gamma -double-precision -threads 16 -out consensus_mllen.nwk protein_aln.afa
```

Run `./build/superFastTree -h` for common options or `./build/superFastTree -expert` for the complete flag reference.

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

- **[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE)**: Million-scale sparse-graph perturbation alignment engine (CPU + bit-exact CUDA).
- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)**: End-to-end perturbation-ensemble phylogenetics (`SuperMUSCLE` + `superFastTree` + `SuperMRE` + depth-stratified `EBC` diagnostics & iTOL export).

---

## License & Citation

`superFastTree` is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md)), derived from VeryFastTree 4.0.5 and FastTree-2.

If you use **superFastTree**, please also cite the foundational works it builds upon:

- **FastTree-2**: Morgan N. Price, Paramvir S. Dehal, and Adam P. Arkin. *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments*. PLoS ONE, **5**(3): e9490, 2010. https://doi.org/10.1371/journal.pone.0009490
- **VeryFastTree 4.0**: César Piñeiro and Juan C. Pichel. *Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa*. GigaScience, **13**, 1–12, 2024. https://doi.org/10.1093/gigascience/giae055
- **VeryFastTree**: César Piñeiro, José M. Abuín, and Juan C. Pichel. *VeryFastTree: speeding up the estimation of phylogenies for large alignments through parallelization and vectorization strategies*. Bioinformatics, **36**(17): 4658–4659, 2020. https://doi.org/10.1093/bioinformatics/btaa582
