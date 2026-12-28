# SuperFastTree

[![CI](https://github.com/pinglu-zhang/SuperFastTree/actions/workflows/ci.yml/badge.svg)](https://github.com/pinglu-zhang/SuperFastTree/actions/workflows/ci.yml)
[![Conda](https://img.shields.io/conda/vn/malab/superfasttree.svg)](https://anaconda.org/malab/superfasttree)
[![Conda Platforms](https://img.shields.io/conda/pn/malab/superfasttree.svg?label=conda%20platforms)](https://anaconda.org/malab/superfasttree)
[![Docker](https://img.shields.io/docker/v/pingluzhang/superfasttree?label=docker&sort=semver)](https://hub.docker.com/r/pingluzhang/superfasttree)
[![Platforms](https://img.shields.io/badge/Platforms-Linux%20%7C%20macOS%20%7C%20Windows-blue.svg)](docs/INSTALLATION.md)
[![glibc](https://img.shields.io/badge/glibc-%3E%3D%202.17-brightgreen.svg)](docs/INSTALLATION.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

SuperFastTree 1.0.0 estimates approximately maximum-likelihood phylogenetic trees
from protein and nucleotide alignments. It is based on [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree)
and [FastTree-2](http://www.microbesonline.org/fasttree/).

`superfasttree` reads aligned FASTA, FASTQ, NEXUS, or interleaved PHYLIP files
(plain, `.gz`, or `.bz2`) from a path or standard input, and writes a Newick tree
to stdout (or `-out` / `-o`) with diagnostics on stderr.

```bash
superfasttree -lg -gamma -double-precision -t 16 -o proteins.nwk proteins.afa
superfasttree -nt -gtr -gamma -double-precision -t 16 -o dna.nwk dna.afa
```

### Key Additions over Upstream VeryFastTree 4.0.5 & FastTree-2

- **Discrete Gamma4 topology and branch-length search**: With `-gamma`, unconstrained ML searches perform Gamma4 NNI, SPR, and five-branch optimization rather than rescaling branch lengths only at the end.
- **CUDA GPU backend**: Optional NVIDIA GPU acceleration (`-DUSE_CUDA=ON`) covering neighbor joining, top hits, ML likelihoods, quartets, local supports, and Gamma4 refinement, with direct device selection via `-gpu-device <id>`.
- **Deterministic multi-threading & CLI ergonomics**: Fixed build, backend, seed, and `-threads-level` settings produce deterministic results across thread counts; supports short aliases `-o` (for `-out`) and `-t` (for `-threads`), plus lowercase RNA (`u`/`n`) normalization under `-nt`.

### Ecosystem

SuperFastTree is part of a three-repository phylogenetics toolkit:

1. **[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE)** — multiple sequence alignment and perturbation ensembles (`supermuscle`).
2. **SuperFastTree** *(this repository)* — CPU/CUDA maximum-likelihood tree inference with Gamma4 refinement (`superfasttree`).
3. **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** — end-to-end 25-replicate perturbation workflow, `supermre` consensus, and depth-stratified diagnostics (`superphylo`).

---

## Quick Start

### 1. Install via Conda or Docker (Recommended — Single Unified Package)

SuperFastTree distributes a **single unified package** (no separate CPU vs. GPU build to choose). It runs on **CPU (AVX2/SSE3) by default**; pass `-gpu` (or `-gpu-device N`) to enable CUDA 12 GPU acceleration, with automatic fallback to CPU if no compatible GPU or driver is available.

Prebuilt Conda packages cover **Linux x86_64** (unified CPU + CUDA 12, `glibc >= 2.17`, `x86-64-v3`, Volta `sm_70` through Blackwell `sm_120` — installs cleanly even on GPU-less HPC login nodes), **macOS Apple Silicon (`osx-arm64`)**, and **Windows x86_64 (`win-64`)**.

```bash
# Conda (single unified package for Linux, macOS Apple Silicon, and Windows)
conda install -c malab -c conda-forge superfasttree
```

```bash
# Docker — Single unified CPU + CUDA 12 image
docker pull pingluzhang/superfasttree:1.0.0

# CPU run (default; works without NVIDIA drivers)
docker run --rm -v "$PWD:/data" pingluzhang/superfasttree:1.0.0 \
  -lg -gamma -double-precision -t 16 -o /data/tree.nwk /data/proteins.afa

# CUDA GPU run (falls back to CPU if no compatible GPU is available)
docker run --rm --gpus all -v "$PWD:/data" pingluzhang/superfasttree:1.0.0 \
  -lg -gamma -double-precision -t 16 -gpu -o /data/tree.nwk /data/proteins.afa

# Singularity / Apptainer (HPC)
singularity exec --nv docker://pingluzhang/superfasttree:1.0.0 \
  superfasttree -lg -gamma -double-precision -t 16 -gpu -o tree.nwk proteins.afa
```

### 2. Run a Minimal Example

A tiny 6-sequence aligned protein FASTA is bundled at [`examples/demo_aligned.afa`](examples/demo_aligned.afa) (< 1 second):

```bash
# If you installed via Conda/Docker without cloning the repo, download the example file first:
curl -fsSLO https://raw.githubusercontent.com/pinglu-zhang/SuperFastTree/master/examples/demo_aligned.afa
# (If running inside a cloned repo, pass examples/demo_aligned.afa directly.)

superfasttree -lg -gamma -double-precision -t 4 -o demo_tree.nwk demo_aligned.afa
# Optional CUDA GPU acceleration (falls back to CPU if no compatible GPU is available):
# superfasttree -lg -gamma -double-precision -t 4 -gpu -o demo_tree.nwk demo_aligned.afa
cat demo_tree.nwk
```

Using Docker instead of Conda:

```bash
docker run --rm -v "$PWD:/data" pingluzhang/superfasttree:1.0.0 \
  -lg -gamma -double-precision -t 4 -o /data/demo_tree.nwk /data/demo_aligned.afa
```

### 3. Build from Source (Linux, macOS, and Windows — CMake)

Requires a C++11 compiler with OpenMP and CMake. All third-party dependencies are bundled in `libs/`.

```bash
git clone https://github.com/pinglu-zhang/SuperFastTree.git
cd SuperFastTree

# Linux: native CPU build for the local host
cmake -B build-cpu && cmake --build build-cpu -j"$(nproc)"

# Linux: portable CPU build (x86-64-v3: AVX2 + FMA)
cmake -B build-portable -DPORTABLE=ON && cmake --build build-portable -j"$(nproc)"

# Linux: CPU + CUDA build for a specific GPU architecture (e.g. A100=80, RTX 4090=89, H100=90)
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80 && cmake --build build-cuda -j"$(nproc)"

# Linux: portable CPU + multi-architecture CUDA fatbin
cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON
cmake --build build-cuda-portable -j"$(nproc)"

# macOS (Apple Silicon ARM64 & Intel, CPU)
brew install libomp
cmake -B build -DPORTABLE=ON -DUSE_CUDA=OFF
cmake --build build -j"$(sysctl -n hw.ncpu)"

# Windows (PowerShell / Visual Studio MSVC, portable AVX2 CPU)
cmake -B build -DPORTABLE=ON -DUSE_CUDA=OFF
cmake --build build --config Release --parallel
# Output: build\Release\superfasttree.exe

# Install one configuration on Linux/macOS
cmake --install build-cpu --prefix "$HOME/.local"
```

Pass `-DBUILD_TESTING=OFF` to build only the `superfasttree` executable without test targets. On Windows, you can also run the Linux CPU/CUDA images directly via **Docker Desktop (`--gpus all`)** or **WSL2 + Conda**. A multi-stage [`Dockerfile`](Dockerfile) is also provided for CPU and CUDA container builds.

### 4. Verify with Built-In Tests

```bash
./build-cpu/superfasttree --version
ctest --test-dir build-cpu --output-on-failure
```

### 5. Common Usage

SuperFastTree accepts standard FastTree-2 and VeryFastTree options. Run `superfasttree --help` for common options or `superfasttree -expert` for the full list.

```bash
# Protein tree (LG + Gamma4 + double precision)
superfasttree -lg -gamma -double-precision -t 16 -o tree.nwk protein_aln.afa

# Nucleotide tree (GTR + Gamma4 + double precision)
superfasttree -nt -gtr -gamma -double-precision -t 16 -o tree.nwk dna_aln.afa

# CUDA GPU acceleration (default device 0, or target a specific device with -gpu-device N)
superfasttree -lg -gamma -double-precision -t 16 -gpu -o tree.nwk protein_aln.afa
superfasttree -lg -gamma -double-precision -t 16 -gpu -gpu-device 0 -o tree.nwk protein_aln.afa

# Select an explicit CPU SIMD backend (default is already CPU AUTO)
superfasttree -lg -gamma -double-precision -t 16 -ext AVX2 -o tree.nwk protein_aln.afa

# Refit ML branch lengths on a fixed binary starting tree
superfasttree -nome -mllen -intree consensus.nwk -lg -gamma -double-precision -t 16 -o consensus_mllen.nwk protein_aln.afa
```

---

## Documentation

- [Installation](docs/INSTALLATION.md) — CPU targets, CUDA architectures, and CMake options.
- [User guide](docs/USER_GUIDE.md) — input formats, fixed-topology refitting, memory options, and logging.
- [Models and Gamma4 search](docs/GAMMA_AND_MODELS.md) — Gamma4 refinement conditions, local support, and determinism.
- [CUDA guide](docs/GPU_GUIDE.md) — backend selection, multi-GPU workflows, and CUDA tests.
- [Validation](docs/VALIDATION.md) — CLI checks, thread-count comparisons, and CPU/CUDA parity tests.
- [Troubleshooting](docs/TROUBLESHOOTING.md) — diagnostics, memory limits, and common errors.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and [CHANGELOG.md](CHANGELOG.md) for release notes.

## License & Citation

SuperFastTree is distributed under the **GNU General Public License v3.0** (`GPL-3.0-only`; see [LICENSE](LICENSE)).

Citation metadata is provided in [CITATION.cff](CITATION.cff) (accessible via GitHub's *Cite this repository* button). When using SuperFastTree, please cite this repository and the upstream publications:

- **FastTree-2**: Morgan N. Price, Paramvir S. Dehal, and Adam P. Arkin. *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments*. PLoS ONE, **5**(3): e9490, 2010. https://doi.org/10.1371/journal.pone.0009490
- **VeryFastTree 4.0**: César Piñeiro and Juan C. Pichel. *Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa*. GigaScience, **13**, 1–12, 2024. https://doi.org/10.1093/gigascience/giae055
- **VeryFastTree**: César Piñeiro, José M. Abuín, and Juan C. Pichel. *VeryFastTree: speeding up the estimation of phylogenies for large alignments through parallelization and vectorization strategies*. Bioinformatics, **36**(17): 4658–4659, 2020. https://doi.org/10.1093/bioinformatics/btaa582
