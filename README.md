# SuperFastTree

[![CI](https://github.com/pinglu-zhang/SuperFastTree/actions/workflows/ci.yml/badge.svg)](https://github.com/pinglu-zhang/SuperFastTree/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

SuperFastTree estimates approximately maximum-likelihood phylogenetic trees
from protein and nucleotide alignments. It is based on [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree)
and [FastTree-2](http://www.microbesonline.org/fasttree/).

`superfasttree` reads FASTA, FASTQ, NEXUS or interleaved PHYLIP from a file
or standard input. By default it writes a Newick tree to stdout and diagnostics
to stderr. Use `-nt` for nucleotides, `-threads` for CPU parallelism and
`-gamma` for discrete Gamma4 refinement on eligible ML searches. CUDA is optional.

```bash
superfasttree -lg -gamma proteins.afa > proteins.nwk
superfasttree -nt -gtr -threads 8 -out dna.nwk dna.afa
```

The program accepts common FastTree-2 and VeryFastTree options. See
`superfasttree --help` for common options and `superfasttree -expert` for the full list.

## Quick Start

### 1. Build from Source (CMake)

Use a C++11 compiler with OpenMP and CMake. Dependencies are bundled in `libs/`.

```bash
# Build for the local CPU
cmake -B build-cpu && cmake --build build-cpu -j"$(nproc)"

# Build for systems supporting x86-64-v3
cmake -B build-portable -DPORTABLE=ON && cmake --build build-portable -j"$(nproc)"

# CPU and CUDA build for compute capability 8.0
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80 && cmake --build build-cuda -j"$(nproc)"

cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON
cmake --build build-cuda-portable -j"$(nproc)"

# Install one configuration. This example selects the native CPU build.
cmake --install build-cpu --prefix "$HOME/.local"
```

A multi-stage [`Dockerfile`](Dockerfile) is also provided for CPU and CUDA container builds.

### 2. Verify with Built-In Tests

```bash
./build-cpu/superfasttree --version
ctest --test-dir build-cpu --output-on-failure
```

### 3. Run Tree Inference

```bash
# Protein tree (LG + Gamma4 + double precision)
./build-cpu/superfasttree -lg -gamma -double-precision -threads 16 -out tree.nwk protein_aln.afa

# Nucleotide tree (GTR + Gamma4 + double precision)
./build-cpu/superfasttree -nt -gtr -gamma -double-precision -threads 16 -out tree.nwk dna_aln.afa

# Request CUDA on GPU device 0
./build-cuda/superfasttree -lg -gamma -double-precision -threads 16 -gpu-device 0 -out tree.nwk protein_aln.afa

# Refit branch lengths on a binary starting tree
./build-cpu/superfasttree -nome -mllen -intree consensus.nwk -lg -gamma -double-precision -threads 16 -out consensus_mllen.nwk protein_aln.afa
```

## Documentation

- [Installation](docs/INSTALLATION.md) covers CPU targets, CUDA architectures and CMake options.
- [User guide](docs/USER_GUIDE.md) covers input formats, fixed-topology refitting, memory and logging.
- [Models and Gamma4 search](docs/GAMMA_AND_MODELS.md) describes the conditions for refinement and local support.
- [CUDA guide](docs/GPU_GUIDE.md) explains backend selection.
- [Validation](docs/VALIDATION.md) describes the CLI, thread-count and CPU/CUDA comparisons.
- [Troubleshooting](docs/TROUBLESHOOTING.md) and [helper tools](tools/README.md) cover warnings and run analysis.

[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE) can generate replicate
alignments. [SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo) can schedule inference
for each replicate, build a consensus and report split frequencies.

## License & Citation

`SuperFastTree` is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md)), derived from VeryFastTree 4.0.5 and FastTree-2.

Please cite the upstream publications when using SuperFastTree.

- **FastTree-2**: Morgan N. Price, Paramvir S. Dehal, and Adam P. Arkin. *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments*. PLoS ONE, **5**(3): e9490, 2010. https://doi.org/10.1371/journal.pone.0009490
- **VeryFastTree 4.0**: César Piñeiro and Juan C. Pichel. *Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa*. GigaScience, **13**, 1–12, 2024. https://doi.org/10.1093/gigascience/giae055
- **VeryFastTree**: César Piñeiro, José M. Abuín, and Juan C. Pichel. *VeryFastTree: speeding up the estimation of phylogenies for large alignments through parallelization and vectorization strategies*. Bioinformatics, **36**(17): 4658–4659, 2020. https://doi.org/10.1093/bioinformatics/btaa582
