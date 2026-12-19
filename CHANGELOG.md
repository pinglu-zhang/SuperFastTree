# Changelog

All notable changes to **superFastTree** are documented in this file.

**superFastTree** is a derivative work continuing development of [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/), distributed under the GNU General Public License v3.0 (GPL-3.0).

## [1.0.0] - 2026-12-19

### Added & Improved
- **Discrete Gamma4 Topology & Branch-Length Search (`-gamma`)**:
  - Full unconstrained discrete Gamma4 NNI, rotating/complete SPR, five-branch split refinement, and perturbation search on both CPU (OpenMP/SIMD) and CUDA GPU backends (`src/GammaTree.cpp`, `src/operations/CudaGamma.cu`).
- **Deterministic Multi-Core & CUDA GPU Acceleration**:
  - Thread-count-invariant deterministic search order and floating-point reduction order across CPU workers (`-threads`, `-threads-level 0..4`, `-seed`).
  - Bit-exact, memory-bounded CUDA kernels for neighbor-joining, top-hits, likelihoods, ordered quartets, SH-like supports, and Gamma4 refinement (`src/operations/Cuda*.cu`), validated through 510K-taxon runs and a dedicated CTest CUDA parity suite.
  - On-demand tip derivative computation and G4 slab management to minimize peak VRAM and host RAM on 100K–500K+ taxon alignments.
- **Release Polish, CLI & Packaging**:
  - Added `-version` / `--version` option and updated version string to `1.0.0 (based on VeryFastTree 4.0.5)`.
  - Fixed `-quiet` so normal runs emit zero bytes to `stderr` (while `-quiet -log <file>` writes exclusively to the log file).
  - Added `-DPORTABLE=ON` CMake option (`-march=x86-64-v3` + multi-arch CUDA fatbin) and `USE_SSE2` / `USE_SSE4` aliases alongside legacy `USE_SEE2` / `USE_SEE4`.
  - Added comprehensive `docs/` user documentation, updated manpage (`man/superFastTree.1`), `.gitignore`, `Dockerfile`, `CONTRIBUTING.md`, and GitHub Actions CI.
  - Removed internal development scratch logs from `benchmarks/`.

---

## Upstream History (VeryFastTree)

- **VeryFastTree 4.0.x (2023–2024)**: Multi-level parallelization (`-threads-level 0..4`), Disk Computing, deterministic parallel mode, FASTQ & libBZ2 compression, NEXUS tree blocks, experimental CUDA support, FastTree-2.1.11 updates.
- **VeryFastTree 3.x (2020–2022)**: AVX2/AVX512 vectorization, parallel NNI/SPR/posterior computation, NEXUS & Zlib support, reduced peak memory.
