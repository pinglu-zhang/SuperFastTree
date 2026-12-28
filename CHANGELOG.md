# Changelog

SuperFastTree is based on [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/), distributed under GNU GPL v3.0.

## [1.0.0] - 2026-12-28

### Added

- **Single unified CPU + CUDA distribution**: `superfasttree` runs on **CPU SIMD (`AVX512 > AVX2 > SSE3 > NONE`) by default** and enables CUDA 12 GPU acceleration via `-gpu` (or `-gpu-device <id>` / `-ext CUDA`). Statically links `CUDA::cudart_static` with zero dynamic `libcudart.so`/`libcuda.so` dependencies and probes GPU kernel compatibility at runtime (`cudaProbeDevice`), automatically warning and falling back to CPU when no compatible GPU or driver is available (including in CPU-only builds).
- **Cross-platform builds & packages**: Full support for **Linux x86_64** (unified CPU + CUDA 12, `glibc >= 2.17`, `x86-64-v3`, Volta `sm_70` through Blackwell `sm_120`), **macOS Apple Silicon (`osx-arm64`, Apple Clang + OpenMP)**, and **Windows x86_64 (`win-64`, MSVC Release with `/openmp:experimental` and Win32 symlink-safe file checks)** via Conda (`malab` channel), unified single-image Docker (`pingluzhang/superfasttree`), and GitHub Actions CI.
- Discrete Gamma4 NNI, SPR, five-branch refinement, and perturbation search for eligible ML runs.
- CUDA GPU backend covering neighbor joining, top hits, ML likelihoods, quartets, local support, and Gamma4 refinement, with direct device selection via `-gpu-device <id>` (alias `-gpu_device`).
- CLI short aliases `-o` (for `-out`) and `-t` (for `-threads`), `--version`, `-DPORTABLE=ON`, `USE_SSE2`, `USE_SSE4`, and `-DBUILD_TESTING=OFF`.
- Built-in CPU and CUDA CTest suites, end-to-end GPU verification (`tests/check_cuda_e2e.py`), CI CUDA compilation check, and CLI validation checks (see [validation](docs/VALIDATION.md)).
- Bundled minimal aligned example (`examples/demo_aligned.afa`), installation, usage, GPU, model, and troubleshooting guides, manual page (`man/superfasttree.1`), unified `Dockerfile`, and `CITATION.cff`.

### Fixed

- Normalized lowercase RNA `'u'` and `'n'` characters under `-nt` (and ASCII case normalization in `Uniquify`), and clarified unequal-length diagnostics for unaligned inputs.
- `-quiet` suppresses routine stderr output while keeping `-log` output intact when requested.
- Fixed bundled `zlib` `fdopen` macro collision on macOS 15 SDK and honored explicit Conda `OpenMP_CXX_FLAGS` on macOS.

### Compatibility and limitations

Prebuilt Linux x86_64 packages target `glibc >= 2.17` and `x86-64-v3` (AVX2/FMA) with static CUDA 12 covering Volta (`sm_70`) through Blackwell (`sm_120`); prebuilt macOS ARM64 packages target macOS 11+ (`osx-arm64`, CPU); prebuilt Windows packages provide x86_64 CPU executables (Windows GPU users can use Docker Desktop or WSL2 + Conda). See [model settings](docs/GAMMA_AND_MODELS.md) and [installation](docs/INSTALLATION.md).

## Upstream History (VeryFastTree)

- **VeryFastTree 4.0.x (2023–2024)**: Multi-level parallelization (`-threads-level 0..4`), Disk Computing, deterministic parallel mode, FASTQ & libBZ2 compression, NEXUS tree blocks, experimental CUDA support, FastTree-2.1.11 updates.
- **VeryFastTree 3.x (2020–2022)**: AVX2/AVX512 vectorization, parallel NNI/SPR/posterior computation, NEXUS & Zlib support, reduced peak memory.
