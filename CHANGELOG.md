# Changelog

SuperFastTree is based on [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/), distributed under GNU GPL v3.0.

## [1.0.0] - 2026-12-26

### Added

- Discrete Gamma4 NNI, SPR, five-branch refinement, and perturbation search for eligible ML runs.
- CUDA GPU backend covering neighbor joining, top hits, ML likelihoods, quartets, local support, and Gamma4 refinement, with direct device selection via `-gpu-device <id>` (alias `-gpu_device`).
- CLI short aliases `-o` (for `-out`) and `-t` (for `-threads`), `--version`, `-DPORTABLE=ON`, `USE_SSE2`, `USE_SSE4`, and `-DBUILD_TESTING=OFF`.
- Built-in CPU and CUDA CTest suites and CLI validation checks (see [validation](docs/VALIDATION.md)).
- Installation, usage, GPU, model, and troubleshooting guides, manual page (`man/superfasttree.1`), Dockerfile, `CITATION.cff`, Conda (`malab` channel), and Docker Hub (`pingluzhang/superfasttree`) distributions.

### Fixed

- Normalized lowercase RNA `'u'` and `'n'` characters under `-nt` (and ASCII case normalization in `Uniquify`), and clarified unequal-length diagnostics for unaligned inputs.
- `-quiet` suppresses routine stderr output while keeping `-log` output intact when requested.

### Compatibility and limitations

Prebuilt Linux x86_64 binaries target `glibc >= 2.17` and `x86-64-v3` (AVX2/FMA), with CUDA builds supporting Volta (`sm_70`) through Blackwell (`sm_120`). See [model settings](docs/GAMMA_AND_MODELS.md) and [installation](docs/INSTALLATION.md).

## Upstream History (VeryFastTree)

- **VeryFastTree 4.0.x (2023–2024)**: Multi-level parallelization (`-threads-level 0..4`), Disk Computing, deterministic parallel mode, FASTQ & libBZ2 compression, NEXUS tree blocks, experimental CUDA support, FastTree-2.1.11 updates.
- **VeryFastTree 3.x (2020–2022)**: AVX2/AVX512 vectorization, parallel NNI/SPR/posterior computation, NEXUS & Zlib support, reduced peak memory.
