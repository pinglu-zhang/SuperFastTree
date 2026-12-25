# Changelog

SuperFastTree is based on [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](http://www.microbesonline.org/fasttree/), distributed under GNU GPL v3.0.

## Unreleased

- Fixed lowercase RNA `'u'` and `'n'` normalization under `-nt` (and ASCII case normalization for `Uniquify`), clarified the unequal-length error message for unaligned inputs, and added `CITATION.cff`.
- Added `-gpu-device <id>` (alias `-gpu_device`) to select a specific CUDA device directly from the command line, plus short aliases `-o` (for `-out`) and `-t` (for `-threads`).
- Scoped compiler options to the program and its tests. `-DBUILD_TESTING=OFF` omits test programs and CTest registration.
- Updated help, version information, error prefixes and warnings about input alphabets and short branches.

## [1.0.0] - 2026-12-19

### Added

- Discrete Gamma4 NNI, SPR, five-branch refinement and perturbation search for eligible ML runs.
- CUDA operations for joining, likelihoods, quartets, local support and Gamma refinement. Gamma4 uses slab allocation and computes derivatives on demand.
- Thread-count comparisons and CUDA tests. See [validation](docs/VALIDATION.md).
- `--version`, `-DPORTABLE=ON`, `USE_SSE2` and `USE_SSE4`. The older `USE_SEE2` and `USE_SEE4` names remain available.
- Installation, usage, GPU and troubleshooting guides, a manual page, container build files and CI checks.

### Fixed

- `-quiet` suppresses routine stderr output. With `-log`, enabled log messages go to the file.

### Compatibility and limitations

The portable Linux build requires x86-64-v3. See [model settings](docs/GAMMA_AND_MODELS.md) for Gamma4 eligibility and [installation](docs/INSTALLATION.md) for compiler requirements.

## Upstream History (VeryFastTree)

- **VeryFastTree 4.0.x (2023–2024)**: Multi-level parallelization (`-threads-level 0..4`), Disk Computing, deterministic parallel mode, FASTQ & libBZ2 compression, NEXUS tree blocks, experimental CUDA support, FastTree-2.1.11 updates.
- **VeryFastTree 3.x (2020–2022)**: AVX2/AVX512 vectorization, parallel NNI/SPR/posterior computation, NEXUS & Zlib support, reduced peak memory.
