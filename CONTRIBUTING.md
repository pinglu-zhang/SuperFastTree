# Contributing to superFastTree

Thank you for your interest in contributing to **superFastTree**!

## Reporting Issues

Please open an issue at <https://github.com/pinglu-zhang/SuperFastTree/issues> and include:

1. Output of `superFastTree --version`
2. Exact command line used (and `-log` file if applicable)
3. OS, CPU model, compiler (`g++ --version`), CMake configuration flags, and GPU/CUDA version (`nvidia-smi`, `nvcc --version`) if using CUDA
4. Minimal reproducible alignment (if possible)

## Development & Verification Guidelines

- **Determinism & Parity**: Changes to search, likelihood, or vector/CUDA kernels must preserve deterministic results across thread counts and bit-exact CPU/CUDA parity.
- **Before Opening a Pull Request**:
  1. Configure and build cleanly with CMake (`cmake -B build -DPORTABLE=ON && cmake --build build -j"$(nproc)"`).
  2. Run the full CTest suite (`ctest --test-dir build --output-on-failure`).
  3. On CUDA machines, also verify `-DUSE_CUDA=ON` with all CUDA unit & parity tests (`cuda_gamma`, `cuda_likelihood`, `cuda_minimum`, `cuda_joining`, `cuda_quartets`, `cuda_parity`).

## License

By contributing to superFastTree, you agree that your contributions will be licensed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).
