# Contributing to SuperFastTree

## Reporting Issues

Please open an issue at <https://github.com/pinglu-zhang/SuperFastTree/issues> and include:

1. Output of `superfasttree --version`
2. Exact command line used (and `-log` file if applicable)
3. OS, CPU model, compiler (`g++ --version`), CMake configuration flags, and GPU/CUDA version (`nvidia-smi`, `nvcc --version`) if using CUDA
4. Minimal reproducible alignment (if possible)

## Development and tests

Configure with `BUILD_TESTING=ON` (the default). Run CTest and the release CLI checks described in [validation](docs/VALIDATION.md). For search or numerical changes, compare Newick output and likelihood summaries with the same input, build options, seed and backend. Include the CUDA tests for GPU changes and identify any tests skipped by the host.

## License

By contributing to SuperFastTree, you agree that your contributions will be licensed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).
