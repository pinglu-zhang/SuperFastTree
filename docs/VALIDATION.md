# Validation

## Compatibility and limitations

| Component | Release baseline | Scope |
| --- | --- | --- |
| `superfasttree` | SuperFastTree 1.0.0, C++11 and OpenMP | Based on VeryFastTree 4.0.5 and FastTree-2. Prebuilt packages cover Linux x86-64 (unified CPU + static CUDA 12, `glibc >= 2.17`), macOS ARM64 (CPU), and Windows x86-64 (MSVC CPU). |
| CPU | Default execution (`-ext AUTO` selects `AVX512 > AVX2 > SSE3 > NONE`) | Portable Linux builds require `x86-64-v3`. The AVX512 comparison requires an AVX512 build and host. |
| CUDA | `USE_CUDA=ON`, enabled via `-gpu` / `-gpu-device` / `-ext CUDA` | Statically links `CUDA::cudart_static`, probes kernel compatibility at runtime, and automatically falls back to CPU if no compatible GPU or driver is available. |

## Release checks

Run from the source directory with testing enabled. For CUDA, substitute the CUDA build directory and select a visible device.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j"$(nproc)"
./build/superfasttree --version
python3 tests/check_release_cli.py ./build/superfasttree
ctest --test-dir build --output-on-failure
```

On an NVIDIA GPU host with CUDA enabled (`-DUSE_CUDA=ON`), run both the 6 CUDA CTests and the end-to-end `-gpu` + CPU-fallback check:

```bash
cmake -S . -B build-cuda -DPORTABLE=ON -DUSE_CUDA=ON -DBUILD_TESTING=ON
cmake --build build-cuda -j"$(nproc)"
ctest --test-dir build-cuda --output-on-failure
python3 tests/check_release_cli.py ./build-cuda/superfasttree
python3 tests/check_cuda_e2e.py ./build-cuda/superfasttree --require-gpu
```

GitHub Actions CI also runs a `cuda-compile` job that compiles both `superfasttree` and all 6 CUDA CTest binaries against CUDA 12.8 static runtime, verifies zero dynamic `libcudart`/`libcuda` linkage, and runs `ctest` + `check_release_cli.py` (testing `-gpu` fallback on a GPU-less host).

To check the application-only build, configure a separate directory with `-DBUILD_TESTING=OFF`.
Build the default target and check that `superfasttree --version` works from that directory.
The test programs should be absent.

The [CLI checks](../tests/check_release_cli.py) use a four-sequence fixture to exercise options, `-gpu` fallback, NEXUS selection, starting trees and file handling. CPU tests cover profile reductions, deterministic math and Gamma refinement.

With `USE_AVX512=ON` and a Python interpreter, CTest registers [determinism.py](../tests/determinism.py). It compares Newick bytes, split counts and Gamma summaries on seeded alignments using 1, 4, 8, 16 and 32 threads. The script also varies the backend and uses a serial SPR reference where applicable.

CUDA tests cover arithmetic and profile operations (`cuda_parity`), joining, minimum-evolution reductions, likelihoods, quartets and Gamma refinement, plus [check_cuda_e2e.py](../tests/check_cuda_e2e.py) for end-to-end `-lg`/`-nt -gtr` GPU execution and fallback. CTest marks exit code 77 as skipped. Verify that the intended device tests ran before reporting a comparison.

## Reporting a measurement

Record input dimensions and checksum, compiler and CMake options, CPU and GPU models, thread count, precision, seed, command line, backend log and output checksum. Report wall time, peak host memory and device memory separately. The comparison tests cover their fixtures and build settings only.
