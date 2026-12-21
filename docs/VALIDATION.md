# Validation

## Compatibility and limitations

| Component | Release baseline | Scope |
| --- | --- | --- |
| `superfasttree` | SuperFastTree 1.0.0, C++11 and OpenMP | Based on VeryFastTree 4.0.5 and FastTree-2. Common CLI options are supported. |
| CPU | Native or `PORTABLE=ON` | Portable Linux builds require x86-64-v3. The AVX512 comparison requires an AVX512 build and host. |
| CUDA | `USE_CUDA=ON` | Select a `CUDA_ARCH` supported by the toolkit and device. |

## Release checks

Run from the source directory with testing enabled. For CUDA, substitute the CUDA build directory and select a visible device.

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build
./build/superfasttree --version
python3 tests/check_release_cli.py ./build/superfasttree
ctest --test-dir build --output-on-failure
```

To check the application-only build, configure a separate directory with `-DBUILD_TESTING=OFF`.
Build the default target and check that `superfasttree --version` works from that directory.
The test programs should be absent.

The [CLI checks](../tests/check_release_cli.py) use a four-sequence fixture to exercise options, NEXUS selection, starting trees and file handling. CPU tests cover profile reductions, deterministic math and Gamma refinement.

With `USE_AVX512=ON` and a Python interpreter, CTest registers [determinism.py](../tests/determinism.py). It compares Newick bytes, split counts and Gamma summaries on seeded alignments using 1, 4, 8, 16 and 32 threads. The script also varies the backend and uses a serial SPR reference where applicable.

CUDA tests cover arithmetic and profile operations (`cuda_parity`), joining, minimum-evolution reductions, likelihoods, quartets and Gamma refinement. CTest marks exit code 77 as skipped. Verify that the intended device tests ran before reporting a comparison.

## Reporting a measurement

Record input dimensions and checksum, compiler and CMake options, CPU and GPU models, thread count, precision, seed, command line, backend log and output checksum. Report wall time, peak host memory and device memory separately. The comparison tests cover their fixtures and build settings only.
