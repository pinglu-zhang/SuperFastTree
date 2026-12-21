# Installation & Build Guide

All third-party libraries (`CLI11`, `bxzstr`, `zlib`, `bzip2`, `robin-map`, `xxhash`, Boost headers) are bundled inside `libs/`. No external package managers are required for a standard build.

---

## 1. System Requirements

| Component | Requirement |
| :--- | :--- |
| **OS** | Linux (recommended), macOS, or Windows (MSVC) |
| **CMake** | `3.5+` (`3.18+` recommended for CUDA builds) |
| **C++ Compiler** | C++11 with OpenMP. Linux CPU CI targets GCC 9 and the runner compiler. Use GCC 11+ for `-march=x86-64-v3`. |
| **CUDA Toolkit** *(optional)* | CUDA Toolkit `11.8+` / `12.x` (`nvcc` + `libcudart`) for `-DUSE_CUDA=ON` |

---

## 2. Building from Source with CMake

Clone the repository:

```bash
git clone https://github.com/pinglu-zhang/SuperFastTree.git
cd SuperFastTree
```

Use a separate build directory for each configuration. CTest is enabled by default.
Add `-DBUILD_TESTING=OFF` at configure time to build `superfasttree` and its dependencies without test executables.

### Option A: Native CPU build

The default build uses `-march=native` on Linux and macOS.

```bash
cmake -B build-cpu
cmake --build build-cpu -j"$(nproc)"
```

### Option B: Portable CPU Build (HPC Clusters / Distribution)

On Linux, `-DPORTABLE=ON` disables `-march=native` and selects `-march=x86-64-v3`.
All target CPUs must support x86-64-v3.

```bash
cmake -B build-portable -DPORTABLE=ON
cmake --build build-portable -j"$(nproc)"
```

### Option C: Unified CPU + CUDA GPU Build

```bash
# Single target GPU architecture (e.g. A100=80, RTX 4090/L40S=89, H100=90, RTX PRO 6000/Blackwell=120)
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80
cmake --build build-cuda -j"$(nproc)"

# Portable CPU (-march=x86-64-v3) + multi-arch CUDA fatbin (75;80;86;89;90 by default)
cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON
cmake --build build-cuda-portable -j"$(nproc)"

# Custom multi-arch list including Blackwell (CUDA 12.8+)
cmake -B build-cuda-custom -DPORTABLE=ON -DUSE_CUDA=ON -DCUDA_ARCH="75;80;86;89;90;120"
cmake --build build-cuda-custom -j"$(nproc)"
```

### Option D: Explicit SIMD Flags (Without `-march=native`)

```bash
cmake -B build-avx512 -DUSE_NATIVE=OFF -DUSE_AVX512=ON   # AVX-512
cmake -B build-avx2 -DUSE_NATIVE=OFF -DUSE_AVX2=ON     # AVX2
cmake -B build-sse4 -DUSE_NATIVE=OFF -DUSE_SSE4=ON     # SSE4.1
```

### All CMake Configuration Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `BUILD_TESTING` | `ON` | Build test programs and register CTest tests |
| `PORTABLE` | `OFF` | Linux x86-64-v3 (`-march=x86-64-v3`) + multi-arch CUDA (`75;80;86;89;90` unless `CUDA_ARCH` is set); forces `USE_NATIVE=OFF` |
| `USE_NATIVE` | `ON` | Enable `-march=native` on Linux/macOS |
| `USE_CUDA` | `OFF` | Compile NVIDIA CUDA GPU backend (`-ext CUDA` / `-ext AUTO`) |
| `CUDA_ARCH` | `""` (`80` or multi-arch if `PORTABLE`) | Target CUDA compute capability or semicolon-separated list (e.g., `120` or `"80;89;90"`) |
| `USE_AVX512` / `USE_AVX2` / `USE_AVX` | `OFF` | Explicit x86 SIMD instruction set flags (when `USE_NATIVE=OFF`) |
| `USE_SSE4` / `USE_SSE2` | `OFF` / `ON` | Explicit SSE4.1 / SSE2 flags (legacy aliases `USE_SEE4` / `USE_SEE2` still accepted) |
| `USE_SHARED` | `OFF` | Link system shared `zlib`/`bzip2` instead of bundled static libraries |

---

## 3. Installing to `PATH`

```bash
# Choose the one directory matching the build above.
cmake --install build-cpu --prefix "$HOME/.local"
# cmake --install build-portable --prefix "$HOME/.local"
# cmake --install build-cuda --prefix "$HOME/.local"
# cmake --install build-cuda-portable --prefix "$HOME/.local"
# cmake --install build-cuda-custom --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
```

---

## 4. Docker Build

```bash
# Pure-CPU portable image
docker build -t superfasttree:latest .
docker run --rm -v "$PWD:/data" superfasttree:latest \
  -lg -gamma -double-precision -threads 16 -out /data/tree.nwk /data/aln.afa

# Unified CPU + CUDA image
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04 \
  --build-arg RUNTIME_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu22.04 \
  --build-arg CMAKE_ARGS="-DPORTABLE=ON -DUSE_CUDA=ON" \
  -t superfasttree:cuda .

docker run --rm --gpus all -v "$PWD:/data" superfasttree:cuda \
  -lg -gamma -double-precision -threads 16 -ext CUDA -out /data/tree.nwk /data/aln.afa
```

---

## 5. Verifying Your Build (CTest Suite)

For builds with testing enabled, run the checks below. See [validation](VALIDATION.md) for the fixtures and hardware requirements.

```bash
# Check version and compiled backends
./build-cpu/superfasttree --version

# Run all compiled CTest targets (CPU: profile_reductions, deterministic_math, gamma_tree;
# CUDA adds: cuda_gamma, cuda_likelihood, cuda_minimum, cuda_joining, cuda_quartets, cuda_parity)
ctest --test-dir build-cpu --output-on-failure
```

## Install all three repositories

Start in an empty directory on Linux x86-64 with Git, GNU Make, GNU patch, CMake, GCC 11+ with OpenMP and Python 3.9+ with venv. SuperPhylo uses C++17 with [floating-point `std::from_chars`](https://gcc.gnu.org/gcc-11/changes.html). The tree engine itself uses C++11. These independent clones build CPU executables for the current host.

```bash
PREFIX="$HOME/.local"
git clone https://github.com/pinglu-zhang/SuperMUSCLE.git muscle
git clone https://github.com/pinglu-zhang/SuperFastTree.git SuperFastTree
git clone https://github.com/pinglu-zhang/SuperPhylo.git SuperPhylo

make -C muscle -j"$(nproc)" CPU_ONLY=1
make -C muscle install PREFIX="$PREFIX"
cmake -S SuperFastTree -B SuperFastTree/build-cpu -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF
cmake --build SuperFastTree/build-cpu --parallel "$(nproc)"
cmake --install SuperFastTree/build-cpu --prefix "$PREFIX"
make -C SuperPhylo -j"$(nproc)"
make -C SuperPhylo install PREFIX="$PREFIX"

python3 -m venv "$PREFIX/share/superphylo/venv"
"$PREFIX/share/superphylo/venv/bin/python" -m pip install ./SuperPhylo
export PATH="$PREFIX/share/superphylo/venv/bin:$PREFIX/bin:$PATH"
supermuscle --version
superfasttree --version
supermre --version
superphylo-diag --version
superphylo --version
superphylo check --strict
```

Keep both PATH entries in future shells. `check --strict` verifies the required executable identities. Inspect `ready_gpu` separately for CUDA. To test the three source trees together on an x86-64-v3 host, run `bash SuperPhylo/tests/verify_release.sh cpu` from the parent directory.
