# Installation & Build Guide

SuperFastTree distributes prebuilt packages via Conda (**Linux x86_64**, **macOS Apple Silicon `osx-arm64`**, and **Windows x86_64**) and Docker (Linux CPU & CUDA), and can also be compiled from source with CMake (all third-party dependencies — `CLI11`, `bxzstr`, `zlib`, `bzip2`, `robin-map`, `xxhash`, Boost headers — are bundled in `libs/`).

---

## 1. Prebuilt Packages (Conda & Docker — Single Unified Install)

Both Conda and Docker distribute a **single unified binary** (no separate CPU vs. GPU install). Execution uses **CPU by default**; pass `-gpu` (or `-gpu-device N`) to enable CUDA 12 acceleration, with automatic fallback to CPU if no compatible GPU is present.

Prebuilt Conda packages cover **Linux x86_64** (unified CPU + CUDA 12, `glibc >= 2.17`, `x86-64-v3`, Volta `sm_70` through Blackwell `sm_120`), **macOS Apple Silicon (`osx-arm64`)**, and **Windows x86_64 (`win-64`)**.

### Conda

```bash
conda install -c malab -c conda-forge superfasttree
```

### Docker & Singularity / Apptainer

```bash
# Single unified CPU + CUDA 12 image
docker pull pingluzhang/superfasttree:1.0.0

# CPU run (default)
docker run --rm -v "$PWD:/data" pingluzhang/superfasttree:1.0.0 \
  -lg -gamma -double-precision -t 16 -o /data/tree.nwk /data/proteins.afa

# CUDA GPU run (falls back to CPU if no compatible GPU is available)
docker run --rm --gpus all -v "$PWD:/data" pingluzhang/superfasttree:1.0.0 \
  -lg -gamma -double-precision -t 16 -gpu -o /data/tree.nwk /data/proteins.afa

# Singularity / Apptainer (HPC clusters)
singularity exec --nv docker://pingluzhang/superfasttree:1.0.0 \
  superfasttree -lg -gamma -double-precision -t 16 -gpu -o tree.nwk proteins.afa
```

---

## 2. Building from Source with CMake

### System Requirements

| Component | Requirement |
| :--- | :--- |
| **OS** | Linux x86_64 (CPU & CUDA), macOS Apple Silicon / Intel (CPU), or Windows x86_64 (MSVC CPU / optional CUDA, or WSL2 / Docker Desktop) |
| **CMake** | `3.5+` (`3.18+` recommended for CUDA builds) |
| **C++ Compiler** | C++11 with OpenMP (Linux: GCC 9+ / GCC 11+ for `-march=x86-64-v3`; macOS: Apple Clang + Homebrew `libomp`; Windows: Visual Studio 2022 MSVC) |
| **CUDA Toolkit** *(optional)* | CUDA Toolkit `11.8+` / `12.x` (`nvcc` + `libcudart`) for `-DUSE_CUDA=ON` |

```bash
git clone https://github.com/pinglu-zhang/SuperFastTree.git
cd SuperFastTree
```

Use a separate build directory per configuration. Pass `-DBUILD_TESTING=OFF` to omit test executables.

```bash
# Native CPU build (-march=native)
cmake -B build-cpu && cmake --build build-cpu -j"$(nproc)"

# Portable CPU build (-march=x86-64-v3)
cmake -B build-portable -DPORTABLE=ON && cmake --build build-portable -j"$(nproc)"

# CPU + CUDA build for a single GPU architecture (e.g. V100=70, A100=80, L40/4090=89, H100=90, Blackwell=120)
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80 && cmake --build build-cuda -j"$(nproc)"

# Portable CPU + multi-architecture CUDA fatbin
cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON -DCUDA_ARCH="70;75;80;86;89;90;100;120"
cmake --build build-cuda-portable -j"$(nproc)"
```

### macOS (Apple Silicon & Intel — CPU)

CMake automatically detects Homebrew `libomp` and skips x86-only flags on ARM64:

```bash
brew install libomp
cmake -B build -DPORTABLE=ON -DUSE_CUDA=OFF
cmake --build build -j"$(sysctl -n hw.ncpu)"
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$HOME/.local"
```

### Windows (Visual Studio MSVC — CPU & Optional CUDA)

In PowerShell or a Developer Command Prompt (Visual Studio 2022 + CMake):

```powershell
# Portable AVX2 CPU build
cmake -B build -DPORTABLE=ON -DUSE_CUDA=OFF
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
.\build\Release\superfasttree.exe --version
```

Add `build\Release` (or copy `superfasttree.exe`) to your Windows `PATH`. Windows GPU users can also pass `-DUSE_CUDA=ON` with CUDA Toolkit installed, or run the prebuilt Linux CUDA container via **Docker Desktop (`--gpus all`)** or **WSL2 + Conda**.

### All CMake Configuration Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `BUILD_TESTING` | `ON` | Build test programs and register CTest tests |
| `PORTABLE` | `OFF` | Linux x86-64-v3 (`-march=x86-64-v3`) + multi-arch CUDA (`75;80;86;89;90` unless `CUDA_ARCH` is set); forces `USE_NATIVE=OFF` |
| `USE_NATIVE` | `ON` | Enable `-march=native` on Linux/macOS |
| `USE_CUDA` | `OFF` | Compile NVIDIA CUDA GPU backend (`-ext CUDA` / `-ext AUTO`) |
| `CUDA_ARCH` | `""` (`80` or multi-arch if `PORTABLE`) | Target CUDA compute capability or semicolon-separated list (e.g., `120` or `"70;75;80;86;89;90;100;120"`) |
| `USE_AVX512` / `USE_AVX2` / `USE_AVX` | `OFF` | Explicit x86 SIMD flags (when `USE_NATIVE=OFF`) |
| `USE_SSE4` / `USE_SSE2` | `OFF` / `ON` | Explicit SSE4.1 / SSE2 flags (legacy aliases `USE_SEE4` / `USE_SEE2` still accepted) |
| `USE_SHARED` | `OFF` | Link system shared `zlib`/`bzip2` instead of bundled static libraries |

### Installing to `PATH`

```bash
cmake --install build-cpu --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
```

---

## 3. Building the Docker Image Locally

```bash
# Pure-CPU portable image
docker build -t superfasttree:1.0.0 .

# CPU + CUDA 12.8 image
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04 \
  --build-arg RUNTIME_IMAGE=nvidia/cuda:12.8.1-base-ubuntu22.04 \
  --build-arg CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DPORTABLE=ON -DUSE_CUDA=ON -DBUILD_TESTING=OFF" \
  -t superfasttree:1.0.0-cuda .
```

---

## 4. Verifying Your Build (CTest Suite)

```bash
./build-cpu/superfasttree --version
ctest --test-dir build-cpu --output-on-failure
```

See [validation](VALIDATION.md) for CLI and CUDA test details. For installing the full three-tool phylogenetics suite (`SuperMUSCLE` + `SuperFastTree` + `SuperPhylo`), see the [SuperPhylo Installation Guide](https://github.com/pinglu-zhang/SuperPhylo/blob/main/docs/INSTALLATION.md).
