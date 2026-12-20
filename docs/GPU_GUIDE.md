# CUDA GPU Acceleration Guide

The optional NVIDIA backend covers neighbor joining, top hits, ML likelihoods, quartets, local supports and Gamma4 refinement (`src/operations/Cuda*.cu`).

---

## 1. Building with CUDA Support

```bash
# Single local GPU architecture (A100=80, RTX 4090/L40S=89, H100=90, RTX PRO 6000/Blackwell=120)
cmake -B build-cuda -DUSE_CUDA=ON -DCUDA_ARCH=80
cmake --build build-cuda -j"$(nproc)"

# Portable CPU (-march=x86-64-v3) + multi-architecture CUDA fatbin
cmake -B build-cuda-portable -DPORTABLE=ON -DUSE_CUDA=ON -DCUDA_ARCH="75;80;86;89;90"
cmake --build build-cuda-portable -j"$(nproc)"
```

> **Note**: CUDA builds compile with `--fmad=false -Xcompiler=-ffp-contract=off` to enforce IEEE-754 floating-point contraction consistency between CPU and GPU kernels.

---

## 2. Backend Selection (`-ext`)

| Flag | Behavior |
| :--- | :--- |
| `-ext AUTO` *(default)* | Selects **`CUDA`** automatically if compiled with `-DUSE_CUDA=ON` **and** a CUDA device is detected at runtime; otherwise selects the widest compiled CPU SIMD (`AVX512` → `AVX2` → `SSE3` → `NONE`). |
| `-ext CUDA` | Explicitly requires CUDA; throws an error if no compatible GPU is available. |
| `-ext AVX512` / `AVX2` / `SSE3` / `NONE` | Forces the specified CPU backend even on a GPU-equipped node. |

The log starts with `Command:`. Check the following version and backend line for the selected extension.

```text
Command: superFastTree -ext CUDA -double-precision -threads 16 input.afa
superFastTree Version 1.0.0 (based on VeryFastTree 4.0.5) (OpenMP, AVX2, CUDA) Double precision with CUDA using threads(16) level 4 deterministic
```

---

## 3. Selecting GPUs & Running Multi-GPU Ensembles

Use `CUDA_VISIBLE_DEVICES` to bind each `superFastTree` process to a specific GPU.

```bash
# Run on GPU 1 with 16 host OpenMP threads
CUDA_VISIBLE_DEVICES=1 ./build-cuda/superFastTree \
  -lg -gamma -double-precision -threads 16 -ext CUDA \
  -out tree.nwk alignment.afa
```

### Parallel Multi-GPU Perturbation Ensemble

To schedule one tree per GPU, run `superphylo run --msa trimmed_dir/ -o phylo_out --gpus 0,1,2 -t 16` or use the loop below.

```bash
# Example: schedule 3 trees concurrently across GPUs 0, 1, 2
CUDA_VISIBLE_DEVICES=0 superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out t0.nwk rep0.afa &
CUDA_VISIBLE_DEVICES=1 superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out t1.nwk rep1.afa &
CUDA_VISIBLE_DEVICES=2 superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out t2.nwk rep2.afa &
wait
```

---

## 4. Memory & Thread Tuning on GPU

- **Host threads**: Use `-threads 16` (or `8`–`32`) alongside `-ext CUDA` so CPU-side tree traversal, pattern compression, and memory staging stay saturated without over-subscribing host memory.
- For large alignments, measure host and device memory on a representative input. `-disk-computing` can reduce host memory use.

---

## 5. Running the Built-In CUDA Verification Suite

Every `-DUSE_CUDA=ON` build compiles 6 dedicated CUDA unit and CPU/GPU bit-parity test targets (`tests/cuda_*.cu` / `.cpp`):

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-cuda --output-on-failure
```

This verifies:
- `cuda_parity` — bit-exact arithmetic parity against host SIMD
- `cuda_joining` — neighbor-joining operations on GPU
- `cuda_minimum` — minimum-evolution reductions on GPU
- `cuda_likelihood` — ML site likelihood & derivative kernels
- `cuda_quartets` — ordered quartet distance & SH-like support kernels
- `cuda_gamma` & `gamma_tree` — discrete Gamma4 topology & branch-length search kernels
