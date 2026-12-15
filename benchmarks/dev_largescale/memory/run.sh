#!/usr/bin/env bash
# Run from the repository root. Keep build products and preflight in scratch.
set -euo pipefail
scratch=$1
arch=$2
shift 2
mkdir -p "$scratch"
probe=benchmarks/dev_largescale/memory/probe.cu
src=(src/operations/{CudaOperations,CudaLikelihood,CudaSupport}.cu)
{
    git rev-parse HEAD
    sha256sum "$probe" "${src[@]}"
    nvcc --version
    nvidia-smi
    ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head
} >&2
nvcc -std=c++17 -O3 -arch="$arch" --fmad=false -Xcompiler=-ffp-contract=off \
    -Xlinker=--wrap=cudaMalloc,--wrap=cudaFree,--wrap=cudaHostAlloc,--wrap=cudaFreeHost \
    -Isrc/operations "$probe" "${src[@]}" -o "$scratch/allocation_probe"
{
    sha256sum "$scratch/allocation_probe"
    nvidia-smi
    ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head
} >&2
"$scratch/allocation_probe" "$@"
