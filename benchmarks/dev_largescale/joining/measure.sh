#!/usr/bin/env bash
# Run at the repository root. Pass a scratch directory and CUDA architecture.
set -euo pipefail
scratch=$1
arch=$2
mkdir -p "$scratch"
bench=benchmarks/dev_largescale/joining
# The Stage 2 source blob is identical in the local and gpu1 histories.
git cat-file blob b7f3cda6d0a63daef96025195540a420729c23ef > "$scratch/stage2.cu"
build() {
    nvcc -std=c++17 -O3 -arch="$arch" --fmad=false -Xcompiler=-ffp-contract=off \
        -Isrc/operations "$bench/batches.cu" "$2" -o "$scratch/$1"
}
build stage2 "$scratch/stage2.cu"
build stage3 src/operations/CudaOperations.cu
nvidia-smi >&2
ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head >&2
printf 'trial\tbuild\tcase\trepetitions\tmean_us\tqueries_sha256\n'
for trial in 1 2 3 4 5 6; do
    order=(stage2 stage3)
    if ((trial % 2 == 0)); then order=(stage3 stage2); fi
    for build in "${order[@]}"; do
        "$scratch/$build" "$scratch/$build.bin" > "$scratch/results"
        digest=$(sha256sum "$scratch/$build.bin")
        awk -v t="$trial" -v b="$build" -v h="${digest%% *}" \
            'BEGIN {OFS="\t"} {print t,b,$0,h}' "$scratch/results"
    done
    cmp "$scratch/stage2.bin" "$scratch/stage3.bin"
done
