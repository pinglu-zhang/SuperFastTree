#!/usr/bin/env bash
set -euo pipefail
# Pass an isolated build directory, revision label and source directory.
h=$1
label=$2
src=$3
export TMPDIR=$h
nvcc -O3 -arch=sm_120 --fmad=false -Xcompiler=-ffp-contract=off -std=c++11 -I"$src/operations" \
    benchmarks/dev_stage5/matrix.cu "$src/operations/CudaOperations.cu" -o "$h/$label.matrix"
"$h/$label.matrix" 2>"$h/$label.matrix.tsv" | sha256sum
cat "$h/$label.matrix.tsv"
