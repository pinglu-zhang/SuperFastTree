#!/usr/bin/env bash
set -eu
b=$(realpath ../build_dev)
e=$PWD/benchmarks/dev_stage5
h=/dev/shm/sft_s5_build
export PANEL=/dev/shm/sft_large_panel TREES=$h/trees TMPDIR=$h
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$b/s5/base/logs" "$TREES"
cp "$b/s4/final/superFastTree" "$h/stage4"
cd "$b/s5/base"
date -u
key=stage4-gpu3-t3_global_510k_std-T-CUDA-16
SFT_PERF="$b/s4/tools/perf" CUDA_INJECTION64_PATH="$b/s3/profiler.so" \
 python3 "$e/measure.py" "$h/stage4" stage4 gpu3 t3_global_510k_std T CUDA 16
"$b/s3/fast_score_unified" "$TREES/$key.nwk" "$PANEL/t3_global_510k_std" lucaprot > "$key.score"
date -u
