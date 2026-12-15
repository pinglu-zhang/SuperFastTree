#!/usr/bin/env bash
# Run from the dev repository on gpu1. The existing log stream captures every round.
set -eu
b=$(realpath ../build_dev)
s=/dev/shm/sft_large_work/stage4
panel=/dev/shm/sft_large_panel
mkdir -p "$s"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
for case in sg_rep_03_SG018 t1_77k_std; do
    prefix="$s/$case"
    date -u
    nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
    CUDA_INJECTION64_PATH="$b/s3/profiler.so" "$b/s3/test/superFastTree" -lg -gamma \
        -double-precision -threads 16 -ext CUDA -log "$prefix.rounds" -out "$prefix.nwk" \
        "$panel/$case/sm_none0_gap90.afa" 2>"$prefix.err"
    sha256sum "$prefix.nwk"
done
