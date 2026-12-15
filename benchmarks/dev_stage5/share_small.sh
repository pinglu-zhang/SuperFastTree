#!/usr/bin/env bash
# Small shared-host sanity check at 8 threads, with opposite order for each alignment.
set -eu
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
export TMPDIR=$b TREES=/dev/shm/sft_large_work/stage5 PANEL=/dev/shm/sft_large_panel
mkdir -p "$b/trial/logs"
cd "$b/trial"
for m in T S; do
    order=(final share4)
    if [[ $m == S ]]; then order=(share4 final); fi
    suffix=sg_rep_04_SG006-$m-CUDA-8
    for variant in "${order[@]}"; do
        date -u
        python3 "$e/measure.py" "$b/$variant/superFastTree" "$variant" gpu1 sg_rep_04_SG006 "$m" CUDA 8
        cmp "$TREES/$variant-gpu1-$suffix.nwk" "$TREES/medium/stage5-gpu1-$suffix.nwk"
        grep -E '^Share probe|^SFT timing ml_' "logs/$variant-gpu1-$suffix.log" |head -7
    done
done
date -u
