#!/usr/bin/env bash
# Validate that a checkpoint result carries over to the full search on a second input.
set -eu
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 TMPDIR=$h
export PANEL=/dev/shm/sft_large_panel TREES=$h/trees
key=t1_77k_std-S-CUDA-16
mkdir -p "$b/trial/logs"
cd "$b/trial"
date -u
python3 "$e/measure.py" "$b/share4/superFastTree" trial gpu3 t1_77k_std S CUDA 16
cmp "$TREES/trial-gpu3-$key.nwk" "$TREES/formal/stage5-gpu3-$key.nwk"
echo 'Confirmed 77K SuperMUSCLE file equality'
grep -E 'Share probe|SFT timing' "logs/trial-gpu3-$key.log"
date -u
