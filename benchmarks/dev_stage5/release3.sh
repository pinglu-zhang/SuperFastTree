#!/usr/bin/env bash
# From the shared dev checkout on gpu3. The entire timed sequence is serial.
set -eu
h=/dev/shm/sft_s5_build
e=$PWD/benchmarks/dev_stage5
b=$(realpath ../build_dev)/s5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$h
date -u
bash "$e/build.sh" final 14 "$h" > "$b/build-balanced3.log" 2>&1
ctest --test-dir "$h/final" --output-on-failure > "$b/test3.log" 2>&1
date -u
bash "$e/checkpoint.sh" > "$b/checkpoint.log" 2>&1
cmp "$h/trees/base161.nwk" "$h/trees/nj.nwk"
cmp "$h/trees/old-me.nwk" "$h/trees/me.nwk"
cmp "$h/trees/old-ml.nwk" "$h/trees/ml.nwk"
date -u
python3 "$e/queue_panel.py" gpu3 formal 9T/CA 9S/C 8T/CA 8S/AC 5T/CA 5S/AC 10T/C 10S/C 4T/CA 4S/AC
python3 "$e/queue_panel.py" gpu3 trace 9T/P
python3 "$e/profile.py" trace stage5-gpu3-t3_global_510k_std-T-CUDA-16
date -u
