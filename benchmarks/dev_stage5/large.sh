#!/usr/bin/env bash
# GPU3 serial measurements, with a separate profiled repeat. All from the dev checkout.
set -eu
h=/dev/shm/sft_s5_build
e=$PWD/benchmarks/dev_stage5
b=$(realpath ../build_dev)/s5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$h
python3 "$e/queue_panel.py" gpu3 formal 9T/C 9S/C 9T/A 8T/CA 8S/AC 5T/CA 5S/AC 10T/C 10S/C
python3 "$e/queue_panel.py" gpu3 cross 0T/D 0S/D 1T/D 1S/D
bash "$e/share_probe.sh" > "$b/split.log" 2>&1
bash "$e/cache_probe.sh" > "$b/cache-trial.log" 2>&1
python3 "$e/queue_panel.py" gpu3 trace 9T/P
python3 "$e/profile.py" trace stage5-gpu3-t3_global_510k_std-T-CUDA-16
bash "$e/replay161.sh" > "$b/replay161.log" 2>&1
bash "$e/references.sh" > "$b/references.log" 2>&1
