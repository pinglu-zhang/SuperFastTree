#!/usr/bin/env bash
# Use gpu1 for the four dense grids and remaining archived inputs.
set -eu
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
python3 "$e/queue_panel.py" gpu1 single grid-one > "$b/single.log" 2>&1 &
one=$!
python3 "$e/queue_panel.py" gpu1 multi grid-many > "$b/multi.log" 2>&1 &
many=$!
python3 "$e/queue_panel.py" gpu1 grid grid-gpu > "$b/grid.log" 2>&1
python3 "$e/queue_panel.py" gpu1 regression 2T/C 2S/C 3T/C 3S/C 6T/C 6S/C 4T/CA 4S/AC 7T/C 7S/C > "$b/regression.log" 2>&1
wait "$one"
wait "$many"
echo 'All checks finished'
