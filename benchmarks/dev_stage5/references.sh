#!/usr/bin/env bash
# The Stage 4 archive has no standard S or stress 510K tree.
set -eu
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
python3 "$e/queue_panel.py" gpu3 references 9S/R 10T/R 10S/R
