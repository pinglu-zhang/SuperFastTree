#!/usr/bin/env bash
set -eu
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
date -u
bash "$e/build.sh" final 5 "$b" > "$b/build-balanced.log" 2>&1
date -u
bash "$e/verify.sh" final > "$b/test-final.txt" 2>&1
date -u
nice -n 8 bash "$e/correctness.sh" > "$b/check.log" 2>&1
date -u
nice -n 8 python3 "$e/medium.py" > "$b/medium.log" 2>&1
date -u
bash "$e/host.sh" cpu san > "$b/host-balanced.log" 2>&1
date -u
python3 "$e/archive.py" gpu1 > "$b/verify1.txt"
date -u
