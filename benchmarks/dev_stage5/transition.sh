#!/usr/bin/env bash
# After the first build's trials and the three remaining frozen references.
set -eu
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
python3 "$e/archive.py" gpu3 > "$b/verified-first3.txt"
python3 "$e/retain.py" gpu3 > "$b/saved3.log"
bash "$e/release3.sh" > "$b/release-new3.log" 2>&1
