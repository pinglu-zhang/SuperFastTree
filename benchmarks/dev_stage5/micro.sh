#!/usr/bin/env bash
# Run on gpu3 only, with all executables built before timing.
set -euo pipefail
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)/s5
for i in 1 2; do
    for x in "$@"; do
        echo "Run $i $x"
        "$b/$x.matrix" 2>"$h/$x.matrix.tsv" | sha256sum
        cat "$h/$x.matrix.tsv"
    done
done
