#!/usr/bin/env bash
# Run from the dev checkout on gpu1, alongside the dedicated server.
set -eu
e=$PWD/benchmarks/dev_stage5
b=$(realpath ../build_dev)/s5
for config in "$@"; do
    date -u
    bash "$e/build.sh" "$config" 6 "$b" > "$b/$config.log" 2>&1
    bash "$e/verify.sh" "$config" > "$b/test-$config.txt" 2>&1
    tail -6 "$b/test-$config.txt"
done
date -u
