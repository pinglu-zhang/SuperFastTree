#!/usr/bin/env bash
set -eu
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
input=/dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa
export TMPDIR=$h OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
exec 9>"$h/serial.lock"
flock -x 9
for trial in cacheall cachetwo; do
    exe=$b/$trial/superFastTree
    sha256sum "$exe"
    bash "$e/phase.sh" "$exe" "$b/$trial" "$h/trees/$trial.nwk" CUDA "$input" ml "$h/trees/me.nwk"
    grep 'Cache probe' "$b/$trial.log" | sort -u
    cmp "$h/trees/ml.nwk" "$h/trees/$trial.nwk"
    echo "Identical $trial checkpoint"
done
