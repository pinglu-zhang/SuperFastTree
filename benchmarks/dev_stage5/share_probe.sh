#!/usr/bin/env bash
# One saved ME tree, same CAT estimation and one ML round for all schedulers.
set -eu
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
input=/dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa
export TMPDIR=$h OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
exec 9>"$h/serial.lock"
flock -x 9
for trial in share24 share12 share6 avx share4; do
    exe=$b/$trial/superFastTree
    engine=CUDA
    if [[ $trial == avx ]]; then exe=$h/final/superFastTree; engine=AVX512; fi
    sha256sum "$exe"
    bash "$e/phase.sh" "$exe" "$b/$trial" "$h/trees/$trial.nwk" "$engine" "$input" ml "$h/trees/me.nwk"
    if [[ $engine == CUDA ]]; then grep 'Share probe' "$b/$trial.log"; fi
    cmp "$h/trees/ml.nwk" "$h/trees/$trial.nwk"
    echo "Identical $trial checkpoint"
done
