#!/usr/bin/env bash
# Same input, thread count and CPU-only search window. No full ML work.
set -eu
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)
e=$PWD/benchmarks/dev_stage5
input=/dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa
export TMPDIR=$h OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
for variant in stage4 final; do
    exe=$h/stage4
    if [[ $variant == final ]]; then exe=$h/final/superFastTree; fi
    key=$b/s5/$variant-avx161
    "$b/s4/tools/perf" record -q -F 149 -e cpu-clock:u -o "$h/$variant-avx161.data" -- \
      "$exe" -lg -gamma -double-precision -threads 16 -ext AVX512 -noml -nni 0 -spr 0 -nosupport \
        -out "$h/trees/$variant-avx161.nwk" "$input" 2>"$key.log"
    "$b/s4/tools/perf" report --stdio --sort symbol --no-children --percent-limit 0.2 -t $'\t' \
        -i "$h/$variant-avx161.data" >"$key.report"
    sha256sum "$h/trees/$variant-avx161.nwk"
    cmp "$h/trees/$variant-avx161.nwk" "$h/trees/nj.nwk"
    grep 'SFT timing' "$key.log"
done
