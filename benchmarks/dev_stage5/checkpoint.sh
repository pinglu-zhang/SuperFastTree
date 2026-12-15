#!/usr/bin/env bash
# Complete each phase as a separate invocation, re-reading the serialized tree.
set -eu
e=$PWD/benchmarks/dev_stage5
b=$(realpath ../build_dev)
h=/dev/shm/sft_s5_build
dir=$b/s5/checkpoint
mkdir -p "$dir"
input=/dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa
export TMPDIR=$h
perf=$b/s4/tools/perf
previous=()
for section in nj me ml; do
    echo "$section"
    key=$dir/$section
    out=$h/trees/$section.nwk
    "$perf" record -q -F 149 -e cpu-clock:u -o "$h/$section.data" -- \
        bash "$e/phase.sh" "$h/final/superFastTree" "$key" "$out" CUDA "$input" "$section" "${previous[@]}"
    "$perf" report --stdio --sort symbol --no-children --percent-limit 0.2 -t $'\t' \
        -i "$h/$section.data" >"$key.report"
    previous=("$out")
done
