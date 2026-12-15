#!/usr/bin/env bash
set -eu
h=/dev/shm/sft_s5_build
b=$(realpath ../build_dev)/s5
e=$PWD/benchmarks/dev_stage5
input=/dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa
for section in me ml; do
    if [[ $section == me ]]; then prior=nj; else prior=me; fi
    bash "$e/phase.sh" "$h/stage4" "$b/old-$section" "$h/trees/old-$section.nwk" CUDA \
        "$input" "$section" "$h/trees/$prior.nwk"
    cmp "$h/trees/$section.nwk" "$h/trees/old-$section.nwk"
    echo "Identical $section output"
done

bash "$e/share_full.sh" > "$b/share-full.log" 2>&1
