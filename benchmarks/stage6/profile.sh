#!/usr/bin/env bash
# Profile the first matching launch, keeping replay times out of wall results.
set -euo pipefail
export LD_LIBRARY_PATH=/opt/conda/lib
out="$x/profile"
mkdir -p "$out"
file="$data/zhou2018_mbe/single-gene_alignments/WhelA7/Gene_0975.aln"
metrics=launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum
metrics+=,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
for label in base v6; do
    binary="$x/$label"
    cuobjdump -res-usage "$binary" > "$out/$label.resources"
    for kernel in differentiate propagate expandMatrices; do
        if [[ $label == base && $kernel == expandMatrices ]]; then continue; fi
        stem="$out/$label-$kernel"
        nvidia-smi
        ps -ef > "$stem.ps"
        ncu --clock-control none --csv --page raw --print-units base --log-file "$stem.csv" \
            --metrics "$metrics" -k "regex:$kernel" -c 1 \
            "$binary" -threads 16 -threads-level 4 -ext CUDA -lg -gamma -double-precision \
            -out "$stem.nwk" "$file" > "$stem.log" 2>&1
        grep -q "$kernel" "$stem.csv"
        grep -q 'TreeCompleted' "$stem.log"
    done
done
(cd "$out"; sha256sum *.nwk)
