#!/usr/bin/env bash
set -eu
d=benchmarks/dev_stage4
s=/dev/shm/sft_large_work/stage4
printf 'tree\tstart\tend\tsmaller_side\tmin_leaf_difference\tconflicting_edges\n' >"$d/near.tsv"
while read -r name kind stage iteration rest; do
    if [[ $name != case ]]; then
        ../build_dev/s4/near "/dev/shm/sft_large_panel/$name/true_tree.nwk" "$s/$name.$iteration.nwk" >> "$d/near.tsv"
    fi
done <"$d/stage_diag.tsv"
awk -F'\t' 'NR>1 {n[$1]++; hit[$1]+=($5==0); one[$1]+=($5==1); few[$1]+=($5>1&&$5<=10); many[$1]+=($5>10); short[$1]+=($6>0&&$6<=2)}END{for(t in n) print t,n[t],hit[t],one[t],few[t],many[t],short[t]}' "$d/near.tsv"
