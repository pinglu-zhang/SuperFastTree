#!/usr/bin/env bash
# Isolate ML on a fixed development guide tree. Timings exclude NJ and ME.
set -eu
b=$(realpath ../build_dev)
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
s=/dev/shm/sft_large_work/stage4
case=sg_rep_03_SG018
for folder in "$@"; do
    name=$(basename "$folder")
    prefix="$b/s4/$name-latency"
    nvidia-smi > "$prefix.load"
    CUDA_INJECTION64_PATH="$b/s3/profiler.so" "$b/$folder/superFastTree" -lg -gamma -double-precision -threads 16 \
        -intree "$s/$case.ME_Lengths.nwk" -nome -mlnni 1 -nosupport -ext CUDA -out "$s/$name-latency.nwk" \
        "/dev/shm/sft_large_panel/$case/sm_none0_gap90.afa" 2>"$prefix.log"
    sha256sum "$s/$name-latency.nwk"
    grep -E '^SFT timing ml|^CUPTI kernel .*::(testCenter|optimizeNNI|selectNNI)' "$prefix.log"
done
