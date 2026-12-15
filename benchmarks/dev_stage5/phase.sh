#!/usr/bin/env bash
# From superFastTree_dev. Output prefix and tree directory must be unique.
set -eu
b=$(realpath ../build_dev)
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
exe=$1
prefix=$2
tree=$3
backend=$4
input=$5
phase=$6
shift 6
case $phase in
    nj) args=(-noml -nni 0 -spr 0 -nosupport) ;;
    me) args=(-intree "$1" -noml -nosupport) ;;
    ml) args=(-intree "$1" -nome -mlnni 1 -nosupport) ;;
esac
nvidia-smi > "$prefix.load"
date -u
CUDA_INJECTION64_PATH="$b/s3/profiler.so" "$exe" -lg -gamma -double-precision -threads 16     "${args[@]}" -ext "$backend" -out "$tree" "$input" 2>"$prefix.log"
sha256sum "$tree"
grep -E '^SFT timing |^CUPTI (dropped|kernel .*::(shortPairs|profilePairs|leafPairs|testCenter|optimizeNNI|selectNNI))' "$prefix.log"
date -u
