#!/usr/bin/env bash
# Rebuild only the instrumented object. No edits to the input build or checkout.
set -eu
d=$PWD/benchmarks/dev_stage4
b=$(realpath ../build_dev)
work=$b/s4/probe
s=/dev/shm/sft_large_work/stage4
mkdir -p "$work"
export TMPDIR=$work OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
p=$b/s3/test-src
python3 "$d/instrument.py" "$p" "$work"
nvcc -I"$p/src/operations" -O3 -DNDEBUG --fmad=false -Xcompiler=-ffp-contract=off -std=c++11 -arch=sm_120 \
    -c "$work/CudaSupport.cu" -o "$work/count.o"
cd "$b/s3/test"
ninja -t commands superFastTree | tail -1 | sed "s|CMakeFiles/superFastTree.dir/src/operations/CudaSupport.cu.o|$work/count.o|;s|-o superFastTree |-o $work/superFastTree |" > "$work/link.sh"
bash "$work/link.sh"
case=sg_rep_03_SG018
"$work/superFastTree" -lg -gamma -double-precision -threads 16 -ext CUDA -out "$s/count.nwk" \
    "/dev/shm/sft_large_panel/$case/sm_none0_gap90.afa" 2>"$work/count.log"
sha256sum "$s/count.nwk" "$s/$case.nwk"
