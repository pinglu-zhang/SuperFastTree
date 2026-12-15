#!/usr/bin/env bash
# Run in a scratch directory. Pass the absolute paths to the binary and repository.
set -eu
binary=$1
repo=$2
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
cases=(t1_5k_std_r1_T t1_5k_std_r1_S t2_L2_rvmt_r1_T t2_L2_rvmt_r1_S)
if [[ $3 == CUDA ]]; then
    cuda=${CUDA_HOME:-/usr/local/cuda}
    g++ -shared -fPIC -O2 -I"$cuda/include" "$repo/benchmarks/stage_gpu/kernel_profile.cpp" \
        -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti -o profiler.so
    export CUDA_INJECTION64_PATH="$PWD/profiler.so"
    python3 "$repo/benchmarks/dev_acc_perf/measure.py" "$binary" gpu1-cupti r1 CUDA 16 "${cases[@]}"
else
    mkdir -p wsl-perf
    perf=${PERF:-perf}
    for name in "${cases[@]}"; do
        f=true_msa_f90.afa
        if [[ $name == *_S ]]; then f=sm_none0_gap90.afa; fi
        out=wsl-perf/$name
        "$perf" record -q -e cpu-clock:u -F 199 -o "$out.data" -- \
            "$binary" -lg -gamma -double-precision -threads 16 -ext AVX512 \
            -out "$out.nwk" "$PANEL/${name%_*}/$f" 2>"$out.log"
        "$perf" report --stdio -i "$out.data" --no-children --percent-limit 0.25 \
            --sort symbol -t $'\t' >"$out.report"
        sha256sum "$out.nwk"
    done
fi
