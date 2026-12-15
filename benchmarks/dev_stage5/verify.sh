#!/usr/bin/env bash
# Use separate builds. Run from superFastTree_dev on gpu1.
set -eu
b=$(realpath ../build_dev)/s5
s=/dev/shm/sft_large_work/stage5
mkdir -p "$s"
export TMPDIR=$b OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
export ASAN_OPTIONS=halt_on_error=1:detect_leaks=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
for config in "$@"; do
    date -u
    printf 'Build %s\n' "$config"
    sha256sum "$b/$config/superFastTree"
    ctest --test-dir "$b/$config" --output-on-failure
    if [[ $config == san ]]; then
        "$b/san/superFastTree" -lg -gamma -double-precision -threads 8 -ext AVX512 \
            -out "$s/sanitized.nwk" /dev/shm/sft_5k_panel/t1_5k_std_r1/sm_none0_gap90.afa 2>"$b/san-5k.log"
        grep -E 'Gamma\(20\) LogLk|TreeCompleted' "$b/san-5k.log"
        sha256sum "$s/sanitized.nwk"
    elif [[ $config == final ]]; then
        for target in cuda_joining cuda_quartets; do
            compute-sanitizer --tool memcheck --error-exitcode 7 "$b/$config/$target"
        done
    fi
done
