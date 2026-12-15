#!/usr/bin/env bash
# Run from the frozen checkout. Keep pairs serial, without other benchmark jobs.
set -eu
d=$PWD/benchmarks/dev_stage4
export PYTHONDONTWRITEBYTECODE=1
final_measure() {
    python3 "$d/run.py" formal stage4 s4/final "$@"
}
case $1 in
    guard) final_measure matrix 0T
           final_measure AUTO 0S 1T 1S ;;
    development) final_measure CUDA 2T 2S 3T 3S ;;
    paired) final_measure pair 4T 4S 5T 5S 8T ;;
    reserved) final_measure CUDA 6T 6S 7T 7S 8S ;;
    ultra) final_measure CUDA 9T 9S ;;
    cpu510) final_measure AVX512 9T ;;
    profile) python3 "$d/run.py" trace stage4 s4/final profile 5S ;;
    baseline) python3 "$d/run.py" baseline 0662d11 s3/master AVX512 7T 7S 9T 9S
              python3 "$d/run.py" baseline stage3 s3/test CUDA 9S ;;
    *) exit 2 ;;
esac
