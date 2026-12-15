#!/usr/bin/env bash
# From the dev checkout on gpu1.
set -eu
b=$(realpath ../build_dev)/s4
mkdir -p "$b"
export TMPDIR=$b
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON)
case $1 in
    cpu) args=(-DUSE_CUDA=OFF) ;;
    san) args=(-DUSE_CUDA=OFF '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -g1 -DNDEBUG' -DCMAKE_EXE_LINKER_FLAGS=-no-pie) ;;
    *) args=(-DUSE_CUDA=ON -DCUDA_ARCH=120 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)") ;;
esac
cmake -S . -B "$b/$1" "${common[@]}" "${args[@]}"
cmake --build "$b/$1" -j6
