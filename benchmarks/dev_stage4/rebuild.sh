#!/usr/bin/env bash
# Reconstruct an exploratory source in a fresh scratch directory.
set -eu
d=$PWD/benchmarks/dev_stage4
b=$(realpath ../build_dev)/s4
export TMPDIR=$b
name=$1
case $name in
    fold|path|deep|split) ;;
    *) exit 2 ;;
esac
src=$b/$name-src
mkdir "$src"
git archive 58d063a | tar -xf - -C "$src"
zcat "$d/profiles/$name.patch.gz" | (cd "$src" && git apply)
cp src/operations/SiteProduct.h "$src/src/operations/"
cmake -S "$src" -B "$b/$name" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON \
  -DUSE_CUDA=ON -DCUDA_ARCH=120 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
cmake --build "$b/$name" -j6
