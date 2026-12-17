#!/usr/bin/env bash
# From the isolated checkout, with a separate x per Linux worker.
set -euo pipefail
export LD_LIBRARY_PATH=/opt/conda/lib
export TMPDIR="$x" CUDA_CACHE_PATH="$x/cache" OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1
out="$x/checks"
mkdir -p "$out"
preflight() {
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
    ps -ef > "$out/$(date +%s%N).ps"
}
preflight
cmake -S . -B "$x/b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120
cmake --build "$x/b" -j6
preflight
ctest --test-dir "$x/b" --output-on-failure | tee "$out/release.txt"
python3 benchmarks/stage5/test_splits.py
python3 - "$out" <<'PY'
import random, sys
from pathlib import Path
sys.path.insert(0,'benchmarks/stage5')
import panel
panel.input_file('nt',Path(sys.argv[1]))
rng=random.Random(922)
with (Path(sys.argv[1])/'aa.fa').open('w') as f:
    for i in range(220):
        seq=''.join(rng.choice('ARRNDCEQGHILKMFPSTWYV-') for _ in range(31))
        print('>s'+str(i), seq, sep='\n', file=f)
PY
base=(-threads 4 -threads-level 4 -double-precision -gamma)
for tool in memcheck synccheck; do
    for target in cuda_gamma cuda_likelihood cuda_minimum cuda_joining nt aa; do
        preflight
        case "$target" in
            nt) cmd=("$x/b/superFastTree" "${base[@]}" -ext CUDA -nt -gtr -mlnni 1 -spr 0 -boot 32 -out "$out/$tool-nt.nwk" "$out/nt.fa") ;;
            aa) cmd=("$x/b/superFastTree" "${base[@]}" -ext CUDA -lg -mlnni 1 -spr 1 -boot 32 -out "$out/$tool-aa.nwk" "$out/aa.fa") ;;
            *) cmd=("$x/b/$target") ;;
        esac
        compute-sanitizer --tool "$tool" --error-exitcode 96 "${cmd[@]}" > "$out/$tool-$target.log" 2>&1
        grep 'SUMMARY: 0 errors' "$out/$tool-$target.log"
    done
done
preflight
cmake -S . -B "$x/san" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DUSE_NATIVE=OFF -DUSE_AVX512=OFF -DUSE_CUDA=OFF \
  -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie" \
  -DCMAKE_EXE_LINKER_FLAGS="-no-pie -fsanitize=address,undefined"
cmake --build "$x/san" -j6
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
preflight
ctest --test-dir "$x/san" --output-on-failure | tee "$out/sanitized.txt"
cpu=("$x/san/superFastTree" "${base[@]}" -ext NONE)
preflight
"${cpu[@]}" -nt -gtr -out "$out/san-nt.nwk" "$out/nt.fa" > "$out/san-nt.log" 2>&1
preflight
"${cpu[@]}" -lg -out "$out/san-gene.nwk" "$data/zhou2018_mbe/single-gene_alignments/WhelA7/Gene_0975.aln" > "$out/san-gene.log" 2>&1
preflight
"${cpu[@]}" -lg -mlnni 1 -spr 1 -boot 32 -out "$out/san-aa.nwk" "$out/aa.fa" > "$out/san-aa.log" 2>&1
cmp "$out/san-aa.nwk" "$out/memcheck-aa.nwk"
cmp "$out/san-aa.nwk" "$out/synccheck-aa.nwk"
cmp "$out/memcheck-nt.nwk" "$out/synccheck-nt.nwk"
(cd "$out"; sha256sum *.nwk)
preflight
cmake -S . -B "$x/avx2" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_AVX2=ON -DUSE_NATIVE=OFF -DUSE_AVX512=OFF -DUSE_CUDA=OFF
cmake --build "$x/avx2" -j6
ctest --test-dir "$x/avx2" --output-on-failure | tee "$out/avx2.txt"
avx2=("$x/avx2/superFastTree" "${base[@]}" -ext AVX2)
preflight
"${avx2[@]}" -nt -gtr -out "$out/avx2-nt.nwk" "$out/nt.fa" > "$out/avx2-nt.log" 2>&1
preflight
"${avx2[@]}" -lg -out "$out/avx2-gene.nwk" "$data/zhou2018_mbe/single-gene_alignments/WhelA7/Gene_0975.aln" > "$out/avx2-gene.log" 2>&1
preflight
"${avx2[@]}" -lg -mlnni 1 -spr 1 -boot 32 -out "$out/avx2-aa.nwk" "$out/aa.fa" > "$out/avx2-aa.log" 2>&1
for name in aa nt gene; do cmp "$out/avx2-$name.nwk" "$out/san-$name.nwk"; done
(cd "$out"; sha256sum avx2-*.nwk)
