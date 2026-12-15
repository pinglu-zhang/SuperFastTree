# Reproduce the two 5K panels

Run from a Linux checkout of the accelerated tree. Use a fresh result directory on each host. The commands below use /tmp for both hosts. Preserve the directory names when copying the gpu1 results to a separate directory on WSL. The staged panel includes eval_harness.py, rdrp.taxALL.220102.mod.tab and both directories of truth data. The scorer uses cutoffs 50 and 250. See [inputs.sha256](inputs.sha256) for the input manifest.

## CPU build and comparison on WSL

```bash
B=benchmarks/stage_gpu
P=/tmp/sft_5k_panel
(cd "$P" && sha256sum -c "$OLDPWD/$B/inputs.sha256")
mkdir /tmp/sft-base-src
git archive 4eec615 | tar xf - -C /tmp/sft-base-src
cmake -S /tmp/sft-base-src -B /tmp/sft-base -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON
cmake --build /tmp/sft-base -j 9
cmake -S . -B /tmp/sft-opt -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON
cmake --build /tmp/sft-opt -j 9
ctest --test-dir /tmp/sft-opt --output-on-failure
python3 "$B/panel.py" /tmp/sft-opt/superFastTree "$P" /tmp/sft-final AVX512-16 AVX512-32 AVX512-8
export GOMP_SPINCOUNT=20000
python3 "$B/panel.py" /tmp/sft-opt/superFastTree "$P" /tmp/sft-final AVX512-{1,4} AVX2-{1,4,8,16,32} NONE-{1,4,8,16,32}
for n in 16 32; do
    python3 "$B/panel.py" /tmp/sft-base/superFastTree "$P" /tmp/sft-wsl-before AVX512-$n
    python3 "$B/panel.py" /tmp/sft-opt/superFastTree "$P" /tmp/sft-wsl-after AVX512-$n
done
```

For the additional CPU fallback check configure two separate build directories with `-DUSE_NATIVE=OFF -DUSE_AVX512=OFF`. Use `-DUSE_AVX2=OFF` in one and `-DUSE_AVX2=ON` in the other. Run the 97-row protein unit with the sanitizer smoke flags below and omit `-ext`. To check the CUDA build as well, run that same unit normally and then with `CUDA_VISIBLE_DEVICES=""`.

The optional binary128 test uses GNU libquadmath and samples two million arguments per function. The binary64 ULP denominator is clamped to the subnormal spacing near zero.

```bash
g++ -O3 -std=gnu++11 -march=native -ffp-contract=off benchmarks/stage_gpu/quad_check.cpp -o /tmp/sft-quad-final -lquadmath
/tmp/sft-quad-final > benchmarks/stage_gpu/quad_check.tsv
```

For a sanitizer build use the same source with the following configuration. The full CTest suite includes the numerical units and a repeated multi-backend tree comparison. The final sanitizer smoke check used the protein and sparse alignments generated in tests/determinism.py with the same generator and seed, both with `-threads 4 -boot 30 -nni 4 -mlnni 2 -lg -gamma -double-precision` under NONE and AVX512.

```bash
cmake -S . -B /tmp/sft-san -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build /tmp/sft-san -j 4
UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=detect_leaks=1 OMP_WAIT_POLICY=PASSIVE \
  ctest --test-dir /tmp/sft-san --output-on-failure
```

## CUDA build, baseline and measurements on gpu1

The original mirror uses a different commit ID with the same source tree. Verify `git rev-parse HEAD^{tree}` is `e038b2738882f16881a1cf3db50bb663f9892d9d` before using HEAD for the reference. The original release binary was retained in ../build_sft. For a fresh copy use the original source archive in a separate build directory. The instrumented copy only adds the timers and their printout.

```bash
B=benchmarks/stage_gpu
P=/dev/shm/sft_5k_panel
A=../build_cuda/superFastTree
cmake -S . -B ../build_cuda -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON \
  -DUSE_CUDA=ON -DCUDA_ARCH=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
make -C ../build_cuda -j 6
ctest --test-dir ../build_cuda -E determinism --output-on-failure
mkdir /tmp/sft-stage2a-src
git archive HEAD | tar xf - -C /tmp/sft-stage2a-src
python3 "$B/instrument.py" /tmp/sft-stage2a-src
cmake -S /tmp/sft-stage2a-src -B /tmp/sft-stage2a-build -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON
cmake --build /tmp/sft-stage2a-build --target superFastTree -j 6
base=/usr/local/cuda/targets/x86_64-linux
g++ -O2 -std=c++11 -shared -fPIC "$B/kernel_profile.cpp" -o /tmp/sft-cupti.so \
  -I$base/include -L$base/lib -Wl,-rpath,$base/lib -lcupti

mkdir /tmp/sft-monitor
nvidia-smi --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv,noheader,nounits \
  -lms 100 >/tmp/sft-monitor/memory.csv &
monitor=$!
export GOMP_SPINCOUNT=20000
python3 "$B/panel.py" "$A" "$P" /tmp/sft-matrix CUDA-1 CUDA-4 AUTO-1 AUTO-4 AUTO-16
CUDA_INJECTION64_PATH=/tmp/sft-cupti.so python3 "$B/panel.py" "$A" "$P" /tmp/sft-matrix CUDA-8
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 taskset -c 0-7 python3 "$B/panel.py" "$A" "$P" /tmp/sft-parity32 CUDA-32
python3 "$B/panel.py" "$A" "$P" /tmp/sft-matrix AVX512-1 AVX512-4 AVX2-16 NONE-16 AVX512-16 CUDA-16
kill "$monitor"
wait "$monitor" || true
python3 "$B/panel.py" ../build_sft/superFastTree "$P" /tmp/sft-old AVX512-16
python3 "$B/panel.py" /tmp/sft-stage2a-build/superFastTree "$P" /tmp/sft-baseline-instr AVX512-16
python3 "$B/panel.py" "$A" "$P" /tmp/sft-cpu-isolated AVX512-16
nvidia-smi --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv,noheader,nounits \
  -lms 100 >/tmp/sft-monitor/repeat.csv &
monitor=$!
python3 "$B/panel.py" "$A" "$P" /tmp/sft-cuda-repeat CUDA-16
kill "$monitor"
wait "$monitor" || true
```

The monitoring process belongs to this shell. Only its samples for the PID of each CUDA process enter the results. The original run used a bounded 1,200-second sampler and concurrent parity jobs. The recipe above serializes them to reduce contention. Use the separate CPU repeat and the unprofiled 16-thread CUDA process for comparisons.

## GPU wave unit and exact comparisons

The synthetic wave test exercises the ML length and NNI kernels with one host thread. The 8-thread panel measures kernels in the main workload. CUPTI is loaded only in the profiled processes.

```bash
mkdir /tmp/sft-waves
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests python3 - <<'PY'
from pathlib import Path
from determinism import alignment
alignment(Path("/tmp/sft-waves/unit.fa"), "ACDEFGHIKLMNPQRSTVWY---.", 480, 96)
PY
for ext in CUDA AVX512; do
    if test "$ext" = CUDA; then export CUDA_INJECTION64_PATH=/tmp/sft-cupti.so; else unset CUDA_INJECTION64_PATH; fi
    "$A" -lg -gamma -double-precision -mlnni 2 -nni 4 -threads 1 -boot 30 -threads-verbose \
      -ext "$ext" /tmp/sft-waves/unit.fa >"/tmp/sft-waves/$ext.nwk" 2>"/tmp/sft-waves/$ext.log"
done
cmp /tmp/sft-waves/{CUDA,AVX512}.nwk
```

On WSL, place the gpu1 result directories sft-matrix, sft-parity32, sft-old, sft-baseline-instr, sft-cpu-isolated, sft-cuda-repeat, sft-monitor and sft-waves under /tmp/sft-gpu1. Run the following from the accelerated checkout with Python assertions enabled.

```bash
python3 benchmarks/stage_gpu/summarize.py /tmp /tmp/sft-gpu1
python3 benchmarks/stage_gpu/splits.py /tmp/sft_5k_panel /tmp/sft-gpu1/sft-old /tmp/sft-final
```

The summary checks every Newick file against its stored digest and compares all bytes to the reference for that version. It verifies the selected backend, input and binary hashes, all applicable scores and the printed Gamma likelihood. The split audit uses exact integer bitsets for both sides of each internal edge and compares them to the supplied true trees.

## Rejected SPR experiment

To reproduce the accuracy experiment in a separate directory, unpack 4eec615, apply `patch -p1 < /path/to/spr_trial.patch`, and build the CPU release. Use `-threads 12 -threads-verbose -lg -gamma -ext AVX512 -double-precision` on the two staged alignments. The trial is excluded from the accelerated build. The separate one-thread profiling comparison used `-threads 1 -lg -noml -nosupport -ext AVX512 -double-precision` on LP to isolate the SPR cost.
