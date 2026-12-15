# Replay on gpu1

Use Bash in the dev checkout on gpu1. The working directory is /personal_fast_storage/MUSCLE5-GPU/vft_opt/superFastTree_dev. The commands below describe a clean replay. Reuse the existing Stage 3 build products when present. Use a fresh experiment directory for a new measurement after removing scratch predictions. Do not reuse a completed run name for a different executable.

## Environment

```bash
set -eu
d=$PWD/benchmarks/dev_stage4
b=$(realpath ../build_dev)
s=/dev/shm/sft_large_work/stage4
mkdir -p "$s" "$b/s4"
export TMPDIR=$b/s4 PYTHONDONTWRITEBYTECODE=1
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD:src
nvidia-smi
```

All new data came from gpu1. The [baseline archive](../dev_largescale/results.tsv) contains older observations on multiple hosts. It contributes matching inputs for accuracy comparisons only. The Stage 3 source ID is 5d13585b9606a554d258b76fb5de35b71fb8e773 on both dev histories. The following commands reconstruct missing prerequisites in empty build directories using Git objects. They never check out a different branch.

```bash
for item in master:0662d11 test:58d063a; do
  name=${item%:*}
  ref=${item#*:}
  if [[ ! -x $b/s3/$name/superFastTree ]]; then
    mkdir -p "$b/s3/$name-src"
    git archive "$ref" | tar -xf - -C "$b/s3/$name-src"
    cmake -S "$b/s3/$name-src" -B "$b/s3/$name" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DUSE_NATIVE=ON -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
    cmake --build "$b/s3/$name" -j6
  fi
done
cuda=${CUDA_HOME:-/usr/local/cuda}
g++ -O3 -std=c++17 -pthread benchmarks/dev_largescale/score/fast_score_unified.cpp -o "$b/s4/scorer-replay"
g++ -shared -fPIC -O2 -I"$cuda/include" benchmarks/stage_gpu/kernel_profile.cpp \
    -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti -o "$b/s4/profiler-replay.so"
test -x "$b/s3/fast_score_unified" || cp "$b/s4/scorer-replay" "$b/s3/fast_score_unified"
test -f "$b/s3/profiler.so" || cp "$b/s4/profiler-replay.so" "$b/s3/profiler.so"
test -x "$b/s4/tools/perf" || bash "$d/perf.sh"
```

## Diagnostics and exploratory builds

The input panels are /dev/shm/sft_5k_panel and /dev/shm/sft_large_panel. Their inputs stay read-only. Run the diagnostic first. Attach the sampling script to the PID of the second diagnostic inference in another gpu1 shell. The instrumented copy used for counter collection replaces only the CUDA support object in a separate binary.

```bash
bash "$d/diagnose.sh" > "$s/diag.log"
python3 "$d/stages.py"
g++ -O3 -std=c++17 -pthread "$d/near.cpp" -o "$b/s4/near"
bash "$d/near.sh"
bash "$d/probe.sh" > "$b/s4/probe.log"
OPENBLAS_NUM_THREADS=1 python3 "$d/columns.py"
nvcc -c -O3 -DNDEBUG --fmad=false -Xcompiler=-ffp-contract=off -Xptxas=-v -arch=sm_120 -std=c++11 \
  "$b/s3/test-src/src/operations/CudaSupport.cu" -o "$b/s4/before.o" > "$b/s4/before.ptxas" 2>&1
```

The two perf attachments used these commands during the 77.5K S diagnostic and the 46.6K S no-gap NJ phase. The latter ablation removes the gap bonus only during ML.

```bash
bash "$d/sample.sh" "$diagnostic_pid" "$b/s4/before77"
PERF=$b/s4/tools/perf bash benchmarks/dev_largescale/profile.sh "$nogap_pid" "$b/s4/njCPU" 32 99
```

Trial numbers 0 through 5 index the two guards, SG019, SG006, SG018 and 77.5K standard, in that order. T and S select TrueMSA and SuperMUSCLE. Exploratory builds use the unchanged Stage 3 command line. The refresh trial uses the existing refresh setting. Only the double AVX-512 object is relinked for AVX-512-only ablations. The GPU trials use complete builds or the equivalent relink of the changed CUDA object. Each compressed patch captures a trial relative to 58d063a and uses the release SiteProduct header.

```bash
for name in fold path deep split; do bash "$d/rebuild.sh" "$name"; done
for name in nogap latecat noR2 weighted clade bridge loggap retention jump; do
  python3 "$d/variant.py" "$name"
done
python3 "$d/ablate.py" refresh AVX512 0T 0S 2S 3S
for name in nogap latecat noR2; do python3 "$d/ablate.py" "$name" AVX512 0T 2S 4S; done
python3 "$d/ablate.py" weighted AVX512 0T 0S 2S 3S 4S
python3 "$d/ablate.py" fold AVX512 0T 0S 1T 1S 2S 3S
CUDA_INJECTION64_PATH=$b/s3/profiler.so python3 "$d/ablate.py" fold CUDA 4S
for name in clade bridge loggap retention path jump; do
  python3 "$d/ablate.py" "$name" AVX512 0T 0S 2S 3S 1T 1S 4S
done
python3 "$d/ablate.py" deep CUDA 0T 0S 1T 1S 2S 3S 4S 5S
bash "$d/latency.sh" s4/path s4/split s3/test > "$b/s4/latency.log"
python3 "$d/diagnostics.py"
```

## Release and measurements

```bash
for name in final cpu san; do
  bash "$d/build.sh" "$name" > "$b/s4/$name.log" 2>&1
  bash "$d/verify.sh" "$name" > "$b/s4/test-$name.txt" 2>&1
done
nvcc -c -O3 -DNDEBUG --fmad=false -Xcompiler=-ffp-contract=off -Xptxas=-v -arch=sm_120 -std=c++11 \
    src/operations/CudaSupport.cu -o "$b/s4/final/ptxas.o" > "$d/profiles/final.ptxas" 2>&1
bash "$d/panel.sh" guard
bash "$d/panel.sh" development
```

The held-out measurements verify the digest in frozen.sha256. For a clean replay with a different compiler or path, record the new executable digest once before beginning held-out evaluation, and preserve the original record separately. The panel runner measures elapsed time with a monotonic clock. Peak RSS uses child ru_maxrss. VRAM is the maximum NVML sample for the inference PID at roughly 50 ms intervals. Sampling can miss short peaks. The CPU path has no GPU measurement. Scoring, CUPTI and perf are outside uninstrumented timing. A pair checks the alignment digest, Newick digest and printed Gamma20 likelihood.

```bash
for part in paired reserved ultra profile baseline; do bash "$d/panel.sh" "$part"; done
python3 "$d/evidence.py"
python3 "$d/report.py"
python3 "$d/timing.py"
```

After the raw Newick files have been removed, the tables can be regenerated from [logs.tar.gz](logs.tar.gz) with the archived score records and the Stage 3 TSV.

```bash
python3 "$d/report.py" --replay
python3 "$d/timing.py"
```

To reproduce the split compiler report before running diagnostics.py, compile the saved split sources with the same nvcc options as the release compiler report. The output path is $b/s4/split/ptxas.log. The reconstruction scripts depend on the gpu1 Git history. All paths are relative to the dev checkout or its two scratch roots.
