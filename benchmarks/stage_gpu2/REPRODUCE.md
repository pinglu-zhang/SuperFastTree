# Reproduce the Phase 2 measurements

The base is `2486a13` on Windows and `809e00c` on gpu1. Both have Git tree
`f3120efde78e985dccc6390c738a9330141237eb`. Apply the Phase 2 working-tree changes
before building. Use fresh output directories. The runner opens logs exclusively
so that it cannot replace an earlier tree.

## Inputs and settings

The 5K panel consists of the files in [the panel manifest](../stage_gpu/inputs.sha256).
The 77K scorer entry in that same copy of `eval_harness.py` resolves to
`/projects/a02012502/buckets/zenith-a02012502/MUSCLE5-GPU/data/sim_phylo/rvmt-twin-sim-v1/data/tier1_77k/t1_77k_std`.
The benchmark reads `true_msa_f90.afa` and scores against `true_tree.nwk`.
Verify the input hashes against [inputs.tsv](inputs.tsv) before comparing runs.

Every real run uses `-lg -gamma -double-precision -threads T -ext E -out TREE MSA`,
including the default SH support calculation. `panel.py` sets
`OMP_WAIT_POLICY=PASSIVE` and `GOMP_SPINCOUNT=0` for the tree builder, verifies the
backend and thread count in its banner and invokes `score_tree_unified` after
the process exits. The scorer uses the supplied taxonomy and cutoffs 50/250
for 5K and 100/1000 for 77K. Wall time runs from immediately before process
launch until process exit. Scoring and hashing are excluded. Timings in
[phases.tsv](phases.tsv) are seconds. The remainder includes uninstrumented
work and process startup and shutdown. Each device run records the initial
GPU state, then samples its own PID with `nvidia-smi` at a target interval of
100 ms. A short-lived peak can fall between samples.

## WSL

The measurement used a copy of the same source on the WSL filesystem for
compilation. Run the following commands from the source root on Linux.

```bash
set -eo pipefail
B=benchmarks/stage_gpu2
P=/tmp/sft_5k_panel
(cd "$P" && sha256sum -c "$OLDPWD/benchmarks/stage_gpu/inputs.sha256")
cmake -S . -B /tmp/sft-g2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_NATIVE=ON -DUSE_AVX512=ON
cmake --build /tmp/sft-g2 -j 9
python3 "$B/panel.py" /tmp/sft-g2/superFastTree "$P" /tmp/sft-g3-wsl 5k AVX512-16
OMP_WAIT_POLICY=PASSIVE ctest --test-dir /tmp/sft-g2 --output-on-failure
cmake -S . -B /tmp/sft-g2-san -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_NATIVE=ON -DUSE_AVX512=ON \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build /tmp/sft-g2-san -j 5
python3 "$B/smoke.py" /tmp/sft-g2-san/superFastTree
python3 "$B/waves.py" /tmp/sft-g2/superFastTree > /tmp/sft-g3-waves-wsl.tsv
```

## gpu1

```bash
set -eo pipefail
B=benchmarks/stage_gpu2
P=/dev/shm/sft_5k_panel
A=../build_cuda3/superFastTree
R=/tmp/sft-g3-gpu1
(cd "$P" && sha256sum -c "$OLDPWD/benchmarks/stage_gpu/inputs.sha256")
cmake -S . -B ../build_cuda3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_NATIVE=ON -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../build_cuda3 -j 10
OMP_WAIT_POLICY=PASSIVE ctest --test-dir ../build_cuda3 -j 2 --output-on-failure
base=/usr/local/cuda/targets/x86_64-linux
g++ -O2 -std=c++11 -shared -fPIC benchmarks/stage_gpu/kernel_profile.cpp \
  -o /tmp/sft-cupti.so -I$base/include -L$base/lib -Wl,-rpath,$base/lib -lcupti
python3 "$B/panel.py" "$A" "$P" "$R" 5k AVX512-1
python3 "$B/panel.py" "$A" "$P" "$R" 5k AVX512-4 AVX512-16 AVX2-16 NONE-16
CUDA_INJECTION64_PATH=/tmp/sft-cupti.so python3 "$B/panel.py" "$A" "$P" "$R" 5k AUTO-16
python3 "$B/panel.py" "$A" "$P" "$R" 5k CUDA-1 CUDA-4 CUDA-16
python3 "$B/waves.py" "$A" /tmp/sft-cupti.so > /tmp/sft-g3-waves-gpu1.tsv
```

The recorded 5K run overlapped the two CPU queues, one GPU queue and parts of
CTest and the synthetic wave test. The recipe serializes them for easier timing comparisons. Copy the
gpu1 output directory intact to the analysis machine. Check the exact 20-run
matrix there before proceeding to the large run.

```bash
python3 benchmarks/stage_gpu2/summarize.py wsl=/tmp/sft-g3-wsl gpu1=/tmp/sft-g3-gpu1
```

The separate `waves.py` check uses a deterministic 480-sequence protein
alignment with duplicate rows added by the generator. Each host compares
Newick bytes directly. Compare the SHA-256 column between hosts and verify
that every CUDA and AUTO row has nonzero counts for both dispatches.

The single large run uses the gpu1 shell variables above. Check memory and
the 5K results first. Keep the CUPTI collector loaded only on the profiled runs.

```bash
mkdir /tmp/sft-g3-77k
nvidia-smi | tee /tmp/sft-g3-77k/before.txt
cat /sys/fs/cgroup/cpu.stat > /tmp/sft-g3-77k/before.cpu
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 CUDA_INJECTION64_PATH=/tmp/sft-cupti.so \
  python3 "$B/panel.py" "$A" "$P" /tmp/sft-g3-77k 77k AUTO-16
cat /sys/fs/cgroup/cpu.stat > /tmp/sft-g3-77k/after.cpu
python3 "$B/panel.py" "$A" "$P" /tmp/sft-g3-repeat 5k AVX512-16 CUDA-16
```

Copy the 77K and sequential repeat directories to the analysis machine. Generate the combined
tables from all raw directories. The script checks the raw bytes, input and
binary identities, logs, scores, sample counts, memory peaks and CUPTI drops.

```bash
python3 benchmarks/stage_gpu2/summarize.py wsl=/tmp/sft-g3-wsl \
  gpu1=/tmp/sft-g3-gpu1 gpu1=/tmp/sft-g3-77k gpu1-repeat=/tmp/sft-g3-repeat
```

## Synthetic SPR comparison

Each trial measures 200 iterations per width of one resident average and a
six-pair quartet on 534 fully mixed sites. The CPU uses independent cursors
with either two or six uncached distances. The GPU computes all six and
returns the distances after each batch. The six-distance results must agree
bit for bit. This excludes topology edits, invalidation, gap sparsity, initial
tree transfer and variation in the number of live cursors.

```bash
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fopenmp "$B/spr_wave.cpp" \
  ../build_cuda3/CMakeFiles/cuda_minimum.dir/src/operations/CudaMinimum.cu.o \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o /tmp/sft-g3-spr-wave
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OMP_NUM_THREADS=16
for i in 1 2 3 4 5; do
    /tmp/sft-g3-spr-wave | awk -v trial=$i 'NR==1 { if (trial==1) print "trial\t"$0; next } { print trial"\t"$0 }'
done > "$B/spr_wave.tsv"
```
