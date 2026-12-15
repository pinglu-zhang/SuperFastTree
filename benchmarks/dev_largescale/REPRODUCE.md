# Reproduce Stage 3

Use a fresh scratch directory for each repetition. Run the following in Bash from the
dev checkout. The source for each build comes from a Git object on the dev history.
The benchmark never switches branches. The two hosts have different commit IDs
for the same Stage 2 and Stage 3 sources.

| Revision | WSL or Windows | gpu1 | Git tree of src |
| --- | --- | --- | --- |
| Master baseline | 0662d11 | 0662d11 | 6e8d3f3ff435960beb940e057d8887b38c94b0d0 |
| Stage 2 | abafc7d | 0140a77 | ae5fc20319f194bcc73b3e541612b76f26217945 |
| Stage 3 | 0e47f7c | d492272 | 5d13585b9606a554d258b76fb5de35b71fb8e773 |

## Build

```bash
set -euo pipefail
repo=$PWD
scripts=$repo/benchmarks/dev_largescale
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
# gpu1
host=gpu1
root=$(realpath ../build_dev)/s3-replay
arch=120
stage2=0140a77
stage3=d492272
export FIVE_PANEL=/dev/shm/sft_5k_panel LARGE_PANEL=/dev/shm/sft_large_panel
export TREES=/dev/shm/sft_large_work/replay
```

The pre-restart WSL records used SM 89, CUDA 12.8 and host-native AVX-512.
The resumed workflow runs entirely on gpu1. The WSL entries in the tables
describe earlier observations only.

```bash
mkdir -p "$root/logs" "$TREES"
export TMPDIR=$root
nvidia-smi
ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head || true
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON)
for ref in 0662d11 "$stage2" "$stage3"; do
    mkdir -p "$root/$ref-src"
    git archive "$ref" | tar -xf - -C "$root/$ref-src"
    cmake -S "$root/$ref-src" -B "$root/$ref" "${common[@]}" \
        -DUSE_CUDA=ON -DCUDA_ARCH="$arch" -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
    cmake --build "$root/$ref" -j4
done
cd "$root"
ctest --test-dir "$stage3" --output-on-failure
for target in cuda_joining cuda_likelihood cuda_quartets; do
    compute-sanitizer --tool memcheck --error-exitcode 1 "$stage3/$target"
done
```

For the CPU sanitizer build, use the same Stage 3 source tree.

```bash
cmake -S "$root/$stage3-src" -B san "${common[@]}" -DUSE_CUDA=OFF \
    -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' \
    -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build san -j4
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
ctest --test-dir san --output-on-failure
nvidia-smi
ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head || true
san/superFastTree -lg -gamma -double-precision -threads 8 -ext AVX512 \
    -out "$TREES/sanitized.nwk" "$FIVE_PANEL/t1_5k_std_r1/sm_none0_gap90.afa"
sha256sum "$TREES/sanitized.nwk"
```

## Measurements

The runner reads only the alignment. AUTO omits the backend selector completely.
For every invocation it records the GPU state and CPU process list, fixes the OpenMP
wait policy, saves stderr and hashes the input, executable and output. Only a process
that exits successfully with a Gamma log likelihood produces a JSON record.
The process wall clock includes startup, reading and writing. On gpu1 the 50 ms
per-PID NVML sampler can miss very brief peaks. WSL lacks equivalent per-process
accounting. RSS is the Linux child high-water mark in KiB.

```bash
exe=$root/$stage3/superFastTree
python3 "$scripts/run_panel.py" "$exe" dev "$host" matrix t1_5k_std_r1 T
python3 "$scripts/run_panel.py" "$exe" dev "$host" AUTO t1_5k_std_r1 t2_L2_rvmt_r1
python3 "$scripts/run_panel.py" "$exe" dev "$host" pair sg_rep_03_SG018 t1_77k_std
python3 "$scripts/run_panel.py" "$root/0662d11/superFastTree" 0662d11 "$host" AVX512 sg_rep_03_SG018
python3 "$scripts/run_panel.py" "$root/$stage2/superFastTree" abafc7d "$host" AVX512 sg_rep_03_SG018
```

Use the case names in [coverage.tsv](coverage.tsv) to replay individual cases on
hosts with enough free RAM and VRAM. Check available memory before each large run,
especially for the baseline builds without a host overflow bank. The pair mode
reverses backend order for S. Completed records are reused within a run directory.
For an individual observation, set PANEL to the directory containing the case.

```bash
PANEL=$LARGE_PANEL python3 "$scripts/measure.py" "$exe" dev "$host" sg_rep_02_SG019 T CUDA 16
```

## Profiles

For CPU sampling run `bash "$scripts/profile.sh" PID nj 40 199` from the scratch
directory during joining. The other two windows use `njS 35 99` and `dev77 45 99`
with DWARF call stacks. Set PERF to the installed Linux perf executable if needed.
Use a separate, fresh directory with logs and its own TREES path for a CUPTI run.

```bash
cuda=${CUDA_HOME:-/usr/local/cuda}
g++ -shared -fPIC -O2 -I"$cuda/include" "$repo/benchmarks/stage_gpu/kernel_profile.cpp" \
    -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti -o profiler.so
CUDA_INJECTION64_PATH=$PWD/profiler.so PANEL=$LARGE_PANEL python3 "$scripts/measure.py" \
    "$root/$stage2/superFastTree" abafc7d "$host" t1_77k_std T CUDA 16
```

## Score, aggregate and verify

Place each run's trees and logs in paired `trees/` and `logs/` subdirectories.
For a clean replay the scorer needs each case's reference tree, the RVMT taxonomy
and the two metadata files for global panels. See [the scorer checks](score/README.md).
For the existing records, `import_prior.py` also stages verified historical observations
when the original WSL archive is available. It checks their hashes against the
earlier manifests.

```bash
cd "$scripts"
g++ -std=c++17 -pthread -O3 score/fast_score_unified.cpp -o "$root/fast_score_unified"
python3 report.py "$root/fast_score_unified" "$root" --out "$root/tables"
python3 verify_records.py
```

### Resume from a partial archive on gpu1

For this collection the original, pre-restart log archive and score tables
were staged in `../build_dev/s3/resume/` relative to the dev checkout. This
preserves existing observations from the other machine without accessing it.
The three inputs are `logs.tar.gz`, `results.tsv` and `ablations.tsv`.
The refresh script takes these files as the previous snapshot and replaces
every `remote/` row with a new score from gpu1. It checks previously recorded
hashes and split counts for overlaps. A new measurement must have its matching
Newick in either `completed/` or the temporary tree directory. Do this before
removing scratch trees. The last two steps below can be repeated while new
trees finish. Only records with a completed measurement JSON are considered.

```bash
cd "$scripts"
scratch=$(realpath "$repo/../build_dev/s3")
export TMPDIR=$scratch TREES=/dev/shm/sft_large_work
export FIVE_PANEL=/dev/shm/sft_5k_panel LARGE_PANEL=/dev/shm/sft_large_panel
g++ -std=c++17 -pthread -O3 score/fast_score_unified.cpp -o "$scratch/fast_score_unified"
python3 rebuild.py "$scratch"
python3 verify_records.py
```

The last command also runs directly on the committed tables and log archive.
It checks the hashes in the measurement records, split counts, the pooled 25-setting
5K matrix and the equality of observed Stage 3 outputs within each alignment.
The earlier scoring step recomputes the actual tree hashes. The archive excludes
tree files, raw perf data and benchmark inputs.
