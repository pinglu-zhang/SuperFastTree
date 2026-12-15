# Reproduce the 5K checks

Use a fresh directory for each run. On gpu1 the source checkout is
`/personal_fast_storage/MUSCLE5-GPU/vft_opt/superFastTree_dev` and the build root is
`/personal_fast_storage/MUSCLE5-GPU/vft_opt/build_dev`. Keep all scratch directories
under that build root. The original raw runs are in its `accB` subdirectory.
The WSL scratch root was `/tmp/sftB/lab`. Paths below assume a Bash shell.

## Sources and inputs

Start in the dev checkout. The two pre-change commits have identical Git trees.
The benchmark uses the 45 files listed in [inputs.sha256](inputs.sha256), including
the scorer and metadata. Use the staged copy of the scorer in the panel. It
has the same SHA-256 as the supplied gpu1 harness. The runner redirects its
absolute taxonomy path to the verified copy and calls `score_tree_unified`
with cutoffs 50 and 250. No inference command takes a truth or metadata file.

```bash
set -eo pipefail
repo=$PWD
scripts=$repo/benchmarks/dev_acc_perf
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_NATIVE=ON -DUSE_AVX512=ON)
# gpu1
host=gpu1
base=7c62370
root=$(realpath ../build_dev)
export PANEL=/dev/shm/sft_5k_panel
gpu=(-DUSE_CUDA=ON -DCUDA_ARCH=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc)
```

On WSL replace the five gpu1 assignments with these settings.

```bash
host=wsl
base=efe0433
root=/tmp/sftB
export PANEL=/tmp/sft_5k_panel
gpu=(-DUSE_CUDA=OFF)
```

Use Linux builds on both hosts. The archived sources also avoid Windows line
endings. The original GPU release executable was `build_dev/superFastTree`.

```bash
(cd "$PANEL" && sha256sum -c "$scripts/inputs.sha256")
test "$(git rev-parse "$base^{tree}")" = 82c6cf3b3ee98bf41d7a76817cedc112dd364640
mkdir -p "$root"
run=$(mktemp -d "$root/verify.XXXXXXXX")
export TMPDIR=$run
for rev in "$base" HEAD; do
    mkdir "$run/$rev-src"
    git archive "$rev" | tar -xf - -C "$run/$rev-src"
    cmake -S "$run/$rev-src" -B "$run/$rev" "${common[@]}" "${gpu[@]}"
    cmake --build "$run/$rev" -j 8
done
old="$run/$base/superFastTree"
new="$run/HEAD/superFastTree"
ctest --test-dir "$run/HEAD" --output-on-failure
cd "$run"
```

## Inference and evaluation

The production command uses the ordinary protein defaults. The benchmark
sets the existing `-ext` flag to verify dispatch. Use the four representative
inputs for performance and byte comparisons. The matrix runner reuses the
four CUDA 16-thread dev cases from the full sweep.

```bash
if [[ $host = gpu1 ]]; then
    python3 "$scripts/measure.py" "$old" baseline r1,r2 CUDA 16
    python3 "$scripts/score.py" baseline
    python3 "$scripts/measure.py" "$new" final r1,r2 CUDA 16
    python3 "$scripts/score.py" final
    mkdir paired
    (cd paired && python3 "$scripts/paired.py" "$old" "$new")
    (cd paired && python3 "$scripts/panel_time.py" "$old" "$new")
else
    mkdir cpu-pair
    (cd cpu-pair && python3 "$scripts/cpu_pair.py" "$old" "$new")
fi
python3 "$scripts/matrix.py" "$host" "$new"
mkdir before
mode=AVX512
if [[ $host = gpu1 ]]; then mode=CUDA; fi
(cd before && bash "$scripts/profile.sh" "$old" "$repo" "$mode")
bash "$scripts/profile.sh" "$new" "$repo" "$mode"
```

Set `PERF` to the Linux perf executable if it is outside PATH. WSL used
`linux-tools-6.8.0-31/perf` with the user CPU clock at 199 Hz. The CUDA
profile uses the existing CUPTI kernel activity collector via injection.
Run performance pairs on a quiet device. Timing runs omit injection.
The first four CUDA pairs are shared with the CPU comparison.
The remaining 18 run in order from the same input list. Every rerun
must have the original binary, input and output hashes and Gamma likelihood.

## WSL sanitizers

```bash
cmake -S "$run/HEAD-src" -B "$run/san" "${common[@]}" -DUSE_CUDA=OFF \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_EXE_LINKER_FLAGS=-no-pie
cmake --build "$run/san" -j 5
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
ctest --test-dir "$run/san" --output-on-failure
python3 "$scripts/measure.py" "$run/san/superFastTree" wsl-san r1 AVX512 12 t1_5k_std_r1_S
python3 "$scripts/score.py" wsl-san
```

## Development screens

[trials.tar.gz](trials.tar.gz) contains independent patches against the common
pre-change tree. For a screen choose a row in [screens.tsv](screens.tsv).
Use the matching host, case list, backend and threads in [ablations.tsv](ablations.tsv).
For example, replay early CAT on gpu1 with the following commands.

```bash
name=early
mkdir "$run/$name-src"
(cd "$repo" && git archive "$base") | tar -xf - -C "$run/$name-src"
tar -xOf "$scripts/trials.tar.gz" "$name.patch" | (cd "$run/$name-src" && git apply -)
cmake -S "$run/$name-src" -B "$run/$name-build" "${common[@]}" "${gpu[@]}"
cmake --build "$run/$name-build" -j 8
python3 "$scripts/measure.py" "$run/$name-build/superFastTree" "$name" r1 CUDA 16 \
  t1_5k_std_r1_T t1_5k_std_r1_S t2_L2_rvmt_r1_T t2_L2_rvmt_r1_S
python3 "$scripts/score.py" "$name"
```

Screen executables used incremental builds of the selected specialization.
Compare Newick hashes when rebuilding with a full CMake invocation.
The two LG distance patches include a 64-byte scratch alignment fix needed by
GCC 11. The final dev build excludes both trial matrices.

## Check the evidence

Run `python3 report.py` in this directory to check the recorded inputs, r1
screen deltas, selected candidate trees, backend coverage, tree hashes, Gamma
summaries and paired measurements, and regenerate the two Markdown reports.
To assemble fresh runs, place the gpu1 output tree under a separate WSL path.
Run `collect.py` in a copy of the scripts directory so the original measurements
remain available. It reads TSVs, final inference logs, CUPTI logs and trees,
and perf data, reports and trees. The paired measurements must use the same
executables as the corresponding full sweeps.

```bash
cp -r "$scripts" "$run/reports"
python3 "$run/reports/collect.py" "$gpu_run_copy" "$run"
python3 "$run/reports/report.py"
```
