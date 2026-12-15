# Stage 5 replay

## Scope

Use the shared dev checkout under `/personal_fast_storage/MUSCLE5-GPU/vft_opt/superFastTree_dev`. Run the shell commands on the indicated servers only. The two machines share the checkout and the GPFS build directory. The RAM disks are per machine. Work in a fresh experiment directory when rerunning an existing name. The measurement helper opens logs exclusively and the panel script checks the binary hash before it accepts any existing result.

The starting Stage 4 source has local commit `9a79b71`, server commit `a33a52b` and Git source tree `e34073201bda1466560b980554996b2111242773`. The completed Stage 4 evidence is in [the preceding directory](../dev_stage4/). Its source tree is unchanged. The first measured Stage 5 build has local commit `7823299`, server commit `94b3f43` and source tree `ee77eebce79ece432159c0591d11fe87b938500d`. The final source has local commit `bc67c18`, server commit `4e6264b` and source tree `1f769e5e204623856d244153e95b51eef7b6a12e`. Build paths can affect executable hashes. The results record each measured executable separately.

## Shared inputs and dependencies

Run at the checkout root. Both machines need their own pre-staged `/dev/shm/sft_5k_panel` and `/dev/shm/sft_large_panel`. Only the input alignments, ground truth and scoring metadata are used. No upstream predictions enter inference or scoring.

```bash
set -eu
b=$(realpath ../build_dev)
e=$PWD/benchmarks/dev_stage5
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$b/s5"
git branch --show-current
git rev-parse HEAD:src
nvidia-smi
```

This experiment reuses the frozen Stage 4 CUDA executable at `$b/s4/final/superFastTree`, its private Linux perf launcher at `$b/s4/tools/perf`, and the [Stage 3 scorer](../dev_largescale/score/fast_score_unified.cpp) and [CUPTI library](../stage_gpu/kernel_profile.cpp) under `$b/s3`. The SHA-256 of the original Stage 4 executable is in [frozen.sha256](../dev_stage4/frozen.sha256). The original Stage 4 predictions used as references are JSON records in `$b/s4/formal`. The same records are preserved in the Stage 4 log archive. If the tools need rebuilding in a fresh server workspace, use the [Stage 3 tool commands](../dev_largescale/REPRODUCE.md). The code builds with CMake, Ninja, the host AVX-512 implementation and CUDA architecture 120.

## Rebuild the tables from the archive

This is the fastest replay. The Python scripts use the supplied log directory in place of the live measurement directory. The repository needs the sibling Stage 4 scripts and tables. No inference, scoring or GPU allocation is required. Run in the shared dev checkout on gpu1.

```bash
a=$(mktemp -d "$b/s5/replay.XXXXXX")
tar -xzf "$e/logs.tar.gz" -C "$a"
for step in aggregate balance rounds checks; do python3 "$e/$step.py" "$a"; done
python3 "$e/coverage.py" "$a"
```

## Reproduce the measurements

The two builds used the same 16-thread release options. For a full replay, use fresh scratch and GPFS measurement paths. Read the binaries and tools above from their original locations. The paths below assume the original server directory layout. All scripts run from the dev checkout unless a subshell changes directory.

Extract the first source to private GPFS scratch once on gpu1. The server commit used here corresponds to local commit `7823299`. This leaves the deployable dev source in place. Both machines use the archive for the first build. The scheduler and cache probes copy the source used by that build from its Ninja recipe.

```bash
first=$b/s5/first-src
mkdir "$first"
git archive 94b3f43 | tar -xC "$first"
```

### gpu1 controls and experiments

Use the shared host for the tests and smaller correctness runs while the dedicated host times the large searches. The coverage script checks every requested backend and thread count. The extra three 10K grids include their six earlier CUDA records. The initial isolation probes each replace one translation unit. Build them before the dedicated trial invocations. Run the 10K trial after the first full medium grid.

```bash
(cd "$first"; bash "$e/build.sh" final 5 "$b/s5") > "$b/s5/release.log" 2>&1
bash "$e/verify.sh" final > "$b/s5/test-final.txt" 2>&1
nice -n 18 python3 "$e/share_probe.py" > "$b/s5/share-build.log" 2>&1
nice -n 18 python3 "$e/cache_probe.py" > "$b/s5/cache-build.log" 2>&1
bash "$e/correctness.sh" > "$b/s5/check.log" 2>&1
nice -n 16 python3 "$e/medium.py" > "$b/s5/medium.log" 2>&1
bash "$e/host.sh" cpu san > "$b/s5/host.log" 2>&1
python3 "$e/archive.py" gpu1 > "$b/s5/verify1.txt"
nice -n 16 bash "$e/share_small.sh" > "$b/s5/share-small.log" 2>&1
```

### gpu3 baseline, first build and ablations

Use the dedicated server serially. The `base` measurement launches the frozen binary with perf and CUPTI. The checkpoint series ends after NJ, re-reads the serialized tree for ME, then starts a single ML round from the ME tree. Reading Newick can round branch lengths. The comparisons always use the same guide as the corresponding control. All reported end-to-end runs start with the alignment.

```bash
first=$b/s5/first-src
h=/dev/shm/sft_s5_build
mkdir -p "$h"
export TMPDIR=$h
bash "$e/base.sh" > "$b/s5/baseline.log" 2>&1
python3 "$e/profile.py" base stage4-gpu3-t3_global_510k_std-T-CUDA-16
bash "$e/phase.sh" "$h/stage4" "$b/s5/base161" "$h/trees/base161.nwk" CUDA \
  /dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa nj > "$b/s5/compare3.log"
(cd "$first"; bash "$e/build.sh" final 14 "$h") > "$b/s5/build3.log" 2>&1
ctest --test-dir "$h/final" --output-on-failure > "$b/s5/test3.log" 2>&1
bash "$e/checkpoint.sh" > "$b/s5/checkpoint.log" 2>&1
cmp "$h/trees/base161.nwk" "$h/trees/nj.nwk"
python3 "$e/queue_panel.py" gpu3 cross 0T/D 0S/D 1T/D 1S/D > "$b/s5/cross.log" 2>&1
bash "$e/large.sh" > "$b/s5/large.log" 2>&1
```

The [panel script](queue_panel.py) indexes the existing Stage 4 case list and appends the stress case. C and A request CUDA and AVX-512. D omits the extension switch. R selects the frozen Stage 4 binary. P enables both profilers. These labels belong solely to the benchmark scripts. Each measurement records the input, executable and prediction SHA-256, component timers, child RSS, process VRAM and score. The scoring process runs after the measurement.

The [first series](large.sh) runs 13 formal measurements. The share and cache probes use the same guide as the ML checkpoint. A blocking file lock serialized the probes in the original experiment. The initial three shares and AVX-512 control ran before the cache variants. The last share ran just after the cache variants. The direct replay groups the four shares and the control together. Probe timings count overlapping CPU and GPU work independently. The master can also take CPU tasks after completing its GPU work. The cache probe reports the occupancy limit from the CUDA runtime. The complete 77K validation then runs from the original alignment. The old binary supplies three missing 510K predictions.

### Final scheduler and release validation

On gpu1, retain the initial correctness series and rebuild the release. This step can overlap the frozen 510K reference jobs on gpu3. CUDA memcheck covers the NJ and quartet tests. The sanitizer build uses ASan, UBSan and leak detection for its CTests and full 5K run.

```bash
python3 "$e/retain.py" gpu1 > "$b/s5/saved1.log"
nice -n 8 bash "$e/release1.sh" > "$b/s5/release1.log" 2>&1
bash "$e/inspect.sh"
```

On gpu3, retain the first series and rebuild on the RAM disk. The final 17 formal searches are serial with adjacent CPU and CUDA runs for every pair. A separate instrumented repeat measures 510K TrueMSA. Separate perf runs compare CPU top hits and NJ. Only after these timings finish does the second server run its entire parallel correctness grid. The grid wall times do not enter the dedicated performance comparisons.

```bash
bash "$e/transition.sh" > "$b/s5/transition.log" 2>&1
bash "$e/avx161.sh" > "$b/s5/avx161.log" 2>&1
python3 "$e/cross_grid.py" > "$b/s5/cross3.log" 2>&1
python3 "$e/archive.py" gpu3 > "$b/s5/verify3.txt"
```

After both server-side verification files are present, run on gpu1. The archive excludes generated trees, build products and raw perf data.

```bash
python3 "$e/aggregate.py"
python3 "$e/coverage.py" > "$b/s5/coverage.txt"
for step in balance rounds checks; do python3 "$e/$step.py"; done > "$b/s5/checkpoint-verify.txt"
python3 "$e/archive.py" archive
```

In [round records](profiles/ml_rounds.tsv), the observed duration starts at the progress banner. The end-to-end interval starts at the preceding completion line and includes intervening work, including reattachment. Empty intervals indicate a missing progress banner or the first round.

## Kernel experiment

The [matrix experiment](matrix.cu) uses a seeded asymmetric matrix and exercises fixed query shapes. Extract the frozen source with `git archive` from the respective Stage 4 commit. Apply each compressed patch in [profiles](profiles/) to a separate copy of that source. The hybrid variant contains separate device arrays for metadata and a four-row leaf kernel. The layout variant adds a second transposed representation for the neighborhood transfer. Its extra memory had no consistent benefit over Stage 4. The precompiled experiments were timed serially on gpu3. The SHA-256 covers the raw output of every shape including exact weight sums.

```bash
for variant in s4src hybrid layout; do
    folder=$b/s5/$variant
    mkdir -p "$folder"
    git archive a33a52b src | tar -xC "$folder"
    if [[ $variant != s4src ]]; then
        patchname=$variant
        if [[ $variant == layout ]]; then patchname=packed; fi
        gzip -dc "$e/profiles/$patchname.patch.gz" | (cd "$folder" && patch -p1)
    fi
    bash "$e/matrix.sh" "$b/s5" "$variant" "$folder/src"
done
bash "$e/micro.sh" s4src hybrid layout > "$b/s5/micro3.log"
```
