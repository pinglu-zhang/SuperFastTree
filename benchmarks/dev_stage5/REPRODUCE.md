# Stage 5 replay

## Scope

Use the shared dev checkout under `/personal_fast_storage/MUSCLE5-GPU/vft_opt/superFastTree_dev`. Run the shell commands on the indicated servers only. The two machines share the checkout and the GPFS build directory. The RAM disks are per machine. Work in a fresh experiment directory when rerunning an existing name. The measurement helper opens logs exclusively and the panel script checks the binary hash before it accepts any existing result.

The starting Stage 4 source has local commit `9a79b71`, server commit `a33a52b` and Git source tree `e34073201bda1466560b980554996b2111242773`. The completed Stage 4 evidence is in [the preceding directory](../dev_stage4/). Its source tree is unchanged. Stage 5 has local commit `7823299`, server commit `94b3f43` and source tree `ee77eebce79ece432159c0591d11fe87b938500d`. Build paths can affect executable hashes. The results record each measured executable separately.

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

## Dedicated gpu3

The profiled baseline precedes optimization. Keep builds and other compute outside timed runs. Allow one benchmark process at a time. The release path is on the RAM disk. The following steps reproduce the final measurements, omitting intermediate development builds.

```bash
h=/dev/shm/sft_s5_build
mkdir -p "$h" "$b/s5"
export TMPDIR=$h
bash "$e/base.sh" > "$b/s5/baseline.log" 2>&1
python3 "$e/profile.py" base stage4-gpu3-t3_global_510k_std-T-CUDA-16
bash "$e/phase.sh" "$h/stage4" "$b/s5/base161" "$h/trees/base161.nwk" CUDA \
  /dev/shm/sft_large_panel/t3_global_species90_std/true_msa_f90.afa nj > "$b/s5/compare3.log"
bash "$e/build.sh" final 14 "$h" > "$b/s5/build3.log" 2>&1
ctest --test-dir "$h/final" --output-on-failure > "$b/s5/test3.log" 2>&1
bash "$e/checkpoint.sh" > "$b/s5/checkpoint.log" 2>&1
cmp "$h/trees/base161.nwk" "$h/trees/nj.nwk"
python3 "$e/queue_panel.py" gpu3 cross 0T/D 0S/D 1T/D 1S/D > "$b/s5/cross.log" 2>&1
bash "$e/large.sh" > "$b/s5/large.log" 2>&1
python3 "$e/cross_grid.py" > "$b/s5/cross3.log" 2>&1
python3 "$e/archive.py" gpu3 > "$b/s5/verify3.txt"
```

The [checkpoint commands](checkpoint.sh) measure NJ alone, save the tree, run ME from it and start an isolated ML round from the ME tree. Reading a saved Newick can round branch lengths. We compare each checkpoint run only against another run starting from the same file. Reported end-to-end timings and accuracy always use fresh full searches. The [panel script](queue_panel.py) indexes the existing Stage 4 case list and appends the stress case. C and A request CUDA and AVX-512. D omits the extension switch. R selects the Stage 4 reference binary. P enables both profilers. These labels belong solely to the benchmarking scripts.

## Shared gpu1

The smaller checks may overlap the dedicated queue. The only jobs sharing the host are correctness runs. Their wall times are unsuitable for a clean scaling comparison. The sanitizer executable uses ASan and UBSan with leak detection enabled. CUDA memcheck covers the NJ and quartet tests.

```bash
bash "$e/host.sh" cpu san > "$b/s5/host.log" 2>&1
bash "$e/build.sh" final 5 "$b/s5" > "$b/s5/release.log" 2>&1
bash "$e/verify.sh" final > "$b/s5/test-final.txt" 2>&1
bash "$e/correctness.sh" > "$b/s5/check.log" 2>&1
python3 "$e/archive.py" gpu1 > "$b/s5/verify1.txt"
```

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

## Rebuild tables from saved results

After both server-side file checks finish, run on gpu1. The coverage check verifies panel membership, byte parity, separate host builds, phase completeness and nonoverlap in the formal queue. The logs include input, binary and prediction SHA-256, GPU process listings, standard error, scores, profile summaries and test output. Temporary trees and raw perf binaries are excluded.

```bash
python3 "$e/aggregate.py"
python3 "$e/coverage.py" > "$b/s5/coverage.txt"
python3 "$e/archive.py" archive
```

To replay the tables without the RAM disks, unpack the Stage 5 log archive to a fresh directory on an authorized server and pass its path to `aggregate.py`. Then run `coverage.py`. Keep the sibling Stage 4 tables in place.

The second grid runs on gpu3 after the last timed job and before verifying RAM-disk files. It reuses the four AUTO records. It can overlap independent correctness checks within this final grid. Their wall times are excluded from all performance comparisons.
