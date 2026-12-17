# Reproducing the Stage 5 measurements

Use the isolated development checkout on a Linux GPU worker. The run used
GCC 11.4, CUDA 12.8.61, driver 580.159.04, CMake 4.0.2, Ninja and
Python 3.11.13. Each worker had a 20-core CPU quota, a 200 GiB cgroup
limit, 100 GiB shared memory and a GPU reporting 97,887 MiB.

The directories below refer to the benchmark harness. The executable
does not consult any of these variables. Give each worker a distinct
scratch directory. Keep the original reference trees read-only.

```sh
export LD_LIBRARY_PATH=/opt/conda/lib
export base=/personal_fast_storage/MUSCLE5-GPU/vft_opt
export repo="$base/superFastTree_zhou"
export data=/personal_fast_storage/MUSCLE5-GPU/data
export x=/dev/shm/sft_s5_replay_1
export s="$repo/benchmarks/stage5"
export TMPDIR="$x" OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=16
export CUDA_CACHE_PATH="$x/cache" PYTHONDONTWRITEBYTECODE=1
cd "$repo"
mkdir -p "$x"
nvidia-smi
ps -ef
cmake -S . -B "$x/b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120
cmake --build "$x/b" -j6
cp "$x/b/superFastTree" "$x/s9"
g++ -O3 -std=c++17 benchmarks/dev_largescale/score/fast_score_unified.cpp -o "$x/score"
ctest --test-dir "$x/b" --output-on-failure
python3 "$s/test_splits.py"
```

## Input identity

Use the GTDB release under `$data/gtdb_r232` and the r232 VFT tree
archive under `$base/gtdb_r232_vft4_ref`. The Zhou manifest, published
trees and AA/DNA matrices are under `$data/zhou2018_mbe`. The AA reference
map is in `../zhou2018/reference_map.tsv`. Gene IQ-TREE files have names
`<case>.treefile` in `/dev/shm/sft_zhou_ref_l2`.

The simulation runner reads `/dev/shm/sft_5k_panel/t2_L2_rvmt_r1`,
`/dev/shm/sft_5k_panel/t1_5k_std_r1` and
`/dev/shm/sft_large_panel/t1_77k_std`, or identically named paths
relative to `$x`. Use `true_msa_f90.afa` for T and `sm_none0_gap90.afa`
for S. The scorer also reads the matching truth tree, split bands and
taxonomic annotations. It is the repository's compiled formal-panel
scorer. The archived runs provide controls for the formal metrics.
The nt grid uses the deterministic sequence generator in `panel.py`.

## Inference and exact comparisons

Inspect `nvidia-smi` and `ps -ef` before each launch. The panel driver
records process snapshots for each cell. Run each cell once, assigning
disjoint cases or backends to the workers. Run genes on the worker with
the IQ-TREE reference files. A root ending in `-grid-runs` selects
1, 4, 16 and 32 threads. Other roots use 16 threads. All inference runs
use double precision, thread level 4 and `-gamma`. The runner chooses
WAG for GTDB, LG for all other proteins and GTR for DNA.

```sh
python3 "$s/panel.py" "$x/s9" "$x/s9-runs" CUDA bac120
python3 "$s/panel.py" "$x/s9" "$x/s9-runs" CUDA,AVX512 \
  ar53 rvmt5T rvmt5S lp5T lp5S rvmt77T rvmt77S HugA11 KatzA10 XiD4
python3 "$s/panel.py" "$x/s9" "$x/s9-runs" CUDA \
  WhelA7 NagyA1 BoroA6 WickA3 YangA8 StruA5 ShenA9 MisoA2 ChenA4
python3 "$s/panel.py" "$x/s9" "$x/s9-runs" CUDA genes
python3 "$s/panel.py" "$x/s9" "$x/s9-grid-runs" NONE,AVX2,AVX512,CUDA,AUTO \
  WhelA7__Gene_0975.aln nt WhelA7 rvmt5T
```

`monitor.py` measures wall time with a monotonic clock and peak host
RSS with `wait4`. The first workers sampled child completion every 200 ms.
Later workers waited directly and sampled RSS in a separate thread.
NVIDIA per-process memory is sampled at 100 ms, so short peaks may be
missed. The runner stops only the process it launched if a sample
reaches 179 GiB RSS or total cgroup anonymous, shared and kernel memory
reaches 187 GiB. This monitor is external to the search. The CLI never
reads its limits. Use a fresh directory to repeat a run.

To reproduce the optional phase trace, run the bac120 command in
the background on a free GPU using the same preflight checks. Set
`pid` to the PID of the panel process and `dir` to its
`$x/s9-runs/bac120/CUDA/16` directory. Start this observer as soon
as the log appears, before the G4 handoff. The observer exits with
the panel. Event times are approximate because the observer reads
the most recent memory sample after each line.

```sh
tail --pid="$pid" -n0 -f "$dir/stderr" |
  while read -r line; do
    case "$line" in
      'G4 '*|'Gamma(20)'*|'Total time:'*)
        printf '%s\\t%s\\n' "$(tail -1 "$dir/memory.tsv" | cut -f1)" "$line" ;;
    esac
  done > "$x/bac_time_s9.out"
python3 "$s/timeline.py" s9 > "$x/s9-events.tsv"
```

The analogous traces for `rotation` and `s3` use their executable
names. Concatenate the three files with one header to obtain
`bac_timing.tsv`. The extended search observer started during the
full-data pass, so its initial pilot events have no timestamps.

## Fixed-topology controls

Use one worker per control. Keep the native VFT score separate from
the score after refitting. The CLI option `-nome` disables ME topology
edits. `-mllen` requests fixed-topology length fitting. The collector
checks every nontrivial unrooted split after fitting.

```sh
for name in ar53 bac120; do
  nvidia-smi
  ps -ef
  ref="$base/gtdb_r232_vft4_ref/trees/$name.nwk"
  python3 "$s/splits.py" "$data/gtdb_r232" "$name" "$ref" >"$x/$name.vft.json"
  python3 "$s/monitor.py" "$x/vft_${name}_s9" "$x/s9" \
    -threads 16 -threads-level 4 -ext CUDA -double-precision -wag -gamma \
    -nome -mllen -nosupport -intree "$ref" "$data/gtdb_r232/${name}_msa_reps.faa"
  nvidia-smi
  ps -ef
  python3 "$s/monitor.py" "$x/refit_s9_$name" "$x/s9" \
    -threads 16 -threads-level 4 -ext CUDA -double-precision -wag -gamma \
    -nome -mllen -nosupport -intree "$x/s9-runs/$name/CUDA/16/out.nwk" \
    "$data/gtdb_r232/${name}_msa_reps.faa"
done
```

Score the archived Stage 4 ar53 tree with the same `splits.py` command
and store the result as `$x/ar53.stage4.json`. For the Stage 4 bac120
memory trace, use a separate build of `e625f07` and send the same CUDA
command to `monitor.py` with work directory `$x/bac_old`. The monitor
intentionally preserves partial traces after a memory stop.

For the CPU VFT memory replay, use a private copy of the archived
executable in `$x/vft4`. `replay.py` verifies its SHA-256 before use.
The command is `python3 "$s/replay.py" rvmt5T rvmt5S lp5T lp5S rvmt77T rvmt77S`.
The original scores and timings come from `../stage4/viral.tsv`. Keep
the memory replay as a distinct series whenever tree hashes differ.

## Diagnostic builds

`diagnostic.py` prints a patch against `e625f07`. Apply each patch in
a disposable copy of that revision, rebuilding with identical release
options. Use `raw` for one ME-SPR round and the original length floor,
`me2` for both ME-SPR rounds, `floor` for both rounds and the ML lower
bound, and `cat` to add the complete CAT warm start. The patch writes
the starting topology, the topology after the climb, the refined incumbent
and the perturbation trial. The last trial can be rejected. Only
`out` describes the selected output. Use `viral.py` with arguments
`BINARY "$x/panel-raw" CUDA rvmt5T rvmt5S lp5T lp5S rvmt77T rvmt77S`,
substituting the appropriate directory for each variant.

`probe.py` rebuilds only the GammaTree translation unit in a separate
executable. It uses the same release build and an existing output tree
from `$x/s3-runs`. It fits the same input topology and branch lengths
from four initial shapes, resetting the tree each time. These comparisons
use the serialized, rescaled tree as input. They cannot reproduce the
original in-memory joint fit exactly.

The separate single-rotation comparison retains the release objects except
for the G4 search loop. It fits full gradients from the CAT tree, makes
three NNI and SPR passes, fits the five-edge alternatives once, then
estimates final lengths, shape and support. It uses the same schedule
for all inputs and has no runtime control in the release executable.

```sh
nvidia-smi
ps -ef
python3 "$s/rotation.py"
python3 "$s/panel.py" "$x/rotation" "$x/rotation-runs" AVX512 ar53 rvmt5T rvmt5S lp5T lp5S
python3 "$s/panel.py" "$x/rotation" "$x/rotation-runs" CUDA bac120
python3 "$s/panel.py" "$x/rotation" "$x/rotation-runs" CUDA \
  rvmt77T rvmt77S ar53 rvmt5T rvmt5S lp5T lp5S
```

## Verification

```sh
nt="$x/s9-grid-runs/nt/NONE/nt.fa"
python3 - <<'PY' > "$x/rotation9.fa"
import random
rng = random.Random(922)
for i in range(220):
    print('>s'+str(i), ''.join(rng.choice('ARRNDCEQGHILKMFPSTWYV-') for _ in range(31)), sep='\n')
PY
for tool in memcheck synccheck; do
  for target in cuda_gamma cuda_likelihood; do
    nvidia-smi
    ps -ef
    compute-sanitizer --tool "$tool" --error-exitcode 96 "$x/b/$target"
  done
  nvidia-smi
  ps -ef
  compute-sanitizer --tool "$tool" --error-exitcode 96 "$x/s9" \
    -threads 4 -threads-level 4 -double-precision -ext CUDA -nt -gtr \
    -mlnni 1 -spr 0 -boot 32 -gamma -out "$x/smoke-$tool.nwk" "$nt"
  nvidia-smi
  ps -ef
  compute-sanitizer --tool "$tool" --error-exitcode 96 "$x/s9" \
    -threads 4 -threads-level 4 -double-precision -ext CUDA -lg \
    -mlnni 1 -spr 1 -boot 32 -gamma -out "$x/checked9-$tool.nwk" "$x/rotation9.fa"
done
nvidia-smi
ps -ef
cmake -S . -B "$x/san" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DUSE_NATIVE=OFF -DUSE_AVX512=OFF -DUSE_CUDA=OFF \
  -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie" \
  -DCMAKE_EXE_LINKER_FLAGS="-no-pie -fsanitize=address,undefined"
cmake --build "$x/san" -j6
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
ctest --test-dir "$x/san" --output-on-failure
nvidia-smi
ps -ef
"$x/san/superFastTree" -threads 4 -threads-level 4 -double-precision -ext NONE \
  -nt -gtr -gamma -out "$x/san-nt.nwk" "$nt"
nvidia-smi
ps -ef
"$x/san/superFastTree" -threads 4 -threads-level 4 -double-precision -ext NONE \
  -lg -gamma -out "$x/san-WhelA7__Gene_0975.aln.nwk" \
  "$data/zhou2018_mbe/single-gene_alignments/WhelA7/Gene_0975.aln"
nvidia-smi
ps -ef
"$x/san/superFastTree" -threads 4 -threads-level 4 -double-precision -ext NONE \
  -lg -mlnni 1 -spr 1 -boot 32 -gamma -out "$x/checked9-cpu.nwk" "$x/rotation9.fa"
sha256sum "$x"/checked9-*.nwk
python3 "$s/collect.py" "$x" s9 >"$x/worker.jsonl"
```

Concatenate the three workers' streams once, excluding repeated runs.
Use `python3 "$s/tables.py" < joined.jsonl` to regenerate the comparison
tables, and `python3 "$s/verify.py"` to check the recorded results.
`ledger.py` verifies that each completed Newick file matches its recorded
SHA-256 and that both likelihoods are finite. `verify.py` also checks
the original option declarations against `5a59c85`. An unmet target
returns a nonzero status.

## Earlier searches and controls

The separate `inputs.py` and `shape_results.py` scripts write the input
manifest and fixed-tree shape measurements to `$x`. The latter expects
the diagnostic outputs under `$x/shapes`. The earlier G4 schedule used
for the initial study can be reconstructed by `extended.py`. It verifies
the reconstructed translation unit against the SHA-256 of the replay
revision. The source of the one-rotation ablation comes from `rotation.py`.
The two-rotation prototype in `second.py` should reproduce the release
ar53 and rvmt5T trees. Compile the benchmark variants with the release
objects present under `$x/b`. The production executable has no switches
for these alternatives.

```sh
nvidia-smi
ps -ef
python3 "$s/extended.py"
nvidia-smi
ps -ef
python3 "$s/second.py"
python3 "$s/panel.py" "$x/second" "$x/second-runs" AVX512 ar53 rvmt5T
```

For the method-of-moments study, reconstruct `src/GammaTree.cpp` from
`extended.source()` in a disposable source copy before applying the
patch printed by `moments.py`. The fixed-topology shape trials use
the earlier trees and should be run on those same serialized inputs.

The worker-local name `s3` denotes the first extended search. `s5` added
narrow-arena fallback and extended mode coverage. `s6` bounded total
SPR visits. `s7` reduced final group padding. `s8` corrected the GTR
handoff. `s9` is the release candidate. These are executable filenames
independent of the stage numbers. The first extended panel predates
the GTR correction. `tables.py xi8.jsonl < joined.jsonl` uses the two
corrected XiD4 records in `xi8.jsonl` and writes the before and after
measurements to `gtr.tsv`. Keep these results in `extended/` and use
no correction file for the main release results.

To collect the comparisons, run `collect.py` with each variant name
and concatenate the worker streams once. Pass only `run` records
to `replicates.py rotation` or `replicates.py second` for their named
comparison tables. Use `replicates.py repeats` for the 108-cell replay
and `replicates.py final_runs` for the 119-cell replay. Grid records
in a replay stream produce `grid_final.tsv`. The capacity grid is
a concatenation of the three tab-separated files produced by
`ledger.py "$x/s5-grid-runs" "$x/grid-worker.tsv"`, retaining one
header. The extra grid and replay tables are archived in `extended/`.
The names `grid_final.tsv` and `final_runs.tsv` there refer to the last
extended search, before switching to the two-rotation search.

Review `report.py` after regenerating tables. The measured sections
are derived from the tables. The diagnostic discussion and interpretation
are specific to these runs. Use `verify.py` in the checkout for an
offline check of the recorded results, including executable output
hashes, fixed-topology controls and threshold checks.
