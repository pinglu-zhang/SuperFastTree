# Reproduce the Stage 6 panel

## Worker setup

Use the isolated development checkout and a separate Linux tmpfs on each worker. All three workers reported an Intel Xeon Platinum 8558P, a quota of 2,000,000 CPU microseconds per 100,000 microseconds, 200 GiB of cgroup memory, 100 GiB of tmpfs, compute capability 12.0 and 97,887 MiB of GPU memory. The build used GCC 11.4, CUDA 12.8.61, CMake 4.0.2, Ninja, driver 580.159.04 and Python 3.11. These variables configure the harness, toolchain and OpenMP runtime. The program has no new configuration input.

```sh
export LD_LIBRARY_PATH=/opt/conda/lib
cd /personal_fast_storage/MUSCLE5-GPU/vft_opt/superFastTree_zhou
export data=/personal_fast_storage/MUSCLE5-GPU/data
export x=/dev/shm/sft_s6_replay
export s="$PWD/benchmarks/stage5" E="$PWD/benchmarks/stage6"
export TMPDIR="$x" CUDA_CACHE_PATH="$x/cache" OMP_NUM_THREADS=16
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE
nvidia-smi
ps -ef
mkdir -p "$x"
cmake -S . -B "$x/b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_AVX512=ON -DUSE_CUDA=ON -DCUDA_ARCH=120
cmake --build "$x/b" -j8
cp "$x/b/superFastTree" "$x/v6"
g++ -O3 -std=c++17 benchmarks/dev_largescale/score/fast_score_unified.cpp -o "$x/score"
```

The main panel and grid use `f6d7862` (`v6`). The 510K retry, wide CPU controls against the new executable, second grid, repeat of all ten large backend pairs and second validation use `111f4d5` (`v7`). The latter changes only the CUDA derivative storage policy and its test. Save a copy of the build as `$x/v7` after rebuilding at that revision. The harness and reports come from the evidence commit. For reproduction, retain the harness files while building the named revisions in the isolated checkout. The executable digests may differ between CUDA compilations. The archived controls are isolated Stage 5 scratch binaries matching [Stage 5 run hashes](../stage5/runs.tsv). Their worker-local names are `base` on gpu2 and gpu3 and also `s9` on gpu3 for the additional CPU comparison. The original stage used the same release build configuration. The two intermediate revisions `4282ef4` and `e145b2f` used the same configuration and are called `v4` and `v5` in trial records. Keep the different executables separate. To repeat a build from source in this checkout, build the corresponding revision before moving to the next revision, and save its executable in the worker scratch directory. A freshly built control can have a different binary hash. Check this against the documented source revision before updating the archived-binary assertion in the verifier.

## Datasets and timing

The immutable input inventory for the main panel and the grid is [Stage 5 inputs](../stage5/inputs.tsv). The Stage 6 exporter rehashes the actual executable, tree and alignment for every inference. It also hashes the ordered stderr lines beginning with `G4 `, including their line endings, to compare search traces within the new panel and against the fresh controls. [truth.tsv](truth.tsv) records the new LucaProt inputs and the rechecked non-Zhou reference files. [Stage 5 panel.py](../stage5/panel.py) selects the alignment and scores each run. Both rounds use the same unrooted split comparison, the same Zhou reference map and the same simulation scorer. The Zhou reference file digests are checked for each scored run. The scorer reads the reference tree, the RVMT annotation table in its parent directory or the LucaProt leaf metadata and backbone splits.

The GTDB and Zhou files are under `$data/gtdb_r232` and `$data/zhou2018_mbe`. On gpu3 the 90 fixed IQ-TREE references are named `<case>.treefile` in `/dev/shm/sft_zhou_ref_l2`. Use the simulation directories `sft_5k_panel/t2_L2_rvmt_r1`, `sft_5k_panel/t1_5k_std_r1` and `sft_large_panel/t1_77k_std` under `/dev/shm` or under `$x` as in [viral.py](../stage5/viral.py). The large LucaProt files resolve directly under the simulation data root in [luca.sh](luca.sh). The nucleotide grid input is generated deterministically by the Stage 5 harness.

Run each benchmark queue sequentially per server after checking `nvidia-smi` and `ps -ef`. The harness repeats those checks before individual inferences. Only the low-thread CPU grid cells overlap on one worker. Each inference uses `-threads-level 4 -double-precision -gamma`. The protein model is WAG for GTDB and LG elsewhere. Nucleotides use `-nt -gtr`. The main runs use 16 threads. [monitor.py](../stage5/monitor.py) records elapsed process time, wait4 peak host RSS and a 100 ms per-PID VRAM sample. It excludes subsequent scoring. The external monitor stops the child if RSS reaches 179 GiB or the sampled anonymous, shared and kernel memory reaches 187 GiB. The low-thread grid measures determinism only.

## Run the inference queues

Use a fresh scratch directory for a new timing series. A complete cell is reused if its saved binary and output digests match. The commands below are grouped by worker and assume the executables described above. Diagnostic trials are kept separate from the final panel.

### gpu1

```sh
python3 "$s/panel.py" "$x/v4" "$x/v4-runs" CUDA bac120
python3 "$E/grid.py" v6 low
bash "$E/luca.sh" t3_global_510k_std "$x/v7" "$x/lp510_final"
python3 "$E/collect_runs.py" "$x" gpu1 v6 trial/v4/bac120 lp510_final > "$x/gpu1.jsonl"
python3 "$E/grid.py" v7 low
python3 "$E/collect_runs.py" "$x" gpu1 v7 > "$x/recheck1.jsonl"
python3 "$s/panel.py" "$x/v7" "$x/v7-pairs" CUDA,AVX512 rvmt77S
python3 "$E/collect_runs.py" "$x" gpu1 pairs > "$x/pairs1.jsonl"
```

The first 510K attempt using `v6` was stopped at the monitor's RSS guard before the output was complete. [memory_stop.tsv](memory_stop.tsv) records it separately. The commands above reproduce the completed search. For [events510.tsv](events510.tsv) and [activity510.tsv](activity510.tsv), use the same two observers described for bac120 below, with the run directory `$x/lp510_final` and the inference PID. The saved 510K samples start 116.79 s into the run. All G4 events are included. Reported peak RSS and VRAM come from the full run monitor, independently of these five-second observations.

### gpu2

```sh
python3 "$s/panel.py" "$x/v4" "$x/v4-runs" CUDA ChenA4 ShenA9
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" CUDA ChenA4 ShenA9 MisoA2 YangA8 NagyA1 BoroA6 WickA3 StruA5
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" CUDA,AVX512 ar53 HugA11 KatzA10 XiD4
bash "$E/checks.sh"
python3 "$E/grid.py" v6 device
bash "$E/profile.sh"
python3 "$E/check_summary.py" "$x"
bash "$E/luca.sh" t3_global_species90_std "$x/v6" "$x/lp161_final"
bash "$E/luca.sh" t3_global_510k_std "$x/base" "$x/lp510_base"
python3 "$E/grid.py" v6 high
python3 "$E/collect_runs.py" "$x" gpu2 v6 trial/v4/ChenA4 trial/v4/ShenA9 lp161_final lp510_base > "$x/gpu2.jsonl"
python3 "$E/grid.py" v7 device
python3 "$E/grid.py" v7 high
python3 "$E/collect_runs.py" "$x" gpu2 v7 > "$x/recheck2.jsonl"
python3 "$s/panel.py" "$x/v7" "$x/v7-pairs" CUDA,AVX512 ar53 KatzA10 HugA11 XiD4
python3 "$E/collect_runs.py" "$x" gpu2 pairs > "$x/pairs2.jsonl"
```

### gpu3

```sh
python3 "$E/truth_inputs.py" > "$x/truth.tsv"
cmp "$x/truth.tsv" "$E/truth.tsv"
bash "$E/luca.sh" t3_global_species90_std "$x/v4" "$x/lp161"
bash "$E/luca.sh" t3_global_species90_std "$x/base" "$x/lp161_base"
for build in v4 v5 base; do
    python3 "$s/panel.py" "$x/$build" "$x/$build-runs" AVX512 rvmt5T
done
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" CUDA WhelA7 rvmt77T rvmt77S rvmt5T rvmt5S lp5T lp5S
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" CUDA genes
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" AVX512 rvmt77T rvmt77S rvmt5T rvmt5S lp5T lp5S
python3 "$s/panel.py" "$x/v6" "$x/v6-runs" CUDA bac120
python3 "$E/collect_runs.py" "$x" gpu3 v6 base trial/v4/rvmt5T trial/v5/rvmt5T lp161_base trial/lp161 > "$x/gpu3.jsonl"
cp "$x/base" "$x/s9"
bash "$E/checks.sh"
python3 "$E/check_summary.py" "$x"
python3 "$E/wide_cpu.py"
python3 "$E/collect_runs.py" "$x" gpu3 wide > "$x/paired.jsonl"
python3 "$s/panel.py" "$x/v7" "$x/v7-pairs" CUDA,AVX512 rvmt77T rvmt5T rvmt5S lp5T lp5S
python3 "$E/collect_runs.py" "$x" gpu3 pairs > "$x/pairs3.jsonl"
```

To record bac120 landmarks, run [landmarks.sh](landmarks.sh) with the run directory and the live panel PID as arguments once the inference has opened its stderr log. It timestamps new lines using the latest sample in the memory trace. Delivery and sampling each have about 0.2 s granularity. Differences of these landmarks are approximate. For the final run, start `python3 "$E/activity.py" "$x/v6-runs/bac120/CUDA/16" > "$x/activity.tsv"` alongside the panel invocation. It finds the exact inference command, samples total GPU activity and memory every five seconds, and measures process CPU seconds per elapsed second. The phases in that trace are delimited by stderr messages. Sampling includes CUDA context and scheduling effects. The measured phases come from the executable. The Stage 5 `ml_nni` timer includes CAT refinement and G4 search.

## Verification

Bring the nine JSONL files together on one Linux worker. Copy the two 510K observer files from gpu1 into `$E`. Save the first bac120 trace from gpu1 as `trial_landmarks.tsv` and the test summary from the second build on gpu3 as `tests_after_qp.tsv`. Save the final bac120 traces from gpu3 as `activity.tsv` and `landmarks.tsv`, and the validation summaries from gpu2 as `tests.tsv` and `kernels.tsv` under `$E`. The first command below regenerates the tables and records for a new full series. The second reads and checks the committed evidence without rerunning inference. The verifier expects Git history including `52c5e46`, the original Stage 5 tables and Python assertions enabled.

```sh
python3 "$E/verify.py" "$x/gpu1.jsonl" "$x/gpu2.jsonl" "$x/gpu3.jsonl" "$x/paired.jsonl" "$x/recheck1.jsonl" "$x/recheck2.jsonl" "$x/pairs1.jsonl" "$x/pairs2.jsonl" "$x/pairs3.jsonl"
python3 "$E/verify.py"
git diff --exit-code 52c5e46..dev -- src/Options.h main.cpp
```

[checks.sh](checks.sh) runs the CUDA release CTests, the split scorer tests, Compute Sanitizer with a nonzero error exit code, ASan plus UBSan with leak detection, and a separate CPU-only AVX2 build without native tuning. The sanitized and AVX2 CPU CLIs run the full gene and nucleotide cases and a seeded protein case. The two Compute Sanitizer CLI probes use the same protein case and a shorter nucleotide search. [check_summary.py](check_summary.py) verifies saved logs and smoke hashes. It writes `tests.tsv` and, when profiling data are present, `kernels.tsv` to the worker directory. The Nsight Compute probes time the first matching launch on the small gene. Their replay times do not enter any end-to-end benchmark.
