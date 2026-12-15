# CUDA allocation probe

This standalone program exercises the production CUDA allocation paths with
synthetic one-hot profiles. It checks indexing, live storage and transfers.
Only a complete tree run can establish the application's peak VRAM, host
memory, accuracy and wall time.

Run from the repository root with a scratch path, CUDA architecture,
leaf count, alignment length and top-hit width. Use the number of unique
sequences for the closest comparison to a tree run. Using all input rows
assumes no deduplication. The default width is the nearest integer to
the square root of the leaf count.

```sh
# Small WSL smoke test with nvcc on PATH
mkdir -p /tmp/sft3ml
bash benchmarks/dev_largescale/memory/run.sh /tmp/sft3ml/memory sm_89 33 17 6 \
    >/tmp/sft3ml/probe.tsv 2>/tmp/sft3ml/probe.log

# gpu1, after checking free VRAM and host resources
work=/dev/shm/sft_large_work
mkdir -p "$work"
nvidia-smi
ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head
bash benchmarks/dev_largescale/memory/run.sh "$work/memory" sm_120 510871 396 715 \
    >"$work/ml510.tsv" 2>"$work/ml510.log"
```

The script logs the source revision, file hashes, compiler, load and binary
hash to stderr. A successful run exits zero after the `ml_released` row.
It uses NVIDIA's CUDA runtime and GNU linker wrapping on Linux.

## What the probe exercises

* **NJ** reads the last element of a full seed batch. It joins disjoint
  leaf pairs until every regular internal slot is occupied, writes the
  temporary final slot, then reuses a freed slot. Known inner products
  check both the temporary and recycled profiles. The NJ engine goes out
  of scope before ML begins.
* **CAT** allocates the normal 20-rate engine, writes distinct values to
  the first and last allocated rows and both sides of the device/host
  boundary when present, then retrieves them in reverse order.
* **Quartets** keep CAT alive and use the default double-precision protein
  queue width. The requested up-profile count grows from one below the
  nominal 1 GiB row limit to one above it, capped by the leaf count.
  This synthetic growth tests a near-full old and new device buffer when
  memory permits. Earlier spill to mapped RAM can reduce device overlap.
  Two retained ancestors and the last new slot feed exact one-hot results
  back into the first and last downward rows. The support engine also
  verifies one row of 1,000 bootstrap votes.

The default downward and NJ profile limits are the smaller of 20 GiB and
75% of free device memory at allocation. The upward limit is the smaller of
1 GiB and 25% of then-free memory. Workspace, codes, scratch and CUDA
context use additional space. At 510,871 × 396 a single uniform sweep
would need about 16.58 GiB before site tiling. A full CAT array is about
30.15 GiB, so even at the maximum device budget roughly 10.15 GiB of the
CAT array lives in pinned host RAM. Lower free VRAM increases that amount.
No full likelihood sweep, ME pass, real tree traversal or timed inference
is performed here. The probe does not recreate topology-dependent ancestor
counts, arbitrary growth histories, CPU profiles or tree-search data.

## Interpreting the TSV

| Fields | Meaning |
| --- | --- |
| `free_B`, `device_delta_B` | Synchronized CUDA free memory and its signed decrease from the warm-context baseline. These values include changes by other processes and may miss transient allocations. |
| `cuda_live_B`, `cuda_peak_B` | Live and peak requested bytes from wrapped `cudaMalloc` and `cudaFree` calls, including overlap during growth. These exclude context overhead, allocation rounding and driver-internal storage. |
| `pinned_live_B`, `pinned_peak_B`, `mapped_live_B` | CUDA host-allocation totals and the mapped subset. Mapped bytes are already included in pinned bytes. |
| `rss_peak_KiB` | Process-lifetime Linux `getrusage` high-water mark. This includes host pages charged to the probe and carries forward across phases. |
| `cat_resident_rows`, `up_slots` | Actual device CAT row capacity and requested ancestor slots. Zero denotes an absent bank. |

Allocation peaks restart after `nj_released`. Divide byte counts by 2³⁰
for GiB. Both release rows require zero live wrapped bytes. The small WSL
run in [wsl.tsv](wsl.tsv) checks the probe and its counters only.

## Full-size allocation check

The [gpu1 probe](ml510.tsv) ran with 510,871 rows, 396 columns and m = 715
on the [recorded build and host load](ml510.log). It started with 26.76 GiB
free after context creation. NJ allocated 16.90 GiB, filled its slots and
recycled one. The CAT array held 338,933 rows on device and 171,938 rows in
mapped host memory. Growing the ancestor bank from 16,945 to 16,947 slots
set the tracked device high-water mark at 24,301,334,980 bytes (22.63 GiB).
The pinned host high-water mark was 10,948,276,076 bytes (10.20 GiB).
Both release checks returned to zero. The input dimensions here include
every sequence, before the application's duplicate removal.
