# CUDA joining microbenchmark

The baseline already recycles internal profiles. At most ⌊N/2⌋ live
internal nodes can coexist because each owns at least two distinct leaves.
One extra slot holds the parent until its children have contributed to the
out-profile update. At 510,871 unique leaves and 396 columns this gives
255,436 × 396 × 176 bytes, or **16.58 GiB**. With all slots in VRAM,
`CudaJoining::Storage` requests 16.90 GiB at this size with m = 715.
These are allocation estimates. They exclude the CUDA context and other
phases.

Stage 3 allocates the fixed buffers first, then limits the resident slots
to the smaller of 20 GiB and 75% of the remaining free VRAM. It places
any remaining slots in pinned, mapped host memory. The allocator takes a
device slot first, including after one or both children become recyclable.
Mapped slots require PCIe access when the live profiles exceed device
capacity. How often that happens depends on join order and free VRAM.

Stage 3 computes the incremental out-profile update in the join kernel.
On resets one warp processes a site in active-node order. Each amino acid
has a separate accumulator and lane 20 sums the weights. Batches below
2,048 pairs use site parallelism to keep more warps active. The previous
threshold was 512 pairs.

## Measurements

The [raw trials](wsl.tsv) compare Stage 2 with the Stage 3 kernel changes
before the mapped overflow allocation was added (`CudaOperations.cu`
blob `f2e546a`). They use 4,096 synthetic leaves, 395 columns and a
fixed random seed on an RTX 4070 Laptop GPU in WSL with NVCC 12.8.93.
The host was also running CPU benchmarks and builds. Each row below gives
the median of six trial means in microseconds per operation. Trial order
alternated between builds. Each case had one warm-up. Joins ran as a
stream with a final synchronization. Queries include transfers and waits.

| Operation | Stage 2 µs | Stage 3 µs | Ratio |
|---|---:|---:|---:|
| Join, incremental update | 49.99 | 26.55 | 1.88× |
| Join, full reset | 5,878.12 | 1,385.61 | 4.24× |
| Two rows × 100 | 310.32 | 279.14 | 1.11× |
| Two rows × 278 | 979.08 | 520.24 | 1.88× |
| Two rows × 714 | 1,258.97 | 904.12 | 1.39× |
| Two rows × 2,546 active nodes | 1,747.60 | 1,877.47 | 0.93× |
| 96 × 192 | 4,585.01 | 4,990.55 | 0.92× |

Both builds used the same kernel for the 100-column case and the two
largest batches. Those controls ranged from 0.92× to 1.11×. The middle
two queries changed dispatch. These measurements cover isolated operations
and cannot establish a whole-tree speedup.

All twelve runs produced the same 411,328 bytes of query results
across the five shapes. The script compares the bytes directly after each
pair and records SHA-256. The expanded `cuda_joining` test separately
checks both GPU paths against the host, including slot reuse, missing
sites, resets and weights of zero and one.

From the repository root with `nvcc` on PATH, run

```bash
mkdir -p /tmp/sft3join
bash benchmarks/dev_largescale/joining/measure.sh /tmp/sft3join/comparison sm_89 > /tmp/sft3join/paired.tsv
```

The script reads the Stage 2 source blob from Git, uses the current headers
for both builds and writes binaries and query bytes to the scratch path.
It measures the current working copy, including the mapped allocation code.

## Mapped profile verification

The WSL unit test passed three times with the final implementation on
the same GPU and toolchain. The unmodified build used all 49 device slots.
Two scratch builds set the pool budget to seven slots and zero slots,
respectively. Each run matched host distances byte for byte at the initial
state and after every third join through join 93.
The test forces slot reuse and resets, uses both distance kernels and
includes all-gap sites. This tests arithmetic and slot selection at small
scale. It does not measure the cost of large mapped allocations.

```bash
d=/tmp/sft3join/mapped
mkdir -p "$d"
source_file=src/operations/CudaOperations.cu
sed 's/20ULL << 30/7ULL * l * sizeof(CudaSite)/' "$source_file" > "$d/seven.cu"
sed 's/20ULL << 30/0ULL/' "$source_file" > "$d/zero.cu"
flags=(-std=c++17 -O3 -arch=sm_89 --fmad=false -Xcompiler=-ffp-contract=off -Isrc/operations)
nvcc "${flags[@]}" -c tests/cuda_joining.cu -o "$d/test.o"
for file in "$d/seven.cu" "$d/zero.cu" "$source_file"; do
    nvcc "${flags[@]}" "$d/test.o" "$file" -o "$d/check"
    "$d/check"
done
```
