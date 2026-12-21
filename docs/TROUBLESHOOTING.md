# Troubleshooting & FAQ

---

## Common Issues & Fixes

### 1. `Illegal instruction (core dumped)` when moving binary between servers
- **Cause**: Built with default `-DUSE_NATIVE=ON` (`-march=native`) on a newer CPU (e.g., AVX-512) and run on an older AVX2 node.
- **Fix**: Rebuild with `-DPORTABLE=ON`:
  ```bash
  cmake -B build -DPORTABLE=ON && cmake --build build -j"$(nproc)"
  ```

### 2. `No CUDA compatible device found` or CUDA runtime errors on GPU
- **Cause**: `-ext CUDA` was requested without a visible CUDA device, or the binary was built for a different `CUDA_ARCH` than the runtime GPU (e.g., built with default `CUDA_ARCH=80` and run on a newer Blackwell `sm_120` or older Turing `sm_75` GPU without matching PTX/SASS).
- **Fix**:
  - Check `nvidia-smi --query-gpu=name,compute_cap --format=csv`.
  - Rebuild with matching `-DCUDA_ARCH=<SM>` (or `-DPORTABLE=ON -DUSE_CUDA=ON -DCUDA_ARCH="75;80;86;89;90;120"`).
  - Or explicitly run on CPU with `-ext AVX2` (or `-ext AVX512`).

### 3. `memory mapping fails` when using `-disk-dynamic-computing`
- **Cause**: Linux `vm.max_map_count` limit exceeded by dynamic memory-mapped files.
- **Fix**: Check the system limit with `sysctl vm.max_map_count` and pass `-disk-dynamic-limit <N>` set slightly below that limit (leaving margin for shared libraries and runtime mappings).

### 4. Sequence names with colons (`:`), spaces, or parentheses get truncated in Newick output
- **Cause**: Unquoted FASTA headers containing Newick metacharacters (e.g., `seq1:75-340`) are split at the first whitespace or break unquoted Newick syntax.
- **Fix**:
  - Pass **`-quote`** for FASTA/FASTQ inputs (quotes names in output Newick; note `SuperFastTree` cannot read quoted names back in via `-intree`), **or**
  - Sanitize IDs reversibly before alignment/tree inference (automated by `superphylo run --sanitize-ids auto`).

### 5. Nucleotide character warnings

`Check whether -nt is appropriate.` and `Consider -nt for nucleotide alignments.`
report the percentage of A, C, G, T, U and N characters. Check the input alphabet.
Use `-nt` for DNA or RNA and omit it for proteins. Periods in the alignment are interpreted as gaps.

### 6. Long, closely related sequences

`Branch-length estimates may be unreliable for this input.` indicates that short
branches may be difficult to resolve at the current precision. Inspect the alignment
and compare a run with `-double-precision`. The model does not account for recombination or gene conversion.

---

## Frequently Asked Questions (FAQ)

### Does `-threads` change the resulting tree?
For a comparison, hold the build, CPU or CUDA backend, precision, `-seed` and `-threads-level` fixed. The [AVX512 test](GAMMA_AND_MODELS.md#3-deterministic-parallel-execution) compares Newick bytes and Gamma summaries over several thread counts.

### Does `-ext AUTO` use GPU automatically?
A CUDA build checks for a device at runtime. Select an available CPU backend explicitly, for example `-ext AVX2`, to run on the CPU.

### How can I suppress routine output?

Use `-quiet` to suppress routine stderr messages. Use `-quiet -log run.log` to save enabled messages. Errors still go to stderr.

### How does SuperPhylo use SuperFastTree?

[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE) generates replicate alignments.
SuperFastTree infers one tree per alignment and can refit branch lengths on a fixed binary topology.
[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo) builds a consensus and compares local support with split frequencies.
