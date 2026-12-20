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
  - Pass **`-quote`** for FASTA/FASTQ inputs (quotes names in output Newick; note `superFastTree` cannot read quoted names back in via `-intree`), **or**
  - Sanitize IDs reversibly before alignment/tree inference (automated by `superphylo run --sanitize-ids auto`).

### 5. Nucleotide character warnings
- **Cause**: Forgot `-nt` on a DNA/RNA alignment, or accidentally passed `-nt` on a protein alignment.
- Check the input alphabet. Use `-nt` for DNA or RNA and omit it for protein.

### 6. Very long, closely related sequences
- Short branches can be difficult to resolve in single precision.
- Inspect the alignment and compare a run with `-double-precision`.

---

## Frequently Asked Questions (FAQ)

### Does `-threads` change the resulting tree?
For a comparison, hold the build, CPU or CUDA backend, precision, `-seed` and `-threads-level` fixed. The [AVX512 test](GAMMA_AND_MODELS.md#3-deterministic-parallel-execution) compares Newick bytes and Gamma summaries over several thread counts.

### Does `-ext AUTO` use GPU automatically?
Yes, **if** `superFastTree` was compiled with `-DUSE_CUDA=ON` and a CUDA device is available at runtime. If you want CPU execution on a GPU machine, pass `-ext AVX512` or `-ext AVX2`.

### How do I suppress all stderr output in automated pipelines?
Pass **`-quiet`**. Normal runs write **0 bytes** to `stderr` while still writing the tree to `-out` (or `stdout`). If you combine `-quiet -log run.log`, logs go exclusively to `run.log` without polluting `stderr`.

### How does `superFastTree` fit into the `SuperPhylo` ecosystem?
- **[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE)** generates ultra-large stratified perturbation alignments (`10K–1M+` sequences).
- **superFastTree** infers a tree for each alignment and can refit branch lengths with `-nome -mllen -intree`.
- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** orchestrates the end-to-end pipeline, builds `SuperMRE` (`Proj20`) consensus trees, and runs depth-stratified `EBC` vs `SH` false-confidence diagnostics.
