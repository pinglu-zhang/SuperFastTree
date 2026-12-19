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

### 5. `WARNING! ONLY X% NUCLEOTIDE CHARACTERS` / `IS THIS REALLY A PROTEIN ALIGNMENT?`
- **Cause**: Forgot `-nt` on a DNA/RNA alignment, or accidentally passed `-nt` on a protein alignment.
- **Fix**: Add `-nt` (and typically `-gtr`) for DNA/RNA; omit `-nt` for proteins.

### 6. `WARNING! This alignment consists of closely-related and very-long sequences`
- **Cause**: Single-precision (`float`) branch-length floor (`5e-4`) is too coarse for long or near-identical sequences.
- **Fix**: Add **`-double-precision`** (recommended for all serious phylogenetic runs).

---

## Frequently Asked Questions (FAQ)

### Does `-threads` change the resulting tree?
No—for a fixed build, precision, `-seed`, and `-threads-level`, `superFastTree` produces deterministic results independent of `-threads`.

### Does `-ext AUTO` use GPU automatically?
Yes, **if** `superFastTree` was compiled with `-DUSE_CUDA=ON` and a CUDA device is available at runtime. If you want CPU execution on a GPU machine, pass `-ext AVX512` or `-ext AVX2`.

### How do I suppress all stderr output in automated pipelines?
Pass **`-quiet`**. Normal runs write **0 bytes** to `stderr` while still writing the tree to `-out` (or `stdout`). If you combine `-quiet -log run.log`, logs go exclusively to `run.log` without polluting `stderr`.

### How does `superFastTree` fit into the `SuperPhylo` ecosystem?
- **[SuperMUSCLE](https://github.com/pinglu-zhang/SuperMUSCLE)** generates ultra-large stratified perturbation alignments (`10K–1M+` sequences).
- **superFastTree** infers deterministic, Gamma4-refined ML trees (CPU SIMD or CUDA GPU) for each replicate and optionally refits ML branch lengths (`-nome -mllen -intree`).
- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** orchestrates the end-to-end pipeline, builds `SuperMRE` (`Proj20`) consensus trees, and runs depth-stratified `EBC` vs `SH` false-confidence diagnostics.
