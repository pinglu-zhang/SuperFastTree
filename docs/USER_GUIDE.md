# User Guide

`superFastTree` preserves full command-line compatibility with **FastTree-2** and **VeryFastTree**, while adding deterministic multi-core parallelism, discrete Gamma4 topology search, and bit-exact CUDA GPU acceleration.

---

## 1. Supported Input & Output Formats

- **Input alignments**: FASTA (`.fa`, `.afa`, `.fasta`), FASTQ (`.fq`), NEXUS (`.nex`), and interleaved PHYLIP (`.phy`).
- **Transparent compression**: Plain text, gzip (`.gz` via zlib), and bzip2 (`.bz2` via libbz2) are automatically detected and decompressed on the fly.
- **Standard I/O**: Reads from `stdin` if no alignment filename is given, and writes the Newick tree to `stdout` unless `-out <file>` is provided.
- **Alphabet**: Defaults to **amino acid (protein)**. Always pass **`-nt`** for DNA/RNA alignments.

---

## 2. Everyday Recipes

### High-Accuracy Protein Tree (Recommended Default for Viral/Protein Phylogenies)

```bash
superFastTree -lg -gamma -double-precision -threads 16 -out tree.nwk protein_aln.afa
```

### High-Accuracy Nucleotide Tree (`GTR + Gamma4`)

```bash
superFastTree -nt -gtr -gamma -double-precision -threads 16 -out tree.nwk dna_aln.afa
```

### Selecting a Specific Backend (`-ext`)

```bash
# Automatic (uses CUDA if built with CUDA and a GPU is present; else widest CPU SIMD)
superFastTree -lg -gamma -double-precision -threads 16 -out tree.nwk aln.afa

# Force CPU AVX2 even on a GPU node
superFastTree -lg -gamma -double-precision -threads 16 -ext AVX2 -out tree.nwk aln.afa

# Require CUDA explicitly (fails fast if no GPU is available)
superFastTree -lg -gamma -double-precision -threads 16 -ext CUDA -out tree.nwk aln.afa
```

### Optimizing ML Branch Lengths on a Fixed Topology (e.g., SuperMRE Consensus)

Combine `-intree`, `-nome`, and `-mllen` to refit maximum-likelihood branch lengths without changing topology:

```bash
superFastTree -nome -mllen -intree consensus.nwk \
  -lg -gamma -double-precision -threads 16 \
  -out consensus_mllen.nwk trimmed_aln.afa
```

> **Note**: When refitting a `SuperMRE` consensus tree, use `superphylo-diag transfer-support` (or `superphylo run --refit`) to copy exact `EBC` supports back onto `consensus_mllen.nwk`.

### Ultra-Large Alignments (`100K–1M+` Sequences)

```bash
# Speed up neighbor joining & cut peak memory for >50K taxa
superFastTree -lg -gamma -double-precision -fastest -threads 32 -out big_tree.nwk big_aln.afa

# If host RAM is tight, spill static profile arrays to a fast scratch directory (NVMe/SSD)
superFastTree -lg -gamma -double-precision -threads 32 \
  -disk-computing -disk-computing-path /scratch/sft_tmp \
  -out big_tree.nwk big_aln.afa
```

### Quiet Mode & Detailed Logging (`-quiet`, `-log`)

```bash
# Completely silent stderr (0 bytes during normal execution)
superFastTree -lg -gamma -double-precision -threads 16 -quiet -out tree.nwk aln.afa

# Silent stderr while saving full model details, intermediate trees & per-site rates to run.log
superFastTree -lg -gamma -double-precision -threads 16 -quiet -log run.log -out tree.nwk aln.afa

# Verbose per-stage timing breakdown (adds SFT timing lines)
superFastTree -lg -gamma -double-precision -threads 16 -verbose 2 -log run.log -out tree.nwk aln.afa
```

### Constrained Topology Search (`-constraints`)

```bash
superFastTree -lg -gamma -double-precision -threads 16 \
  -constraints constraints.fa -constraintWeight 100.0 \
  -out constrained.nwk aln.afa
```

---

## 3. Complete Common Option Reference

Run `superFastTree -h` for common options or `superFastTree -expert` for the full option list.

| Option | Default | Description |
| :--- | :--- | :--- |
| `-out <file>` | `stdout` | Write output Newick tree to `<file>` |
| `-nt` | Off (protein) | Nucleotide alignment mode |
| `-lg` / `-wag` | JTT 1992 | Protein substitution model (LG 2008 or WAG 2001) |
| `-gtr` | Jukes-Cantor | Nucleotide GTR model (optionally `-gtrrates` / `-gtrfreq`) |
| `-trans <file>` | Built-in | Custom tab-delimited amino acid transition matrix |
| `-gamma` | Off | Discrete Gamma4 topology & branch-length refinement + rescaled gamma lengths & LogLk |
| `-cat <n>` / `-nocat` | `20` | Number of CAT rate categories (`-nocat` = 1 constant rate) |
| `-double-precision` | Off (`float`) | Use 64-bit double precision (strongly recommended for large alignments & `-gamma`) |
| `-threads <n>` | `OMP_NUM_THREADS` or `1` | Parallel worker thread count (deterministic across thread counts) |
| `-threads-level <0..4>` | `4` | Cumulative parallelization scope (`0`=NJ, `1`=+profiles/splits, `2`=+NNI, `3`=+ML lens/Lk, `4`=+SPR) |
| `-ext <name>` | `AUTO` | Backend: `AUTO`, `NONE`, `SSE`, `SSE3`, `AVX`, `AVX2`, `AVX512`, `CUDA` |
| `-fastexp <0..3>` | `0` | `exp(x)` implementation (`0`=double libm, `1`=float libm, `2`=fast double approx, `3`=fast float approx) |
| `-intree <file>` / `-intree1 <file>` | None | Starting Newick topology (or `*` / `*name` from NEXUS tree block) |
| `-nome` / `-noml` / `-mllen` | All on | Disable ME moves (`-nome`), disable ML NNI (`-noml`), or optimize lengths only (`-mllen`) |
| `-nni` / `-spr` / `-mlnni` / `-mlacc` | Adaptive | Explicit move round counts and ML optimization accuracy (`-mlacc 1..3`) |
| `-sprlength <n>` | `10` (ME) / adaptive (G4) | Maximum SPR regraft radius |
| `-fastest` | Off | Fast visible-set neighbor joining + `-2nd` heuristic (lower RAM for >50K taxa) |
| `-boot <n>` / `-nosupport` | `1000` | SH-like local support resamples (`-nosupport` disables support calculation) |
| `-seed <n>` | `314159` | Deterministic random seed for bootstrap resampling |
| `-pseudo [w]` | Off (`1.0` if set) | Pseudocounts for distances between poorly overlapping sequences |
| `-quote` | Off | Allow & quote spaces/colons/parentheses in FASTA/FASTQ sequence names |
| `-disk-computing` | Off | Store static profiles on disk (optional `-disk-computing-path`, `-disk-dynamic-computing`, `-disk-dynamic-limit`) |
| `-log <file>` | None | Save intermediate trees, model parameters, and per-site rates |
| `-quiet` / `-nopr` | Off | Suppress all normal stderr output (`-quiet`) or progress bar only (`-nopr`) |
| `-version` / `--version` | — | Print version string and compiled backend flags |
