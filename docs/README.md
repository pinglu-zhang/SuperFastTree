# SuperFastTree Documentation

Welcome to the **SuperFastTree** documentation hub. Choose the guide that fits your task:

| Guide | What You Will Learn |
| :--- | :--- |
| [**Installation & Build Guide**](INSTALLATION.md) | Requirements, CMake presets (native CPU, `PORTABLE=ON`, AVX-512, CUDA multi-arch), `cmake --install`, Docker, and running the built-in CTest suite. |
| [**User Guide**](USER_GUIDE.md) | Protein & nucleotide tree inference recipes, fixed-topology branch-length refitting (`-intree -nome -mllen`), constraints, large-tree memory options (`-fastest`, `-disk-computing`), and CLI reference. |
| [**Gamma4 Search, Models & Determinism**](GAMMA_AND_MODELS.md) | Discrete Gamma4 topology & branch-length search (`-gamma`), CAT vs Gamma4, deterministic search across `-threads` / `-threads-level`, `-fastexp`, and SH-like local supports. |
| [**CUDA GPU Guide**](GPU_GUIDE.md) | Compiling with `-DUSE_CUDA=ON`, `-ext AUTO` vs `-ext CUDA`, multi-arch `CUDA_ARCH`, multi-GPU ensemble parallelism, and running the CUDA parity CTest suite. |
| [**Troubleshooting & FAQ**](TROUBLESHOOTING.md) | Fixing `Illegal instruction`, `vm.max_map_count` disk-computing limits, Newick special characters (`-quote`), quiet logging, and frequently asked questions. |
| [**Helper Scripts (`tools/`)**](../tools/README.md) | RF tree comparison (`treecmp.py`), CPU/RAM profiler (`prof`), and log/plot summaries (`vftsum.py`, `vftplot.py`). |

## Quickest Start (3 Commands)

```bash
# 1. Configure & build (add -DUSE_CUDA=ON for GPU support)
cmake -B build -DPORTABLE=ON && cmake --build build -j"$(nproc)"

# 2. Verify with built-in CTest suite
ctest --test-dir build --output-on-failure

# 3. Infer a protein tree (LG + Gamma4 + double precision)
./build-cpu/superfasttree -lg -gamma -double-precision -threads 16 -out tree.nwk alignment.afa
```
