# superFastTree

**superFastTree** is a high-performance phylogenetic tree inference engine tailored for ultra-large alignments (100K–1M+ sequences), derived from [VeryFastTree 4.0.5](https://github.com/citiususc/veryfasttree) and [FastTree-2](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0009490) under the GNU GPL v3.0 license.

It preserves full command-line compatibility with FastTree-2 and VeryFastTree while targeting further acceleration via modern CPU vectorization (AVX-512), multi-core parallelization, and GPU (CUDA) offloading.

### License & Attribution

`superFastTree` is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see `LICENSE`), modified from VeryFastTree 4.0.5 (2026).

If you use **superFastTree**, please also cite the foundational works it builds upon:

* **FastTree-2**: Morgan N. Price, Paramvir S. Dehal, and Adam P. Arkin. *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments*. PLoS ONE, 5(3): e9490, 2010.
* **VeryFastTree 4.0**: [Efficient phylogenetic tree inference for massive taxonomic datasets: harnessing the power of a server to analyze 1 million taxa](https://doi.org/10.1093/gigascience/giae055), César Piñeiro and Juan C. Pichel, GigaScience, vol. 13, pages 1-12, 2024.
* **VeryFastTree**: [VeryFastTree: speeding up the estimation of phylogenies for large alignments through parallelization and vectorization strategies](https://doi.org/10.1093/bioinformatics/btaa582), César Piñeiro, José M. Abuín and Juan C. Pichel, Bioinformatics, vol. 36, no. 17, pages 4658-4659, 2020.

**Upstream Release Notes (VeryFastTree)**:

- v4.0 (July 2023):
    - Introduction of new thread levels for improved parallelization.
    - Enhanced performance through new parallel regions (e.g., ML Lengths, ML splits, LogLk, etc.).
    - Threads used in tree creation: Top hits, TopHitNJSearch, FastNJSearch, and ExhaustiveNJSearch (-slow).
    - Implementation of a faster tree partitioning approach with significant speed improvements.
    - Tree partitioning limited to NNI, SPR, and upProfiles computations for memory conservation:
    - Parallel tree traversal implemented for remaining parts. 
    - Replacement of disk storage for profiles with Disk Computing.
    - Shared and reused Top upProfiles among threads for memory efficiency and accelerated sequential parts.
    - Improved non-deterministic mode with removal of mutex usage.
    - Optimized performance by parallelizing non-deterministic parts in deterministic mode:
    - Also implemented non-deterministic parts in deterministic mode for improved performance.
    - Deterministic mode now outperforms non-deterministic mode in terms of speed.
    - Tree partitioning method logging now hidden by default.
    - Support for Fastq format and libBZ2 compression.
    - Support for reading trees from NEXUS block trees.
    - Nvidia CUDA GPU computing support (experimental)
    - Introduced parallel compilation.
    - Incorporation of changes from FastTree-2.1.11.
    - Clang Support
    - Addressed critical errors and implemented substantial corrections.

- v3.3.0 (merged into 4.0):
    - Deterministic mode now also parallelizes non-deterministic parts, but it requires more computation.
    - Tree partitioning algorithm is faster and has a partitioning cache.

- v3.2.0 (December 2022):
    - Decrease in the peak memory usage.
    - Now profiles can be optionally stored on disk. It causes an important reduction in the memory usage.
    - All supported input files (NEXUS, Fasta and Phylip) supports Zlib compression.

- v3.1.0 (December 2021):
    - NEXUS format is now supported.
    - Parallelization of SPR (Subtree-Prune-Regraft) moves.
    - New tree partitioning algorithm for NNI and SPR.
    - Choose between deterministic and non-deterministic parallelization (best performance).
    - Minor fixes.

- v3.0 (May 2020):
    - AVX2 and AVX512 support.
    - NNI (Nearest-Neighbor-Interchange) parallelization.
    - Parallel computation of posterior distributions for each internal node.
    - Deterministic result.

# Getting started #

## Requirements

All the libraries needed to compile **superFastTree** are included inside the `libs` folder. The
other basic requirements are:

* CMake v3.5+
* C++11 compiler
    * GCC 5+ (GCC 4 is [bugged](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=56859))
    * Visual studio 2015 (previous versions with support for C++11 may work)
    * Clang (requires minimal support for C++11 and OpenMP)
* make (Linux only)
* CUDA Toolkit (CUDA only)

## Configuring

CMake will generate the necessary configuration files for the compilation. In Linux/MacOS by
default a native compilation is done for the considered architecture. This
allows to detect automatically the hardware features. If the
program is going to be executed on a different machine, this option must be disabled.

Options can be listed with cmake:

    cmake -LH

    // enable/disable system's processor architecture optimization (linux)
    USE_NATIVE:BOOL=ON

    // enable/disable SSE2 in Windows (Linux default)
    USE_SEE2:BOOL=ON

    // enable/disable SSE4.1
    USE_SEE4:BOOL=OFF

    // enable/disable AVX
    USE_AVX:BOOL=OFF

    // enable/disable AVX2
    USE_AVX2:BOOL=OFF

    // enable/disable AVX512
    USE_AVX512:BOOL=OFF

    // enable/disable CUDA
    USE_CUDA:BOOL=OFF
    
    // change CUDA Architecture
    CUDA_ARCH:STRING=80

Example:

    cmake -DUSE_NATIVE=OFF -DUSE_SEE4=ON . // Disable native compilation and use SSE 4.1

## Building

Windows:

    cmake [options] .
    cmake --build

Linux/MacOS:

    cmake [options] .
    make
    make install #Optional


## Running superFastTree ##

**superFastTree preserves the same command-line interface as FastTree-2 and VeryFastTree.** All arguments can be consulted with the `-h` or `-expert` option.

superFastTree accepts alignments in NEXUS, Fasta, Fastq or Phylip interleaved formats compressed with ZLib and libBZ2.

Extra arguments in the *Optimizations* section:

- **-threads [n]** sets the worker count. If omitted, superFastTree uses *OMP_NUM_THREADS* when set and one worker otherwise. With the same input, build, precision, seed and search settings, CPU workers use a common search order and floating-point reduction order. The default bootstrap seed is 314159. Use `-seed` to select another stream.

- **-threads-level [level]** controls which computations run in parallel. Level 0 parallelizes neighbor joining. Level 1 adds profile updates and split tests. Level 2 adds partitioned NNI, level 3 adds branch-length optimization and tree likelihoods, and level 4 (default) parallelizes the six pairwise distances in each balanced SPR quartet. SPR keeps moves and profile updates in postorder. BIONJ and slow searches use the serial SPR traversal. Each level includes all lower levels. Changing the level can change the traversal order. For a fixed level, the partition planner uses the same cuts at every thread count, including one. Slow searches that update the whole tree keep their global traversal.

- **-threads-mode [mode]** accepts 0 and 1 for compatibility. Both values use deterministic search.

- **-threads-ptw [n]** sets the extra search steps beyond the fixed planning width of 64 when refining partitions. The default is 50. The planner estimates work from the number of nodes each subtree can process independently.

- **-threads-verbose** reports independent subtrees and the theoretical speedup when verbosity is positive.

- **-double-precision**
To use double precision arithmetic. Therefore, it is equivalent to compile FastTree-2 with *-DUSE\_DOUBLE*.

- **-ext [type]**
It enables the vector extensions:
    - **AUTO** (default) selects the widest CPU implementation in the build, preferring AVX512, then AVX2, SSE3 and NONE.
    - **NONE**: Operations are performed with the native programming language operators. In addition, loops are unrolled with the aim of providing hints to the compiler for applying some optimization (including vectorization).
    - **SSE3**: Arithmetic operations are performed using SSE3 vector intrinsics. Each instruction operates on 128 bit registers, which could contain four 32-bit floats or two 64-bit doubles.
    - **AVX**: Arithmetic operations are performed using AVX vector intrinsics. Each instruction operates on 256 bit registers, which could contain eight 32-bit floats or four 64-bits doubles.
    - **AVX2**: Similar to AVX, but some arithmetic operations are performed using  additional AVX2 vector intrinsics not included in the AVX instruction set. Each instruction operates on 256 bit registers, which could contain eight 32-bit floats or four 64-bit doubles).
    - **AVX512**: Arithmetic operations are performed using AVX512 vector intrinsics. Each instruction operates on 512 bit registers, which could contain sixteen 32-bit floats or eight 64-bits doubles.
    - **CUDA**: (Experimental) Arithmetic operations are performed using NVIDIA CUDA.

- **-fastexp [implementation]**
This option is used to select an alternative implementation for the exponential function (e<sup>x</sup>), which has a significant impact on performance:
    - **0**: (default) Use the *exp* function included in the built-in math library with double precision.
    - **1**: Use the *exp* function included in the built-in math library with simple precision (not recommended together with *-double-precision* option).
    - **2**: Use a very efficient and fast implementation to compute an accurate approximation of e<sup>x</sup> using double precision arithmetic.
    - **3**: Use a very efficient and fast implementation to compute an accurate approximation of e<sup>x</sup> using simple precision arithmetic (not recommended together with *-double-precision* option).

- **-disk-computing**
If there is not enough available RAM to perform the computation, disk will be used to store extra data when it was not needed. Using disk to perform the computation will substantially increase the execution time.

- **-disk-computing-path [path]**
Like **-disk-computing** but using a custom path folder to store data.

- **-disk-dynamic-computing**
By default, disk computing only creates files associated with static data in RAM, which means that there is no significant impact on performance as long as there is available RAM. This option further reduces memory usage by storing dynamic data on disk. However, even if there is enough RAM, it will have a negative impact on performance due to the creation and deletion of files.
