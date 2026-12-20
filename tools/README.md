# SuperFastTree helper tools

Run these commands from the repository root.

| Command | Dependencies and output |
| --- | --- |
| `python3 tools/treecmp.py a.nwk b.nwk` | ete3. Prints `Accuracy` as 100 × (1 − RF / maximum RF) for unrooted trees. The maximum must be nonzero. |
| `bash tools/prof 1 sample.prof superfasttree -out tree.nwk input.afa` | Bash, Linux procps `top` and awk. Creates a new file of space-separated VIRT, RES, SHR, %MEM and %CPU samples in the default `top` column order. The interval is the pause in seconds after each sample. The exit status follows the child. |
| `python3 tools/vftsum.py run.out [-s]` | Python standard library. Writes stage timings and total seconds to `run.out.sum`. `-s` groups timing entries. A directory selects `*.out`. |
| `python3 tools/vftplot.py sample.prof [step]` | NumPy and Matplotlib. Writes `sample.prof.<step>.png` with CPU (%CPU/100) and a memory estimate ((RES + SHR)/1,000,000). Shared pages may be counted twice. Default step is 1. A directory selects `*.prof`. |
| `python tools/winbuild.py VERSION` | Windows x64 CMake toolchain and Python. Produces three `superfasttree-VERSION-Win64-*.zip` archives with the Release executable, README and license. |
