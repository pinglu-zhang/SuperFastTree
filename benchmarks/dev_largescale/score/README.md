# Exact split scoring

Compile the standalone scorer on Linux or WSL. It uses C++17, POSIX memory maps
and the standard thread library. The third argument is the suite, either
`rvmt` or `lucaprot`. For RVMT, place the taxonomy table in the parent of the
dataset directory. Each invocation prints a single JSON object.

```sh
cd benchmarks/dev_largescale/score
mkdir -p /tmp/sft3score
bin=/tmp/sft3score/fast_score_unified
g++ -O3 -std=c++17 -pthread fast_score_unified.cpp -o "$bin"
"$bin" /tmp/sft-final/AVX512-16-rvmt_5k_L2_r1.nwk /tmp/sft_5k_panel/t2_L2_rvmt_r1 rvmt
```

## Why the counts are exact

Number leaves by their order in the reference Newick. Orient each reference
edge toward the side excluding rank zero. That side is always one interval.
For a candidate split, the minimum and maximum ranks and the leaf count prove
whether its members fill that interval. Edges on the path to rank zero use
the union of off-path siblings on the other side. The same test handles
supergroup boundaries and backbone unions. The scorer stores each reference
interval directly at one of its two endpoints. A last child uses its left
endpoint because the parent shares the right one. Other children use the
right endpoint. The scorer checks both endpoints for equality and also checks
the complementary prefix for a suffix interval. A root with two children
represents one unrooted split. The scorer counts it once.

The parser reserves its initial buffers from the file size, uses a byte table
to scan Newick separators and reuses the current supergroup between adjacent
metadata rows. Label lookup checks a short hash tag before accessing the label
and requires a full string match.

The band cutoffs follow the official leaf-count rule. Phylum F1 uses both
sides of every nontrivial predicted split, then averages the best F1 for each
major phylum present in the reference. The parser targets the staged Newick
format with complete, unique leaf sets and simple labels.

## Reference check

The [agreement table](agreement.tsv) compares both 5K suites and a development
46,615-leaf prediction on WSL. All 11 fields returned by the staged Python
harness matched exactly on all three trees. `score_s` measures the C++
subprocess including startup and JSON parsing. The C++ output also includes
tree, shallow and mid hit counts, which the Python function does not return.
The SHA-256 values identify the exact predictions, truths and harness.

Run the following with the original **WSL regular files**. For a fresh check
one can substitute other predictions for the same three datasets. The script
only redirects the harness's taxonomy path to the staged table.

```sh
python3 verify.py "$bin" /tmp/sft_5k_panel /tmp/sft_large_panel \
  /tmp/sft-final/AVX512-16-lp_5k_std_r1.nwk \
  /tmp/sft-final/AVX512-16-rvmt_5k_L2_r1.nwk \
  /tmp/sft_large_panel/sg_rep_03_SG018/vft405_sm.nwk
```

## Reference self-test on the two global panels

This check scores each **true tree against itself**. It opens no predictions or
alignments and provides no evidence of inference accuracy. A separate streaming
pass checks every metadata label against the Newick leaf order and tracks each
subtree's supergroup bit set and leaf count. Those quantities identify complete
unions of supergroups on either side of an edge. Both panels contained all 175
eligible backbone splits and all 178 supergroup boundaries. The C++ scorer
recovered each one, along with every nontrivial reference split.

| Reference leaves | Reference splits | Median seconds | Range in seconds | Under 0.3 s |
| ---: | ---: | ---: | ---: | ---: |
| 161,093 | 161,028 | 0.083194 | 0.062106–0.097744 | 5/5 |
| 510,871 | 510,706 | 0.173489 | 0.154020–0.181961 | 5/5 |

Other tree jobs were active on the WSL host. Each [timed observation](self_test.tsv)
includes process startup, scoring and JSON parsing. The streaming check and
input hashing warmed the file cache. A distinct predicted tree can have
different memory locality and parsing cost. No inference parameter was
selected from these checks.

```sh
python3 self_test.py "$bin" /tmp/sft3/panel > self_test.tsv
```

## Timed gpu1 predictions

[Five repeats per measured Stage 3 run](gpu1_predictions.tsv) check all
the output fields against the main results. Each timing includes process
startup, opening the reference files, lookup, scoring and JSON decoding.
On the actual 510,871-sequence TrueMSA prediction the median was 0.405 s
(range 0.393–0.491 s). The faster reference self-test timings above
came from a different host and tree.

To run before removing the temporary trees, use the benchmark report
directory and the same scratch root as rebuild.py.

```sh
python3 score/time_predictions.py "$scratch" > score/gpu1_predictions.tsv
```
