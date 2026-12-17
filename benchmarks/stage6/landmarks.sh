#!/usr/bin/env bash
# Read new G4 landmarks without changing the executable. Time is the nearest
# preceding monitor sample when tail delivers a line, rounded to 0.1 s.
set -euo pipefail
export LD_LIBRARY_PATH=/opt/conda/lib
dir="$1"
process="$2"
echo -e 'approx_s\tevent'
tail -n 0 -s .2 -f --pid="$process" "$dir/stderr" | python3 -u -c '
import pathlib, sys
trace = pathlib.Path(sys.argv[1])/"memory.tsv"
for line in sys.stdin:
    if line.startswith(("Optimize all lengths:", "G4 ", "Gamma(20) LogLk", "Total time:")):
        elapsed = float(trace.read_text().splitlines()[-1].split()[0])
        print(round(elapsed,1),line.rstrip(),sep="\t")
' "$dir"
