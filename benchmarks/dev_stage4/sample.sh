#!/usr/bin/env bash
# Attach only to a known benchmark PID. Keep raw samples under build_dev.
set -eu
pid=$1
prefix=$2
perf=$(realpath ../build_dev)/s4/tools/perf
grep -q 'superFastTree' "/proc/$pid/cmdline"
"$perf" record -q -e cpu-clock:u -F 199 -o "$prefix.data" -p "$pid"
"$perf" report --stdio --sort symbol --no-children --percent-limit 0.2 -t $'\t' \
    -i "$prefix.data" > "$prefix.report"
