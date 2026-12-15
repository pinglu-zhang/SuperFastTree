#!/usr/bin/env bash
# From a scratch directory, sample an existing run of this benchmark.
set -eu
pid=$1
report=$2
duration=$3
frequency=$4
perf=${PERF:-perf}
callgraph=()
fields=(--no-children --percent-limit 0.25)
if [[ $frequency == 99 ]]; then
    callgraph=(-g --call-graph dwarf,4096)
    fields=(--children --percent-limit 0.25 --call-graph none)
fi
grep -q superFastTree "/proc/$pid/cmdline"
"$perf" record -q -p "$pid" "${callgraph[@]}" -e cpu-clock:u -F "$frequency" \
    -o "$report.data" -- sleep "$duration"
"$perf" report --stdio -i "$report.data" "${fields[@]}" --sort symbol -t $'\t' >"$report.report"
