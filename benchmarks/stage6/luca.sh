#!/usr/bin/env bash
# Reuse Stage 5's external memory monitor and the formal-panel split scorer.
set -euo pipefail
export LD_LIBRARY_PATH=/opt/conda/lib
dir=/projects/a02012502/buckets/zenith-a02012502/MUSCLE5-GPU/data/sim_phylo/lucaprot-twin-sim-v2.1/data/$1
bin=$2
work=$3
nvidia-smi
ps -ef
python3 benchmarks/stage5/monitor.py "$work" "$bin" -threads 16 -threads-level 4 \
  -double-precision -ext CUDA -lg -gamma "$dir/true_msa_f90.afa"
"$x/score" "$work/out.nwk" "$dir" lucaprot | tee "$work/score.json"
