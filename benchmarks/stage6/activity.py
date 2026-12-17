"""Sample GPU activity and CPU usage during an isolated run of the Stage 6 binary."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

directory = Path(sys.argv[1])
command = directory/'command.json'
# Started alongside the panel worker, including reading the large alignment.
for _ in range(120):
    if command.exists() and (directory/'stderr').exists():
        args = json.loads(command.read_text())['command']
        procs = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True)
        pids = [int(line.split()[0]) for line in procs.splitlines()
                if line.split()[1:] == args]
        if pids:
            break
    time.sleep(1)
else:
    raise RuntimeError('Inference did not start')

process = Path('/proc')/str(pids[0])
rate = os.sysconf('SC_CLK_TCK')
writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
writer.writerow('seconds phase gpu_pct gpu_mib rss_mib cpu_cores'.split())
phase = 'NJ'
stages = [('Initial topology in', 'ME'), ('Total branch-length', 'CAT'),
          ('G4 patterns ', 'G4'), ('G4 final LogLk', 'scaling')]
prev = None
with (directory/'stderr').open() as log, (directory/'memory.tsv').open() as samples:
    while process.exists():
        try:
            stat = (process/'stat').read_text().split()
        except FileNotFoundError:
            break
        now = time.monotonic()
        ticks = int(stat[13])+int(stat[14])
        for line in log:
            for marker, label in stages:
                if line.startswith(marker):
                    phase = label
        for sample in samples:
            if sample.endswith('\n'):
                elapsed, rss, _ = map(float, sample.split())
        if prev:
            cores = (ticks-prev[1])/rate/(now-prev[0])
            query = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                     '--format=csv,noheader,nounits']
            pct, memory = map(int, subprocess.check_output(query, text=True).strip().split(','))
            writer.writerow([elapsed, phase, pct, memory, round(rss/(1<<20), 1), round(cores, 2)])
            sys.stdout.flush()
        prev = now, ticks
        time.sleep(5)
