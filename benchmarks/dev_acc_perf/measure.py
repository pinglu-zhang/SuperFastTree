"""Time the staged 5K inputs, preserving unmodified trees and stderr.

python3 measure.py BINARY OUTPUT r1,r2 CUDA 16 [CASE_T CASE_S ...]
Run in a scratch directory with PANEL pointing at the staged 5K panel.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time


sources = {"T": "true_msa_f90.afa", "S": "sm_none0_gap90.afa"}
panel = Path(os.environ.get("PANEL", "/dev/shm/sft_5k_panel"))
exe, destination, subsets, extension, threads = sys.argv[1:6]
directory = Path(destination)
directory.mkdir(parents=True, exist_ok=True)
binary_hash = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
environment = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")


def run(case, kind):
    name = f"{case.name}_{kind}"
    if sys.argv[6:] and name not in sys.argv[6:]:
        return
    prefix = directory / name
    tree = prefix.with_suffix(".nwk")
    cmd = [exe, "-lg", "-gamma", "-double-precision", "-threads", threads,
           "-ext", extension, "-out", str(tree), str(case / sources[kind])]
    with prefix.with_suffix(".log").open("xb") as log:
        start = time.perf_counter()
        subprocess.run(cmd, stderr=log, check=True, env=environment)
        wall = time.perf_counter() - start
    sha = subprocess.check_output(["sha256sum", str(tree)], text=True).split()[0]
    prefix.with_suffix(".time").write_text(
        f"{wall:.6f}\t{extension}\t{threads}\t{sha}\t{binary_hash}\n")
    print(directory, name, round(wall, 2), sha, flush=True)


for subset in subsets.split(","):
    for folder in sorted(panel.glob("*_" + subset)):
        for kind in sources:
            run(folder, kind)
