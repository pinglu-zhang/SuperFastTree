"""Measure the ordinary command on the CPU-only build, alternating revision order."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from matrix import cases

here = Path(__file__).resolve().parent
panel = Path(os.environ["PANEL"])
environment = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
rows = []
for i, case in enumerate(cases):
    name, msa = case.rsplit("_", 1)
    source = panel / name / {"T": "true_msa_f90.afa", "S": "sm_none0_gap90.afa"}[msa]
    revisions = [("baseline", sys.argv[1]), ("final", sys.argv[2])]
    for tag, exe in (revisions if i % 2 == 0 else reversed(revisions)):
        path = Path(tag + "-" + case)
        tree = path.with_suffix(".nwk")
        cmd = [exe, "-lg", "-gamma", "-double-precision", "-threads", "16", "-out", tree, source]
        with path.with_suffix(".log").open("xb") as log:
            start = time.perf_counter()
            subprocess.run(cmd, env=environment, stderr=log, check=True)
            wall = time.perf_counter() - start
        text = path.with_suffix(".log").read_text()
        assert "Double precision with AVX512 using threads(16)" in text
        sha = subprocess.check_output(["sha256sum", tree], text=True).split()[0]
        with (here / (tag + ".tsv")).open() as f:
            ref, = (r for r in csv.DictReader(f, delimiter="\t") if r["case"] == name and r["msa"] == msa)
        assert sha == ref["sha256"]
        assert f'Gamma(20) LogLk = {ref["gamma_lk"]}' in text
        row = dict(run=tag, case=name, msa=msa, selected="AVX512", threads=16, wall_s=f"{wall:.6f}", sha256=sha)
        row.update(re.findall(r"SFT timing (\w+) ([0-9.]+)", text))
        rows.append(row)
        print(tag, case, round(wall, 2), sha[:12], flush=True)
with open("wsl-pair.tsv", "x") as data:
    writer = csv.DictWriter(data, list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
