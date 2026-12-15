"""Complete the serial CUDA timing pairs for the other 18 alignments.

Run inside paired/ after paired.py. Tree scores remain those of the original
sweeps. The collector checks the rerun hashes, likelihoods and binaries.
"""
import csv
from pathlib import Path
import subprocess
import sys

from matrix import cases

here = Path(__file__).resolve().parent
old, new = sys.argv[1:]
with open("../final.tsv") as f:
    todo = [r["case"] + "_" + r["msa"] for r in csv.DictReader(f, delimiter="\t")]
todo = sorted(set(todo) - set(cases))
revisions = [("base", old), ("dev", new)]
with open("load-extra.tsv", "x") as load:
    load.write("case\trevision\tgpu_util_pct\tgpu_used_mib\n")
    for i, case in enumerate(todo):
        for revision, exe in (revisions if i % 2 == 0 else reversed(revisions)):
            tag = "gpu1-repeat-" + revision
            util, mem = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                text=True).strip().split(", ")
            load.write(f"{case}\t{revision}\t{util}\t{mem}\n")
            load.flush()
            subprocess.run([sys.executable, here / "measure.py", exe, tag,
                            case.split("_")[-2], "CUDA", "16", case], check=True)
subprocess.run([sys.executable, here / "score.py", "gpu1-repeat-base", "gpu1-repeat-dev"], check=True)
