"""Run the four 5K representatives serially, alternating backend and revision order."""
from itertools import product
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
cases = ["t1_5k_std_r1_T", "t1_5k_std_r1_S", "t2_L2_rvmt_r1_T", "t2_L2_rvmt_r1_S"]
old, new = sys.argv[1:3]
jobs = list(product(["CUDA", "AVX512"], [("base", old), ("dev", new)]))
with open("load.tsv", "x") as load:
    load.write("case\tbackend\trevision\tgpu_util_pct\tgpu_used_mib\tother_cpu_pct\n")
    for i, case in enumerate(cases):
        for backend, (revision, exe) in (jobs if i % 2 == 0 else reversed(jobs)):
            tag = f"gpu1-pair-{revision}-{backend}"
            util, mem = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                text=True).strip().split(", ")
            cpu = subprocess.check_output(["ps", "-eo", "pcpu="], text=True)
            load.write(f"{case}\t{backend}\t{revision}\t{util}\t{mem}\t{sum(map(float, cpu.split())):.1f}\n")
            load.flush()
            subprocess.run([sys.executable, here / "measure.py", exe, tag, "r1",
                            backend, "16", case], check=True)
subprocess.run([sys.executable, here / "score.py",
                *(f"gpu1-pair-{rev}-{backend}" for backend, (rev, _) in jobs)], check=True)
