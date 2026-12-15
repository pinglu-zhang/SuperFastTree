"""Serial replay in a scratch directory. Use the frozen build for validation."""
from pathlib import Path
import json
import os
import subprocess
import sys


GUARD = ("t1_5k_std_r1", "t2_L2_rvmt_r1")
DEV = ("sg_rep_02_SG019", "sg_rep_04_SG006", "sg_rep_03_SG018", "t1_77k_std")
HELD = ("sg_rep_06_SG024", "t1_77k_stress", "t3_global_species90_std", "t3_global_510k_std")
SOURCES = {"T": "true_msa_f90.afa", "S": "sm_none0_gap90.afa"}


def run(case, kind, backend, threads):
    panel = os.environ["FIVE_PANEL" if case in GUARD else "LARGE_PANEL"]
    args = [rev, host, case, kind, backend, str(threads)]
    prefix = "-".join(args)
    record = Path("logs", prefix + ".json")
    if not record.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("measure.py")),
                        exe, *args], env=dict(os.environ, PANEL=panel), check=True)
    return json.loads(record.read_text())


def matrix(case, kind):
    hashes = set()
    for n in (16, 4, 8, 32, 1):
        for backend in ("CUDA", "AUTO", "AVX512", "AVX2", "NONE"):
            row = run(case, kind, backend, n)
            hashes.add((row["input_sha256"], row["sha256"], row["gamma_lk"]))
            if len(hashes) > 1:
                raise SystemExit(f"Parity failure on {case} {kind}, {backend}, {n} threads")


if __name__ == "__main__":
    exe, rev, host, mode, *cases = sys.argv[1:]
    Path("logs").mkdir(exist_ok=True)
    Path(os.environ["TREES"]).mkdir(exist_ok=True)
    if mode == "matrix":
        matrix(*(cases or [GUARD[0], "T"]))
    else:
        for case in cases or (GUARD + DEV + HELD):
            for kind in SOURCES:
                engines = ["CUDA", "AVX512"] if mode == "pair" else [mode]
                if kind == "S":
                    engines.reverse()
                for backend in engines:
                    run(case, kind, backend, 16)
