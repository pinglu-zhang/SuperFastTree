"""Measure isolated 5K pairs and compare raw output against a reference run.

Usage: python3 measure.py HOST PANEL RESULT_DIR BASELINE DEV EXT-THREADS [...]
A 16-thread AVX512 or CUDA case runs the corresponding baseline immediately
before dev. Other cases reuse the reference bytes in RESULT_DIR/ref.
"""
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "stage_gpu2"))
from panel import parse_log, PHASES, digest


def run(host, panel, out, record, binary, rev, ext, threads):
    prefix = out / f"{record['case']}-{rev}-{ext}-{threads}"
    tree = prefix.with_suffix(".nwk")
    log = prefix.with_suffix(".log")
    source = panel / record["input"]
    assert digest(source) == record["input_sha256"]
    cmd = [str(binary), "-lg", "-gamma", "-double-precision", "-threads", threads,
           "-ext", ext, "-out", str(tree), str(source)]
    env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
    with log.open("xb") as f:
        start = time.perf_counter()
        subprocess.run(cmd, env=env, stderr=f, check=True)
        elapsed = time.perf_counter() - start
    parsed = parse_log(log.read_text(), ext, threads)
    data = tree.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    assert (sha, len(data)) == (record["sha256"], int(record["bytes"])), (tree, sha, len(data))
    reference = out / "ref" / (record["case"] + ".nwk")
    if rev == "0662d11" and not reference.exists():
        reference.hardlink_to(tree)
    assert data == reference.read_bytes(), tree
    row = dict(host=host, case=record["case"], revision=rev, requested=ext,
               selected=parsed["selected"], threads=threads,
               **{key: parsed[key] for key in PHASES},
               other=f"{elapsed - sum(float(parsed[key]) for key in PHASES):.6f}",
               wall_s=f"{elapsed:.6f}", gamma_lk=parsed["gamma_lk"], bytes=len(data),
               sha256=sha, binary_sha256=digest(binary), diff_bytes=0)
    with prefix.with_suffix(".tsv").open("x") as f:
        writer = csv.DictWriter(f, list(row), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(prefix.name, row["wall_s"], sha, flush=True)


def main():
    host = sys.argv[1]
    panel, out, old, new = [Path(p).resolve() for p in sys.argv[2:6]]
    (out / "ref").mkdir(parents=True, exist_ok=True)
    with (HERE / "inputs.tsv").open() as f:
        inputs = list(csv.DictReader(f, delimiter="\t"))
    for case in sys.argv[6:]:
        ext, threads = case.split("-")
        paired = ext in ("AVX512", "CUDA") and threads == "16"
        for record in inputs:
            if paired:
                state = subprocess.check_output(["ps", "-eo", "pid,comm,pcpu", "--sort=-pcpu"], text=True)
                state = "\n".join(state.splitlines()[:10]) + "\n"
                if host == "gpu1" or ext == "CUDA":
                    state += subprocess.check_output(["nvidia-smi"], text=True)
                (out / f"{record['case']}-{case}.state").write_text(state)
                run(host, panel, out, record, old, "0662d11", ext, threads)
            run(host, panel, out, record, new, "dev", ext, threads)


if __name__ == "__main__":
    main()
