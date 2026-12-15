"""Assemble measured runs into the repo after the two hosts finish.

python3 collect.py GPU_RUN_DIRECTORY WSL_RUN_DIRECTORY
The GPU directory can be a copy containing the root and paired TSV files, gpu1-cupti
logs and trees, before/gpu1-cupti and final logs. Run under WSL with PERF set.
"""
from collections import Counter
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from matrix import grid

gpu, wsl = map(Path, sys.argv[1:])
out = Path(__file__).resolve().parent
reps = {"t1_5k_std_r1", "t2_L2_rvmt_r1"}


def load(path):
    return list(csv.DictReader(path.open(), delimiter="\t"))


def save(name, rows):
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(tag):
    src = gpu / (tag + ".tsv")
    data = load(src)
    for r in data:
        r["n_seqs"] = r.pop("n_seqs")
    save(src.name, data)
    return {r["case"] + "_" + r["msa"]: r for r in data}


base, final = reference("baseline"), reference("final")
parity = []
for host, backend in grid.items():
    directory = gpu if host == "gpu1" else wsl
    for ext, counts in backend.items():
        for count in counts:
            tag = "final" if (ext, count) == ("CUDA", 16) else f"{host}-{ext}-{count}"
            data = [r for r in load(directory / (tag + ".tsv")) if r["case"] in reps]
            assert len(data) == 4
            for r in data:
                assert (r["ext"], r["threads"]) == (ext, str(count))
                fields = list(r)[:list(r).index("gamma")+1]
                parity.append(dict(host=host, **{k: r[k] for k in fields}))
save("parity.tsv", parity)

paired = []
for item in load(gpu / "paired" / "load.tsv"):
    rev, backend, case = item["revision"], item["backend"], item["case"]
    runs = load(gpu / "paired" / f"gpu1-pair-{rev}-{backend}.tsv")
    row, = (r for r in runs if r["case"] + "_" + r["msa"] == case)
    ref = (base if rev == "base" else final)[case]
    assert all(row[k] == ref[k] for k in ("sha256", "gamma_lk", "binary_sha256", "input_sha256"))
    paired.append({**row, **{k: item[k] for k in ("gpu_util_pct", "gpu_used_mib", "other_cpu_pct")}})
assert len(paired) == 16
save("paired.tsv", paired)
shutil.copyfile(wsl / "cpu-pair" / "wsl-pair.tsv", out / "wsl-pair.tsv")

serial = [{k: v for k, v in row.items() if k != "other_cpu_pct"}
          for row in paired if row["selected"] == "CUDA"]
for item in load(gpu / "paired" / "load-extra.tsv"):
    rev, case = item["revision"], item["case"]
    runs = load(gpu / "paired" / f"gpu1-repeat-{rev}.tsv")
    row, = (r for r in runs if r["case"] + "_" + r["msa"] == case)
    ref = (base if rev == "base" else final)[case]
    assert all(row[k] == ref[k] for k in ("sha256", "gamma_lk", "binary_sha256", "input_sha256"))
    serial.append({**row, **{k: item[k] for k in ("gpu_util_pct", "gpu_used_mib")}})
assert len(serial) == 44
save("serial.tsv", serial)

moves = []
for name, ref in final.items():
    log = (gpu / "final" / (name + ".log")).read_text()
    assert log.index("Switched to using") < log.index("ML-NNI round 1:")
    targets, kept, delta = re.search(
        r"ML radius-2: (\d+) targets, (\d+) kept, proposed delta ([-+.e0-9]+)", log).groups()
    assert not int(kept) or float(delta) > 0
    moves.append(dict(case=name, weak_pairs=targets, accepted=kept, cat_delta=delta))
save("moves.tsv", moves)

cpu, kernels = [], []
for revision, prefix, ref in (("efe0433", "before", base), ("dev", "", final)):
    for name in sorted(n for n, r in ref.items() if r["case"] in reps):
        perf = wsl / prefix / "wsl-perf" / name
        cupti = gpu / prefix / "gpu1-cupti" / name
        for path in (perf, cupti):
            assert hashlib.sha256(path.with_suffix(".nwk").read_bytes()).hexdigest() == ref[name]["sha256"]
        assert "Total Lost Samples: 0" in perf.with_suffix(".report").read_text()
        command = [os.environ.get("PERF", "perf"), "script", "-i", str(perf.with_suffix(".data")), "-F", "ip,sym"]
        samples = subprocess.check_output(command, text=True).splitlines()
        counts = Counter()
        for text in samples:
            if not text.strip():
                continue
            func = re.search(r"(?:AVX512Operations|64)>::(\w+)[(<]", text)
            counts[func[1] if func else "other"] += 1
        total = sum(counts.values())
        for key, count in counts.most_common():
            cpu.append(dict(revision=revision, case=name, method=key, samples=count, total=total,
                            self_pct=f"{100*count/total:.4f}"))
        log = cupti.with_suffix(".log").read_text()
        assert "CUPTI dropped 0" in log
        values = re.findall(r"CUPTI kernel (\d+) (\d+) (.*)", log)
        total = sum(int(ns) for _, ns, _ in values)
        for calls, ns, kernel in values:
            label = kernel.replace("(anonymous namespace)::", "").split("(")[0]
            kernels.append(dict(revision=revision, case=name, kernel=label, calls=calls,
                                ns=ns, device_pct=f"{100*int(ns)/total:.4f}"))
save("perf.tsv", cpu)
save("kernels.tsv", kernels)
