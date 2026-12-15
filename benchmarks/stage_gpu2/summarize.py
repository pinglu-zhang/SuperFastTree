"""Check raw trees across hosts, then collect runs, phases, accuracy and CUPTI.

python3 summarize.py wsl=/tmp/wsl gpu1=/tmp/gpu1-5k gpu1=/tmp/gpu1-77k
"""
import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
from panel import DATA, PHASES, parse_log

DEST = Path(__file__).resolve().parent
SCORES = ("n_seqs tree_acc shallow mid deep deep_hit backbone backbone_hit boundary boundary_hit "
          "phy_f1 gamma_lk mid_cut deep_cut").split()
INPUTS = "msa_sha256 truth_sha256 leaf_meta_sha256 backbone_splits_sha256 scorer_sha256 tax_sha256".split()


def pick(row, fields):
    return {k: row[k] for k in fields}


def write(name, rows):
    with (DEST / (name + ".tsv")).open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open() as handle:
        row, = csv.DictReader(handle, delimiter="\t")
    raw = path.with_suffix(".nwk").read_bytes()
    log = path.with_suffix(".log").read_text()
    verify = parse_log(log, row["ext"], row["threads"])
    if (pick(row, verify) != verify or row["total"] != row["n_seqs"] or
            not raw.rstrip().endswith(b";") or len(raw) != int(row["bytes"]) or
            hashlib.sha256(raw).hexdigest() != row["sha256"]):
        raise ValueError(f"Log or Newick mismatch in {path}")
    if row["selected"] == "CUDA":
        with path.with_suffix(".memory.csv").open() as memory:
            mib = [int(r["used_mib"]) for r in csv.DictReader(memory) if r["pid"] == row["pid"]]
        if not mib or len(mib) != int(row["samples"]) or max(mib) != int(row["peak_mib"]):
            raise ValueError(f"GPU memory sample mismatch in {path}")
    return row, raw, log


def device_report(path, row):
    with path.with_suffix(".gpu.csv").open() as snapshot:
        gpu, = csv.DictReader(snapshot, skipinitialspace=True)
    with path.with_suffix(".memory.csv").open() as samples:
        peak = max(csv.DictReader(samples), key=lambda r: int(r["used_mib"]))
    gpu.update(pid=row["pid"], peak_time=peak["timestamp"], **pick(row, ("peak_mib", "samples")))
    stats = []
    for tag in ("before", "after"):
        lines = (path.parent / (tag + ".cpu")).read_text().splitlines()
        stats.append(dict(line.split() for line in lines))
    for key in ("nr_periods", "nr_throttled"):
        gpu[key] = int(stats[1][key]) - int(stats[0][key])
    write("device", [gpu])


def collect_kernels(ident, log):
    records = re.findall(r"CUPTI kernel (\d+) (\d+) (.+)", log)
    dropped = re.findall(r"CUPTI dropped (\d+)", log)
    if not records or dropped != ["0"]:
        raise ValueError(f"CUPTI trace missing or incomplete in {ident}, dropped {dropped}")
    for calls, ns, signature in records:
        name = signature.replace("(anonymous namespace)::", "").split("(")[0].split("::")[-1]
        yield dict(**ident, kernel=name, calls=calls, time_ns=ns)


def check_matrix(runs):
    devices = "CUDA-1 CUDA-4 CUDA-16 AUTO-16 AVX512-1 AVX512-4 AVX512-16 AVX2-16 NONE-16"
    expected = {(key, "gpu1", case) for key in DATA["5k"] for case in devices.split()}
    expected.update((key, "wsl", "AVX512-16") for key in DATA["5k"])
    if any(r["dataset"] in DATA["77k"] for r in runs):
        expected.add(("rvmt_77k_std", "gpu1", "AUTO-16"))
    observed = {(r["dataset"], r["host"], r["requested"] + "-" + r["threads"]) for r in runs}
    if len(observed) != len(runs) or expected != observed:
        raise ValueError(f"Unexpected matrix of {len(runs)} runs, missing {expected - observed}, "
                         f"extra {observed - expected}")
    for host in ("gpu1", "wsl"):
        if len({r["binary_sha256"] for r in runs if r["host"] == host}) != 1:
            raise ValueError(f"Different binaries on {host}")


def main():
    runs, phases, kernels, repeats = [], [], [], []
    reference, scores, inputs = {}, {}, {}
    outputs = defaultdict(set)
    for source in sys.argv[1:]:
        group, directory = source.split("=", 1)
        repeat = group == "gpu1-repeat"
        host = "gpu1" if repeat else group
        folder = Path(directory)
        tables = sorted(folder.glob("*-*-*k*.tsv"))
        if not tables:
            raise ValueError(f"No result tables in {folder}")
        for path in tables:
            row, raw, log = read(path)
            key = row["dataset"]
            if key in DATA["77k"]:
                device_report(path, row)
            accuracy = dict(dataset=key, **pick(row, SCORES), sha256=row["sha256"])
            manifest = dict(dataset=key, **pick(row, INPUTS))
            if raw != reference.setdefault(key, raw):
                raise ValueError(f"Different Newick bytes in {path}")
            if scores.setdefault(key, accuracy) != accuracy or inputs.setdefault(key, manifest) != manifest:
                raise ValueError(f"Scorer or input mismatch in {path}")
            outputs[key].add(host)
            ident = dict(host=host, run=folder.name, dataset=key, requested=row["ext"],
                         **pick(row, ("selected", "threads", "cupti")))
            measurements = pick(row, ("peak_mib", "samples", "wall_s"))
            remainder = float(row["wall_s"]) - sum(float(row[p]) for p in PHASES)
            phase = dict(**ident, **pick(row, PHASES), other=f"{remainder:.6f}", **measurements)
            if repeat:
                repeats.append(dict(**phase, **pick(row, ("binary_sha256", "sha256"))))
                continue
            runs.append(dict(**ident, **measurements, **pick(row, (
                "unique", "total", "bytes", "sha256", "gamma_lk", "binary_sha256", "msa_sha256",
                "truth_sha256", "pid"))))
            phases.append(phase)
            if row["cupti"] == "1":
                kernels.extend(collect_kernels(ident, log))
    check_matrix(runs)
    if repeats:
        expected = {(k, e, "16") for k in DATA["5k"] for e in ("CUDA", "AVX512")}
        observed = {(r["dataset"], r["requested"], r["threads"]) for r in repeats}
        binaries = {r["binary_sha256"] for r in runs + repeats if r["host"] == "gpu1"}
        if len(repeats) != 4 or observed != expected or len(binaries) != 1:
            raise ValueError("Incomplete or inconsistent sequential repeats")
        write("repeat", repeats)
        print("Verified four sequential gpu1 repeats against the primary matrix")
    for key, raw in reference.items():
        count = sum(r["dataset"] == key for r in runs)
        print(key, count, "verified tree(s)", sorted(outputs[key]), hashlib.sha256(raw).hexdigest())
    write("runs", runs)
    write("phases", phases)
    write("accuracy", list(scores.values()))
    write("inputs", list(inputs.values()))
    if kernels:
        write("kernels", kernels)


if __name__ == "__main__":
    main()
