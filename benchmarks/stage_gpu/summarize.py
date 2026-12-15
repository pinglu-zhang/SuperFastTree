"""Verify each raw tree, selected backend and score before writing review tables."""
import csv
import hashlib
import re
import sys
from pathlib import Path

dest = Path(__file__).resolve().parent
local, server = map(Path, sys.argv[1:])
data = ["lp_5k_std_r1", "rvmt_5k_L2_r1"]
cpu = [f"{ext}-{n}" for ext in ["AVX512", "AVX2", "NONE"] for n in [1, 4, 8, 16, 32]]
remote = ["AVX512-1", "AVX512-4", "AVX512-16", "AVX2-16", "NONE-16",
          "CUDA-1", "CUDA-4", "CUDA-8", "CUDA-16", "AUTO-1", "AUTO-4", "AUTO-16"]
tests = [
    ("wsl", "accelerated", local / "sft-final", cpu),
    ("wsl", "4eec615", local / "sft-wsl-before", ["AVX512-16", "AVX512-32"]),
    ("wsl", "accelerated", local / "sft-wsl-after", ["AVX512-16", "AVX512-32"]),
    ("gpu1", "accelerated", server / "sft-matrix", remote),
    ("gpu1", "accelerated", server / "sft-parity32", ["CUDA-32"]),
    ("gpu1", "4eec615", server / "sft-old", ["AVX512-16"]),
    ("gpu1", "4eec615+timers", server / "sft-baseline-instr", ["AVX512-16"]),
    ("gpu1", "accelerated", server / "sft-cpu-isolated", ["AVX512-16"]),
    ("gpu1", "accelerated", server / "sft-cuda-repeat", ["CUDA-16"]),
]
peaks = {}
for sample in ["memory.csv", "repeat.csv"]:
    with (server / "sft-monitor" / sample).open() as f:
        for stamp, pid, value in csv.reader(f, skipinitialspace=True):
            peaks[pid] = max(peaks.get(pid, 0), int(value))

metrics = ["tree_acc", "shallow", "mid", "deep", "backbone", "boundary", "phy_f1", "gamma_lk"]
phases = ["top_hits", "nj", "me_nni", "me_spr", "ml_len", "ml_nni", "site_lk", "support", "gamma"]
runs, times, scores, kernels = [], [], [], []


def write_table(name, rows):
    with (dest / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(folder, key, case):
    prefix = folder / (case + "-" + key)
    with prefix.with_suffix(".tsv").open() as f:
        row, = csv.DictReader(f, delimiter="\t")
    raw = prefix.with_suffix(".nwk").read_bytes()
    log = prefix.with_suffix(".log").read_text()
    assert row["dataset"] == key and row["ext"] + "-" + row["threads"] == case
    assert int(row["n_seqs"]) == 5000 and "TreeCompleted" in log
    assert raw.rstrip().endswith(b";") and len(raw) == int(row["bytes"])
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    return row, raw, log


def pick(row, fields):
    return {name: row[name] for name in fields}


def record_kernels(key, threads, log):
    assert "CUPTI dropped 0" in log
    matches = re.findall(r"CUPTI kernel (\d+) (\d+) (.+)", log)
    assert matches
    for calls, ns, signature in matches:
        name = signature.replace("(anonymous namespace)::", "").split("(")[0].split("::")[-1]
        kernels.append(dict(dataset=key, threads=threads, kernel=name, calls=calls, time_ns=ns))


for key in data:
    old, original, _ = read(server / "sft-old", key, "AVX512-16")
    new, reference, _ = read(local / "sft-final", key, "AVX512-16")
    for version, row in [("4eec615", old), ("accelerated", new)]:
        scores.append(dict(dataset=key, version=version, **pick(row, metrics), sha256=row["sha256"]))
    for host, version, folder, cases in tests:
        for case in cases:
            row, raw, log = read(folder, key, case)
            device = row["ext"] in ("AUTO", "CUDA")
            selected = "CUDA" if device else row["ext"]
            banner = log.splitlines()[1]
            if selected == "NONE":
                assert "Double precision" in banner and " with " not in banner
            else:
                assert "with " + selected in banner
            if row["threads"] != "1":
                assert f"threads({row['threads']})" in banner
            expected = reference if version == "accelerated" else original
            assert raw == expected, (key, case, folder)
            assert pick(row, metrics) == pick(old, metrics), (key, case, folder)
            assert row["msa_sha256"] == old["msa_sha256"]
            ident = dict(host=host, version=version, run=folder.name, dataset=key,
                         requested=row["ext"], selected=selected, threads=row["threads"])
            peak = peaks[row["pid"]] if device else ""
            runs.append(dict(**ident, **pick(row, ["wall_s", "bytes", "sha256", "gamma_lk"]),
                             peak_mib=peak, matches_wsl=int(raw == reference),
                             **pick(row, ["binary_sha256", "msa_sha256"])))
            if version != "4eec615":
                remainder = float(row["wall_s"]) - sum(float(row[name]) for name in phases)
                times.append(dict(**ident, **pick(row, phases), other=f"{remainder:.6f}",
                                  peak_mib=peak, wall_s=row["wall_s"]))
            if case == "CUDA-8":
                record_kernels(key, 8, log)

wave = server / "sft-waves"
assert (wave / "CUDA.nwk").read_bytes() == (wave / "AVX512.nwk").read_bytes()
record_kernels("unit_480", 1, (wave / "CUDA.log").read_text())
for host, version in sorted({(row["host"], row["version"]) for row in runs}):
    subset = [row for row in runs if (row["host"], row["version"]) == (host, version)]
    assert len({row["binary_sha256"] for row in subset}) == 1
    print(host, version, len(subset), "trees,", sum(row["matches_wsl"] for row in subset),
          "equal to accelerated WSL")
write_table("runs.tsv", runs)
write_table("phases.tsv", times)
write_table("accuracy.tsv", scores)
write_table("kernels.tsv", kernels)
