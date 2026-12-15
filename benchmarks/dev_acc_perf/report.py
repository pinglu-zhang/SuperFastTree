"""Check the retained evidence and regenerate the side-by-side Markdown tables."""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
columns = ["tree_acc", "shallow", "mid", "deep", "backbone", "boundary", "phy_f1", "gamma_lk", "wall_s"]
headings = ["TreeAcc", "Shallow", "Mid", "Deep", "Backbone", "Boundary", "Phylum F1", "Gamma20LogLk", "Wall (s)"]
kinds = {"T": "TrueMSA", "S": "SuperMUSCLE"}
suites = {"t1": "LucaProt", "t2": "RVMT"}


def rows(name):
    with (here / name).open() as data:
        return list(csv.DictReader(data, delimiter="\t"))


def keyed(name):
    data = rows(name)
    index = {(r["case"], r["msa"]): r for r in data}
    assert len(index) == len(data) == 22
    return index


def table(header, data):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |\n"
    return line(header) + line(["---"] + ["---:"] * (len(header) - 1)) + "".join(map(line, data)) + "\n"


before, after = keyed("baseline.tsv"), keyed("final.tsv")
assert before.keys() == after.keys()
measured = set()
for r in rows("serial.tsv"):
    key = (r["case"], r["msa"])
    tag = "base" if "-base" in r["run"] else "dev"
    ref = (before if tag == "base" else after)[key]
    assert (r["selected"], r["threads"]) == ("CUDA", "16")
    assert all(r[k] == ref[k] for k in ("sha256", "gamma_lk", "binary_sha256", "input_sha256"))
    assert (tag, key) not in measured
    measured.add((tag, key))
    ref["wall_s"] = r["wall_s"]
assert len(measured) == 44
for key in before:
    assert before[key]["input_sha256"] == after[key]["input_sha256"]
    for r in (before[key], after[key]):
        assert (r["n_seqs"], r["selected"], r["threads"]) == ("5000", "CUDA", "16")

trials = rows("ablations.tsv")
assert len(trials) == 100 and all(r["case"].endswith("_r1") for r in trials)
for trial in rows("screens.tsv"):
    runs = [r for r in trials if r["run"] == trial["run"]]
    assert len(runs) == int(trial["n"])
    for s in suites:
        for m in kinds:
            diff = []
            for r in runs:
                key = (r["case"], r["msa"])
                assert before[key]["input_sha256"] == r["input_sha256"]
                if trial["run"] == "symtieescape":
                    assert r["sha256"] == after[key]["sha256"]
                if key[0].startswith(s) and key[1] == m:
                    diff.append(float(r["tree_acc"]) - float(before[key]["tree_acc"]))
            assert trial[s + "_" + m] == (f"{mean(diff):+.4f}" if diff else "")


def summary(label, keys):
    cells = [label]
    for col in columns:
        x = [before[k][col] for k in keys]
        y = [after[k][col] for k in keys]
        if all(v == "" for v in x + y):
            cells.append("—")
            continue
        a, b = mean(map(float, x)), mean(map(float, y))
        fmt = ",.3f" if col == "gamma_lk" else ".2f"
        cells.append(f"{a:{fmt}} → {b:{fmt}}")
    diff = mean(float(after[k]["tree_acc"]) - float(before[k]["tree_acc"]) for k in keys)
    return cells[:2] + [f"{diff:+.3f}"] + cells[2:]


out = """# Paired 5K results

Each cell shows efe0433 → dev. Accuracy, recall and F1 are percentages.
Δ is the change in TreeAcc in percentage points. Means weight alignments equally.
An em dash means the metric does not apply. The scorer uses split sizes 2–49,
50–249 and ≥250. Gamma log likelihoods compare trees on the same alignment only.
The underlying TSVs preserve full precision and include the deep, backbone and boundary counts.
Wall times use [serial CUDA pairs](serial.tsv) at 16 threads. The builds ran
back to back, reversing order on alternating inputs. All 44 reruns matched the
original trees and likelihoods. Other GPU users were active. The [timing report](timing.md)
compares the two backends and records the largest CPU and GPU costs.

"""
for subset, label in [("r1", "Development"), ("r2", "Held-out validation")]:
    groups, cases = [], []
    for suite, name in suites.items():
        for kind, source in kinds.items():
            keys = sorted(k for k in before if k[0].startswith(suite) and k[0].endswith(subset) and k[1] == kind)
            groups.append(summary(f"{name} {source} (n={len(keys)})", keys))
            cases.extend(summary(f"{k[0]} · {source}", [k]) for k in keys)
    assert len(cases) == (14 if subset == "r1" else 8)
    header = ["TreeAcc", "Δ (pp)"] + headings[1:]
    out += f"## {label} ({subset})\n\n"
    out += table(["Quadrant"] + header, groups) + table(["Alignment"] + header, cases)
    for g in groups:
        print(subset, *g[:3])
(here / "results.md").write_text(out.rstrip() + "\n")

if (here / "parity.tsv").exists():
    hashes = rows("parity.tsv")
    representatives = {(case, msa) for case in ("t1_5k_std_r1", "t2_L2_rvmt_r1") for msa in kinds}
    assert set((r["case"], r["msa"]) for r in hashes) == representatives
    required = {("gpu1", e, n) for e, ns in {
        "CUDA": [1, 4, 16], "AUTO": [16], "AVX512": [1, 4, 16], "AVX2": [16], "NONE": [16]
    }.items() for n in ns} | {("wsl", "AVX512", n) for n in [1, 16, 32]}
    grid = {(e, n) for e in ("CUDA", "AUTO", "AVX512", "AVX2", "NONE") for n in (1, 4, 8, 16, 32)}
    for key in sorted(representatives):
        matching = [r for r in hashes if (r["case"], r["msa"]) == key]
        settings = {(r["host"], r["ext"], int(r["threads"])) for r in matching}
        assert len(settings) == len(matching) and required <= settings
        for r in matching:
            assert r["selected"] == ("CUDA" if r["ext"] == "AUTO" else r["ext"])
            assert all(r[k] == after[key][k] for k in ("sha256", "input_sha256", "gamma_lk"))
        print(key, len(settings), "identical outputs", after[key]["sha256"])
        assert grid <= {(e, n) for host, e, n in settings}

if (here / "paired.tsv").exists():
    paired = rows("paired.tsv")
    labels = ["base-CUDA", "dev-CUDA", "base-AVX512", "dev-AVX512"]
    by_case = {}
    for r in paired:
        key = r["case"], r["msa"]
        tag = r["run"].removeprefix("gpu1-pair-")
        ref = before if tag.startswith("base") else after
        assert tag in labels and tag.endswith(r["selected"]) and r["threads"] == "16"
        assert all(r[k] == ref[key][k] for k in ("sha256", "binary_sha256", "input_sha256", "gamma_lk"))
        by_case.setdefault(key, {})[tag] = float(r["wall_s"])
    assert len(paired) == 16 and len(by_case) == 4
    timing = """# Timing and hotspot checks

Each row covers the same 5K input on gpu1. The four combinations ran serially
at 16 threads, reversing order on alternate alignments. The ratios divide
dev AVX-512 seconds by dev CUDA seconds. Values above 1 favor CUDA.
One observation per cell cannot measure run-to-run variability.
See [paired.tsv](paired.tsv) for phases and GPU load at the start of each run.

"""
    times = []
    for key in sorted(by_case):
        times.append([f"{key[0]} · {kinds[key[1]]}", *[by_case[key][k] for k in labels]])
    times.append(["Total", *[sum(col) for col in list(zip(*times))[1:]]])
    timing += table(["Alignment", "Base CUDA (s)", "Dev CUDA (s)", "Base AVX-512 (s)",
                     "Dev AVX-512 (s)", "Ratio"],
                    [[name, *[f"{v:.2f}" for v in vals], f"{vals[3]/vals[1]:.3f}×"]
                     for name, *vals in times])
    total_base = sum(float(r["wall_s"]) for r in before.values())
    total_dev = sum(float(r["wall_s"]) for r in after.values())
    timing += (f"Across all 22 [serial CUDA pairs](serial.tsv), total process time changed from "
               f"{total_base:.2f} to {total_dev:.2f} seconds "
               f"({100*(total_dev/total_base-1):+.1f}%). The serial runs supply the wall times in "
               "[results.md](results.md). The original sweeps overlapped different amounts of "
               "other work and their times remain in baseline.tsv and final.tsv.\n\n")
    timing += """## Phase totals in seconds

Process wall time also includes uninstrumented work and startup. Phase values
are the engine's own timers. The ML-NNI timer includes the two-edge search.

"""
    phases = ["top_hits", "nj", "me_nni", "me_spr", "ml_len", "ml_nni", "site_lk", "support", "gamma"]
    timing += table(["Build and backend", *phases], [
        [label, *[f"{sum(float(r[p]) for r in paired if r['run'].endswith(label)):.3f}" for p in phases]]
        for label in labels])
    timing += """## Other thread and host measurements

The single-thread comparison uses the gpu1 parity runs. The CUDA and
AVX-512 runs took place at different times with shared device load.
The WSL CPU comparison alternated the revision order for successive
inputs, using the default backend setting at 16 threads. Each cell
is a process wall time in seconds. See [parity.tsv](parity.tsv) and
[wsl-pair.tsv](wsl-pair.tsv) for the original records.

"""
    wsl = rows("wsl-pair.tsv")
    comparison = []
    for key in sorted(by_case):
        times = []
        for backend in ("CUDA", "AVX512"):
            r, = (r for r in hashes if r["host"] == "gpu1" and r["threads"] == "1"
                  and r["ext"] == backend and (r["case"], r["msa"]) == key)
            times.append(float(r["wall_s"]))
        for tag, ref in [("baseline", before), ("final", after)]:
            r, = (r for r in wsl if (r["case"], r["msa"]) == key and r["run"] == tag)
            assert r["sha256"] == ref[key]["sha256"]
            times.append(float(r["wall_s"]))
        comparison.append([f"{key[0]} · {kinds[key[1]]}", *times])
    comparison.append(["Total", *[sum(col) for col in list(zip(*comparison))[1:]]])
    timing += table(["Alignment", "gpu1 dev CUDA 1", "gpu1 dev AVX-512 1",
                     "WSL base AVX-512 16", "WSL dev AVX-512 16"],
                    [[name, *[f"{v:.2f}" for v in vals]] for name, *vals in comparison])
    timing += """## Profile shares

CPU shares use sampled user-space instruction pointers across four WSL runs.
GPU shares use the sum of CUPTI kernel durations across four gpu1 runs.
Neither includes time waiting for the other processor. These profiles
come from separate runs and include concurrent machine activity.
Shares are exclusive. A caller's row excludes work in its callees.

"""
    for title, filename, field, value, extra in (
        ("WSL AVX-512", "perf.tsv", "method", "samples",
         {"gapScores", "gapProfiles", "tryMLReattachments"}),
        ("gpu1 CUDA", "kernels.tsv", "kernel", "ns", {"quartet::scoreCherries"})):
        profile = rows(filename)
        shares = []
        for rev in ("efe0433", "dev"):
            count = Counter()
            for r in profile:
                if r["revision"] == rev:
                    k = r[field].replace("void ", "").replace("veryfasttree::", "")
                    count[k] += int(r[value])
            total = sum(count.values())
            shares.append(Counter({k: 100 * v / total for k, v in count.items()}))
        names = set(k for share in shares for k, _ in share.most_common(10)) | extra
        names = sorted(names, key=lambda k: (-shares[1][k], k))
        timing += f"### {title}\n\n"
        timing += table([field.title(), "efe0433", "dev"],
                        [[f"`{k}`", *[f"{c[k]:.3f}%" for c in shares]] for k in names])
    (here / "timing.md").write_text(timing.rstrip() + "\n")
