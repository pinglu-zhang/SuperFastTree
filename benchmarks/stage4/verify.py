"""Check the recorded runs and comparison tables with Python 3, offline."""

import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parent
BASE = "dd9bcd5"
FINAL = "stage4"
BUILDS = {"VFT", "d5e480d", BASE, FINAL}
GRIDS = {"WhelA7__Gene_0975.aln", "nt", "WhelA7", "rvmt5T"}
CELLS = set(product(("NONE", "AVX2", "AVX512", "CUDA", "AUTO"), (1, 4, 16, 32)))
CPU = {"ar53", "WhelA7", "BoroA6", "HugA11", "KatzA10", "ChenA4"}


def read(name):
    with (ROOT / (name + ".tsv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def identity(row):
    return row["sha256"], row["native_g4"], row["gamma20"]


def panel(name, count):
    records = read(name)
    cases = {r["case"] for r in records}
    index = {(r["case"], r["build"]): r for r in records}
    check(len(cases) == count and len(index) == len(records), name)
    check(set(index) == set(product(cases, BUILDS)), name)
    return cases, index


def main():
    matrices, trees = panel("matrices", 12)
    genes, single = panel("genes", 90)
    viral, controls = panel("viral", 6)
    all_cases = matrices | genes | viral | {"ar53", "nt"}
    check(len(all_cases) == 110 and "XiD4" in matrices, "panel coverage")

    baseline = {}
    final = {}
    for r in read("runs"):
        c = r["case"]
        check(re.fullmatch("[0-9a-f]{64}", r["sha256"]), c)
        if r["build"] == BASE:
            check(baseline.setdefault(c, identity(r)) == identity(r), c)
        if r["build"] == FINAL:
            key = (c, r["backend"], int(r["threads"]))
            check(key not in final and float(r["seconds"]) > 0, key)
            final[key] = r
    expected = {(c, "CUDA", 16) for c in all_cases}
    expected.update((c, "AVX512", 16) for c in CPU | viral | genes | {"XiD4"})
    expected.update((c, e, t) for c in GRIDS for e, t in CELLS)
    check(set(final) == expected, expected ^ set(final))
    check(set(baseline) == all_cases, "baseline coverage")
    check(len({r["binary"] for r in final.values()}) == 1, "mixed release binaries")
    for key, row in final.items():
        check(identity(row) == baseline[key[0]], key)
        check(isfinite(float(row["gamma20"])), key)
        if key[0] not in viral:
            check(isfinite(float(row["native_g4"])), key)

    for r in read("checkpoints"):
        check(identity(r) == baseline[r["case"]], (r["build"], r["case"]))
    portable = read("builds")
    check({(r["build"], r["backend"]) for r in portable}
          == set(product((BASE, FINAL), ("NONE", "AVX2"))), "separate builds")
    for r in portable:
        check(identity(r) == baseline["WhelA7"], r["binary"])
    profiles = read("profiles")
    pairs = {(r["build"], r["case"], r["backend"]): r for r in profiles}
    check(len(pairs) == len(profiles) == 14, "profile coverage")
    for key, r in pairs.items():
        check(baseline[r["case"]][0] == r["sha256"], r["case"])
        fields = ("NJ", "ME", "prepare", "fit", "neighbors", "screen", "polish",
                  "refineSplits", "support", "Gamma20", "other")
        check(isclose(sum(float(r[f]) for f in fields), float(r["seconds"]), abs_tol=.001), key)
        a, b = (pairs[build, r["case"], r["backend"]] for build in (BASE, FINAL))
        for field in ("fits", "fit_evals", "fit_rejections", "local_rejections", "screen_calls"):
            check(a[field] == b[field], (key, field))

    timings = {(r["case"], r["backend"]): r for r in read("speed")}
    for (c, e), r in timings.items():
        check(isclose(float(r["stage4_s"]), float(final[c, e, 16]["seconds"]), abs_tol=.001), c)
        for b, field in (("dd9bcd5_s", "vs_dd9bcd5"), ("VFT_cpu_s", "vs_VFT")):
            check(isclose(float(r[b]) / float(r["stage4_s"]), float(r[field]), abs_tol=.002), (c, field))
    for c in ("WhelA7", "BoroA6"):
        times = [float(r["seconds"]) for r in read("repeats") if r["case"] == c]
        reported = float(timings[c, "AVX512"]["dd9bcd5_s"])
        check(len(times) == 3 and isclose(sorted(times)[1], reported, abs_tol=.001), c)

    ar = [r for r in read("ar53") if r["build"] == FINAL]
    check({r["backend"] for r in ar} == {"AVX512", "CUDA"}, "ar53 backends")
    for r in ar:
        check(r["sha256"] == baseline["ar53"][0], "ar53 hash")
        check(int(r["shared"]) >= 8846 and float(r["nRF"]) <= .126, "ar53 splits")
        check(float(r["IQ_WAG_G4"]) >= -12402122, "ar53 refit")
        for rank, expected in zip(("p__", "c__", "o__", "f__"), ("21/23", "59/62", "140/142", "449/458")):
            check(r[rank] == expected, rank)

    for (c, build), r in {**trees, **single, **controls}.items():
        if build in (BASE, FINAL):
            check(r["sha256"] == baseline[c][0], c)
    for c in matrices | genes:
        table = trees if c in matrices else single
        for field in ("IQ_G4", "nRF_IQ", "nRF_RAxML", "nRF_published"):
            check(table[c, FINAL][field] == table[c, BASE][field], (c, field))
        if c in genes or c == "XiD4":
            for field in ("nRF_IQ", "IQ_G4"):
                check(isclose(float(table[c, FINAL][field]), float(table[c, "d5e480d"][field]),
                              rel_tol=0, abs_tol=1e-8), (c, field))
    for c in ("WhelA7", "BoroA6", "YangA8", "ChenA4", "XiD4"):
        for field in ("nRF_IQ", "nRF_RAxML"):
            check(float(trees[c, FINAL][field]) == 0, (c, field))
    for c, floor in (("HugA11", -5506400), ("KatzA10", -6606800)):
        check(float(trees[c, FINAL]["native_G4"]) >= floor, c)
    published = [trees[c, FINAL]["nRF_published"] for c in matrices - {"XiD4"}]
    rf = [float(x) for x in published if x != "NA"]
    check(len(rf) == 10 and mean(rf) <= .068, "published references")

    for c in viral:
        now, old = controls[c, FINAL], controls[c, "d5e480d"]
        check(now["sha256"] == old["sha256"], c)
        for field in ("tree_acc", "shallow", "mid", "deep", "phy_f1"):
            a, b = now[field], old[field]
            check(a == b or isclose(float(a), float(b), rel_tol=0, abs_tol=1e-7), (c, field))
    print(f"{len(final)} release runs across {len(all_cases)} inputs match {BASE}.")
    print(f"{len(GRIDS)} complete grids. Mean published nRF {mean(rf):.8f}.")


if __name__ == "__main__":
    main()
