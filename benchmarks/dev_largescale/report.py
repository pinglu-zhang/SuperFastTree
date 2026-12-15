"""Score measure.py outputs and generate the Stage 3 tables from completed runs."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time


REVISIONS = ("0662d11", "abafc7d", "dev")
EARLY_BUILDS = {
    "7f914f7ca99ea0ba09ef756e94a362616b9eb69803492b6936dc0c3b1f95e064",
    "c423336b70d8e128a2e899253a1b1a2170ddbc0e48db498e2b18ddc9790134dd",
}
PANELS = {
    "5K guard": ("t1_5k_std_r1", "t2_L2_rvmt_r1"),
    "Development": ("sg_rep_02_SG019", "sg_rep_04_SG006", "sg_rep_03_SG018", "t1_77k_std"),
    "Held-out validation": ("sg_rep_06_SG024", "t1_77k_stress", "t3_global_species90_std",
                            "t3_global_510k_std", "t3_global_510k_stress"),
}
PANEL = {case: panel for panel, cases in PANELS.items() for case in cases}
PHASES = "top_hits nj me_nni me_spr ml_len ml_nni site_lk support gamma".split()
RUN = "run rev host panel suite case msa backend selected threads source instrument".split()
HASHES = "input_sha256 binary_sha256 sha256".split()
ACCURACY = ("n_seqs tree_acc tree_hit delta_master_pp delta_stage2_pp shallow shallow_hit mid mid_hit "
            "deep deep_hit backbone backbone_hit boundary boundary_hit phy_f1").split()
TIMING = ["wall_s", "rss_kib", "vram_mib", *PHASES]
RESULT = [*RUN, *ACCURACY, "gamma_lk", *TIMING, *HASHES, "internal_s", "archive_log_sha256", "score_s", "score_origin"]
PARITY = [*RUN, *HASHES, "gamma_lk", "observations", "distinct_sha256", "comparison"]
PAIR = ["rev", "host", "case", "msa", "threads", "source", "input_sha256", "same_tree", "same_binary"]
PAIR += [f"{backend}_{field}" for backend in ("avx512", "cuda")
         for field in ["run", "binary_sha256", "sha256", "gamma_lk", *TIMING]]
PAIR += [f"{field}_speedup" for field in ["wall_s", *PHASES]]


def collect(binary, directories):
    for directory in directories:
        for path in sorted((directory / "logs").glob("*.json")):
            row = json.loads(path.read_text())
            if row["binary_sha256"] in EARLY_BUILDS:
                row["rev"] = "before_mapped_nj"
            elif row["rev"] == "repeat":
                row["rev"] = "dev"
            case = row["case"]
            row["threads"] = int(row["threads"])
            row["run"] = f"{directory.name}/{path.stem}"
            row.setdefault("source", "measure.py")
            log = path.with_suffix(".log").read_text()
            if "CUPTI dropped " in log:
                row["instrument"] = "CUPTI"
            if row["host"] == "wsl" and row["rev"] == "abafc7d" and case == "sg_rep_03_SG018":
                row["instrument"] = "perf (NJ sample)"
            if path.stem == "dev-wsl-t1_77k_std-T-AVX512-16":
                row["instrument"] = "perf (NJ sample)"
            tree = directory / "trees" / path.with_suffix(".nwk").name
            if sha256(tree.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"{tree} disagrees with {path}")
            if case != "sample":
                row["panel"] = PANEL.get(case, "Other")
                row["suite"] = "rvmt" if case.startswith(("t1_77k", "t2_L2_rvmt")) else "lucaprot"
                env = "FIVE_PANEL" if row["panel"] == "5K guard" else "LARGE_PANEL"
                folder = Path(os.environ[env]) / case
                args = [binary, tree, folder, row["suite"]]
                start = time.perf_counter()
                row.update(json.loads(subprocess.check_output(args)))
                row["score_s"] = round(time.perf_counter() - start, 6)
                row["score_origin"] = os.environ.get("SCORE_HOST", "direct")
            yield row


def add_comparisons(rows):
    # Only pair the same alignment bytes. A divergent baseline cannot supply
    # a unique reference tree, so leave its delta blank.
    groups = defaultdict(list)
    for row in rows:
        key = row["case"], row["msa"], row["input_sha256"]
        groups[key, row["rev"]].append(row)
    for (key, rev), group in groups.items():
        count = len({r["sha256"] for r in group})
        comparison = "single" if len(group) == 1 else "identical" if count == 1 else "different"
        for row in group:
            row.update(observations=len(group), distinct_sha256=count, comparison=comparison)
            if "tree_acc" not in row:
                continue
            for base, field in zip(REVISIONS[:2], ("delta_master_pp", "delta_stage2_pp")):
                refs = groups.get((key, base), [])
                if base != rev and len({r["sha256"] for r in refs}) == 1:
                    row[field] = row["tree_acc"] - refs[0]["tree_acc"]


def pairs(rows):
    groups = defaultdict(lambda: defaultdict(list))
    fields = ("rev", "host", "case", "msa", "threads", "source", "input_sha256")
    for row in rows:
        if row["threads"] == 16 and row["backend"] == row.get("selected"):
            groups[tuple(row[k] for k in fields)][row["backend"]].append(row)
    for key, backend in groups.items():
        for cpu, gpu in zip(backend["AVX512"], backend["CUDA"]):
            pair = dict(zip(fields, key))
            pair["same_tree"] = cpu["sha256"] == gpu["sha256"]
            pair["same_binary"] = cpu["binary_sha256"] == gpu["binary_sha256"]
            for prefix, run in (("avx512", cpu), ("cuda", gpu)):
                for field in ["run", "binary_sha256", "sha256", "gamma_lk", *TIMING]:
                    pair[f"{prefix}_{field}"] = run.get(field)
            for field in ["wall_s", *PHASES]:
                if gpu.get(field) and cpu.get(field) is not None:
                    pair[f"{field}_speedup"] = cpu[field] / gpu[field]
            yield pair


def save(path, fields, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def coverage(rows):
    for case, panel in PANEL.items():
        for msa in ("T", "S"):
            group = [r for r in rows if (r["case"], r["msa"]) == (case, msa)]
            if len({r["input_sha256"] for r in group}) > 1:
                raise ValueError(f"Different input bytes for {case} {msa}")
            record = dict(panel=panel, case=case, msa=msa)
            for rev in REVISIONS:
                runs = [r for r in group if r["rev"] == rev]
                record[rev] = len(runs)
            final = [r for r in group if r["rev"] == "dev"]
            if final:
                record["hosts"] = ",".join(sorted({r["host"] for r in final}))
                record["settings"] = len({(r["backend"], r["threads"]) for r in final})
                record["trees"] = len({r["sha256"] for r in final})
                record["likelihoods"] = len({r["gamma_lk"] for r in final})
                record["cuda_avx512_hosts"] = ",".join(sorted(
                    {r["host"] for r in final if r["backend"] == "CUDA" and r["threads"] == 16}
                    & {r["host"] for r in final if r["backend"] == "AVX512" and r["threads"] == 16}))
            yield record


def table(headings, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |\n"
    return line(headings) + line(["---"] + ["---:"] * (len(headings) - 1)) + "".join(map(line, rows)) + "\n"


def num(value, spec=".3f"):
    return "—" if value is None or value == "" else format(float(value), spec)


def label(r):
    suffix = "" if r.get("source", "measure.py") == "measure.py" else " †"
    return f"{r['case']} {r['msa']} · {r['rev']} · {r['host']}{suffix}"


def provenance(rows):
    if not any(r["source"] != "measure.py" for r in rows):
        return ""
    return """† marks archived observations imported by [import_prior.py](import_prior.py).
Their source and profiler are recorded in [results.tsv](results.tsv).
The archived 77K AUTO measurement includes CUPTI profiling. The archived 5K
SuperMUSCLE master captures used perf and recorded only the program's internal
elapsed time. Their external wall time remains blank. Historical timings reflect
the load during those earlier sessions.

"""


def setting(r):
    backend = r["backend"]
    if backend == "AUTO" and r.get("selected"):
        backend += "→" + r["selected"]
    return f"{backend} × {r['threads']}"


def results(rows):
    text = """# Stage 3 accuracy and resource use

T denotes TrueMSA and S denotes SuperMUSCLE Gap <90%. The tables use percentages for
split recall and phylum F1. Parentheses show recovered and eligible splits. Below
20,000 leaves the mid and deep bands begin at 50 and 250. At or above 20,000
they begin at 100 and 1,000. A dash indicates an unavailable or inapplicable value.

TreeAcc changes are percentage points relative to master `0662d11` and Stage 2
`abafc7d` for the same input SHA-256. The corresponding baseline must have one
distinct output hash. Compare Gamma20LogLk only within the same alignment.
[Full precision, counts, timings and hashes](results.tsv) accompany the
[backend comparisons](timing.md), [parity observations](parity.tsv) and
[experimental revisions](ablations.tsv).

"""
    text += provenance(rows)
    text += ("[Study notes and limitations](README.md) cover selection, shared load and missing runs. "
             "The Markdown tables omit repeated 5K parity tests outside 16 threads. "
             "All observations remain in the TSV files.\n\n")
    rows = [r for r in rows if r["panel"] != "5K guard" or r["threads"] == 16]
    for panel in [*PANELS, "Other"]:
        group = [r for r in rows if r["panel"] == panel]
        if not group:
            continue
        text += f"## {panel}\n\n"
        measurements = []
        for r in group:
            values = [label(r), setting(r), r["n_seqs"], num(r["tree_acc"]),
                      num(r.get("delta_master_pp"), "+.3f"), num(r.get("delta_stage2_pp"), "+.3f")]
            for field in ("shallow", "mid", "deep", "backbone", "boundary"):
                value = num(r.get(field))
                hits = r.get(field + "_hit")
                values.append(f"{value} ({hits})" if hits and value != "—" else value)
            measurements.append([*values, num(r.get("phy_f1")), num(r.get("gamma_lk")),
                                 num(r.get("wall_s"), ".2f")])
        text += table(["Alignment · revision · host", "Backend × threads", "N", "TreeAcc",
                       "Δ master", "Δ Stage 2", "Shallow", "Mid", "Deep", "Backbone", "Boundary",
                       "Phylum F1", "Gamma20LogLk", "Wall (s)"], measurements)
    text += """## Peak memory

RSS is the process high-water mark. GPU memory is the largest per-process
NVML sample recorded during a run. Missing GPU observations remain blank in the TSV.

"""
    text += table(["Alignment · revision · host", "Backend × threads", "RSS (MiB)", "VRAM (MiB)"],
                  [[label(r), setting(r), num(r["rss_kib"] / 1024 if r.get("rss_kib") else None, ".1f"),
                    num(r.get("vram_mib"), ".1f")] for r in rows])
    return text.rstrip() + "\n"


def timing(rows, matched):
    text = """# Stage 3 timing

Each [pair](pairs.tsv) uses the same revision, host, input SHA-256 and 16 threads,
with explicit AVX-512 and CUDA selection. Repeats are paired in input order.
Ratios divide AVX-512 seconds by CUDA seconds. Values above one favor CUDA.
The hash columns compare complete Newick outputs and executables independently.
Pairing alone establishes neither consecutive execution nor equal machine load.

"""
    text += provenance(rows)
    text += ("See [measurement notes](README.md) for load and ordering, "
             "[CPU samples](perf.tsv) for user-space hotspots and "
             "[CUPTI activity](kernels.tsv) for device kernel durations.\n\n")
    rows = [r for r in rows if r["panel"] != "5K guard" or r["threads"] == 16]
    if matched:
        text += table(["Alignment · revision · host", "AVX-512 (s)", "CUDA (s)", "Ratio",
                       "Same tree", "Same binary"],
                      [[label(r), num(r.get("avx512_wall_s")), num(r.get("cuda_wall_s")),
                        num(r.get("wall_s_speedup")), r["same_tree"], r["same_binary"]] for r in matched])
        text += "## Phase speedups\n\n"
        text += table(["Alignment · revision · host", *PHASES],
                      [[label(r), *[num(r.get(p + "_speedup")) for p in PHASES]] for r in matched])
    else:
        text += "No complete 16-thread pairs were available.\n\n"
    text += """## Process and phase times in seconds

The internal timers omit startup and other work outside the measured phases.
An em dash indicates a missing timer or a ratio with a zero denominator.

"""
    text += table(["Alignment · revision · host", "Backend × threads", "Wall", *PHASES],
                  [[label(r), setting(r), *[num(r.get(p)) for p in ["wall_s", *PHASES]]] for r in rows])
    return text.rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer", type=Path)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    rows = list(collect(args.scorer.resolve(), args.directories))
    render(rows, args.out)


def render(rows, out):
    add_comparisons(rows)
    cases = [*PANEL, *(sorted({r["case"] for r in rows} - PANEL.keys()))]
    rows.sort(key=lambda r: (cases.index(r["case"]), r["msa"] != "T",
                             REVISIONS.index(r["rev"]) if r["rev"] in REVISIONS else 3,
                             r["host"], r["threads"], r["backend"]))
    standard = [r for r in rows if r["rev"] in REVISIONS]
    scored = [r for r in standard if r["case"] != "sample"]
    trials = [r for r in rows if r["rev"] not in REVISIONS]
    matched = list(pairs(scored))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "results.tsv", RESULT, scored)
    save(out / "parity.tsv", PARITY, standard)
    save(out / "pairs.tsv", PAIR, matched)
    save(out / "ablations.tsv", RESULT, trials)
    save(out / "coverage.tsv", ["panel", "case", "msa", *REVISIONS, "hosts", "settings", "trees",
                                "likelihoods", "cuda_avx512_hosts"], coverage(scored))
    (out / "results.md").write_text(results(scored))
    (out / "timing.md").write_text(timing(scored, matched))
    print(f"{len(scored)} scored runs, {len(standard)} parity records, "
          f"{len(matched)} pairs, {len(trials)} trials")


if __name__ == "__main__":
    main()
