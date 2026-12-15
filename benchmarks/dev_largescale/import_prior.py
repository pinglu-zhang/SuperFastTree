"""Verify archived predictions against the checked-in manifests and stage inputs for report.py."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copyfile


BENCH = Path(__file__).resolve().parents[1]
CASES = {"lp_5k_std_r1": "t1_5k_std_r1", "rvmt_5k_L2_r1": "t2_L2_rvmt_r1",
         "rvmt_77k_std": "t1_77k_std"}
MSA = {"T": "true_msa_f90.afa", "S": "sm_none0_gap90.afa"}
TAX = "rdrp.taxALL.220102.mod.tab"


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(out, tree, folder, row):
    log = tree.with_suffix(".log")
    text = log.read_text()
    source = folder / MSA[row["msa"]]
    assert digest(source) == row["input_sha256"], source
    assert digest(tree) == row["sha256"], tree
    assert "TreeCompleted" in text and f"Double precision with {row['selected']} using threads(16)" in text
    assert text.splitlines()[0].endswith(f"/{folder.name}/{source.name}"), log
    for phase, seconds in re.findall(r"SFT timing (\w+) ([0-9.]+)", text):
        assert phase not in row or float(row[phase]) == float(seconds), (log, phase)
        row[phase] = float(seconds)
    likelihood = re.search(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+)", text)[1]
    assert row.get("gamma_lk", likelihood) == likelihood
    row.update(gamma_lk=likelihood, archive_log_sha256=digest(log), rss_kib=None)
    name = "-".join(str(row[k]) for k in ("rev", "host", "case", "msa", "backend", "threads"))
    copyfile(tree, out / "trees" / f"{name}.nwk")
    copyfile(log, out / "logs" / f"{name}.log")
    (out / "logs" / f"{name}.json").write_text(json.dumps(row) + "\n")
    print(name, row["sha256"], row["source"])


def stage2(out, tmp, five):
    run = "wsl-AVX512-16"
    data = [r for r in records(BENCH / "dev_acc_perf/parity.tsv") if r["run"] == run]
    assert len(data) == 4
    for r in data:
        tree = tmp / "sftB/lab" / run / f"{r['case']}_{r['msa']}.nwk"
        stamp = tree.with_suffix(".time").read_text().strip().split("\t")
        assert stamp == [r[k] for k in ("wall_s", "ext", "threads", "sha256", "binary_sha256")]
        r.update(rev="abafc7d", source=f"dev_acc_perf/{run}", backend=r["ext"],
                 wall_s=float(r["wall_s"]), vram_mib=None)
        stage(out, tree, five / r["case"], r)


def stage_gpu2(out, tmp, five, large):
    archive = BENCH / "stage_gpu2"
    phases = records(archive / "phases.tsv")
    inputs = {r["dataset"]: r for r in records(archive / "inputs.tsv")}
    runs = records(archive / "runs.tsv")
    selected = [r for r in runs if r["threads"] == "16" and (
        r["run"] == "sft-g3-77k" or
        (r["run"] in {"sft-g3-wsl", "sft-g3-gpu1"} and r["requested"] in {"AVX512", "CUDA"}))]
    assert len(selected) == 7
    for r in selected:
        dataset, backend, run = r["dataset"], r["requested"], r["run"]
        panel = large if run == "sft-g3-77k" else five
        folder = panel / CASES[dataset]
        tsv = tmp / run / f"{backend}-16-{dataset}.tsv"
        raw, = records(tsv)
        times, = [p for p in phases if all(p[k] == r[k] for k in ("run", "dataset", "threads", "requested"))]
        for manifest in (r, times, inputs[dataset]):
            for k in manifest.keys() & raw.keys():
                assert raw[k] == manifest[k], (tsv, k, raw[k], manifest[k])
        assert digest(folder / "true_tree.nwk") == raw["truth_sha256"]
        assert digest(panel / TAX) == raw["tax_sha256"]
        assert digest(five / "eval_harness.py") == raw["scorer_sha256"]
        for name in ("leaf_meta", "backbone_splits"):
            if raw[name + "_sha256"]:
                assert digest(folder / f"{name}.tsv") == raw[name + "_sha256"]
        row = dict(rev="0662d11", case=folder.name, msa="T", threads=16, host=r["host"],
                   source=f"stage_gpu2/{run}", instrument="CUPTI" if r["cupti"] == "1" else "",
                   backend=backend, selected=r["selected"], input_sha256=r["msa_sha256"],
                   sha256=r["sha256"], binary_sha256=r["binary_sha256"], gamma_lk=r["gamma_lk"],
                   wall_s=float(r["wall_s"]), vram_mib=int(r["peak_mib"]) if r["peak_mib"] else None)
        for phase in ("top_hits", "nj", "me_nni", "me_spr", "ml_len", "ml_nni", "site_lk", "support", "gamma"):
            row[phase] = float(times[phase])
        stage(out, tsv.with_suffix(".nwk"), folder, row)
    return {r["binary_sha256"] for r in selected if r["host"] == "wsl"}


def perf(out, tmp, five, binaries):
    # The original perf traces have phase timers and internal elapsed time
    # only. Verify the executable named in the log against the Stage GPU2 hash.
    exe = tmp / "sft-g2/superFastTree"
    binary = digest(exe)
    assert binaries == {binary}
    for r in records(BENCH / "dev_perf/inputs.tsv"):
        case, filename = r["input"].split("/")
        if filename != MSA["S"]:
            continue
        tree = tmp / "sft-dev-a/raw" / f"{case}-{Path(filename).stem}.nwk"
        text = tree.with_suffix(".log").read_text()
        assert text.startswith(f"Command: {exe} ") and "perf record:" in text
        row = dict(rev="0662d11", case=case, msa="S", threads=16, host="wsl", source="dev_perf/raw",
                   instrument="perf", backend="AVX512", selected="AVX512", input_sha256=r["input_sha256"],
                   sha256=r["sha256"], binary_sha256=binary, wall_s=None, vram_mib=None,
                   internal_s=float(re.search(r"Total time: ([0-9.]+) seconds", text)[1]))
        stage(out, tree, five / case, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archives", type=Path, default=Path("/tmp"))
    args = parser.parse_args()
    five, large = Path(os.environ["FIVE_PANEL"]), Path(os.environ["LARGE_PANEL"])
    for sub in ("trees", "logs"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    stage2(args.out, args.archives, five)
    binaries = stage_gpu2(args.out, args.archives, five, large)
    perf(args.out, args.archives, five, binaries)


if __name__ == "__main__":
    main()
