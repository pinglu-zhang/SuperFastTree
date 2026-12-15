"""Score complete .time/.nwk/.log triples from measure.py using the staged 5K harness."""
import csv
import hashlib
import os
from pathlib import Path
import re
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


panel = Path(os.environ.get("PANEL", "/dev/shm/sft_5k_panel"))
tax = panel / "rdrp.taxALL.220102.mod.tab"
script = panel / "eval_harness.py"
# Redirect the harness's absolute taxonomy path to the staged copy. The
# scoring functions run unchanged and its dataset registry is unused.
scope = {"__name__": "staged_harness", "__file__": str(script)}
code = re.sub(r"(?m)^TAX_PATH = .*$", f"TAX_PATH = Path({str(tax)!r})", script.read_text())
exec(compile(code, script, "exec"), scope)
phases = "top_hits nj me_nni me_spr ml_len ml_nni site_lk support gamma".split()


def record(path):
    wall, ext, threads, sha, binary = path.read_text().strip().split("\t")
    case, msa = path.stem.rsplit("_", 1)
    folder = panel / case
    src = folder / {"T": "true_msa_f90.afa", "S": "sm_none0_gap90.afa"}[msa]
    tree = path.with_suffix(".nwk")
    log = path.with_suffix(".log").read_text()
    selected, count = re.search(r"Double precision(?: with (\w+))?(?: using threads\((\d+)\))?", log).groups()
    selected = selected or "NONE"
    assert selected == ("CUDA" if ext == "AUTO" else ext) and threads == (count or "1")
    assert "TreeCompleted" in log and sha == digest(tree)
    gamma, alpha = re.findall(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+) alpha = ([0-9.]+)", log)[-1]
    timings = dict(re.findall(r"SFT timing (\w+) ([0-9.]+)", log))
    row = dict(run=path.parent.name, case=case, msa=msa, ext=ext, selected=selected, threads=threads,
               wall_s=wall, gamma_lk=gamma, alpha=alpha, sha256=sha, input_sha256=digest(src),
               binary_sha256=binary)
    row.update({key: timings[key] for key in phases})
    if not path.parent.name.startswith(("gpu1-", "wsl-")):
        suite = "lucaprot" if case.startswith("t1_") else "rvmt"
        row.update(scope["score_tree_unified"](tree, folder, suite, 50, 250))
        assert row["n_seqs"] == 5000
        row["n_seqs"] = row.pop("n_seqs")
    return row


for tag in sys.argv[1:]:
    directory = Path(tag)
    rows = [record(p) for p in sorted(directory.glob("*.time"))]
    with directory.with_suffix(".tsv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if "tree_acc" in row:
            print(tag, row["case"], row["msa"], *[
                round(row[k], 3) if row[k] is not None else "-"
                for k in ["tree_acc", "shallow", "mid", "deep", "backbone", "boundary", "phy_f1"]
            ])
