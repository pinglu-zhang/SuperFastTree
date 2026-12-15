"""Run the unchanged official score_tree_unified on development predictions and compare JSON fields."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(binary, score, script, ds, suite, prediction, size):
    cuts = (50, 250) if size < 20000 else (100, 1000)
    expected = score(prediction, ds, suite, *cuts)
    start = perf_counter()
    result = json.loads(subprocess.check_output([binary, prediction, ds, suite]))
    seconds = perf_counter() - start
    assert expected["n_seqs"] == size
    for key, value in expected.items():
        if result[key] != value:
            raise ValueError(f"{prediction} {key} expected {value!r}, got {result[key]!r}")
    return dict(dataset=ds.name, suite=suite, prediction=prediction.name, sha256=digest(prediction),
                truth_sha256=digest(ds / "true_tree.nwk"), harness_sha256=digest(script),
                fields_equal=len(expected), score_s=f"{seconds:.6f}", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("panel5", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("lucaprot_5k", type=Path)
    parser.add_argument("rvmt_5k", type=Path)
    parser.add_argument("lucaprot_46k", type=Path)
    args = parser.parse_args()
    script = args.panel5 / "eval_harness.py"
    taxonomy = args.panel5 / "rdrp.taxALL.220102.mod.tab"
    # Redirect the harness's taxonomy file to the staged copy as in Stage 2.
    source = re.sub(r"(?m)^TAX_PATH = .*$", f"TAX_PATH = Path({str(taxonomy)!r})", script.read_text())
    scope = {"__name__": "staged_harness", "__file__": str(script)}
    exec(compile(source, script, "exec"), scope)
    writer = None
    for folder, suite, prediction, size in (
        (args.panel5 / "t1_5k_std_r1", "lucaprot", args.lucaprot_5k, 5000),
        (args.panel5 / "t2_L2_rvmt_r1", "rvmt", args.rvmt_5k, 5000),
        (args.large / "sg_rep_03_SG018", "lucaprot", args.lucaprot_46k, 46615),
    ):
        row = compare(args.binary.resolve(), scope["score_tree_unified"], script, folder,
                      suite, prediction, size)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys(), delimiter="\t", lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
