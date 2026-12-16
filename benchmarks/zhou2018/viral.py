"""Measure simulated trees and cross-check fast_tree_eval with exact split scoring."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from run import p, predict, run, w

panels = [
    ("rvmt5", "t2_L2_rvmt_r1", "rvmt"),
    ("lp5", "t1_5k_std_r1", "lucaprot"),
    ("rvmt77", "t1_77k_std", "rvmt"),
]


def panel(k, ds):
    return (
        Path("/dev/shm") / ("sft_large_panel" if k == "rvmt77" else "sft_5k_panel") / ds
    )


def check(tree, src, suite):
    path = Path(tree)
    m = path.with_suffix(".score")
    if not m.exists():
        v = json.loads(subprocess.check_output([w / "score", path, src, suite]))
        mat = path.with_suffix(".tsv")
        mre = path.with_suffix(".mre")
        run(
            path.with_suffix(".fast"),
            [p / "tools/fast_tree_eval", src / "true_tree.nwk", path, mat, mre, path],
        )
        with open(mat) as f:
            cnt = sum(int(r["true_match"]) for r in csv.DictReader(f, delimiter="\t"))
        print(v, cnt, flush=True)
        assert int(v["tree_hit"].split("/")[0]) == cnt
        m.write_text(json.dumps(v))


if __name__ == "__main__":
    stage, *engines = sys.argv[1:]
    for k, ds, suite in panels:
        src = panel(k, ds)
        for i, (aln, label) in enumerate(
            [("true_msa_f90.afa", "T"), ("sm_none0_gap90.afa", "S")]
        ):
            for e, ext in enumerate(("AVX512", "CUDA")):
                for kind in engines[:: 1 if (i + e) % 2 == 0 else -1]:
                    key = k + label
                    if stage == "measure":
                        predict(kind, ext, "16", key, src / aln)
                    if stage == "score":
                        check(
                            w / (kind + "_" + ext + "_16") / (key + ".nwk"), src, suite
                        )
