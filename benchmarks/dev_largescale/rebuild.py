"""Re-score the available gpu1 trees and merge pre-restart observations.

Run from benchmarks/dev_largescale. The scratch argument holds logs/, completed/,
fast_score_unified and resume/{logs.tar.gz,results.tsv,ablations.tsv}.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import report


def records(previous):
    for filename in ("results.tsv", "ablations.tsv"):
        with (previous / filename).open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                row["threads"] = int(row["threads"])
                for key in [*report.TIMING, "tree_acc"]:
                    row[key] = json.loads(row[key]) if row[key] else None
                row["score_origin"] = "pre-restart"
                yield row


def link(source, target):
    if not target.exists():
        target.symlink_to(source)


def main():
    scratch = Path(sys.argv[1]).resolve()
    previous = scratch / "resume"
    work = scratch / "recap/sft3"
    remote = work / "remote"
    (remote / "trees").mkdir(parents=True, exist_ok=True)
    link(scratch / "logs", remote / "logs")
    with tarfile.open(previous / "logs.tar.gz") as archive:
        for item in archive:
            group, name = item.name.split("/")
            if group == "remote":
                continue
            if group == "perf":
                dest = work / name
            else:
                dest = (work if group == "sft3" else work / group) / "logs" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile(item).read())

    staged = Path(os.environ["TREES"])
    for record in (remote / "logs").glob("*.json"):
        name = record.with_suffix(".nwk").name
        tree = next(p / name for p in (scratch / "completed", staged, scratch / "evidence/trees")
                    if (p / name).is_file())
        link(tree, remote / "trees" / name)

    previous_rows = {row["run"]: row for row in records(previous)}
    originals = {key: value for key, value in previous_rows.items() if not key.startswith("remote/")}
    os.environ["SCORE_HOST"] = "gpu1"
    fresh = list(report.collect(scratch / "fast_score_unified", [remote]))
    checked = 0
    for row in fresh:
        if row["run"] in previous_rows:
            old = previous_rows[row["run"]]
            for k in (*report.HASHES, "tree_hit", "shallow_hit", "mid_hit", "deep_hit",
                      "backbone_hit", "boundary_hit", "gamma_lk"):
                assert str(row.get(k) or "") == old[k], (row["run"], k)
            checked += 1
    assert checked + len(originals) == len(previous_rows)
    print(f"{len(fresh)} fresh gpu1 scores, {checked} overlapping predictions agree, "
          f"{len(originals)} earlier records retained")
    report.render([*originals.values(), *fresh], Path.cwd())
    subprocess.run([sys.executable, "profiles.py", work], check=True)
    subprocess.run([sys.executable, "verify_records.py"], check=True)


if __name__ == "__main__":
    main()
