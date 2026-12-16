"""Score completed concatenated trees with IQ-TREE on fixed topologies."""

import json
import sys

from run import cases, d, iq, run, w

group, *folders = sys.argv[1:]
for a in cases(group, "1"):
    k = a["case_id"]
    aln = d / a["rel_path"]
    for folder in folders:
        tree = w / folder / (k + ".nwk")
        if not (w / folder / (k + ".json")).exists():
            continue
        pre = w / folder / ("iq_" + k)
        # The manifest contains AA only. Preserve the exact invocation
        # of completed jobs that used automatic sequence type detection.
        meta = pre.with_suffix(".json")
        st = ["-st", "AA"]
        if meta.exists() and "-st" not in json.loads(meta.read_text())["cmd"]:
            st = []
        run(
            pre,
            [
                iq,
                "-s",
                aln,
                *st,
                "-m",
                "LG+G4",
                "-te",
                tree,
                "-nt",
                "4",
                "-seed",
                "1",
                "-pre",
                pre,
            ],
        )
