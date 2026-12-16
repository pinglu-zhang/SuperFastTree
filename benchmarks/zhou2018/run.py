"""Launch a case from the Zhou AA manifest. Use an empty scratch tree for replay."""

import concurrent.futures as cf
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

p = Path("/personal_fast_storage/MUSCLE5-GPU")
d = p / "data/zhou2018_mbe"
w = Path("/dev/shm/sft_zhou_run")
ref = Path("/dev/shm/sft_zhou_ref_l2")
iq = p / "tools/iqtree3"
dev = {"BoroA6", "NagyA1", "WhelA7", "WickA3", "YangA8", "KatzA10"}
blind = {"ChenA4", "ShenA9", "StruA5", "MisoA2", "HugA11"}


def cases(group, level):
    if group == "blind":
        frozen = (w / "freeze").read_text().split()[0]
        assert frozen == hashlib.sha256((w / "final").read_bytes()).hexdigest(), (
            "source freeze mismatch"
        )
    else:
        assert group == "dev"
    with open(d / "manifest_layer1_layer2_aa.tsv") as f:
        return [
            a
            for a in csv.DictReader(f, delimiter="\t")
            if a["dataset"] in (dev if group == "dev" else blind)
            and a["layer"].startswith("layer" + level)
        ]


def run(prefix, cmd):
    prefix.parent.mkdir(exist_ok=True, parents=True)
    meta = Path(str(prefix) + ".json")
    if meta.exists():
        assert json.loads(meta.read_text())["cmd"] == list(map(str, cmd))
        return
    t = time.monotonic()
    cmd = list(map(str, cmd))
    print("start", time.ctime(), prefix, flush=True)
    with open(str(prefix) + ".logrun", "w") as log:
        r = subprocess.run(
            cmd,
            stderr=subprocess.STDOUT,
            stdout=log,
            check=False,
            cwd=prefix.parent,
            env=dict(os.environ, TMPDIR=str(w)),
        )
    s = time.monotonic() - t
    print("end", prefix, s, r.returncode, flush=True)
    if r.returncode:
        raise RuntimeError(cmd)
    meta.write_text(json.dumps({"cmd": cmd, "wall": s}))


def predict(name, ext, threads, k, aln, flags=("-lg",)):
    exe = w / name
    pre = w / (name + "_" + ext + "_" + threads) / k
    tree = str(pre) + ".nwk"
    run(
        pre,
        [
            exe,
            *flags,
            "-gamma",
            "-double-precision",
            "-threads",
            threads,
            *(["-ext", ext] if ext != "default" else []),
            "-out",
            tree,
            aln,
        ],
    )
    assert Path(tree).stat().st_size
    return tree


def analyze(a, kind, ext, threads, score):
    k = a["case_id"]
    aln = d / a["rel_path"]
    if kind == "ref":
        pre = ref / k
        run(pre, [iq, "-s", aln, "-m", "LG+G4", "-nt", "4", "-seed", "1", "-pre", pre])
    else:
        tree = predict(kind, ext, threads, k, aln)
        if score:
            pre = w / (kind + "_" + ext + "_" + threads) / ("iq_" + k)
            run(
                pre,
                [
                    iq,
                    "-s",
                    aln,
                    "-m",
                    "LG+G4",
                    "-te",
                    tree,
                    "-nt",
                    "1",
                    "-seed",
                    "1",
                    "-pre",
                    pre,
                ],
            )


if __name__ == "__main__":
    group, level, kind, ext, threads, nproc, score, *keys = sys.argv[1:]
    rows = cases(group, level)
    if keys:
        rows = sorted(
            [a for a in rows if a["case_id"] in keys],
            key=lambda a: keys.index(a["case_id"]),
        )
    with cf.ThreadPoolExecutor(int(nproc)) as ex:
        list(ex.map(lambda a: analyze(a, kind, ext, threads, int(score)), rows))
