"""Check the 5 by 4 backend and worker matrix on the unmodified Newicks."""

import hashlib
import random
import re
import sys
from pathlib import Path

from run import cases, d, predict, w
from viral import panel


def test(exe, k, msa, flags):
    found = {}
    for ext in ["AVX512", "CUDA", "AUTO", "AVX2", "NONE"]:
        for threads in ["16", "4", "1", "32"]:
            tree = Path(predict(exe, ext, threads, k, msa, flags))
            h = hashlib.sha256(tree.read_bytes()).hexdigest()
            log = tree.with_suffix(".logrun").read_text()
            assert "TreeCompleted" in log
            lk = re.search(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+)", log)[1]
            found[ext + threads] = h, lk
    print("grid", k, len(found), set(found.values()), flush=True)
    assert len(set(found.values())) == 1


if __name__ == "__main__":
    exe, *subset = sys.argv[1:]
    a = cases("dev", "2")[0]
    nt = w / "nt.fa"
    rng = random.Random(2018)
    if not nt.exists():
        with nt.open("w") as f:
            for i in range(36):
                seq = "".join(rng.choice("AAGCTTGCCGA-T") for j in range(187))
                print(">t" + str(i), seq + seq[:27], sep="\n", file=f)
    tests = [
        (a["case_id"], d / a["rel_path"], ["-lg"]),
        ("nt", nt, ["-nt", "-gtr"]),
        ("rvmt5T", panel("rvmt5", "t2_L2_rvmt_r1") / "true_msa_f90.afa", ["-lg"]),
        ("WhelA7", d / "supermatrices/WhelA7/WhelA7.aln", ["-lg"]),
    ]
    for k, msa, flags in tests:
        if not subset or k in subset:
            test(exe, k, msa, flags)
