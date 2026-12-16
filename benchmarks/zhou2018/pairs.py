"""Alternate paired timings and require identical output on repeated invocations."""

import hashlib
import json
import statistics as st
import sys
from pathlib import Path

from report import write
from run import predict, w
from viral import panel, panels


def measure():
    # Consecutive pairs are run in alternating order. No scoring within timing intervals.
    for j, (k, ds, suite) in enumerate(panels):
        src = panel(k, ds)
        runs = 3 if k == "rvmt77" else 5
        for i, (aln, label) in enumerate(
            [("true_msa_f90.afa", "T"), ("sm_none0_gap90.afa", "S")]
        ):
            for e, ext in enumerate(["AVX512", "CUDA"]):
                for r in range(runs):
                    for binary in ["base", "final"][
                        :: 1 if (r + i + e + j) % 2 == 0 else -1
                    ]:
                        key = k + label + ("" if r == 0 else ".rep" + str(r + 1))
                        tree = Path(predict(binary, ext, "16", key, src / aln))
                        original = tree.parent / (k + label + ".nwk")
                        assert (
                            hashlib.sha256(original.read_bytes()).digest()
                            == hashlib.sha256(tree.read_bytes()).digest()
                        )
    print("all timings done", flush=True)


def summary():
    rows = []
    for k, ds, suite in panels:
        for label in ["T", "S"]:
            key = k + label
            for ext in ["AVX512", "CUDA"]:
                result = {"case": key, "ext": ext}
                for binary in ["base", "final"]:
                    f = w / (binary + "_" + ext + "_16")
                    paths = [f / (key + ".json")] + sorted(f.glob(key + ".rep*.json"))
                    if not paths[0].exists():
                        continue
                    wall = [json.loads(q.read_text())["wall"] for q in paths]
                    result[binary + "_median"] = st.median(wall)
                    result[binary + "_runs"] = ",".join(f"{s:.6f}" for s in wall)
                    result[binary + "_sha"] = hashlib.sha256(
                        (f / (key + ".nwk")).read_bytes()
                    ).hexdigest()
                if "base_median" in result and "final_median" in result:
                    result["match"] = int(result["base_sha"] == result["final_sha"])
                    result["speedup"] = result["base_median"] / result["final_median"]
                    rows.append(result)
    write(w / "report" / "timings.tsv", rows)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure()
    summary()
