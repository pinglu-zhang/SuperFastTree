"""Read completed runs and write case-level and summary TSV files."""

import csv
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path

from metrics import labels, ll, row_for, s2, splits, superrefs
from run import cases, d, ref, w
from viral import panels


def write(path, data):
    if not data:
        return
    fields = list(dict.fromkeys(k for row in data for k in row))
    with open(path, "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, delimiter="\t", lineterminator="\n", restval="NA"
        )
        writer.writeheader()
        for row in data:
            writer.writerow(
                {
                    k: (
                        "NA"
                        if x is None
                        else f"{x:.10f}"
                        if isinstance(x, float)
                        else x
                    )
                    for k, x in row.items()
                }
            )


def agg(rows, key, reduce=st.mean):
    v = [t[key] for t in rows if t.get(key) is not None]
    return reduce(v) if v else None


def win(data, b, c, key, sign):
    xs = [
        sign * (x[key] - y[key])
        for x in data
        if x["engine"] == c
        for y in data
        if y["case"] == x["case"] and y["engine"] == b
    ]
    return "/".join(str(sum((d > 0) - (d < 0) == i for d in xs)) for i in [1, 0, -1])


def per_gene(group):
    inputs = cases(group, "2")
    refdata = s2(group)
    assert len(refdata) == len(inputs)
    raw = []
    sums = []
    phases = ["vft_default", "base_AVX512"]
    if group == "dev":
        phases += [
            "nnionly_AVX512",
            "g4_AVX512",
            "extended_AVX512",
            "bionj_AVX512",
            "polish_AVX512",
            "breadth_AVX512",
        ]
    for a in inputs:
        k = a["case_id"]
        q = ref / (k + ".treefile")
        if not Path(str(ref / k) + ".json").exists():
            continue
        assert splits(q)[0] == set(labels(a)), k
        for tool in phases + ["final_AVX512"]:
            folder = tool + "_16"
            x = row_for(a, folder, {"nRF": q})
            if not x or x["LG4"] is None:
                continue
            x.update(
                {
                    "group": group,
                    "n": a["taxa"],
                    "sites": a["sites"],
                    "IQ3_ref": ll(ref / k),
                    "IQ3_delta": x["LG4"] - ll(ref / k),
                    "reference_sha": hashlib.sha256(q.read_bytes()).hexdigest(),
                }
            )
            for name, v in refdata[k].items():
                x["S2_" + name] = v
                x["delta_" + name] = x["LG4"] - v
            log = (w / folder / (k + ".logrun")).read_text()
            g = re.search("G4 final LogLk ([-0-9.]+) alpha ([-0-9.]+)", log)
            if g:
                x["G4"] = float(g[1])
                x["alpha4"] = float(g[2])
                x["g4_spr"] = log.count("G4 SPR")
                x["g4_nni_rounds"] = log.count("G4 NNI")
            raw.append(x)
    for tool in phases + ["final_AVX512"]:
        f = tool + "_16"
        sub = [r for r in raw if r["engine"] == f]
        if not sub:
            continue
        a = {
            "group": group,
            "engine": f,
            "n": len(sub),
            "mean_nRF": agg(sub, "nRF"),
            "median_nRF": agg(sub, "nRF", st.median),
            "mean_IQ3_delta": agg(sub, "IQ3_delta"),
            "median_IQ3_delta": agg(sub, "IQ3_delta", st.median),
            "total_wall": agg(sub, "wall", sum),
            "mean_Gamma20": agg(sub, "gamma20"),
            "mean_LG4": agg(sub, "LG4"),
        }
        for name in ["IQ-TREE", "RAxML", "PhyML", "FastTree"]:
            a["mean_delta_" + name] = agg(sub, "delta_" + name)
        for b in phases[:2]:
            a["RF_vs_" + b] = win(raw, b + "_16", f, "nRF", -1)
            a["LG4_vs_" + b] = win(raw, b + "_16", f, "LG4", 1)
        sums.append(a)
    return raw, sums


def families(rows):
    result = []
    for name in sorted({r["case"].split("__")[0] for r in rows}):
        group = [r for r in rows if r["case"].split("__")[0] == name]
        for engine in ["vft_default_16", "base_AVX512_16", "final_AVX512_16"]:
            r = [v for v in group if v["engine"] == engine]
            if r:
                result.append(
                    {
                        "group": r[0]["group"],
                        "family": name,
                        "engine": engine,
                        "n": len(r),
                        "mean_nRF": agg(r, "nRF"),
                        "median_nRF": agg(r, "nRF", st.median),
                        "mean_IQ3_delta": agg(r, "IQ3_delta"),
                        "total_wall": agg(r, "wall", sum),
                    }
                )
    return result


def matrices(group):
    refs = superrefs(group)
    raw = []
    sums = []
    maps = []
    for a in cases(group, "1"):
        k = a["case_id"]
        maps.append(
            dict(
                group=group,
                dataset=k,
                n=a["taxa"],
                sites=a["sites"],
                format=a["format"],
                **{j: str(x.relative_to(d)) for j, x in refs[k].items()},
            )
        )
        engines = [
            "vft_default",
            "base_AVX512",
            "base_CUDA",
            "control_CUDA",
            "final_AVX512",
            "final_CUDA",
        ]
        if group == "dev":
            engines.insert(4, "nnionly_CUDA")
        for tag in engines:
            f = tag + "_16"
            x = row_for(a, f, refs[k])
            if not x:
                continue
            x["group"] = group
            if tag.endswith("_CUDA"):
                cpu = next(
                    (
                        v
                        for v in raw
                        if v["case"] == k
                        and v["engine"]
                        == f.replace("control_", "base_").replace("_CUDA", "_AVX512")
                    ),
                    None,
                )
                if cpu:
                    x["same_sha"] = int(cpu["sha"] == x["sha"])
                    if x["same_sha"]:
                        x["LG4"] = cpu["LG4"]
                    if tag.startswith(("final", "control")):
                        assert x["same_sha"], k
            log = (w / f / (k + ".logrun")).read_text()
            assert "numerical problem" not in log
            m = re.search("G4 final LogLk ([-0-9.]+) alpha ([-0-9.]+)", log)
            if m:
                x["G4"] = float(m[1])
                x["alpha4"] = float(m[2])
                x["patterns"] = int(re.search(r"G4 patterns (\d+)/", log)[1])
                x["g4_spr"] = log.count("G4 SPR")
                x["g4_nni_rounds"] = log.count("G4 NNI")
            raw.append(x)
    for tag in dict.fromkeys(x["engine"] for x in raw):
        sub = [v for v in raw if v["engine"] == tag]
        a = {"group": group, "engine": tag, "n": len(sub)}
        for key in ("IQ-TREE", "RAxML", "Published", "gamma20", "LG4", "wall"):
            a["n_" + key] = sum(x.get(key) is not None for x in sub)
            a["mean_" + key] = agg(sub, key)
        sums.append(a)
    return raw, sums, maps


def grid():
    data = []
    for k in [cases("dev", "2")[0]["case_id"], "WhelA7", "nt", "rvmt5T"]:
        for ext in ["NONE", "AVX2", "AVX512", "CUDA", "AUTO"]:
            for t in [1, 4, 16, 32]:
                pre = w / ("final_" + ext + "_" + str(t)) / k
                meta = Path(str(pre) + ".json")
                if not meta.exists():
                    continue
                log = Path(str(pre) + ".logrun").read_text()
                tree = Path(str(pre) + ".nwk")
                assert "TreeCompleted" in log and tree.read_bytes().strip().endswith(
                    b";"
                )
                data.append(
                    {
                        "case": k,
                        "ext": ext,
                        "threads": t,
                        "sha256": hashlib.sha256(tree.read_bytes()).hexdigest(),
                        "gamma20": float(
                            re.search(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+)", log)[1]
                        ),
                        "wall": json.loads(meta.read_text())["wall"],
                    }
                )
    return data


def viral():
    out = []
    for k, ds, suite in panels:
        for msa in ("T", "S"):
            key = k + msa
            for ext in ["AVX512", "CUDA"]:
                for rev in ["base", "final"]:
                    f = rev + "_" + ext + "_16"
                    pre = w / f / key
                    if not pre.with_suffix(".score").exists():
                        continue
                    q = json.loads(pre.with_suffix(".score").read_text())
                    row = dict(
                        case=key,
                        source=ds,
                        msa=msa,
                        revision=rev,
                        ext=ext,
                        wall=json.loads(pre.with_suffix(".json").read_text())["wall"],
                        **q,
                    )
                    row["sha256"] = hashlib.sha256(
                        pre.with_suffix(".nwk").read_bytes()
                    ).hexdigest()
                    out.append(row)
    return out


if __name__ == "__main__":
    groups = sys.argv[1:]
    out = w / "report"
    out.mkdir(exist_ok=True)
    genes = []
    gs = []
    matrices_all = []
    ms = []
    mapping = []
    for group in groups:
        g, h = per_gene(group)
        genes.extend(g)
        gs.extend(h)
        g, h, j = matrices(group)
        matrices_all.extend(g)
        ms.extend(h)
        mapping.extend(j)
    for key, batch in [
        ("single", genes),
        ("single_summary", gs),
        ("single_by_family", families(genes)),
        ("super", matrices_all),
        ("super_summary", ms),
        ("reference_map", mapping),
        ("parity", grid()),
        ("viral", viral()),
    ]:
        write(out / (key + ".tsv"), batch)
        print(key, len(batch))
