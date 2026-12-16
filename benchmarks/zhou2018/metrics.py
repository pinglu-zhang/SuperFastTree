"""Check exact taxon sets before unrooted RF and likelihood comparisons."""

import csv
import hashlib
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

from run import cases, d, w


def labels(a):
    with (d / a["rel_path"]).open() as f:
        if a["format"] == "PHYLIP":
            next(f)
            names = [line.split()[0] for line in f if line.strip()]
        else:
            names = [line[1:].split()[0] for line in f if line.startswith(">")]
    assert len(names) == len(set(names)) == int(a["taxa"])
    return names


@lru_cache(None)
def splits(path):
    tree = Path(path).read_text().strip()
    stack = [[]]
    tokens = re.findall(r"'[^']*'|[(),;]|[^(),;]+", re.sub(r"\[[^]]*\]", "", tree))
    sets = []
    leaves = []
    new = True
    for t in tokens:
        t = t.strip()
        if t == "(":
            stack.append([])
            new = True
        elif t == ",":
            new = True
        elif t == ")":
            node = stack.pop()
            sets.append(node)
            stack[-1].extend(node)
            new = False
        elif new and t and t != ";":
            leaf = t.split(":")[0].strip().strip("'")
            assert leaf not in leaves, (leaf, path)
            leaves.append(leaf)
            stack[-1].append(leaf)
            new = False
    assert len(stack) == 1 and sorted(leaves) == sorted(stack[0]) and tree.endswith(";")
    order = {x: 1 << i for i, x in enumerate(sorted(leaves))}
    allbits = (1 << len(order)) - 1
    bip = set()
    for s in sets:
        if 1 < len(s) < len(order) - 1:
            u = sum(order[x] for x in s)
            bip.add(min(u, allbits ^ u))
    return frozenset(order), bip


def distances(q, refs):
    leaves, qp = splits(q)
    answer = {}
    for name, path in refs.items():
        ls, tp = splits(path)
        assert leaves == ls, (str(q), str(path), list(leaves ^ ls)[:4])
        answer[name] = len(qp ^ tp) / (len(qp) + len(tp))
    return answer


def superrefs(group):
    result = {}
    for a in cases(group, "1"):
        names = frozenset(labels(a))
        # The source directory names for the two displaced families are reversed.
        folder = {"KatzA10": "HugA11", "HugA11": "KatzA10"}.get(
            a["dataset"], a["dataset"]
        )
        files = (d / "concatenation_species_trees" / folder).glob("*.concatenation.tre")
        refs = {}
        for path in files:
            name = path.name.split(".")[1]
            if name in ("IQ-TREE", "RAxML", "ExaML", "Published"):
                assert splits(path)[0] == names, (
                    a["case_id"],
                    path,
                    list(splits(path)[0] ^ names)[:5],
                )
                refs[{"ExaML": "RAxML"}.get(name, name)] = path
        assert "IQ-TREE" in refs and "RAxML" in refs
        result[a["dataset"]] = refs
    return result


def s2(group):
    lookup = {a["dataset"]: {} for a in cases(group, "2")}
    with open(d / "Supplementary_table_S2.txt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["Data set"] in lookup:
                lookup[row["Data set"]][row["Gene name"]] = row
    out = {}
    for a in cases(group, "2"):
        name = a["case_id"].split("__", 1)[1]
        hits = [
            g for g in lookup[a["dataset"]] if name == g or name.startswith(g + ".")
        ]
        if hits:
            row = lookup[a["dataset"]][max(hits, key=len)]
            out[a["case_id"]] = {
                alg: max(
                    float(x)
                    for k, x in row.items()
                    if k.startswith(alg + ".") or k == alg
                )
                for alg in ["IQ-TREE", "RAxML", "PhyML", "FastTree"]
            }
        else:
            print("no s2", name, file=sys.stderr)
    return out


def ll(pre):
    path = Path(str(pre) + ".iqtree")
    if Path(str(pre) + ".json").exists():
        return float(
            re.search(r"Log-likelihood of the tree:\s*([-0-9.]+)", path.read_text())[1]
        )


def row_for(a, folder, refs):
    k = a["case_id"]
    prefix = w / folder / k
    tree = Path(str(prefix) + ".nwk")
    meta = Path(str(prefix) + ".json")
    if not meta.exists():
        return
    log = Path(str(prefix) + ".logrun").read_text()
    assert "TreeCompleted" in log and "numerical problem" not in log
    q = dict(
        case=k,
        engine=folder,
        wall=json.loads(meta.read_text())["wall"],
        sha=hashlib.sha256(tree.read_bytes()).hexdigest(),
        **distances(tree, refs),
    )
    token = re.search(r"Gamma\(20\) LogLk\s*=\s*(\S+)", log)[1]
    value = float(token)
    q["gamma20"] = value if math.isfinite(value) else None
    if not math.isfinite(value):
        assert folder.startswith("vft_"), (folder, k, token)
        q["gamma20_error"] = token
    q["LG4"] = ll(w / folder / ("iq_" + k))
    return q
