"""Check and publish the WSL 5K evidence from the isolated result directory."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
from measure import HERE, PHASES, digest

root = Path(sys.argv[1]).resolve()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(name, rows):
    with (HERE / name).open("w") as f:
        table = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


inputs = {r["case"]: r for r in read(HERE / "inputs.tsv")}
cases = list(inputs)
parity, timings, kernels = [], [], []
for folder in ("final", "paired"):
    for table in sorted((root / folder).glob("*.tsv")):
        row, = read(table)
        key = row["case"]
        ext = row["requested"]
        tree = table.with_suffix(".nwk")
        ref = root / "paired/ref" / (key + ".nwk")
        assert digest(tree) == inputs[key]["sha256"] == row["sha256"]
        assert len(tree.read_bytes()) == int(row["bytes"]) == int(inputs[key]["bytes"])
        assert tree.read_bytes() == ref.read_bytes()
        assert row["selected"] == ("CUDA" if ext == "AUTO" else ext)
        assert row["diff_bytes"] == "0"
        log = table.with_suffix(".log").read_text()
        if folder == "paired":
            timings.append(row)
        if row["revision"] == "dev":
            binary = "cuda" if ext in ("AUTO", "CUDA") else "cpu"
            assert row["binary_sha256"] == digest(root / binary / "superFastTree")
            fields = "host case requested selected threads gamma_lk bytes sha256 diff_bytes binary_sha256"
            parity.append({k: row[k] for k in fields.split()})
        if "CUPTI kernel" in log:
            assert "CUPTI dropped 0" in log
            for calls, ns, name in re.findall(r"^CUPTI kernel (\d+) (\d+) (.+)$", log, re.M):
                kernel = name.replace("(anonymous namespace)::", "").split("(", 1)[0].split("::")[-1]
                kernels.append(dict(host=row["host"], case=key, requested=ext, threads=row["threads"],
                                    kernel=kernel, calls=calls, time_ns=ns))

expected = "AVX512-1 AVX512-4 AVX512-8 AVX512-16 AVX512-32 AVX2-16 NONE-16 CUDA-1 CUDA-4 CUDA-16 AUTO-16"
grid = {(key, mode) for key in cases for mode in expected.split()}
assert {(r["case"], r["requested"] + "-" + r["threads"]) for r in parity} == grid
assert len(parity) == len(grid)
assert {r["case"] for r in kernels} == set(cases)
for key in cases:
    assert len({r["gamma_lk"] for r in parity + timings if r["case"] == key}) == 1

parity.sort(key=lambda r: (cases.index(r["case"]), r["requested"], int(r["threads"])))
timings.sort(key=lambda r: (cases.index(r["case"]), r["requested"], r["revision"]))
write("parity.tsv", parity)
write("phases.tsv", timings)
write("cupti.tsv", kernels)
speeds = []
for key in cases:
    for ext in ("AVX512", "CUDA"):
        old, new = [r for r in timings if r["case"] == key and r["requested"] == ext]
        assert old["revision"] == "0662d11" and new["revision"] == "dev"
        speed = dict(host=new["host"], case=key, ext=ext, threads=new["threads"],
                     before_s=old["wall_s"], after_s=new["wall_s"])
        for k in ["wall_s"] + PHASES:
            speed[k.removesuffix("_s") + "_x"] = f"{float(old[k]) / float(new[k]):.4f}"
        speeds.append(speed)
write("speed.tsv", speeds)
print(f"Verified {len(parity)} dev outputs and {len(timings)//2} timing pairs")

# Show the self percentages reported by perf. Group clones (including
# OpenMP worker functions and lambdas) with the enclosing method.
flat, callers = [], []
for key, row in inputs.items():
    tag = row["input"].removesuffix(".afa").replace("/", "-")
    for revision, folder, hz in [("0662d11", "perf", 199), ("dev", "sampled", 79)]:
        path = root / folder / tag
        tree = root / ("raw" if folder == "perf" else folder) / (tag + ".nwk")
        assert digest(tree) == row["sha256"]
        text = path.with_suffix(".report").read_text()
        assert "Total Lost Samples: 0" in text
        totals = defaultdict(float)
        for value, name in re.findall(r"^\s*([0-9.]+)%\s+superFastTree\s+superFastTree\s+\[.\] (.*)", text, re.M):
            match = re.match(r"veryfasttree::(?:NeighbourJoining|TransitionMatrix)<.+?>::(\w+)\(", name)
            if match:
                totals[match[1]] += float(value)
        for function, share in sorted(totals.items(), key=lambda kv: -kv[1]):
            flat.append(dict(case=key, revision=revision, event="cpu-clock:u", hz=hz, method=function,
                             self_pct=f"{share:.2f}"))
    text = path.with_suffix(".parents").read_text()
    pattern = (r"^\s*([0-9.]+)%\s+([0-9.]+)%\s+superFastTree\s+superFastTree\s+\[.\] "
               r"veryfasttree::NeighbourJoining<.+?>::(\w+)\(.*$")
    methods = ("fastNJ setAllLeafTopHits DoNNI traverseNNI SPR balancedSPR MLQuartetNNI "
               "MLSiteLikelihoodsByRate testSplitsML optimizeAllBranchLengths preparePair "
               "preparedPairLogLk pairNegLogLk profileDist posteriorProfile").split()
    for line in text.splitlines():
        match = re.match(pattern, line)
        if match and match[3] in methods:
            suffix = re.search(r"\[clone (.*?)\]", line)
            label = suffix[1] if suffix else ""
            subroutine = re.search(r"::\{lambda.*?#(\d+)\}", line)
            if subroutine:
                label = f"lambda#{subroutine[1]}{label}"
            callers.append(dict(case=key, method=match[3], clone=label,
                                children_pct=match[1], self_pct=match[2]))
write("perf.tsv", flat)
write("callers.tsv", callers)

with (HERE / "tests.txt").open("w") as f:
    for name in ["cpu.ctest", "cuda.ctest", "san.ctest", "san.smoke"]:
        print(name, file=f)
        print((root / "final" / name).read_text().replace(str(root), "<work>"), file=f)
