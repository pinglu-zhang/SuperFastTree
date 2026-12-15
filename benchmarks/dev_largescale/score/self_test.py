"""Time reference vs itself. No inferred trees or alignment files are opened."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter_ns


def digest(file):
    h = sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def memberships(path):
    with path.open("rb") as f:
        columns = next(f).rstrip().split(b"\t")
        leaf, group = columns.index(b"leaf_id"), columns.index(b"supergroup")
        for row in f:
            fields = row.split(b"\t", max(leaf, group) + 1)
            yield fields[leaf], fields[group]


def check_metadata(folder):
    # Independently check the two supergroup metrics. In these reference
    # trees the leaf order matches the TSV. Check that property as we stream.
    meta = folder / "leaf_meta.tsv"
    size = Counter(group for _, group in memberships(meta))
    n = sum(size.values())
    bit = {g: 1 << i for i, g in enumerate(size)}
    all_groups = (1 << len(size)) - 1
    sides = {}

    def register(kind, groups):
        count = sum(size[g] for g in groups)
        mask = sum(bit[g] for g in groups)
        if 1 < count < n - 1:
            complement = all_groups ^ mask
            key = kind, min(mask, complement)
            sides[mask, count] = key
            sides[complement, n - count] = key

    for g in size:
        register("boundary", {g})
    with (folder / "backbone_splits.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            groups = {s.strip().encode() for s in row["side_sg"].split(",")}
            assert len(groups) == int(row["n_sg"])
            register("backbone", groups)

    # A subtree is a union of complete groups exactly when its set of
    # groups AND its leaf count agree with the candidate side.
    matches = set()
    leaves = memberships(meta)
    count, mask = 0, 0
    stack = []
    with (folder / "true_tree.nwk").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as text:
        for token in re.finditer(rb"\(|\)|(?<=[(,])[^(),:;]+:", text):
            item = token[0]
            if item == b"(":
                stack.append((count, mask))
                mask = 0
            elif item == b")":
                start, parent = stack.pop()
                key = sides.get((mask, count - start))
                if key:
                    matches.add(key)
                mask |= parent
            else:
                leaf, group = next(leaves)
                assert leaf == item[:-1]
                mask |= bit[group]
                count += 1
    assert count == n and mask == all_groups and not stack
    return n, len(size), Counter(kind for kind, _ in matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    writer = None
    for case in ("t3_global_species90_std", "t3_global_510k_std"):
        folder = args.panel / case
        truth = folder / "true_tree.nwk"
        n, groups, counts = check_metadata(folder)
        hashes = {p.stem + "_sha256": digest(p) for p in
                  (truth, folder / "leaf_meta.tsv", folder / "backbone_splits.tsv")}
        hashes["fast_score_unified_sha256"] = digest(binary)
        for trial in range(1, 6):
            start = perf_counter_ns()
            result = json.loads(subprocess.check_output([binary, truth, folder, "lucaprot"]))
            seconds = (perf_counter_ns() - start) / 1e9
            assert result["n_seqs"] == n
            for k in ("backbone", "boundary"):
                assert result[k + "_hit"] == f"{counts[k]}/{counts[k]}"
            assert all(result[k] == 100 for k in ("tree_acc", "shallow", "mid", "deep", "backbone", "boundary"))
            row = dict(test="reference_self", dataset=case, n_seqs=n, groups=groups, trial=trial,
                       score_s=f"{seconds:.6f}", **{k: v for k, v in result.items() if k.endswith("_hit")},
                       **hashes)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, row, delimiter="\t", lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
