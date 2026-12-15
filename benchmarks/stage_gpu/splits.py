"""Compare exact bipartitions of the two 5K releases using the staged parser."""
import csv
import sys
from pathlib import Path

panel, original, accelerated = map(Path, sys.argv[1:4])
sys.path.insert(0, str(panel.resolve()))
from eval_harness import parse_newick


def leaves(tree):
    root, children, labels = tree
    return sorted(labels[i] for i in range(len(labels)) if not children[i])


def splits(tree, names):
    root, children, labels = tree
    assert leaves(tree) == names
    ids = {name: 1 << i for i, name in enumerate(names)}
    all_ids = (1 << len(names)) - 1
    masks = [0] * len(children)
    by_split = {}
    for i in reversed(range(len(children))):
        if not children[i]:
            masks[i] = ids[labels[i]]
        else:
            for child in children[i]:
                masks[i] |= masks[child]
            if i != root:
                mask = min(masks[i], all_ids ^ masks[i])
                by_split[mask] = labels[i]
    assert masks[root] == all_ids
    return by_split


rows = []
for dataset, directory in [("lp_5k_std_r1", "t1_5k_std_r1"), ("rvmt_5k_L2_r1", "t2_L2_rvmt_r1")]:
    filename = f"AVX512-16-{dataset}.nwk"
    truth = parse_newick(panel / directory / "true_tree.nwk")
    names = leaves(truth)
    actual = splits(truth, names)
    old = splits(parse_newick(original / filename), names)
    new = splits(parse_newick(accelerated / filename), names)
    common = old.keys() & new.keys()
    diff = old.keys() ^ new.keys()
    rows.append(dict(dataset=dataset, leaves=len(names), old_splits=len(old), new_splits=len(new),
                     shared_splits=len(common), unweighted_rf=len(diff),
                     lost_true=len((old.keys() - new.keys()) & actual.keys()),
                     gained_true=len((new.keys() - old.keys()) & actual.keys()),
                     max_changed_smaller_side=max((min(bin(mask).count("1"), len(names) - bin(mask).count("1"))
                                                   for mask in diff), default=0),
                     shared_with_changed_support=sum(old[k] != new[k] for k in common)))
with Path(__file__).with_name("splits.tsv").open("w", newline="") as f:
    writer = csv.DictWriter(f, rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
