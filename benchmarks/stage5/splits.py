"""Exact unrooted RF and GTDB monophyly on the common leaf set, without recursion."""
from collections import defaultdict
from pathlib import Path
import json
import re
import sys

TOKEN = re.compile(r"""\s*('(?:[^']|'')*'|"(?:[^"]|"")*"|\[[^\]]*\]|[(),:;]|[^()\s,:;\[\]'"]+)""")

def read(path):
    graph, tips = [], {}
    stack = []
    child, length = True, False
    for token in TOKEN.findall(Path(path).read_text()):
        if token.startswith('['):
            continue
        if token == ';':
            break
        if token == ':':
            length = True
        elif length:
            length = False
        elif token == ')':
            stack.pop()
            child = False
        elif token == ',':
            child = True
        elif child:
            i = len(graph)
            graph.append([])
            if stack:
                graph[stack[-1]].append(i)
                graph[i].append(stack[-1])
            if token == '(':
                stack.append(i)
            else:
                if token[0] in ('"', "'"):
                    token = token[1:-1].replace(token[0]*2, token[0])
                if token in tips:
                    raise ValueError(f'duplicate leaf {token} in {path}')
                tips[token] = i
                child = False
        # A label following ')' is metadata, including quoted GTDB taxonomy.
    if stack or length or child or any(len(graph[i]) != 1 for i in tips.values()):
        raise ValueError(f'incomplete tree in {path}')
    return graph, tips

def traverse(tree, anchor):
    graph, tips = tree
    stack = [(tips[anchor], -1)]
    while stack:
        i, parent = stack.pop()
        yield i, parent
        stack.extend((j, i) for j in graph[i] if j != parent)

def indexed(test, common):
    anchor = min(common)
    names = {test[1][name]:name for name in common}
    return {name:i for i,name in enumerate(names[v] for v,_ in traverse(test,anchor) if v in names)}

def intervals(tree, order):
    """Orient away from leaf zero. Each test clade is an interval in test DFS order."""
    n = len(order)
    path = list(traverse(tree, min(order)))
    count = [0]*len(path)
    lo, hi = [n]*len(path), [-1]*len(path)
    for name, pos in order.items():
        i = tree[1][name]
        count[i] = 1
        lo[i] = hi[i] = pos
    splits = set()
    for i, parent in reversed(path[1:]):
        if 1 < count[i] < n-1:
            splits.add((lo[i],hi[i],count[i]))
        count[parent] += count[i]
        lo[parent] = min(lo[i],lo[parent])
        hi[parent] = max(hi[i],hi[parent])
    return splits

def compare(test, ref, common):
    # A non-contiguous reference clade can share its endpoints and size
    # with another, so use its own traversal to count distinct ref splits.
    order = indexed(test,common)
    a = intervals(test, order)
    b = intervals(ref, indexed(ref,common))
    shared = len(a.intersection(intervals(ref,order)))
    return dict(test_leaves=len(test[1]),ref_leaves=len(ref[1]),common=len(common),
                test_splits=len(a),ref_splits=len(b),shared_splits=shared,
                nrf=1-2*shared/(len(a)+len(b)) if a or b else 0)

def taxonomy(test, common, path):
    order = indexed(test,common)
    splits = intervals(test,order)
    n = len(common)
    # In this traversal a clade containing the anchor is the complement
    # of an interval. Compare the endpoints of its missing segment.
    groups = defaultdict(list)
    seen = set()
    with open(path) as f:
        for line in f:
            key, ranks = line.rstrip().split('\t')[:2]
            if key not in order:
                continue
            seen.add(key)
            for rank in ranks.split(';')[1:6]:
                if rank[3:]:
                    groups[rank].append(order[key])
    out = {'taxonomy_leaves':len(seen)}
    for prefix in ('p','c','o','f','g'):
        hit = count = 0
        for rank, positions in groups.items():
            if rank[0]!=prefix or not 1<len(positions)<n-1:
                continue
            count += 1
            if 0 in positions:
                pos = sorted(positions)
                start = next((i for i,p in enumerate(pos) if i!=p),len(pos))
                width = n-len(pos)
                end = start+width-1
                if start<len(pos) and pos[start]<=end:
                    continue
                hit += (start,end,width) in splits
            else:
                hit += (min(positions),max(positions),len(positions)) in splits
        out[prefix] = f'{hit}/{count}'
    return out

def gtdb(root, case, prediction):
    test = read(prediction)
    ref = read(root/f'{case}.tree')
    with (root/f'{case}_msa_reps.faa').open() as f:
        seqs = {line[1:].split()[0] for line in f if line.startswith('>')}
    common = seqs.intersection(test[1],ref[1])
    result = compare(test,ref,common)
    result.update(dataset=case, alignment_leaves=len(seqs),
                  msa_only=sorted(seqs-ref[1].keys())[:10], ref_only=sorted(ref[1].keys()-seqs)[:10])
    result.update(taxonomy(test,common,root/f'{case}_taxonomy.tsv'))
    return result

if __name__=='__main__':
    print(json.dumps(gtdb(Path(sys.argv[1]), *sys.argv[2:])))
