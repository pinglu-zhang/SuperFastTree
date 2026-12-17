"""Run the simulation panel and score any instrumented intermediate trees."""
from pathlib import Path
from collections import defaultdict
import os
import json
import sys
import subprocess
import monitor

def dataset(case):
    root = Path('/dev/shm')
    panel = {'lp5': 'sft_5k_panel/t1_5k_std_r1', 'rvmt5': 'sft_5k_panel/t2_L2_rvmt_r1',
             'rvmt77': 'sft_large_panel/t1_77k_std'}[case[:-1]]
    ds = root/panel
    if not ds.exists():
        ds = Path(os.environ['x'])/panel
    return ds / ('true_msa_f90.afa' if case.endswith('T') else 'sm_none0_gap90.afa')

def reconstruct(path):
    names = defaultdict(list)
    for line in Path('tips').read_text().splitlines():
        i, name = line.split()
        names[int(i)].append(name)
    children = defaultdict(list)
    for line in path.read_text().splitlines():
        a, b = map(int,line.split())
        children[b].append(a)
    todo = [next(iter(children))]
    buf = []
    while todo:
        v = todo.pop()
        if isinstance(v, str):
            buf.append(v)
        elif v in names:
            group=names[v]
            buf.append(group[0] if len(group)==1 else '('+','.join(group)+')')
        else:
            todo.append(')')
            for i, child in enumerate(reversed(children[v])):
                if i: todo.append(',')
                todo.append(child)
            todo.append('(')
    out=path.with_suffix('.nwk')
    out.write_text(''.join(buf)+';\n')
    return out

def run(binary, work, ext, case):
    msa = dataset(case)
    work.mkdir(parents=True,exist_ok=True)
    os.chdir(work)
    if not Path('final/run.json').exists():
        subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu','--format=csv'],check=True)
        subprocess.run(['ps','-ef'],stdout=Path('processes').open('w'),check=True)
        cmd = [binary,'-threads','16','-threads-level','4','-double-precision','-ext',ext,'-lg','-gamma',str(msa)]
        if monitor.main(Path('final'),cmd):
            raise RuntimeError(case)
    for tree in [reconstruct(p) for p in sorted(Path('.').glob('phase-*')) if not p.suffix]+[Path('final/out.nwk')]:
        result = json.loads(subprocess.check_output([Path(os.environ['x'])/'score', tree, msa.parent,
                                                     'lucaprot' if case.startswith('lp') else 'rvmt']))
        tree.with_suffix('.json').write_text(json.dumps(result)+'\n')
        print(case,tree, result['tree_hit'],result['tree_acc'],result['deep'], flush=True)

if __name__ == '__main__':
    binary, root, ext, *cases = sys.argv[1:]
    for case in cases:
        run(binary,Path(root)/case,ext,case)
