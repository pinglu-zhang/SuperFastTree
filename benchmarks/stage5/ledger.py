"""Export verified local run records. Paths are node-local, hashes are portable."""
import csv
import json
import math
from pathlib import Path
import re
import sys
import monitor

def table(rows,output):
    rows=list(rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with output.open('w') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n',restval='NA')
        w.writeheader()
        for row in rows:
            w.writerow({k:'NA' if v is None else v for k,v in row.items()})

def rows(root):
    for path in sorted(root.glob('*/*/*/run.json')):
        case,ext,t,_=path.relative_to(root).parts
        info=json.loads(path.read_text())
        log=(path.parent/'stderr').read_text()
        metrics=path.parent/'score.json'
        if info['status'] or 'TreeCompleted' not in log:
            continue
        assert info['sha256']==monitor.sha(path.parent/'out.nwk')
        assert math.isfinite(info['g4']) and math.isfinite(info['gamma20'])
        row=dict(case=case,backend=ext,threads=int(t),seconds=round(info['seconds'],3),
                 rss_mib=round(info['rss_mib'],2),vram_mib=info['vram_mib'],
                 native_g4=info['g4'],gamma20=info['gamma20'],sha256=info['sha256'],
                 binary=info['binary'],host='gpu'+root.parent.name.split('_')[-1])
        row.update({k:float(v) for k,v in re.findall(r'SFT timing (\w+) ([\d.]+)',log)})
        tips=int(re.search(r'Unique: (\d+)/',log)[1])
        visits=[int(v) for v in re.findall(r'G4 SPR walks \d+ visits (\d+)',log)]
        states=4 if '-nt' in info['command'] else 20
        sampled=tips**3*states**2>4_000_000_000
        row.update(tips=tips,walks='sampled' if sampled else 'exhaustive',
                   sweeps=len(visits),max_visits=max(visits,default=0),
                   extension_pool=6*(tips-2)*math.ceil(2*math.log2(tips)) if sampled else None)
        if metrics.exists():
            row.update({k:v for k,v in json.loads(metrics.read_text()).items()
                        if k not in ('msa_only','ref_only','dataset')})
        yield row

def diagnostic(root):
    for path in sorted(root.glob('panel-*/*/final/run.json')):
        variant=path.parents[2].name[6:]
        case=path.parents[1].name
        info=json.loads(path.read_text())
        if info['status'] or not (path.parent/'out.json').is_file():
            continue
        assert info['sha256']==monitor.sha(path.parent/'out.nwk')
        log=(path.parent/'stderr').read_text()
        start=re.search(r'G4 initial LogLk (\S+) alpha (\S+)', log)
        for p in sorted(path.parents[1].glob('phase-*.json'))+[path.parent/'out.json']:
            m=json.loads(p.read_text())
            yield dict(case=case,variant=variant,phase=p.stem,backend=info['command'][7],
                       **{k:m[k] for k in ('tree_hit','tree_acc','shallow','mid','deep','phy_f1')},
                       initial_g4=start[1],initial_alpha=start[2],final_g4=info['g4'],gamma20=info['gamma20'],
                       wall_s=round(info['seconds'],3),sha256=monitor.sha(p.with_suffix('.nwk')))

if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    table(diagnostic(root) if root.name.startswith('sft_s5_') else rows(root),out)
