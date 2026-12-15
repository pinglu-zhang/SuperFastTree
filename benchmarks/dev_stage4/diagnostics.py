"""Collect diagnostic output without embedding raw trees or input identifiers."""
from pathlib import Path
from collections import defaultdict
import json, csv, gzip, re

here = Path(__file__).resolve().parent
b = here.parents[2]/'build_dev'/'s4'
w = Path('/dev/shm/sft_large_work/stage4')
p = here/'profiles'
p.mkdir(exist_ok=True)
def table(path, cols, rows):
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=cols.split(),delimiter='\t',extrasaction='ignore',lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)

groups=defaultdict(list)
lines=[]
round_id=1
for line in (b/'probe/count.log').read_text().splitlines():
    if line.startswith('ML-NNI round '):
        round_id=int(line.split()[2][:-1])+1
    if not line.startswith('WAVE '): continue
    _,op,*fields=line.split()
    n,sites,shared,post,search,evals,stars,leaves,gpu,up,limit=map(int,fields)
    group=round_id if op=='optimizeNNI' else 'all'
    item=dict(operation=op,ml_round=group,width=n,sites=sites,smem=shared,posterior=post,
              searches=search,evaluations=evals,stars=stars,leaves=leaves,resident=gpu,up=up,up_limit=limit)
    groups[op,group].append(item)
    lines.append(item)
    if op=='optimizeNNI': groups[op,'all'].append(item)
table(p/'waves.tsv','operation ml_round width sites smem posterior searches evaluations stars leaves resident up up_limit',lines)
with (p/'waves.tsv.gz').open('wb') as f:
    f.write(gzip.compress((p/'waves.tsv').read_bytes(),mtime=0))
(p/'waves.tsv').unlink()
summaries=[]
for (op,r),rows in groups.items():
    widths=sorted(a['width'] for a in rows)
    stats={k:sum(a[k] for a in rows) for k in ('width','posterior','searches','evaluations','stars')}
    stats.update(operation=op,ml_round=r,waves=len(rows),thin=sum(x<32 for x in widths),
                 p50=widths[len(rows)//2],peak=max(widths),mean=round(sum(widths)/len(rows),2),
                 max_smem=max(a['smem'] for a in rows),max_up=max(a['up'] for a in rows))
    summaries.append(stats)
table(p/'width.tsv','operation ml_round waves thin width mean p50 peak posterior searches evaluations stars max_smem max_up',summaries)

for name in ['sg_rep_03_SG018','t1_77k_std']:
    with (w/(name+'.err')).open() as src, (p/(name+'.log')).open('w') as dst:
        for line in src:
            if line.startswith(('Command:','superFastTree Version','Alignment:','ML-NNI round ',
                                'ML reattachments:', 'SFT timing','Gamma(20)','CUPTI ','Total time')):
                dst.write(line)
for name in ('latency.log','probe.log','before77.report','njCPU.report','before.ptxas'):
    (p/name).write_bytes((b/name).read_bytes())
for name in ('split','test','path'):
    for ext in ('log','load'):
        base=name+'-latency.'+ext
        (p/base).write_bytes((b/base).read_bytes())
(p/'split.ptxas').write_bytes((b/'split/ptxas.log').read_bytes())
old = {}
with (here.parent/'dev_largescale/results.tsv').open() as f:
    for x in csv.DictReader(f,delimiter='\t'):
        if x['rev']=='dev': old[x['case'],x['msa']]=x
ab=[]
for path in sorted((b/'logs').glob('*.json')):
    x=json.loads(path.read_text())
    ref=old[x['case'],x['msa']]
    assert x['input_sha256']==ref['input_sha256']
    for field in ('tree','mid','deep','backbone','boundary'):
        k=field+'_hit'
        if x[k]:
            a,n=map(int,x[k].split('/'))
            c,m=map(int,ref[k].split('/'))
            assert n==m
            x['d_'+field]=a-c
    s=path.with_suffix('.log').read_text()
    m=re.search(r'ML reattachments: (\d+) targets, (\d+) kept(?: \((\d+) beyond radius 2\))?',s)
    if m: x.update(zip(('targets','kept','longer'),m.groups()))
    ab.append(x)
table(here/'ablations.tsv','variant case msa backend threads tree_hit d_tree shallow_hit mid_hit d_mid deep_hit d_deep backbone_hit d_backbone boundary_hit d_boundary phy_f1 gamma_lk targets kept longer input_sha256 sha256',ab)

(p/'diag.log').write_bytes((w/'diag.log').read_bytes())
for path in p.iterdir():
    if path.suffix in ('.report','.log','.load','.ptxas'):
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()).rstrip()+'\n')
