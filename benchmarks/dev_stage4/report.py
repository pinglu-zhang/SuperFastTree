"""Regenerate the Stage 4 accuracy, resource and parity tables from saved records."""
from pathlib import Path
import collections, csv, json, sys, tarfile
from run import cases, phases, backends
here = Path(__file__).resolve().parent
work = here.parents[2]/'build_dev'/'s4'
fields = ('case msa panel revision host source backend selected threads instrument n_seqs tree_acc tree_hit '
          'delta_master_pp delta_stage3_pp shallow shallow_hit mid mid_hit deep deep_hit backbone backbone_hit '
          'boundary boundary_hit phy_f1 gamma_lk wall_s rss_kib vram_mib '+ ' '.join(phases) +
          ' input_sha256 binary_sha256 sha256 start end run').split()

def save(name, rows, cols):
    with (here/name).open('w') as dest:
        w=csv.DictWriter(dest,fieldnames=cols,delimiter='\t',lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def readrecords():
    if '--replay' in sys.argv:
        with tarfile.open(here/'logs.tar.gz') as t:
            for entry in t:
                if entry.name.endswith('.score'):
                    yield entry.name, json.load(t.extractfile(entry))
    else:
        for directory in ('formal','trace','baseline'):
            for f in sorted((work/directory).glob('*.score')):
                yield directory+'/'+f.name,json.loads(f.read_text())

def display(x, precision=2, div=1):
    return '—' if x in (None,'','NA') else f'{float(x)/div:.{precision}f}'

def diff(x):
    return '—' if x=='' else f'{x:+.3f}'

def pct(x):
    a,b=map(int,x['tree_hit'].split('/'))
    return 100*a/b

def key(r):
    return (r['case'],r['msa'])

def tag(r):
    return cases.index(r['case']),r['msa']=='S',r['revision'],r['backend'],int(r['threads'])

def group(i):
    return '5K guard' if i<2 else 'Development' if i<6 else 'Held out'

def preferred(r):
    return (r['host']=='gpu1', not r.get('instrument'), int(r['threads'])==16,
            r['backend']=='CUDA',r['backend']=='AVX512',bool(r.get('rss_kib')))

refs={}
with (here.parent/'dev_largescale/results.tsv').open() as data:
    for r in csv.DictReader(data,delimiter='\t'):
        if r['rev'] not in ('0662d11','dev') or r['case'] not in cases: continue
        r['revision']='stage3' if r['rev']=='dev' else r['rev']
        k=key(r)+(r['revision'],)
        if k not in refs or preferred(refs[k])<preferred(r):
            r.update(source='Stage 3 archive')
            refs[k]=r
raw=[]
for source,r in readrecords():
    r.update(revision=r['rev'],run=source,source='new gpu1')
    if r['revision']=='stage4': raw.append(r)
    else: refs[key(r)+(r['revision'],)]=r
rows=sorted([*refs.values(),*raw],key=tag)
for r in rows:
    r['panel']=group(cases.index(r['case']))
    for rev,col in (('0662d11','delta_master_pp'),('stage3','delta_stage3_pp')):
        ref=refs.get(key(r)+(rev,))
        if ref:
            assert ref['input_sha256']==r['input_sha256'],(r['case'],r['msa'],r['revision'])
            assert ref['tree_hit'].split('/')[1]==r['tree_hit'].split('/')[1]
            r[col]=pct(r)-pct(ref)
        else:
            r[col]=''
save('results.tsv',rows,fields)

runs=collections.defaultdict(list)
for x in raw:
    if not x.get('instrument'): runs[key(x)].append(x)
parity=[]
pairs=[]
for k,g in sorted(runs.items(),key=lambda kv:tag(kv[1][0])):
    primary=max(g,key=preferred)
    measured={(x['backend'],int(x['threads'])):x for x in g}
    same=all(len({str(x[c]) for x in g})==1 for c in ('input_sha256','binary_sha256','sha256','gamma_lk'))
    if len(g)>1:
        for row in sorted(g,key=lambda x:(int(x['threads']),backends.index(x['backend']))):
            parity.append(dict(row,reference=primary['backend']+'-'+str(primary['threads']),
                               match='yes' if same else 'NO'))
    gpu=measured.get(('CUDA',16))
    cpu=measured.get(('AVX512',16))
    if gpu and cpu and k[0]!=cases[0]:
        pair=dict(case=k[0],msa=k[1],hash_match='yes' if same else 'NO',sha256=gpu['sha256'],
                  order='CUDA first' if gpu['start']<cpu['start'] else 'AVX512 first')
        for col in ['wall_s']+phases:
            pair['cpu_'+col]=cpu[col]
            pair['gpu_'+col]=gpu[col]
            pair['speed_'+col]=float(cpu[col])/float(gpu[col]) if float(gpu[col]) else None
        pairs.append(pair)
save('parity.tsv',parity,'case msa backend selected threads input_sha256 binary_sha256 sha256 gamma_lk reference match wall_s start end'.split())
save('pairs.tsv',pairs,['case','msa','order','hash_match','sha256']+
     [prefix+c for c in ['wall_s']+phases for prefix in ('cpu_','gpu_','speed_')])

md=['# Stage 4 accuracy and resource use','',
    'T denotes TrueMSA. S denotes SuperMUSCLE. Each delta is a percentage point difference from the same input and scoring denominator. '
    'The size classes use the unchanged Stage 3 scorer. An em dash means the result or annotation is unavailable.','',
    'The main table uses 16 threads and prefers CUDA among uninstrumented Stage 4 runs. '
    'The [TSV](results.tsv) contains every measured backend and all phase times. '
    'Baseline rows marked as archived retain their original host, thread count and resource fields. '
    'The timing comparison uses only new gpu1 measurements.','']
for panel in ('5K guard','Development','Held out'):
    md.extend(['## '+panel,'',
        '| Input | Master % | Stage 3 % | Stage 4 % | Δ master | Δ S3 | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    chosen=[]
    for i,name in enumerate(cases):
        if group(i)!=panel: continue
        for kind in ('T','S'):
            k=name,kind
            if k not in runs: continue
            r=max(runs[k],key=preferred)
            chosen.append(r)
            cols=[f'{name} {kind}']+[display(refs.get(k+(rev,),{}).get('tree_acc'),3) for rev in ('0662d11','stage3')]
            cols.extend([display(r['tree_acc'],3),diff(r['delta_master_pp']),diff(r['delta_stage3_pp'])])
            cols.extend(r[col+'_hit'] or '—' for col in ('shallow','mid','deep','backbone','boundary'))
            cols.append(display(r.get('phy_f1')))
            md.append('| '+' | '.join(cols)+' |')
    md.extend(['','| Input | Selected | Gamma20LogLk | Wall s | RSS GiB | VRAM GiB |',
               '|---|---|---:|---:|---:|---:|'])
    for r in chosen:
        md.append('| '+' | '.join([r['case']+' '+r['msa'],r['selected'],str(r['gamma_lk']),display(r['wall_s'],1),
                                    display(r['rss_kib'],2,2**20),display(r['vram_mib'],2,1024)])+' |')
    md.append('')
md.extend(['## Changes in matching splits','',
           'The following differences are counts of recovered reference splits relative to Stage 3. '
           'They show whether a higher overall score coincides with a change on deeper edges.','',
           '| Input | All | Shallow | Mid | Deep | Backbone | Boundary |','|---|---:|---:|---:|---:|---:|---:|'])
for k,g in sorted(runs.items(),key=lambda kv:tag(kv[1][0])):
    ref=refs.get(k+('stage3',))
    if not ref: continue
    x=max(g,key=preferred)
    nums=[]
    for cat in ('tree','shallow','mid','deep','backbone','boundary'):
        col=cat+'_hit'
        if not ref[col] or not x[col]: nums.append('—')
        else:
            a,n=map(int,x[col].split('/'))
            b,m=map(int,ref[col].split('/'))
            assert n==m
            nums.append(f'{a-b:+d}')
    md.append('| '+' | '.join([' '.join(k)]+nums)+' |')
(here/'results.md').write_text('\n'.join(md)+'\n')
print(len(raw),'new final runs,',len(runs),'distinct alignments,',len(parity),'parity rows,',len(pairs),'pairs')
