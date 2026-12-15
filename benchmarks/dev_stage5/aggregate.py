"""Pair, verify and tabulate completed results. Can replay from an unpacked logs archive."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
from queue_panel import here,work,cases,phases,verify,backends

root=Path(sys.argv[1]) if len(sys.argv)>1 else work
before=list(csv.DictReader((here.parent/'dev_stage4/results.tsv').open(),delimiter='\t'))
ref={}
for d in before:
    if d['revision']=='stage4': ref[d['case'],d['msa']]=d
def table(path,fields,rows):
    with (here/path).open('w') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
allrows=[]
def add(label,path):
    d=json.loads((root/label/'logs'/(path.stem+'.json')).read_text())
    d.update(json.loads(path.read_text()))
    d['run']=label+'/'+path.stem
    if label=='base': d['instrument']='perf+CUPTI'
    d['key']=(d['case'],d['msa'])
    allrows.append(d)
for folder in ('base','formal','trace','references','single','multi','grid','medium','regression','cross'):
    for path in sorted((root/folder).glob('*.score')): add(folder,path)
allrows.sort(key=lambda r:(cases.index(r['case']),r['msa']=='S',r['rev'],r['host'],int(r['threads']),backends.index(r['backend']),r['run']))
for d in allrows:
    if d['rev']=='stage4': ref[d['key']]=d
peer={}
for d in allrows:
    k=d['key']
    if k in ref:
        b=ref[k]
        assert all(d[z]==b[z] for z in ('input_sha256','sha256','gamma_lk')),d['run']
        for field in ('tree_hit','shallow_hit','mid_hit','deep_hit','backbone_hit','boundary_hit','phy_f1'):
            if b.get(field) in (None,''): assert d[field] in (None,''),(d['run'],field)
            elif field=='phy_f1': assert float(d[field])==float(b[field])
            else: assert b[field]==d[field],(d['run'],field)
        d['stage4_sha256']=b['sha256']
        d['stage4_match']='yes'
    if k in peer: verify(d,peer[k])
    else: peer[k]=d
    d['input_match']='yes'
fields='case msa rev host backend selected threads instrument n_seqs tree_acc tree_hit shallow shallow_hit mid mid_hit deep deep_hit backbone backbone_hit boundary boundary_hit phy_f1 gamma_lk wall_s rss_kib vram_mib'.split()+phases+' input_sha256 binary_sha256 sha256 stage4_sha256 stage4_match start end run'.split()
table('results.tsv',fields,allrows)
runs=[x for x in allrows if x['rev']=='stage5']
table('parity.tsv','case msa host backend selected threads input_sha256 binary_sha256 sha256 gamma_lk stage4_sha256 stage4_match input_match run'.split(),runs)
grouped=defaultdict(dict)
for d in runs:
    if d['run'].split('/')[0] in ('formal','regression'):
        grouped[d['host'],d['case'],d['msa']][d['backend']]=d
pairs=[]
def name(d): return d['case']+' '+d['msa']
def resource(d):
    v=d.get('vram_mib')
    return f"{d['wall_s']:.2f} | {d['rss_kib']/2**20:.2f} | "+(f'{v/1024:.2f}' if v else '—')
def accuracy(d):
    return ' | '.join([f"{d['tree_acc']:.4f}",d['tree_hit']]+
        [d.get(k+'_hit') or '—' for k in ('shallow','mid','deep','backbone','boundary')]+
        [('—' if d['phy_f1'] is None else f"{d['phy_f1']:.4f}"),d['gamma_lk']])
for k,pair in grouped.items():
    if set(pair)!={'CUDA','AVX512'}: continue
    c=pair['CUDA']
    a=pair['AVX512']
    assert a['host']==c['host'] and a['binary_sha256']==c['binary_sha256']
    if c['host']=='gpu3': assert c['end']<=a['start'] or a['end']<=c['start']
    out=dict(case=k[1],msa=k[2],host=c['host'],first='CUDA' if c['start']<a['start'] else 'AVX512',sha256=c['sha256'])
    for p in ['wall_s']+phases:
        out[p+'_cuda']=c[p]
        out[p+'_avx512']=a[p]
        out[p+'_ratio']=a[p]/c[p] if c[p] else None
    pairs.append(out)
if pairs: table('pairs.tsv',list(pairs[0]),pairs)
r=['# Stage 5 accuracy and memory','','T denotes TrueMSA and S denotes SuperMUSCLE. Each row summarizes one alignment. A dash marks a missing taxonomy annotation. The counts use exactly the Stage 3 scoring rules. ',
   '', 'The [individual runs](results.tsv) include all nine phase timers and per-process memory samples. The [hashes](parity.tsv) compare every release prediction against the other runs of that input and against available frozen Stage 4 predictions.',
   '', '| Input | TreeAcc % | Correct splits | Shallow | Mid | Deep | Backbone | Boundary | Phylum F1 % | Gamma20LogLk | S4 SHA-256 |',
   '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for k,d in peer.items():
    if not any(x['key']==k for x in runs): continue
    r.append(f"| {name(d)} | {accuracy(d)} | {'equal' if k in ref else 'unavailable'} |")
r+=['','## Resources','','The gpu3 formal series used 16 threads per inference with no other benchmark running. The earlier and instrumented runs are labeled separately. RSS uses the child high-water mark. VRAM is sampled with NVML by PID every 50 ms and can miss short peaks.',
    '', '| Input | Revision | Backend | Profiling | Wall s | RSS GiB | VRAM GiB |','|---|---|---|---|---:|---:|---:|']
for d in allrows:
    if d['host']=='gpu3' and cases.index(d['case'])>=4:
        r.append(f"| {name(d)} | {d['rev']} | {d['backend']} | {d.get('instrument') or 'off'} | {resource(d)} |")
(here/'results.md').write_text('\n'.join(x.rstrip() for x in r)+'\n')
print(len(runs),'Stage 5 runs,',len(peer),'inputs,',len(pairs),'pairs,',sum(d.get('stage4_match')=='yes' for d in runs),'frozen SHA matches')

def speed(x): return f'{x:.2f}×'
timing=['# Dedicated timing and profiles', '',
        'The gpu3 queue ran one benchmark at a time. CUDA and AVX-512 share one release executable, 16 threads, LG, Gamma20 and double precision. Speedup divides AVX-512 time by CUDA time. An equal hash covers the entire Newick file, including branch lengths and support.',
        '', '| Input | CPU s | CUDA s | Wall speedup | CPU ML-NNI s | CUDA ML-NNI s | ML speedup | SHA-256 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
for x in pairs:
    if x['host']!='gpu3': continue
    timing.append(f"| {name(x)} | {x['wall_s_avx512']:.2f} | {x['wall_s_cuda']:.2f} | {speed(x['wall_s_ratio'])} | {x['ml_nni_avx512']:.2f} | {x['ml_nni_cuda']:.2f} | {speed(x['ml_nni_ratio'])} | equal |")
timing+=['','## Phase times in seconds','','[Raw paired measurements and ratios](pairs.tsv) include the shared gpu1 regression pairs. Only the dedicated gpu3 formal series appears below. Wall time includes input, output and other work outside the nine timers.','',
         '| Input | Backend | Top hits | NJ | ME-NNI | ME-SPR | ML lengths | ML-NNI | Site LK | Support | Gamma |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for d in runs:
    if d['run'].startswith('formal/'):
        timing.append('| '+name(d)+' | '+d['backend']+' | '+' | '.join(f'{d[k]:.6f}' if k=='gamma' else f'{d[k]:.2f}' for k in phases)+' |')
def cupti(path):
    totals=defaultdict(lambda:[0,0])
    lines=path.read_text().splitlines()
    assert 'CUPTI dropped 0' in lines
    for line in lines:
        if not line.startswith('CUPTI kernel '): continue
        _,_,n,ns,s=line.split(maxsplit=4)
        short=s.replace('(anonymous namespace)::','').split('(')[0].split('::')[-1]
        totals[short][0]+=int(n)
        totals[short][1]+=int(ns)
    return totals
def read_profile(folder):
    path=next((root/folder/'logs').glob('*.log'))
    return cupti(path),list(csv.DictReader((root/folder/(path.stem+'.samples')).open(),delimiter='\t'))
if (root/'trace').exists() and list((root/'trace').glob('*.samples')):
    original=next(x for x in allrows if x['run'].startswith('base/'))
    new=next(x for x in allrows if x['run'].startswith('trace/'))
    normal=grouped['gpu3',cases[9],'T']['CUDA']
    old=next(x for x in before if x['case']==cases[9] and x['revision']=='stage3')
    timing+=['','## 510,871 sequences on the standard TrueMSA','','Both profiled runs use 149 Hz user-mode cpu-clock samples and CUPTI kernel activity. The formal run omits both profilers. The two samples of Stage 5 quantify run-to-run and instrumentation differences.','',
        '| Timer | S4 profiled s | S5 profiled s | S4 / S5 profiled | S5 formal s |','|---|---:|---:|---:|---:|']
    for k in ['wall_s']+phases:
        timing.append(f"| {k} | {original[k]:.4f} | {new[k]:.4f} | {speed(original[k]/new[k])} | {normal[k]:.4f} |")
    wall=normal['wall_s']
    timing+=['',f"The Stage 5 CUDA wall time corresponds to {speed(float(old['wall_s'])/wall)} versus the [archived Stage 3 gpu1 result](../dev_largescale/results.tsv) of {float(old['wall_s']):,.1f} s. The upstream range of 4,678 to 6,600 s supplied with the task implies {speed(4678/wall)} to {speed(6600/wall)}. The host load and measurement protocols differ. No upstream or production executable was run.",
             '', '## GPU kernel activity','','Totals combine all launches of each kernel. Device work can overlap host work. CUPTI reported zero dropped records in both traces.','',
             '| Kernel | S4 calls | S4 seconds | S5 calls | S5 seconds |','|---|---:|---:|---:|---:|']
    pre,a=read_profile('base')
    post,b=read_profile('trace')
    kernel=[]
    for k in sorted(set(pre)|set(post),key=lambda k:-pre[k][1]-post[k][1]):
        kernel.append(dict(kernel=k,s4_calls=pre[k][0],s4_ns=pre[k][1],s5_calls=post[k][0],s5_ns=post[k][1]))
        timing.append(f'| {k} | {pre[k][0]} | {pre[k][1]/1e9:.3f} | {post[k][0]} | {post[k][1]/1e9:.3f} |')
    table('profiles/kernels.tsv',list(kernel[0]),kernel)
    for label,rows in (('stage4',a),('stage5',b)):
        table('profiles/'+label+'.tsv',list(rows[0]),rows)
    timing+=['','## CPU samples while running CUDA','','Shares use sampled CPU time within each window. The boundaries come from progress messages. They are approximate and the windows contain other work. A dash indicates a symbol below the 0.1% export cutoff or absent. Unresolved addresses remain in the denominator. The archive includes the perf reports.',
             '', '| Window | Symbol | S4 self % | S5 self % |','|---|---|---:|---:|']
    for section in ('top_hits','nj','me','ml_nni'):
        sets=[{x['symbol']:float(x['share_pct']) for x in rows if x['window']==section} for rows in (a,b)]
        ordered=sorted(set(sets[0])|set(sets[1]),key=lambda k:(-sum(d.get(k,0) for d in sets),k))
        for sym in ordered[:7]:
            parts=[f'{d[sym]:.2f}' if sym in d else '—' for d in sets]
            timing.append(f"| {section} | {sym} | {parts[0]} | {parts[1]} |")
fresh={r['key']:r for r in allrows if r['rev']=='stage4' and r['run'].startswith('references/')}
rows={r['key']:r for r in runs if r['backend']=='CUDA' and r['run'].startswith('formal/')}
if fresh:
    timing+=['','## Full CUDA replays against the frozen binary','',
        'Both versions used 16 threads on gpu3. These three controls use the unchanged Stage 4 binary without profiling. The separate instrumented comparison above covers standard TrueMSA. All elapsed times below are seconds.',
        '', '| Input | Phase | Stage 4 | Stage 5 | Speedup |','|---|---|---:|---:|---:|']
    for key,a in fresh.items():
        if key not in rows: continue
        b=rows[key]
        for k in ['wall_s']+phases:
            timing.append(f"| {name(a)} | {k} | {a[k]:.4f} | {b[k]:.4f} | {speed(a[k]/b[k])} |")
(here/'timing.md').write_text('\n'.join(timing)+'\n')
