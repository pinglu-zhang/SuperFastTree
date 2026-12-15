"""Compare equal-input pairs. Keep profiler runs separate from wall measurements."""
from pathlib import Path
import csv,re
from collections import defaultdict
here=Path(__file__).resolve().parent
p=here/'profiles'
work=here.parents[2]/'build_dev'/'s4'
pairs=list(csv.DictReader((here/'pairs.tsv').open(),delimiter='\t'))
def extract(source, out):
    for line in source.splitlines():
        if line.startswith('CUPTI dropped '): assert line.split()[2]=='0'
        if not line.startswith('CUPTI kernel '): continue
        _,_,calls,ns,symbol=line.split(maxsplit=4)
        short=symbol.replace('(anonymous namespace)::','').split('(')[0].split('::')[-1]
        out[short][0]+=int(calls)
        out[short][1]+=int(ns)
def perf(path):
    out={}
    for line in path.read_text().splitlines():
        if not re.match(r'\s*\d+\.\d+%',line): continue
        value,symbol=line.strip().split('\t',1)
        if 'veryfasttree::' not in symbol: continue
        match=re.search(r'NeighbourJoining<.+?Operations>::(\w+)',symbol)
        if not match: continue
        name=match[1]
        out[name]=out.get(name,0)+float(value.strip().strip('%'))
    return out
def seconds(x):
    return f'{float(x):.2f}'
def speed(x):
    return f'{float(x):.2f}×' if x else '—'

table=['# CUDA and AVX-512 on gpu1','',
       'Each pair uses the same Stage 4 executable and 16 threads, with the two runs adjacent in the measurement queue. '
       'Speedup is AVX-512 wall time divided by CUDA wall time. All times are seconds. '
       'The machine was shared. The captured process and GPU snapshots are in [logs.tar.gz](logs.tar.gz).','',
       '| Input | Order | CPU ML-NNI | GPU ML-NNI | ML speedup | CPU wall | GPU wall | Wall speedup | Same SHA-256 |',
       '|---|---|---:|---:|---:|---:|---:|---:|---|']
for x in pairs:
    row=[x['case']+' '+x['msa'],x['order']]
    for col in ('ml_nni','wall_s'):
        row.extend([seconds(x['cpu_'+col]),seconds(x['gpu_'+col]),speed(x['speed_'+col])])
    table.append('| '+' | '.join(row+[x['hash_match']])+' |')
table+=['','## Phase ratios','',
        'Each cell is the ratio of CPU to CUDA time. ME-SPR executes on the host in both configurations. '
        'The [complete phase times](pairs.tsv) include the exact wall measurements.','',
        '| Input | Top hits | NJ | ME-NNI | ME-SPR | ML lengths | ML-NNI | Site likelihood | Support |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in pairs:
    table.append('| '+' | '.join([x['case']+' '+x['msa']]+[speed(x['speed_'+k]) for k in
        'top_hits nj me_nni me_spr ml_len ml_nni site_lk support'.split()])+' |')
table+=['','## Development profile on 77.5K SuperMUSCLE','',
        'The instrumented runs use CUPTI kernel activity and perf cpu-clock at 199 Hz. '
        'The Stage 3 diagnostic also wrote intermediate trees. Kernel durations can include interference from other GPU clients. '
        'The 174.26 s figure from the earlier kernel table carries the Stage 2 revision label. '
        'This comparison uses the measured Stage 3 diagnostic for the baseline.','']
trace=work/'trace'
if (trace/'logs').exists() and list(trace.glob('*.score')):
    (p/'after77.report').write_text('\n'.join(line.rstrip() for line in next(trace.glob('*.report')).read_text().splitlines())+'\n')
    (p/'after77.log').write_bytes(next((trace/'logs').glob('*.log')).read_bytes())
if (p/'after77.log').exists():
    old,new=[defaultdict(lambda:[0,0]) for _ in range(2)]
    extract((p/'t1_77k_std.log').read_text(),old)
    extract((p/'after77.log').read_text(),new)
    table+=['| CUDA kernel | S3 launches | S3 time | S4 launches | S4 time |','|---|---:|---:|---:|---:|']
    with (p/'kernels.tsv').open('w') as out:
        print('kernel','before_calls','before_ns','after_calls','after_ns',sep='\t',file=out)
        for k in sorted(set(old)|set(new),key=lambda k:-(old[k][1]+new[k][1])):
            print(k,*old[k],*new[k],sep='\t',file=out)
            if max(old[k][1],new[k][1])<1e8 and k!='selectNNI': continue
            table.append(f'| {k} | {old[k][0]} | {old[k][1]/1e9:.3f} | {new[k][0]} | {new[k][1]/1e9:.3f} |')
    def nni(data): return sum(data[k][1] for k in ('testCenter','optimizeNNI','selectNNI'))/1e9
    table+=['',f'The three NNI kernels together took {nni(new):.2f} s versus {nni(old):.2f} s for the original kernel. '
              'The phase includes dependent wave submissions, ancestor updates and CPU work above the cuts.','',
            '| CPU symbol | S3 self samples | S4 self samples |','|---|---:|---:|']
    for k in ['profileDist','balancedSPR','outProfile','addToFreq','averageProfile','scanDistance','seqDist','getBestFromTopHits','preparedPairLogLk','tryMLReattachments']:
        vals=[perf(p/(name+'77.report')).get(k) for name in ('before','after')]
        if any(vals):
            table.append('| '+k+' | '+' | '.join('below cutoff' if x is None else f'{x:.2f}%' for x in vals)+' |')
    table+=['','The raw [before](profiles/before77.report) and [after](profiles/after77.report) perf reports retain unresolved symbols. '
            'Percentages are shares of sampled host work, with a 0.2% display cutoff.','']
table+=['## Fixed first ML round','',
        'A separate probe started from the saved Stage 3 ME tree for 46.6K SuperMUSCLE. '
        'It used the same single ML round in all three builds. These are instrumented measurements under changing load.','',
        '| Build | ML-NNI phase | NNI kernels |','|---|---:|---:|']
for label,name in [('Stage 3','test'),('Parallel product','path'),('Parallel product and concurrent trials','split')]:
    buf=(p/(name+'-latency.log')).read_text()
    kernels=defaultdict(lambda:[0,0])
    extract(buf,kernels)
    seconds_nni=sum(kernels[k][1] for k in ('testCenter','optimizeNNI','selectNNI'))/1e9
    phase=float(re.search(r'SFT timing ml_nni (\S+)',buf)[1])
    table.append(f'| {label} | {phase:.2f} | {seconds_nni:.2f} |')
table+=['','Both new variants emitted the same SHA-256. The parallel product changes the arithmetic order relative to Stage 3. '
        '[Fixed-tree logs and hashes](profiles/latency.log) record the actual run order.']
(here/'timing.md').write_text('\n'.join(table)+'\n')
