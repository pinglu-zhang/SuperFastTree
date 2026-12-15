"""Export cpu-clock self samples in windows anchored to progress markers."""
from pathlib import Path
from collections import Counter,defaultdict
import re,json,subprocess as sp,sys
from queue_panel import build,work,tmp

label,key=sys.argv[1:]
meta=work/label/'logs'/key
source=tmp/(key+'.data')
target=work/label
perf=build/'s4/tools/perf'
row=json.loads(meta.with_suffix('.json').read_text())
start=float(meta.with_suffix('.start').read_text())
text=meta.with_suffix('.log').read_text()
markers=[(float(t),msg) for t,msg in re.findall(r'(\d+\.\d+) seconds: ([^\n]+)',text)]
def at(prefix,which=0):
    markers_for=[t for t,s in markers if s.startswith(prefix)]
    return markers_for[which]
# Use broad windows. These are separate from the timers printed by inference.
end_me=float(re.search(r'Total branch-length .* after (\S+) sec',text)[1])
begin_ml=at('ML NNI round 1 ')
end_ml=float(re.findall(r'ML-NNI round .* Time ([0-9.]+)',text)[-1])
sections=[(at('Top hits for'),'setup'),(at('Joined'),'top_hits'),(at('ME NNI'),'nj'),
          (end_me,'me'),(begin_ml,'lengths_cat'),(end_ml,'ml_nni'),(float('inf'),'final')]
totals=defaultdict(Counter)
samples=Counter()
with (target/(key+'.report')).open('w') as out:
    raw=sp.check_output([perf,'report','--stdio','--sort','symbol','--no-children','--percent-limit','0.2',
                         '-t','\t','-i',source],text=True)
    print('\n'.join(x.rstrip() for x in raw.splitlines()).rstrip(),file=out)
def short(sym):
    if 'std::__introsort' in sym or 'std::__partial_sort' in sym: return 'sorting'
    match=re.match(r'veryfasttree::NeighbourJoining<.+?Operations>::(\w+)',sym)
    if match: return match[1]
    if not sym or sym.startswith('0x'): return 'unresolved'
    return sym.split('(')[0].split('<')[0].strip() or 'other'
p=sp.Popen([perf,'script','-i',source,'-F','time,period,ip,sym'],text=True,stdout=sp.PIPE)
for line in p.stdout:
    fields=line.split(maxsplit=3)
    if len(fields)<3 or not fields[0].endswith(':'): continue
    t=float(fields[0][:-1])-start
    phase=next(name for end,name in sections if t<=end)
    sym=short(fields[3].rstrip() if len(fields)==4 else '')
    for k in (phase,'all'):
        totals[k][sym]+=int(fields[1])
        samples[k]+=1
assert p.wait()==0 and samples['all']>0
with (target/(key+'.samples')).open('w') as out:
    print('window','end_s','samples','symbol','period','share_pct',sep='\t',file=out)
    for end,phase in sections+[(row['wall_s'],'all')]:
        total=sum(totals[phase].values())
        for name,value in totals[phase].most_common():
            if value/total<.001: continue
            print(phase,min(end,row['wall_s']),samples[phase],name,value,
                  f'{100*value/total:.4f}',sep='\t',file=out)
print(key,samples)
