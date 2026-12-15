"""Reconstruct the phase-isolated comparisons on gpu3 from the saved text logs."""
import csv
import re
import sys
from pathlib import Path
from queue_panel import here, work, phases

root = Path(sys.argv[1]) if len(sys.argv) > 1 else work
checksums = {}
for file in ['checkpoint', 'replay161', 'compare3', 'avx161', 'split', 'cache-trial']:
    text = (root/(file+'.log')).read_text()
    for digest,key in re.findall(r'^([a-f0-9]{64})  /dev/shm/sft_s5_build/trees/([\w-]+)\.nwk$', text, re.M):
        checksums[key] = digest

data = []
def entry(section,key,revision,backend,profile,log=None):
    text = (root/((log or key)+'.log')).read_text()
    values = dict(re.findall(r'^SFT timing (\w+) (\S+)$', text, re.M))
    assert set(values)==set(phases), key
    assert checksums[section]==checksums[key], key
    row = dict(section=section, trial=key, revision=revision, backend=backend, profiling=profile, **values)
    for op in ('shortPairs','profilePairs','leafPairs','optimizeLengths','optimizeNNI','testCenter'):
        matches = re.findall(r'^CUPTI kernel (\d+) (\d+) .*::'+op+r'\(',text,re.M)
        if matches:
            assert 'CUPTI dropped 0' in text
            row[op+'_calls'] = sum(int(n) for n,t in matches)
            row[op+'_ns'] = sum(int(t) for n,t in matches)
    split = re.search(r'^Share probe nni cuts (\d+/\d+) owned (\d+) missing (\d+) download (\S+) cpu (\S+) gpu (\S+) upload (\S+)',text,re.M)
    if key.startswith('share'):
        assert split, key
        row.update(zip(['host_cuts','owned','missing','download_s','cpu_s','gpu_s','upload_s'],split.groups()))
    if key.startswith('cache'):
        configs = set(re.findall(r'^Cache probe sites (\d+) categories (\d+) dynamic (\d+) blocks_per_sm (\d+)',text,re.M))
        assert configs, key
        row.update(zip(['sites','categories','dynamic_bytes','blocks_per_sm'],max(configs,key=lambda x:int(x[1]))))
    row['sha256'] = checksums[key]
    data.append(row)

entry('nj','base161','stage4','CUDA','CUPTI')
entry('nj','nj','stage5','CUDA','perf+CUPTI','checkpoint/nj')
entry('nj','stage4-avx161','stage4','AVX512','perf')
entry('nj','final-avx161','stage5','AVX512','perf')
for section in ['me','ml']:
    entry(section,'old-'+section,'stage4','CUDA','CUPTI')
    entry(section,section,'stage5','CUDA','perf+CUPTI','checkpoint/'+section)
for key in ['share24','share12','share6','share4','cacheall','cachetwo','avx']:
    if key=='avx': entry('ml',key,'stage5','AVX512','off')
    else: entry('ml',key,'experiment','CUDA','CUPTI')
keys = list(dict.fromkeys(k for row in data for k in row if k!='sha256')) + ['sha256']
with (here/'profiles/checkpoints.tsv').open('w') as out:
    writer = csv.DictWriter(out,keys,delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
print('All',len(data),'checkpoint outputs matched the corresponding phase reference.')

# perf may give the main function and outlined OpenMP helpers the same name.
# Combine the exported contributions from the same method and retain both raw reports.
summary = {}
for rev,label in [('stage4','stage4'),('stage5','final')]:
    text = (root/(label+'-avx161.report')).read_text()
    assert 'Total Lost Samples: 0' in text
    entries = re.findall(r'^\s*(\d+\.\d+)%\s+\[\.\] veryfasttree::NeighbourJoining<[^>]+>::(\w+)', text, re.M)
    assert entries
    for pct,sym in entries:
        r = summary.setdefault(sym,{'method':sym})
        r[rev] = round(r.get(rev,0)+float(pct),2)
with (here/'profiles/avx161.tsv').open('w') as out:
    writer = csv.DictWriter(out,['method','stage4','stage5'],delimiter='\t',lineterminator='\n',restval='—')
    writer.writeheader()
    writer.writerows(sorted(summary.values(), key=lambda x:(-x.get('stage5',0), x['method'])))
print('Exported CPU-only self samples. No samples lost in either AVX-512 recording.')
