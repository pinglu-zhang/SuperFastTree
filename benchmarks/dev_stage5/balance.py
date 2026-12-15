"""Compare the two builds. Only release rows in results.tsv provide final performance."""
import csv
import json
import sys
from pathlib import Path
from queue_panel import here, work, cases, verify

root=Path(sys.argv[1]) if len(sys.argv)>1 else work
old=root/'prebalance'

def read(folder):
    for f in sorted(folder.glob('*.score')):
        d=json.loads((folder/'logs'/(f.stem+'.json')).read_text())
        d.update(json.loads(f.read_text()))
        yield d

def index(d):
    return (d['host'],d['case'],d['msa'],d['backend'],str(d['threads']))

def difference(a,b):
    assert a['sha256']==b['sha256'] and a['gamma_lk']==b['gamma_lk'] and a['input_sha256']==b['input_sha256']
    fields=dict(zip(('host','case','msa','backend','threads'),index(b)))
    for k in ['wall_s','nj','ml_len','ml_nni','rss_kib','vram_mib']:
        fields['first_'+k]=a.get(k)
        fields['second_'+k]=b.get(k)
    fields.update(first_binary=a['binary_sha256'],second_binary=b['binary_sha256'],sha256=b['sha256'])
    return fields

all_rows=[]
for label in ['formal','trace','single','multi','grid','medium','regression','cross']:
    final={index(d):d for d in read(root/label)}
    for a in read(old/label):
        b=final[index(a)]
        verify(b,a)
        all_rows.append(dict(label=label,**difference(a,b)))
assert len(all_rows)==274
with (here/'profiles/builds.tsv').open('w') as f:
    writer=csv.DictWriter(f,list(all_rows[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(all_rows)
text=['# Scheduling experiments','',
      'All runs in the first build have a matching final record with the same input hash, prediction hash, reported Gamma20 log likelihood and split counts. The [paired records](profiles/builds.tsv) include both instrumented repeats and the correctness runs. The following table uses only uninstrumented CUDA runs on gpu3. The same hardware ran the two series at different times. NJ and the other phases also exhibit run-to-run variation.',
      '', '| Input | First wall s | Release wall s | First lengths s | Release lengths s | First ML-NNI s | Release ML-NNI s | ML-NNI speedup |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
for row in all_rows:
    if row['label']!='formal' or row['backend']!='CUDA': continue
    items=[row['case']+' '+row['msa']]
    items.extend(f"{row[x+'_'+k]:.2f}" for k in ['wall_s','ml_len','ml_nni'] for x in ['first','second'])
    items.append(f"{row['first_ml_nni']/row['second_ml_nni']:.2f}×")
    text.append('| '+' | '.join(items)+' |')
text.extend(['','## Instrumented scheduler trials','',
    'The first build assigned a device weight of 24 for both phases. The selected weights were 4 for NNI and 12 for length optimization. The host target fraction is the number of non-master threads divided by that number plus the device weight. The resulting boundary always lies between intact independent subtrees.',
    '', 'The 77.5K experiment used the first formal GPU timing as the control. The shared 10K tests used fresh eight-thread controls in alternating order. These data informed the choice of scheduler. The main report uses separate release measurements.',
    '', '| Input | Server | Threads | Control wall s | Trial wall s | Control ML-NNI s | Trial ML-NNI s | SHA-256 |',
    '|---|---|---:|---:|---:|---:|---:|---|'])
for f in sorted((root/'trial/logs').glob('*.json')):
    b=json.loads(f.read_text())
    if b['rev']=='final': continue
    if b['host']=='gpu1':
        a=json.loads(f.with_name(f.name.replace('share4-','final-')).read_text())
    else:
        a=next(d for d in read(old/'formal') if index(d)==index(b))
    difference(a,b)
    text.append(f"| {b['case']} {b['msa']} | {b['host']} | {b['threads']} | {a['wall_s']:.2f} | {b['wall_s']:.2f} | {a['ml_nni']:.2f} | {b['ml_nni']:.2f} | equal |")
(here/'balance.md').write_text('\n'.join(text)+'\n')
print('Verified',len(all_rows),'first-build records against the new scheduler and three instrumented trial hashes.')
