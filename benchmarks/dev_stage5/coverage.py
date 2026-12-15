"""Release gates for a complete archive. Run after aggregate.py."""
import csv,sys
from pathlib import Path
from queue_panel import cases,here,backends,phases,work
data=list(csv.DictReader((here/'results.tsv').open(),delimiter='\t'))
measured=[d for d in data if d['rev']=='stage5']
assert len(measured)==374 and len(data)==378
root=Path(sys.argv[1]) if len(sys.argv)>1 else work
large=[d for d in data if d['host']=='gpu3' and not d['run'].startswith('cross/')]
assert len(large)==22
for d in large:
    folder,key=d['run'].split('/')
    assert 'No running processes found' in (root/folder/'logs'/(key+'.load')).read_text()
print('Checked',len(large),'dedicated large-run start snapshots. No other GPU processes listed.')
for row in measured:
    assert row['selected']==('CUDA' if row['backend']=='AUTO' else row['backend'])
    assert row['stage4_match']=='yes' and row['sha256']==row['stage4_sha256'],row['run']
    assert all(float(row[k])>=0 for k in phases)
    assert float(row['rss_kib'])>0
    if row['selected']=='CUDA': assert float(row['vram_mib'])>0
for host in ['gpu1','gpu3']:
    assert len({r['binary_sha256'] for r in measured if r['host']==host})==1
for i,name in enumerate(cases):
    for msa in 'TS':
        rows=[r for r in measured if (r['case'],r['msa'])==(name,msa)]
        assert len({(r['input_sha256'],r['sha256'],r['gamma_lk']) for r in rows})==1,(name,msa)
        grid={(r['host'],r['backend'],int(r['threads'])) for r in rows}
        if i<2:
            for host in ('gpu1','gpu3'):
                assert all((host,e,t) in grid for t in (1,4,8,16,32) for e in backends)
        elif i in (2,3,6):
            assert all(('gpu1',e,t) in grid for t in (1,4,8,16,32) for e in backends)
        elif i in (5,8,9,10):
            assert ('gpu3','CUDA',16) in grid
            if i in (5,8) or (i==9 and msa=='T'): assert ('gpu3','AVX512',16) in grid
        else:
            assert ('gpu1','CUDA',16) in grid
            if i==4: assert ('gpu1','AVX512',16) in grid
        print(name,msa,len(rows),'verified',rows[0]['sha256'])
formal=[r for r in measured if r['run'].startswith('formal/')]
assert len(formal)==17
ordered=sorted(formal,key=lambda r:r['start'])
for a,b in zip(ordered,ordered[1:]): assert a['end']<=b['start']
for i in (4,5,8,9):
    for m in ('T' if i==9 else 'TS'):
        a,b=[n for n,r in enumerate(ordered) if (r['case'],r['msa'])==(cases[i],m)]
        assert b==a+1
print('Validated',len(measured),'release measurements including',len(formal),'serial formal runs')
