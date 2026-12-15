"""Archive measured records and verify the new predictions before scratch cleanup."""
import json, tarfile
from pathlib import Path
from run import here, scratch, cases, backends, sha, large, small, build

b=build/'s4'
frozen=(here/'frozen.sha256').read_text().split()[0]
assert frozen==sha(b/'final/superFastTree')
records={}
files=[]
for folder in ('formal','trace','baseline'):
    root=b/folder
    for path in sorted(root.glob('*.score')):
        x=json.loads(path.read_text())
        k=(x['case'],x['msa'],x['backend'],int(x['threads']))
        source=(small if cases.index(k[0])<2 else large)/k[0]/('true_msa_f90.afa' if k[1]=='T' else 'sm_none0_gap90.afa')
        assert sha(source)==x['input_sha256']
        raw=json.loads((root/'logs'/(path.stem+'.json')).read_text())
        assert all(x[f]==v for f,v in raw.items())
        tree=scratch/folder/(path.stem+'.nwk')
        assert sha(tree)==x['sha256']
        if x['rev']=='stage4':
            assert x['binary_sha256']==frozen
            if folder=='formal':
                records[k]=x
            else:
                assert records[k]['sha256']==x['sha256']
        files.append(path)
        files.extend(sorted((root/'logs').glob(path.stem+'.*')))
for n in [1,4,8,16,32]:
    for engine in backends:
        assert (cases[0],'T',engine,n) in records
for c in ['4T','4S','5T','5S']:
    for engine in ('CUDA','AVX512'):
        assert (cases[int(c[0])],c[1],engine,16) in records
for i,name in enumerate(cases[:9]):
    for kind in 'TS':
        g=[x for k,x in records.items() if (name,kind)==k[:2]]
        assert g,(name,kind)
        assert len({(x['input_sha256'],x['sha256'],x['gamma_lk']) for x in g})==1,(name,kind)
for config in ['final','cpu','san']:
    log=b/('test-'+config+'.txt')
    assert '100% tests passed' in log.read_text()
    files.extend([log,b/(config+'.log')])
files.extend([b/'san-5k.log',b/'probe/count.log',b/'measurements.log',b/'release.log',b/'master-stress.log'])
for path in sorted((b/'logs').glob('*.json')):
    x=json.loads(path.read_text())
    assert sha(scratch/(path.stem+'.nwk'))==x['sha256']
    files.extend((path,path.with_suffix('.log')))
with tarfile.open(here/'logs.tar.gz','w:gz') as dest:
    for path in files:
        dest.add(path,path.relative_to(b))
with (here/'tests.txt').open('w') as out:
    for config in ['final','cpu','san']:
        print((b/('test-'+config+'.txt')).read_text().rstrip(),file=out)
    print('Archived gpu1 log files',len(files),file=out)
    print('Stage 4 uninstrumented measurements',len(records),file=out)
    print('For each measurement, verified the binary, input and output SHA-256.',file=out)
    print('For each input, every measured backend produced the same SHA-256 and Gamma20LogLk.',file=out)
    print('5K T full grid verified across',len(backends),'backends and 5 thread counts.',file=out)
    print('Largest sampled device allocation (MiB)',max(x['vram_mib'] or 0 for x in records.values()),file=out)
    print('5K S sanitizer tree matches release',sha(scratch/'sanitized.nwk')==
          records[(cases[0],'S','AUTO',16)]['sha256'],file=out)
print('Archived',len(files),'logs and verified',len(records),'trees')
