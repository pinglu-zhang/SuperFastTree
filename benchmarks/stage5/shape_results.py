"""Collect the fixed-tree shape trials without using the trials as inference scores."""
import json
import os
from pathlib import Path
import re
import ledger
import monitor
import splits

def trials(root):
    for path in sorted((root/'shapes').glob('*/run.json')):
        case=path.parent.name
        run=json.loads(path.read_text())
        assert run['status']==0 and run['sha256']==monitor.sha(path.parent/'out.nwk')
        origin=Path(run['command'][run['command'].index('-intree')+1])
        a,b=splits.read(origin),splits.read(path.parent/'out.nwk')
        assert a[1].keys()==b[1].keys()
        score=splits.compare(a,b,set(a[1]))
        assert score['shared_splits']==score['test_splits']==score['ref_splits']
        trace=(path.parent/'stderr').read_text()
        seeds=re.findall(r'Shape trial seed (\S+) alpha (\S+) LogLk (\S+)',trace)
        assert len(seeds)==4
        for seed,shape,lk in seeds:
            yield dict(case=case,seed=seed,alpha12=shape,g4_12=lk,final_best_g4=run['g4'],
                       unchanged_splits=score['shared_splits'],tree=monitor.sha(origin),
                       probe_binary=run['binary'])

if __name__=='__main__':
    root=Path(os.environ['x'])
    ledger.table(trials(root),root/'shapes.tsv')
