"""Join measurements from additional binaries without replacing the primary series."""
from pathlib import Path
import json
import sys

import ledger
import verify

HERE = Path(__file__).resolve().parent

def output(name,rows):
    ledger.table(rows,HERE/(name+'.tsv'))

def join(stream):
    cols=list(verify.table('runs')[0])
    repeats=[]
    cells=[]
    for line in stream:
        r=json.loads(line)
        if r['kind']=='grid':
            cells.append({k:r[k] for k in cols})
        if r['kind']=='run':
            result={k:r[k] for k in cols}
            if len(sys.argv)>1 and sys.argv[1]=='rotation':
                for k in ('tree_hit','tree_acc','shallow','mid','deep','phy_f1',
                          'ref_splits','test_splits','shared_splits','nrf','p','c','o','f','g'):
                    result[k]=r.get(k)
            repeats.append(result)
    def key(r):
        return r['case'],r['backend'],int(r['threads'])
    if repeats:
        output(sys.argv[1] if len(sys.argv)>1 else 'repeats',sorted(repeats,key=key))
    if cells:
        output('grid_final',sorted(cells,key=key))


if __name__=='__main__':
    join(sys.stdin)
