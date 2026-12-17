"""Record RSS separately from historical timings with the archived 4.0.5 executable."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys

import monitor
import panel
from viral import dataset
import ledger

def replay(root,case):
    exe=root/'vft4'
    path=root/'replay'/case
    old=next(r for r in panel.table(panel.ROOT/'stage4/viral.tsv') if r['case']==case and r['build']=='VFT')
    if not (path/'run.json').exists():
        sp.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv'],check=True)
        sp.run(['ps','-ef'],stdout=(root/'vft.ps').open('w'),check=True)
        cmd=[str(exe),'-lg','-gamma','-double-precision','-threads','16',str(dataset(case))]
        if monitor.main(path,cmd):
            raise RuntimeError(case)
    info=json.loads((path/'run.json').read_text())
    assert info['status']==0 and info['sha256']==monitor.sha(path/'out.nwk')
    score=panel.score(case,path)
    return dict(case=case,seconds=round(info['seconds'],3),rss_mib=round(info['rss_mib'],2),
                vram_mib=info['vram_mib'],gamma20=info['gamma20'],tree_hit=score['tree_hit'],
                tree_acc=score['tree_acc'],shallow=score['shallow'],mid=score['mid'],deep=score['deep'],
                phy_f1=score['phy_f1'],matches_archive=int(old['sha256']==info['sha256']),
                sha256=info['sha256'],binary=info['binary'])

if __name__=='__main__':
    root=Path(os.environ['x'])
    assert monitor.sha(root/'vft4')=='770b626136c86430502cd253fd7cd01d3edb3d28ff8a4358181f4c022403b64c'
    rows=[]
    for case in sys.argv[1:]:
        rows.append(replay(root,case))
        ledger.table(rows,root/'replay.tsv')
