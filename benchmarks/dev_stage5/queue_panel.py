"""Run the release in serial on gpu3 or run a correctness queue on gpu1."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'dev_stage4'))
from run import cases as original, small, large, build, sha, phases, backends

cases = original + ('t3_global_510k_stress',)
work = build / 's5'
tmp = Path('/dev/shm/sft_s5_build')
trees = dict(gpu3=tmp/'trees', gpu1=Path('/dev/shm/sft_large_work/stage5'))
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def reference(case, msa):
    return sorted((build/'s4/formal').glob(f'stage4-gpu1-{case}-{msa}-*-16.score'))


def verify(row, ref):
    for field in ('input_sha256','sha256','gamma_lk'):
        assert row[field] == ref[field], (row['case'],row['msa'],field,row[field],ref[field])
    for field in ('tree_hit','shallow_hit','mid_hit','deep_hit','backbone_hit','boundary_hit','phy_f1'):
        if field in ref:
            assert row[field] == ref[field],(row['case'],field,row[field],ref[field])


def perform(root, host, rev, i, msa, backend, threads, profile=False):
    case = cases[i]
    key = f'{rev}-{host}-{case}-{msa}-{backend}-{threads}'
    exe = (tmp if host=='gpu3' else work)/'final/superFastTree'
    if rev=='stage4': exe = tmp/'stage4'
    target = trees[host]/root.name
    target.mkdir(parents=True, exist_ok=True)
    tree = target/(key+'.nwk')
    bank = small if i<2 else large
    src = bank/case/('true_msa_f90.afa' if msa=='T' else 'sm_none0_gap90.afa')
    meta = root/'logs'/(key+'.json')
    score = root/(key+'.score')
    if score.exists():
        row = json.loads(score.read_text())
        assert row['binary_sha256']==sha(exe) and row['sha256']==sha(tree)
        return
    if not meta.exists():
        if host=='gpu1' and backend in ('CUDA','AUTO'):
            while int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'])) < (22000 if i>=4 else 6500):
                time.sleep(30)
        start = now()
        print(start, 'starting',key,flush=True)
        env = dict(os.environ, PANEL=str(bank), TREES=str(target),
                   TMPDIR=str(tmp if host=='gpu3' else work))
        if profile:
            env['SFT_PERF']=str(build/'s4/tools/perf')
            if backend=='CUDA': env['CUDA_INJECTION64_PATH']=str(build/'s3/profiler.so')
        sp.run([sys.executable,here/'measure.py',exe,rev,host,case,msa,backend,str(threads)],
               cwd=root,env=env,check=True)
        row=json.loads(meta.read_text())
        row.update(start=start,end=now(),instrument=('perf+CUPTI' if backend=='CUDA' else 'perf') if profile else '')
        meta.write_text(json.dumps(row)+'\n')
    row=json.loads(meta.read_text())
    assert all(x in row for x in phases)
    assert sha(src)==row['input_sha256'] and sha(tree)==row['sha256'] and sha(exe)==row['binary_sha256']
    assert row['selected']==('CUDA' if backend=='AUTO' else backend)
    result=sp.check_output([build/'s3/fast_score_unified',tree,bank/case,
                            'rvmt' if i in (1,5,7) else 'lucaprot'])
    row.update(json.loads(result))
    score.write_text(json.dumps(row)+'\n')
    refs=reference(case,msa)
    if rev=='stage5' and refs: verify(row,json.loads(refs[0].read_text()))
    if rev=='stage5':
        for path in (work/'references').glob(f'stage4-gpu3-{case}-{msa}-CUDA-16.score'):
            verify(row,json.loads(path.read_text()))
        first=work/'prebalance'/root.name/score.name
        if first.exists(): verify(row,json.loads(first.read_text()))
    if (case,msa)==(cases[9],'T'):
        original_key='stage4-gpu3-t3_global_510k_std-T-CUDA-16'
        verify(row,json.loads((work/'base/logs'/(original_key+'.json')).read_text()))
    for peer in root.glob(f'*-{host}-{case}-{msa}-*.score'):
        verify(row,json.loads(peer.read_text()))
    print(now(),key,'score',row['tree_hit'],row['gamma_lk'],flush=True)


if __name__=='__main__':
    host, label, *tasks=sys.argv[1:]
    output=work/label
    (output/'logs').mkdir(parents=True,exist_ok=True)
    lock=(tmp/'serial.lock' if host=='gpu3' else output/'serial.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX)
    for task in tasks:
        if task in ('grid-gpu','grid-cpu','grid-one','grid-many','grid-all'):
            engines=backends if task=='grid-all' else backends[:2] if task=='grid-gpu' else backends[2:]
            widths={'grid-one':(1,), 'grid-many':(4,8,16,32)}.get(task,(16,1,4,8,32))
            for t in widths:
                for i in (0,1):
                    for m in 'TS':
                        for engine in engines: perform(output,host,'stage5',i,m,engine,t)
        else:
            spec,engines=task.split('/')
            for code in engines:
                engine=dict(C='CUDA',A='AVX512',D='AUTO',R='CUDA',P='CUDA',V='AVX512')[code]
                perform(output,host,'stage4' if code=='R' else 'stage5',
                        int(spec[:-1]),spec[-1],engine,16,code in 'PV')
    print(now(),'queue complete',host,label,flush=True)
