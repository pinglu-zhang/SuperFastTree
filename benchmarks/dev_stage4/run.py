"""One serial queue per experiment directory. All inputs and programs live on gpu1."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import subprocess as sp
import sys
import time

here = Path(__file__).resolve().parent
repo = here.parents[1]
build = repo.parent / 'build_dev'
large = Path('/dev/shm/sft_large_panel')
small = Path('/dev/shm/sft_5k_panel')
scratch = Path('/dev/shm/sft_large_work/stage4')
cases = ('t1_5k_std_r1', 't2_L2_rvmt_r1', 'sg_rep_02_SG019', 'sg_rep_04_SG006',
         'sg_rep_03_SG018', 't1_77k_std', 'sg_rep_06_SG024', 't1_77k_stress',
         't3_global_species90_std', 't3_global_510k_std')
phases = 'top_hits nj me_nni me_spr ml_len ml_nni site_lk support gamma'.split()
backends = ['CUDA','AUTO','AVX512','AVX2','NONE']
previous = here.parent / 'dev_largescale'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def run(root, rev, binary, code, engine, threads, profile):
    number = int(code[0])
    name = cases[number]
    kind = code[1]
    bank = small if number < 2 else large
    key = f'{rev}-gpu1-{name}-{kind}-{engine}-{threads}'
    tree = scratch/root.name/(key+'.nwk')
    record = root/'logs'/(key+'.json')
    score = root/(key+'.score')
    src = bank/name/('true_msa_f90.afa' if kind=='T' else 'sm_none0_gap90.afa')
    tree.parent.mkdir(exist_ok=True, parents=True)
    if number >= 6 and rev == 'stage4':
        assert sha(binary) == (here/'frozen.sha256').read_text().split()[0]
    if not record.exists():
        if engine in ('AUTO', 'CUDA'):
            # Give existing jobs headroom. No reservation or process management.
            while True:
                free = int(sp.check_output(['nvidia-smi','--query-gpu=memory.free',
                                            '--format=csv,noheader,nounits']))
                if free >= (25000 if number >= 4 else 6000):
                    break
                time.sleep(30)
        env = dict(os.environ, PANEL=str(bank), TREES=str(tree.parent), TMPDIR=str(root))
        if profile:
            env['CUDA_INJECTION64_PATH'] = str(build/'s3/profiler.so')
        start = now()
        print(start,'running',key,flush=True)
        cmd = [sys.executable, previous/'measure.py',binary,rev,'gpu1',name,kind,engine,str(threads)]
        proc = sp.Popen(cmd,cwd=root,env=env)
        if profile:
            # Attach to this measurement's direct child only.
            while proc.poll() is None:
                children = Path(f'/proc/{proc.pid}/task/{proc.pid}/children')
                if children.exists():
                    for child in children.read_text().split():
                        if Path(f'/proc/{child}/exe').resolve() == binary:
                            sampler = sp.Popen(['bash', here/'sample.sh', child, root/key],cwd=repo)
                            break
                    else:
                        time.sleep(.1)
                        continue
                    break
        rc = proc.wait()
        if rc: raise SystemExit(f'{key} failed with status {rc}')
        if profile: sampler.wait()
        d = json.loads(record.read_text())
        d.update(start=start, end=now(),instrument='perf+CUPTI' if profile else '')
        record.write_text(json.dumps(d)+'\n')
    data = json.loads(record.read_text())
    assert data['binary_sha256'] == sha(binary) and data['input_sha256'] == sha(src)
    assert data['selected'] == ('CUDA' if engine == 'AUTO' else engine)
    assert data['sha256'] == sha(tree)
    if not score.exists():
        content = sp.check_output([build/'s3/fast_score_unified',tree,bank/name,
                                   'rvmt' if number in (1,5,7) else 'lucaprot'])
        data.update(json.loads(content))
        score.write_text(json.dumps(data)+'\n')
        print(now(),key,data['tree_hit'],data['mid_hit'],data['deep_hit'],data['backbone_hit'],
              data['ml_nni'],data['vram_mib'],flush=True)
    return (data['input_sha256'],data['sha256'],data['gamma_lk'])


def sequence(mode, code):
    if mode == 'matrix':
        return [(engine,n) for n in (16,4,8,32,1) for engine in backends]
    if mode == 'pair':
        engines = ['CUDA','AVX512'] if code[1] == 'T' else ['AVX512','CUDA']
        return [(e,16) for e in engines]
    return [('CUDA' if mode=='profile' else mode,16)]


if __name__ == '__main__':
    exp,rev,folder,mode,*panel = sys.argv[1:]
    root = build/'s4'/exp
    (root/'logs').mkdir(parents=True,exist_ok=True)
    # A queue owns its log names and runs consecutive pairs without
    # another invocation of that experiment interleaving measurements.
    lock = (root/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    binary = (build/folder/'superFastTree').resolve()
    for code in panel:
        observed = set()
        for engine,count in sequence(mode, code):
            observed.add(run(root,rev,binary,code,engine,count,mode=='profile'))
            if len(observed)>1: raise SystemExit('Parity failure on '+code)
