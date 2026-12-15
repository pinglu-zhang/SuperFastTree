"""Exploratory runs, never used to calculate a speed ratio."""
import subprocess as sp, hashlib, os, json, sys, re, fcntl
from pathlib import Path
here=Path(__file__).resolve().parent
b=here.parents[2]/'build_dev'
work=b/'s4'
temp=Path('/dev/shm/sft_large_work/stage4')
five=Path('/dev/shm/sft_5k_panel')
large=Path('/dev/shm/sft_large_panel')
dev=['t1_5k_std_r1','t2_L2_rvmt_r1','sg_rep_02_SG019','sg_rep_04_SG006','sg_rep_03_SG018','t1_77k_std']
variant,engine,*cases=sys.argv[1:]
exe=b/'s3/test/superFastTree' if variant in ('refresh','control','wide') else work/variant/'superFastTree'
flags={'refresh':['-refresh','0.5'],'wide':['-sprlength','16']}.get(variant,[])
(work/'logs').mkdir(exist_ok=True)
temp.mkdir(exist_ok=True,parents=True)
queue=(work/'logs'/(variant+'-'+engine+'.lock')).open('a')
fcntl.flock(queue,fcntl.LOCK_EX)
for case in cases:
    i=int(case[0])
    name=dev[i]
    panel=(five if i<2 else large)/name
    kind=case[1]
    inp=panel/('true_msa_f90.afa' if kind=='T' else 'sm_none0_gap90.afa')
    key=f'{variant}-{case}-{engine}'
    tree=temp/(key+'.nwk')
    log=work/'logs'/(key+'.log')
    record=log.with_suffix('.json')
    if record.exists(): continue
    print('start',key,flush=True)
    cmd=[exe,'-lg','-gamma','-double-precision','-threads','8','-ext',engine,*flags,'-out',tree,inp]
    with log.open('w') as output:
        sp.run(cmd,stderr=output,check=True,env=dict(os.environ,OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='0'))
    lines=log.read_text()
    row=dict(variant=variant,case=name,msa=kind,backend=engine,threads=8,
        sha256=hashlib.sha256(tree.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
        gamma_lk=re.search(r'Gamma\(20\) LogLk = (\S+)',lines)[1])
    row.update(json.loads(sp.check_output([b/'s3/fast_score_unified',tree,panel,'rvmt' if i in [1,5] else 'lucaprot'])))
    row.update({p: float(s) for p,s in re.findall(r'SFT timing (\w+) (\S+)',lines)})
    record.write_text(json.dumps(row)+'\n')
    print(key,*(row[k] for k in ('tree_hit','mid_hit','deep_hit','gamma_lk','nj','ml_nni')),flush=True)
