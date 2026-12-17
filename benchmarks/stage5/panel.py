"""Run a reproducible set of Stage 5 benchmark cells on one Linux worker."""
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import monitor
import splits
from viral import dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ['data'])
Z = DATA/'zhou2018_mbe'
GENE_REFS = Path('/dev/shm/sft_zhou_ref_l2')

def table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))

def input_file(name, root):
    if name in ('bac120','ar53'):
        return DATA/f'gtdb_r232/{name}_msa_reps.faa',['-wag']
    if name.startswith(('rvmt','lp5')):
        return dataset(name),['-lg']
    if name == 'nt':
        f = root/'nt.fa'
        rng = random.Random(2018)
        with f.open('w') as fp:
            for i in range(36):
                s = ''.join(rng.choice('AAGCTTGCCGA-T') for _ in range(187))
                print('>t'+str(i), s+s[:27], sep='\n', file=fp)
        return f,['-nt','-gtr']
    if name == 'XiD4':
        return Z/'supermatrices/XiD4/XiD4.aln',['-nt','-gtr']
    rows = table(Z/'manifest_layer1_layer2_aa.tsv')
    return Z/next(r['rel_path'] for r in rows if r['case_id']==name),['-lg']

def score(name, path):
    tree = path/'out.nwk'
    if name in ('bac120','ar53'):
        return splits.gtdb(DATA/'gtdb_r232',name,tree)
    if name.startswith(('rvmt','lp5')):
        cmd = [Path(os.environ['x'])/'score',tree,dataset(name).parent,
               'lucaprot' if name.startswith('lp') else 'rvmt']
        return json.loads(subprocess.check_output(cmd))
    if name=='nt':
        return {}
    if '__' in name:
        refs={'IQ-TREE': GENE_REFS/(name+'.treefile')}
    elif name=='XiD4':
        refs={k:Z/f'concatenation_species_trees/{name}/{name}.{k}.concatenation.tre'
              for k in ('IQ-TREE','RAxML','Published')}
    else:
        entry = next(r for r in table(ROOT/'zhou2018/reference_map.tsv') if r['dataset']==name)
        refs={k:Z/entry[k] for k in ('IQ-TREE','RAxML','Published') if entry[k]!='NA'}
    test = splits.read(tree)
    res = {}
    for k, ref in refs.items():
        ref_tree = splits.read(ref)
        assert test[1].keys()==ref_tree[1].keys(),(name,ref)
        res[k]=splits.compare(test,ref_tree,set(test[1]))['nrf']
        res[k+'_sha']=monitor.sha(ref)
    return res

def run(binary,root,case,ext,threads):
    work = root/case/ext/str(threads)
    work.parent.mkdir(exist_ok=True, parents=True)
    if not (work/'run.json').exists():
        msa, model = input_file(case,work.parent)
        cmd=[binary,'-threads',str(threads),'-threads-level','4','-double-precision','-ext',ext,
             *model,'-gamma',str(msa)]
        print(time.ctime(),work,flush=True)
        subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv'],check=True)
        with work.with_suffix('.ps').open('w') as f:
            subprocess.run(['ps','-ef'], stdout=f, check=True)
        if monitor.main(work,cmd):
            raise RuntimeError(work)
    record=json.loads((work/'run.json').read_text())
    assert monitor.sha(binary)==record['binary']
    assert monitor.sha(work/'out.nwk')==record['sha256'] and record['status']==0
    if 'grid' not in root.name and threads==16 and ext in ('CUDA','AVX512'):
        metrics=score(case,work)
        print(case,ext,metrics,flush=True)
        (work/'score.json').write_text(json.dumps(metrics)+'\n')

if __name__=='__main__':
    binary, root, backend, *cases = sys.argv[1:]
    if cases==['genes']:
        cases=[r['case'] for r in table(ROOT/'stage4/genes.tsv') if r['build']=='stage4']
    for case in cases:
        for ext in backend.split(','):
            for threads in ([1,4,16,32] if 'grid' in Path(root).name else [16]):
                run(binary,Path(root),case,ext,threads)
