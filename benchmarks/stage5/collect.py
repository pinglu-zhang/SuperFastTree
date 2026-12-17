"""Export one worker's measurements as JSON Lines. Only completed trees are counted."""
import argparse
import json
import os
from pathlib import Path
import re
import ledger
import monitor
import splits


def summary(root, build):
    for name, kind in (('runs','run'), ('grid-runs','grid')):
        path = root / f'{build}-{name}'
        for row in ledger.rows(path):
            d = path/row['case']/row['backend']/str(row['threads'])
            info = json.loads((d/'run.json').read_text())
            assert info['binary'] == monitor.sha(root/build)
            assert monitor.sha(d/'out.nwk') == row['sha256']
            log = (d/'stderr').read_text()
            unique, sites = re.search(r'G4 patterns (\d+)/(\d+)', log).groups()
            alpha = re.search(r'G4 final LogLk \S+ alpha (\S+)',log)[1]
            yield dict(kind=kind, **row, patterns=unique, sites=sites, alpha=alpha)


def memory(path, name):
    log = (path/'stderr').read_text()
    times = [(float(t),int(b),int(c)) for t,b,c in
             (line.split() for line in (path/'memory.tsv').read_text().splitlines())]
    cuts = [('start',0.0)]
    for phase, expr in [
        ('ME', r'([\d.]+) seconds: ME NNI round 1 of'),
        ('ML', r'Total branch-length \S+ after ([\d.]+) sec'),
        ('CAT_NNI',r'([\d.]+) seconds: ML NNI round 1 of'),
        ('G4',r'Optimize all lengths: [^\n]+ Time ([\d.]+)'),
    ]:
        m = re.search(expr,log)
        if m:
            cuts.append((phase,float(m[1])))
    labels = ['joining','ME','ML lengths and rates','CAT NNI and final length fit','G4 and reporting']
    schedule=path.parents[2].name.removesuffix('-runs')
    clock=path.parents[3]/('bac_time_'+schedule+'.out')
    if name=='stage5' and clock.exists():
        pattern=re.search(r'(?m)^([\d.]+)\tG4 patterns ',clock.read_text())
        if pattern:
            cuts.append(('G4 patterns',float(pattern[1])))
            labels.insert(-1,'CAT release and pattern setup')
    cuts.append(('end',times[-1][0]+.001))
    for i, ((_,start),(_,stop)) in enumerate(zip(cuts,cuts[1:])):
        sample=[t for t in times if start<=t[0]<stop]
        if sample:
            peak = max(sample,key=lambda x:x[1])
            yield dict(kind='memory',build=name,stage=labels[i],start_s=start,end_s=round(stop,2),
                       peak_sample_s=peak[0],rss_mib=round(peak[1]/2**20,2),
                       cgroup_peak_mib=round(max(t[2] for t in sample)/2**20,2))


def refit(path, case, source):
    info = json.loads((path/'run.json').read_text())
    ref = Path(info['command'][info['command'].index('-intree')+1])
    assert not info['status'] and info['sha256']==monitor.sha(path/'out.nwk')
    a = splits.read(path/'out.nwk')
    b = splits.read(ref)
    assert a[1].keys()==b[1].keys()
    counts = splits.compare(a,b,set(a[1]))
    assert counts['test_splits']==counts['ref_splits']==counts['shared_splits']
    return dict(kind='refit',case=case,source=source,source_sha256=monitor.sha(ref),output_sha256=info['sha256'],
                unchanged_splits=counts['shared_splits'],seconds=round(info['seconds'],3),
                rss_mib=round(info['rss_mib'],2),vram_mib=info['vram_mib'],g4=info['g4'],
                gamma20=info['gamma20'],binary=info['binary'])


def emit(root, build):
    for row in summary(root,build):
        print(json.dumps(row, separators=(',',':')))
    for case in ('bac120','ar53'):
        refit_path=root/f'refit_{build}_{case}'
        if build=='s3':
            refit_path=root/f'refit_stage5_{case}'
        for source,path in [('VFT-4.0.5',root/f'vft_{case}_{build}'),('stage5',refit_path)]:
            if (path/'run.json').exists():
                print(json.dumps(refit(path,case,source)))
        for tag in ('vft','stage4'):
            p=root/f'{case}.{tag}.json'
            if p.exists():
                scores=json.loads(p.read_text())
                missing=scores.pop('msa_only'),scores.pop('ref_only')
                assert not any(missing)
                print(json.dumps(dict(kind='historical',build=tag,**scores)))
    for version,path in [('e625f07',root/'bac_old'),('stage5',root/f'{build}-runs/bac120/CUDA/16')]:
        if (path/'run.json').exists():
            for row in memory(path,version):
                print(json.dumps(row))
            info = json.loads((path/'run.json').read_text())
            print(json.dumps(dict(kind='bac',build=version,
                **{k:info[k] for k in ('status','memory_stop','seconds','rss_mib','vram_mib','binary')})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('build')
    args = parser.parse_args()
    emit(args.root,args.build)
