"""Combine the three collect.py streams, historical scores, and r232 reference metadata."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import ledger
import monitor

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'stage4'
REF = Path(os.environ['base'])/'gtdb_r232_vft4_ref'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def save(name,rows):
    if rows:
        ledger.table(rows,HERE/(name+'.tsv'))


def measurements(row):
    return {k:row[k] for k in ('seconds','rss_mib','vram_mib','native_g4','gamma20','sha256')}


def combine(stream, corrections=None):
    parts=defaultdict(list)
    for line in stream:
        r=json.loads(line)
        parts[r.pop('kind')].append(r)
    if corrections:
        new=[json.loads(line) for line in corrections]
        cases={r['case'] for r in new}
        previous=[r for r in parts['run'] if r['case'] in cases]
        evidence=[]
        for fit,series in [('twice',previous),('once',new)]:
            for r in series:
                evidence.append(dict(fits=fit,case=r['case'],backend=r['backend'],**measurements(r),
                                     IQ=r['IQ-TREE'],RAxML=r['RAxML'],published=r['Published'],binary=r['binary']))
        save('gtr',evidence)
        parts['run']=[r for r in parts['run'] if r['case'] not in cases]+new
    hist={(r['dataset'],r['build']):r for r in parts['historical']}
    fixed={(r['case'],r['source']):r for r in parts['refit']}
    for name,kind in [('fixed','refit'),('bac_memory','memory'),('bac_runs','bac')]:
        save(name,parts[kind])
    fields=('case','backend','threads','seconds','rss_mib','vram_mib','native_g4','gamma20',
            'patterns','sites','alpha','sha256','binary','host','tips','walks','sweeps',
            'max_visits','extension_pool')
    cases=defaultdict(list)
    for kind in ('run','grid'):
        rows=sorted(parts[kind], key=lambda r:(r['case'],r['backend'],r['threads']))
        assert len({(r['case'],r['backend'],r['threads']) for r in rows})==len(rows)
        save(kind+'s' if kind=='run' else kind,[{k:r[k] for k in fields} for r in rows])
        if kind=='run':
            for r in rows:
                cases[r['case']].append(r)
            phases=('case','backend','top_hits','nj','me_nni','me_spr','ml_len','ml_nni','site_lk','support','gamma')
            save('phases',[{k:r[k] for k in phases} for r in rows])
    old=[r for r in read(OLD/'runs.tsv') if r['build']=='stage4' and r['threads']=='16'
         and r['backend'] in ('CUDA','AVX512')]
    gtdb=[]
    for r in read(REF/'results.tsv'):
        case=r['dataset']
        if (case,'vft') not in hist:
            continue
        def tree(build,backend,meta,metric,refit='NA'):
            counts={k:metric[k] for k in ('alignment_leaves','taxonomy_leaves','ref_leaves','test_leaves','common',
                    'test_splits','ref_splits','shared_splits','nrf','p','c','o','f','g')}
            return dict(case=case,build=build,backend=backend,**meta,refit_g4=refit,**counts)
        path=REF/'trees'/(case+'.nwk')
        meta=dict(seconds=r['wall_seconds'],rss_mib=r['peak_rss_mib'],vram_mib=0,native_g4='NA',
                  gamma20=r['gamma20_loglk'],sha256=monitor.sha(path))
        if (case,'VFT-4.0.5') in fixed:
            assert fixed[case,'VFT-4.0.5']['source_sha256']==meta['sha256']
        gtdb.append(tree('VFT-4.0.5','AUTO-CPU',meta,hist[case,'vft'],
                         fixed.get((case,'VFT-4.0.5'),{}).get('g4','NA')))
        if (case,'stage4') in hist:
            for prev in old:
                if prev['case']==case:
                    gtdb.append(tree('e625f07',prev['backend'],measurements(prev),hist[case,'stage4']))
        for item in cases[case]:
            control=fixed.get((case,'stage5'))
            if control:
                assert control['source_sha256']==item['sha256']
            gtdb.append(tree('stage5',item['backend'],measurements(item),item,
                             control['g4'] if control else 'NA'))
    save('gtdb',gtdb)
    viral=[]
    for v in read(OLD/'viral.tsv'):
        case=v['case']
        if v['build'] not in ('VFT','stage4'):
            continue
        def metric(build,backend,meta,item):
            scores={k:item[k] for k in ('tree_acc','shallow','mid','deep','phy_f1')}
            return dict(case=case,build=build,backend=backend,**meta,**scores,
                        **{k:item.get(k,'NA') for k in ('tree_hit','shallow_hit','mid_hit','deep_hit',
                                                        'backbone','boundary')})
        if v['build']=='VFT':
            meta=dict(seconds=v['cpu_s'],rss_mib='NA',vram_mib=0,native_g4='NA',gamma20='NA',sha256=v['sha256'])
            viral.append(metric('VFT-4.0.5','CPU',meta,v))
            continue
        for prev in old:
            if prev['case']==case:
                assert prev['sha256']==v['sha256']
                viral.append(metric('e625f07',prev['backend'],measurements(prev),v))
        for item in cases[case]:
            viral.append(metric('stage5',item['backend'],measurements(item),item))
    save('viral',viral)
    for suite in ('genes','matrices'):
        rows=[]
        for v in read(OLD/(suite+'.tsv')):
            if v['build']!='stage4':
                continue
            for r in cases[v['case']]:
                row=dict(case=v['case'],group=v['group'],backend=r['backend'],taxa=v['taxa'],sites=r['sites'],
                         **measurements(r))
                for k,tag in [('IQ','IQ-TREE'),('RAxML','RAxML'),('published','Published')]:
                    row['stage4_'+k]=v['nRF_'+k]
                    row['nrf_'+k]=r.get(tag,'NA')
                    row['reference_'+k+'_sha256']=r.get(tag+'_sha','NA')
                rows.append(row)
        save(suite,rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open() as fixes:
            combine(sys.stdin,fixes)
    else:
        combine(sys.stdin)
