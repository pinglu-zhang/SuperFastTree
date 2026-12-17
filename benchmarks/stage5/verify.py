"""Check recorded evidence using Python 3, without rebuilding or running inference."""
from collections import defaultdict
import csv
from itertools import product
import hashlib
import math
from pathlib import Path
import re
from statistics import mean
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FAILED=[]

def table(name):
    with (HERE/(name+'.tsv')).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def check(ok,what):
    print(('PASS' if ok else 'FAIL')+'  '+what)
    if not ok:
        FAILED.append(what)

def ident(r):
    return r['sha256'],float(r['native_g4']),float(r['gamma20'])

def bycase(records):
    result=defaultdict(list)
    for r in records:
        result[r['case']].append(r)
    return result

def cli():
    lines=(HERE/'source.sha256').read_text().splitlines()
    check(all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
              for expected,name in (line.split('  ',1) for line in lines)),
          'working files match the source manifest')
    tests=table('tests')
    smokes=[t['sha256'] for t in tests if t['case']=='nt GTR CLI']
    check(len(smokes)==2 and len(set(smokes))==1 and len(smokes[0])==64,
          'identical memcheck and synccheck CLI output')
    check(len(tests)==24 and all(t['result'] in ('pass','0 errors') for t in tests),
          'release and sanitizer records')
    rotations=[t['sha256'] for t in tests if t['case']=='AA rotations']
    check(len(rotations)==3 and len(set(rotations))==1 and len(rotations[0])==64,
          'identical ASan+UBSan, memcheck and synccheck output on rotating walks')
    smoke_grid='grid'
    for t in tests:
        if t['suite']=='ASan+UBSan CLI':
            check(t['sha256']==bycase(table(smoke_grid))[t['case']][0]['sha256'],
                  'sanitized CLI hash '+t['case'])
    pattern=r'app\.add_(?:option|flag(?:_function)?)\(\s*"([^"]+)"'
    old=subprocess.check_output(['git','show','5a59c85:main.cpp'],text=True,cwd=ROOT)
    before=re.findall(pattern,old)
    after=re.findall(pattern,(ROOT/'main.cpp').read_text())
    check(before==after and len(after)==68,'68 option declarations in original order')
    impl=(ROOT/'src/VeryFastTreeImpl.tcc').read_text()
    nj=(ROOT/'src/NeighbourJoining.tcc').read_text()
    check('GammaTree::fits' not in nj and 'fullWalkLimit' not in impl and
          'nj.totalLen() <= aln.nPos' not in impl and impl.count('sprRemaining =')==1,
          'no alignment/arena exclusion or SPR reduction at handoff')

def grid(name,expected=None):
    cells=bycase(table(name))
    required=set(product(('NONE','AVX2','AVX512','CUDA','AUTO'),('1','4','16','32')))
    for case in ('WhelA7__Gene_0975.aln','nt','WhelA7','rvmt5T'):
        batch=cells[case]
        check(len(batch)==20 and {(r['backend'],r['threads']) for r in batch}==required and
              len(set(map(ident,batch)))==1 and (not expected or ident(batch[0])==ident(expected[case][0])),
              f'{name} {case}  {len(batch)}/20 cells, distinct outputs {len(set(map(ident,batch)))}')
    return cells

def panels():
    records=table('runs')
    check(len(records)==120 and len({(r['case'],r['backend']) for r in records})==120,
          f'primary panel {len(records)}/120 cells')
    check(all(len(r['sha256'])==64 and all(math.isfinite(float(r[k])) for k in ('gamma20','native_g4'))
              for r in records),'finite G4 and Gamma(20), complete SHA-256 values')
    check(all(r['walks']=='exhaustive' or int(r['max_visits']) < int(r['extension_pool'])
              for r in records+table('grid')+table('extended/runs')),
          'sampled walks fit below even the extension pool alone')
    index=bycase(records)
    viral=('rvmt5T','rvmt5S','lp5T','lp5S','rvmt77T','rvmt77S')
    for case in (*viral,'ar53','HugA11','KatzA10','XiD4'):
        batch=index[case]
        check(len(batch)==2 and {r['backend'] for r in batch}=={'AVX512','CUDA'} and
              len(set(map(ident,batch)))==1,'16-thread AVX512 and CUDA agree on '+case)

    scores=bycase(table('viral'))
    check(set(scores)==set(viral),'all six viral cases')
    for case,batch in scores.items():
        now=[float(r['tree_acc']) for r in batch if r['build']=='stage5']
        prev=max(float(r['tree_acc']) for r in batch if r['build']!='stage5')
        check(bool(now) and min(now)>prev,f'{case} TreeAcc above {prev:.6f}%')
        for field in ('shallow','mid','deep','phy_f1'):
            earlier=[float(r[field]) for r in batch if r['build']!='stage5' and r[field]!='NA']
            if earlier:
                check(all(r[field]!='NA' and float(r[field])>=max(earlier)
                          for r in batch if r['build']=='stage5'),
                      f'{case} {field} at least both archived controls')
    g=bycase(table('gtdb'))
    for case in ('ar53','bac120'):
        rows=g[case]
        check(all(len({r[k] for k in ('common','alignment_leaves','taxonomy_leaves','ref_leaves','test_leaves')})==1 for r in rows),
              'identical alignment, taxonomy, test and reference leaves for '+case)
        ref=next(r for r in rows if r['build']=='VFT-4.0.5')
        previous=next((r for r in rows if r['build']=='e625f07'),ref)
        current=next((r for r in rows if r['build']=='stage5' and r['backend']=='CUDA'),None)
        if not current:
            check(False,case+' CUDA completion')
            continue
        check(float(current['nrf'])<float(ref['nrf']) and int(current['shared_splits'])>int(ref['shared_splits']),
              case+' RF and shared splits improve over VFT')
        check(float(current['native_g4'])>float(ref['refit_g4']),case+' G4 above fixed VFT score')
        if current['refit_g4']!='NA':
            check(float(current['refit_g4'])>float(ref['refit_g4']),
                  case+' fixed topology comparison favors Stage 5')
        def mono(r,k):
            a,b=r[k].split('/')
            return int(a)/int(b)
        check(all(mono(current,k)>=mono(previous,k) for k in 'pcofg'),
              case+' no monophyly losses relative to '+previous['build'])
        if case=='ar53':
            check(float(current['nrf'])<=.1258 and float(current['native_g4'])>=-12402122,
                  'ar53 nRF and G4 targets')
        else:
            check(float(current['seconds'])<float(ref['seconds']),'bac120 faster than VFT')
            check(float(current['seconds'])<5400,'bac120 under 90 minutes')
            check(float(current['rss_mib'])<180*1024,'bac120 RSS below 180 GiB')
    z=[r for r in table('matrices') if r['backend']=='CUDA']
    check(len(z)==12 and len({r['case'] for r in z})==12,'11 AA supermatrices and XiD4')
    for column in ('IQ','RAxML','published'):
        zero=[r for r in z if r['stage4_'+column]!='NA' and float(r['stage4_'+column])==0.]
        check(all(float(r['nrf_'+column])==0. for r in zero),column+' zero distances retained')
    published=[float(r['nrf_published']) for r in z if r['group']!='DNA' and r['nrf_published']!='NA']
    check(len(published)==10 and mean(published)<=.0655,
          f'mean published AA nRF {mean(published or [math.nan]):.9f} on {len(published)}/10')
    genes=table('genes')
    scores=[float(r['nrf_IQ']) for r in genes]
    check(len(genes)==len(set(r['case'] for r in genes))==90 and mean(scores)<=.2415,
          f'mean gene IQ nRF {mean(scores or [math.nan]):.9f} on {len(genes)}/90')
    refit=table('fixed')
    for r in refit:
        check(all(math.isfinite(float(r[k])) for k in ('g4','gamma20')),
              r['case']+' '+r['source']+' finite fixed scores')
        src=next(t for t in g[r['case']] if t['build']==r['source'])
        check(r['unchanged_splits']==src['test_splits'] and r['source_sha256']==src['sha256'],
              r['case']+' fixed '+r['source']+' comparison retains every split')
    check({(r['case'],r['source']) for r in refit}==set(product(('ar53','bac120'),('VFT-4.0.5','stage5'))),
          'all four fixed-topology controls')

if __name__=='__main__':
    cli()
    cells=grid('grid')
    original=grid('extended/grid')
    grid('extended/grid_capacity',original)
    previous=grid('extended/grid_final')
    for case in ('WhelA7__Gene_0975.aln','WhelA7','rvmt5T'):
        check(ident(previous[case][0])==ident(original[case][0]),case+' unchanged by GTR correction')
    for case in ('WhelA7__Gene_0975.aln','WhelA7','nt'):
        check(ident(cells[case][0])==ident(previous[case][0]),case+' unchanged by rotating schedule')
    panels()
    old={(r['case'],r['backend']):ident(r) for r in table('extended/runs')}
    for series,total in [('repeats',108),('final_runs',119)]:
        echoes=table('extended/'+series)
        unique={(r['case'],r['backend']) for r in echoes}
        identical=sum(old.get((r['case'],r['backend']))==ident(r) for r in echoes)
        check(len(echoes)==len(unique)==identical==total,
              f'previous schedule {series} panel replay {identical}/{total}')
    final=table('runs')
    full=[r for r in final if r['walks']=='exhaustive']
    changed=[r for r in final if r['walks']=='sampled']
    check(len(full)==101 and all(ident(r)==old.get((r['case'],r['backend'])) for r in full),
          f'all {len(full)}/101 exhaustive cases retain the previous trees and likelihoods')
    check(len(changed)==19 and all(int(r['sweeps'])==6 for r in changed),
          f'joint G4 fit and both cut rotations on {len(changed)}/19 sampled cells')
    for r in table('extended/fixed'):
        rec=next(t for t in table('extended/gtdb') if t['case']==r['case'] and t['build']==r['source'])
        check(r['unchanged_splits']==rec['test_splits'] and r['source_sha256']==rec['sha256'],
              'extended '+r['case']+' fixed '+r['source']+' comparison retains every split')
    for name in ('rotation','second'):
        for case,group in bycase(table(name)).items():
            if name=='second':
                check(ident(group[0])==ident(bycase(final)[case][0]),case+' two-rotation prototype matches release')
            elif len(group)>1:
                check(len(set(map(ident,group)))==1,case+' one-rotation CPU and CUDA agree')
    raise SystemExit(int(bool(FAILED)))
