"""Record raw evidence on GPFS and validate files before deleting private RAM-disk trees."""
import json,sys,tarfile
from queue_panel import work,build,tmp,trees,here,cases,small,large,sha,phases,reference,verify

dirs=['base','trace','formal','cross','single','multi','grid','medium','regression','references','checkpoint','trial']
host=sys.argv[1]
if host in trees:
    root=trees[host]
    count=0
    for folder in dirs:
        for path in sorted((work/folder).glob('*-'+host+'-*.score')):
            raw=json.loads(path.with_suffix('.score').read_text())
            row=json.loads((path.parent/'logs'/(path.stem+'.json')).read_text())
            tree=root/path.parent.name/(path.stem+'.nwk')
            if folder=='base': tree=root/(path.stem+'.nwk')
            exe=(tmp if host=='gpu3' else work)/'final/superFastTree'
            if row['rev']=='stage4': exe=tmp/'stage4'
            case=row['case']
            src=(small if cases.index(case)<2 else large)/case/('true_msa_f90.afa' if row['msa']=='T' else 'sm_none0_gap90.afa')
            assert row['binary_sha256']==sha(exe) and row['input_sha256']==sha(src),path
            assert row['sha256']==sha(tree),path
            assert all(x in row for x in phases)
            assert all(raw.get(x,v)==v for x,v in row.items())
            assert 'tree_hit' in raw
            count+=1
    print(host,count,'verified executable, input and Newick SHA-256 records')
    if host=='gpu1':
        for mode in ('cpu','san','final'):
            report=(work/('test-'+mode+'.txt')).read_text()
            assert '100% tests passed' in report and 'Skipped' not in report
        assert (work/'test-final.txt').read_text().count('ERROR SUMMARY: 0 errors')==2
        sanitized=sha(root/'sanitized.nwk')
        assert sanitized==json.loads(reference(cases[0],'S')[0].read_text())['sha256']
        print('Sanitized 5K S matches release',sanitized)
    sys.exit()
assert host=='archive'
paths=[]
def evidence_folders():
    for base in (work,work/'prebalance'):
        for d in dirs:
            yield base/d
for folder in evidence_folders():
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix in {'.json','.log','.load','.start','.report','.score','.samples'}:
            paths.append(path)
for mask in ('*.log','*.load','*.report','*.samples','*.tsv','*.txt'):
    for base in (work,work/'prebalance'):
        paths.extend(sorted(base.glob(mask)))
with tarfile.open(here/'logs.tar.gz','w:gz') as f:
    for path in paths: f.add(path,path.relative_to(work))
with (here/'tests.txt').open('w') as f:
    for name in ('test3.log','test-final.txt','test-cpu.txt','test-san.txt','verify1.txt','verify3.txt','coverage.txt','checkpoint-verify.txt'):
        print(name,file=f)
        print('\n'.join(x.rstrip() for x in (work/name).read_text().splitlines()).rstrip(),file=f)
    print('Archived files',len(paths),file=f)
print(len(paths),'files archived')
