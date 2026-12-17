"""Export input hashes from a worker with both simulation panels staged."""
from pathlib import Path
import os

import ledger
import monitor
import panel


def rows(root):
    names = ['ar53','bac120','rvmt5T','rvmt5S','lp5T','lp5S','rvmt77T','rvmt77S','nt']
    for suite in ('matrices','genes'):
        names.extend(v['case'] for v in panel.table(panel.ROOT/'stage4'/(suite+'.tsv'))
                     if v['build']=='stage4')
    def entry(case,role,path):
        return dict(case=case,role=role,file=path.name,bytes=path.stat().st_size,sha256=monitor.sha(path))

    for case in names:
        msa,model=panel.input_file(case,root)
        yield entry(case,'alignment',msa)
        if case in ('ar53','bac120'):
            yield entry(case,'GTDB',msa.parent/(case+'.tree'))
            yield entry(case,'taxonomy',msa.parent/(case+'_taxonomy.tsv'))
        if case.endswith('T') and case.startswith(('rvmt','lp')):
            yield entry(case[:-1],'truth',msa.parent/'true_tree.nwk')
            if case.startswith('lp'):
                for name in ('backbone_splits.tsv','leaf_meta.tsv'):
                    yield entry(case[:-1],'annotations',msa.parent/name)
            else:
                yield entry(case[:-1],'annotations',msa.parent.parent/'rdrp.taxALL.220102.mod.tab')


if __name__=='__main__':
    root=Path(os.environ['x'])
    ledger.table(rows(root),root/'inputs.tsv')
