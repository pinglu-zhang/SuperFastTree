"""Emit observed bac120 phase boundaries. The clock is seconds since child launch."""
from pathlib import Path
import csv
import os
import re
import sys

root=Path(os.environ['x'])
versions={'s3':'extended','rotation':'one rotation','s9':'stage5'}


def extract(version):
    trace=root/('bac_time_'+version+'.out')
    path=root/(version+'-runs')/'bac120/CUDA/16'
    log=(path/'stderr').read_text()
    def event(seconds,text):
        assert text in log
        return versions[version],seconds,text

    for line in log.splitlines():
        if line.startswith('Initial topology in '):
            yield event(line.split()[3],line)
        if line.startswith('Total branch-length '):
            yield event(line.split()[-2],line)
        if line.startswith('Optimize all lengths:'):
            yield event(line.split()[-1],line)
    for row in trace.read_text().splitlines():
        stamp,event_name=row.split('\t',1)
        if re.match(r'(G4 |Gamma\(20\)|Total time:)',event_name):
            yield event(stamp,event_name)


if __name__=='__main__':
    writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    writer.writerow(['build','wall_s','event'])
    writer.writerows(extract(sys.argv[1]))
