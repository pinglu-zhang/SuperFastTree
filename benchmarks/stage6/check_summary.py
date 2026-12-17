"""Summarize run logs after checks.sh and profile.sh on the validation worker."""
import csv
import hashlib
from pathlib import Path
import re
import sys

from verify import table

WORK = Path(sys.argv[1])
CHECKS = WORK/'checks'
PROFILE = WORK/'profile'
GOLD = {r['case']: r['sha256'] for r in table('grid')}
GENE = 'WhelA7__Gene_0975.aln'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checks():
    yield ['suite', 'target', 'result', 'sha256']
    for name, count in (('release', 10), ('sanitized', 3), ('avx2', 3)):
        report = (CHECKS/(name+'.txt')).read_text()
        assert f'100% tests passed, 0 tests failed out of {count}' in report
        rows = re.findall(r'Test\s+#\d+:\s+(\w+)\s+\.+\s+Passed', report)
        assert len(rows) == count
        for row in rows:
            yield [name, row, 'pass', 'NA']
    for name in ('memcheck', 'synccheck'):
        for test in ('cuda_gamma', 'cuda_likelihood', 'cuda_minimum', 'cuda_joining', 'nt', 'aa'):
            log = (CHECKS/f'{name}-{test}.log').read_text()
            assert 'SUMMARY: 0 errors' in log and 'ERROR SUMMARY: 1' not in log
            sha = 'NA'
            if test in ('nt', 'aa'):
                assert 'TreeCompleted' in log
                sha = digest(CHECKS/f'{name}-{test}.nwk')
                assert sha == digest(CHECKS/f'memcheck-{test}.nwk')
            yield [name, test, '0 errors', sha]
    for name in ('san', 'avx2'):
        for test, ref in (('nt', GOLD['nt']), ('gene', GOLD[GENE]),
                          ('aa', digest(CHECKS/'memcheck-aa.nwk'))):
            log = (CHECKS/f'{name}-{test}.log').read_text()
            assert 'TreeCompleted' in log
            assert not re.search('runtime error:|Sanitizer:', log)
            sha = digest(CHECKS/f'{name}-{test}.nwk')
            assert sha == ref
            yield [name+'-cli', test, 'pass', sha]


def probes():
    yield ['revision', 'kernel', 'registers', 'stack_bytes', 'shared_bytes', 'active_warps_pct',
           'duration_ns', 'load_sectors', 'load_requests']
    for label, revision in (('base', '52c5e46'), ('v6', 'f6d7862')):
        resources = (PROFILE/f'{label}.resources').read_text()
        for kernel in ('propagate', 'differentiate', 'expandMatrices'):
            if label == 'base' and kernel == 'expandMatrices':
                continue
            stem = PROFILE/f'{label}-{kernel}'
            assert digest(stem.with_suffix('.nwk')) == GOLD[GENE]
            reg, stack, shared = re.search(kernel+r'ILi20.*\n\s+REG:(\d+) STACK:(\d+) SHARED:(\d+)',
                                           resources).groups()
            with stem.with_suffix('.csv').open() as file:
                header, units, row = [r for r in csv.reader(file) if len(r) > 10]
            values = dict(zip(header, row))
            assert int(float(values['launch__registers_per_thread'])) == int(reg)
            assert units[header.index('gpu__time_duration.sum')] in ('nsecond', 'ns')
            yield [revision, kernel, reg, stack, shared,
                   values['sm__warps_active.avg.pct_of_peak_sustained_active'],
                   values['gpu__time_duration.sum'],
                   values['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'],
                   values['l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum']]


if __name__ == '__main__':
    sections = [('tests', checks)]
    if PROFILE.exists():
        sections.append(('kernels', probes))
    for name, source in sections:
        rows = list(source())
        with (WORK/(name+'.tsv')).open('w') as out:
            csv.writer(out, delimiter='\t', lineterminator='\n').writerows(rows)
        print(name, len(rows)-1)
