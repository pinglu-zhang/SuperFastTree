"""Check complete saved worker exports against the Stage 5 panel and regenerate tables."""
import csv
import hashlib
from itertools import product
from io import StringIO
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'stage5'
PAIRS = 'rvmt77T rvmt77S ar53 HugA11 KatzA10 XiD4 rvmt5T rvmt5S lp5T lp5S'.split()
GRID = set(product(('WhelA7__Gene_0975.aln', 'nt', 'WhelA7', 'rvmt5T'),
                   ('NONE', 'AVX2', 'AVX512', 'CUDA', 'AUTO'), (1, 4, 16, 32)))
PHASES = 'top_hits nj me_nni me_spr ml_len ml_nni site_lk support gamma'.split()
GTDB = 'alignment_leaves taxonomy_leaves ref_leaves test_leaves common test_splits ref_splits shared_splits nrf p c o f g'.split()
VIRAL = 'tree_acc shallow mid deep phy_f1 tree_hit shallow_hit mid_hit deep_hit backbone boundary'.split()


def table(name):
    with (PREV / (name+'.tsv')).open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def key(row):
    return row['case'], row['backend'], int(row['threads'])


def group(rows, suite):
    result = {}
    for row in rows:
        if row['suite'] == suite:
            k = key(row)
            assert k not in result, (suite, k)
            result[k] = row
    return result


def cli():
    def options(rev):
        code = subprocess.check_output(['git', 'show', rev+':main.cpp'], cwd=ROOT, text=True)
        return re.findall(r'app\.add_(?:option|flag(?:_function)?)\(\s*"([^"]+)"', code)
    baseline = options('52c5e46')
    assert len(baseline) == 68 and baseline == options('HEAD')
    subprocess.run(['git', 'diff', '--exit-code', '52c5e46', 'HEAD', '--',
                    'main.cpp', 'src/Options.h'], cwd=ROOT.parents[1], check=True)


def verify_metrics(r, previous):
    m = r['metrics']
    case = r['case']
    ref = previous[case, r['backend']]
    assert r['sha256'] == ref['sha256']
    if case in ('ar53', 'bac120') or case.startswith(('lp5', 'rvmt')):
        for k in GTDB if case in ('ar53', 'bac120') else VIRAL:
            if ref[k] == 'NA':
                assert m[k] is None
            elif isinstance(m[k], str) and '/' in m[k]:
                assert ref[k] == m[k], (case, k)
            else:
                assert float(ref[k]) == float(m[k]), (case, k, ref[k], m[k])
    else:
        for name, field in (('Published', 'published'), ('IQ-TREE', 'IQ'), ('RAxML', 'RAxML')):
            value = ref['nrf_'+field]
            if value == 'NA':
                assert name not in m
            else:
                assert float(value) == m[name], (case, name)
                assert ref['reference_'+field+'_sha256'] == m[name+'_sha']


def compare(rows):
    samples = {r['case']: r['sha256'] for r in table('inputs') if r['role'] == 'alignment'}
    refs = {(r['case'], r['backend']): r for t in ('viral', 'gtdb', 'matrices', 'genes')
            for r in table(t) if r.get('build', 'stage5') == 'stage5'}
    prev = {key(r): r for r in table('runs')}
    old_grid = {key(r): r for r in table('grid')}
    assert len(prev) == 120 and set(old_grid) == GRID
    with (ROOT/'truth.tsv').open() as stream:
        truth = list(csv.DictReader(stream, delimiter='\t'))
    assert [t for t in truth if t['case'] not in ('lp161', 'lp510')] == [
        t for t in table('inputs') if t['role'] != 'alignment']
    samples.update({r['case']: r['sha256'] for r in truth if r['role'] == 'alignment'})
    binaries = {}
    for r in rows:
        k = key(r)
        executable = r['host'], r['revision']
        assert binaries.setdefault(executable, r['binary']) == r['binary'], executable
        assert r['suite'] in ('grid', 'main', 'control', 'luca', 'trial', 'wide5', 'wide6', 'recheck', 'pairs')
        assert r['selected'] == ('CUDA' if r['backend'] == 'AUTO' else r['backend']), k
        assert r['seconds'] > 0 and 0 < r['rss_mib'] < 179*1024
        assert 0 <= r['vram_mib'] <= 97887 and 0 < r['patterns'] <= r['sites']
        assert all(re.fullmatch('[0-9a-f]{64}', r[q]) for q in ('sha256', 'binary', 'input_sha256', 'g4_trace_sha256'))
        assert r['input_sha256'] == samples[r['case']], k
        if r['suite'] == 'luca' or r['case'] in ('lp161', 'lp510'):
            continue
        if r['suite'] in ('wide5', 'wide6'):
            previous = prev[r['case'], 'CUDA', r['threads']]
        else:
            previous = (old_grid if r['suite'] in ('grid', 'recheck') else prev)[k]
        assert r['sha256'] == previous['sha256'], (k, r['sha256'])
        for name in ('native_g4', 'gamma20', 'patterns', 'sites', 'alpha', 'sweeps', 'max_visits'):
            assert float(previous[name]) == r[name], (k, name, previous[name], r[name])
        if r['suite'] not in ('grid', 'recheck'):
            verify_metrics(dict(r, backend='CUDA') if r['suite'].startswith('wide') else r, refs)
            assert set(PHASES) == set(r['phases']), k
    return prev


def complete(rows):
    prev = compare(rows)
    main, grid, luca, controls = [group(rows, s) for s in ('main', 'grid', 'luca', 'control')]
    assert set(main) == set(prev), set(main) ^ set(prev)
    assert set(grid) == GRID, set(grid) ^ GRID
    assert set(k[0] for k in main if k[1] == 'AVX512') == set(PAIRS)
    for name in PAIRS:
        a, b = [main[name, ext, 16] for ext in ('AVX512', 'CUDA')]
        for field in ('metrics', 'sha256', 'g4_trace_sha256'):
            assert a[field] == b[field], (name, field)
    for name, _, _ in GRID:
        for field in ('sha256', 'g4_trace_sha256'):
            assert len({r[field] for k, r in grid.items() if k[0] == name}) == 1
    for (case, backend, threads), r in (*main.items(), *grid.items(), *luca.items()):
        assert r['revision'] == ('111f4d5' if case == 'lp510' else 'f6d7862')
    recheck = group(rows, 'recheck')
    assert set(recheck) == GRID, set(recheck) ^ GRID
    for k, r in recheck.items():
        assert r['revision'] == '111f4d5' and r['sha256'] == grid[k]['sha256']
        assert r['g4_trace_sha256'] == grid[k]['g4_trace_sha256']
    print('All 80 grid cells also reproduced after the QP memory change.')
    pairs = group(rows, 'pairs')
    assert set(pairs) == set(product(PAIRS, ('AVX512', 'CUDA'), (16,)))
    for k, r in pairs.items():
        assert r['revision'] == '111f4d5'
        for field in ('sha256', 'g4_trace_sha256', 'metrics', 'input_sha256'):
            assert r[field] == main[k][field], (k, field)
    print(f'All {len(PAIRS)} CPU and CUDA pairs reproduced on the final build.')
    wide5, wide6 = group(rows, 'wide5'), group(rows, 'wide6')
    assert set(wide5) == set(wide6) == {('BoroA6', 'AVX2', 16), ('BoroA6', 'AVX512', 16)}
    for k, old in wide5.items():
        assert old['binary'] in {r['binary'] for r in prev.values()}
        assert old['revision'] == '52c5e46' and wide6[k]['revision'] == '111f4d5'
        assert old['host'] == wide6[k]['host']
        assert old['g4_trace_sha256'] == wide6[k]['g4_trace_sha256']
    expected_trials = {('4282ef4', name) for name in ('bac120', 'ChenA4', 'ShenA9', 'rvmt5T', 'lp161')}
    expected_trials.add(('e145b2f', 'rvmt5T'))
    trials = [(r['revision'], r['case']) for r in rows if r['suite'] == 'trial']
    assert set(trials) == expected_trials and len(trials) == len(expected_trials)
    for ref in rows:
        if ref['suite'] != 'trial':
            continue
        current = (luca if key(ref) in luca else main)[key(ref)]
        for field in ('sha256', 'input_sha256', 'native_g4', 'gamma20', 'alpha', 'sweeps', 'max_visits', 'metrics', 'g4_trace_sha256'):
            assert current[field] == ref[field], (key(ref), field)
    for k, ref in controls.items():
        current = (luca if k in luca else main)[k]
        for field in ('sha256', 'input_sha256', 'native_g4', 'gamma20', 'alpha', 'sweeps', 'max_visits', 'metrics', 'g4_trace_sha256'):
            assert current[field] == ref[field], (k, field)
        assert ref['revision'] == '52c5e46' and ref['binary'] in {r['binary'] for r in prev.values()}
    assert set(luca) == {('lp161', 'CUDA', 16), ('lp510', 'CUDA', 16)}
    assert set(controls) == set(luca) | {('rvmt5T', 'AVX512', 16)}
    for (case, ext, threads), r in luca.items():
        assert ext == 'CUDA' and threads == 16
        assert r['taxa'] == {'lp161': 161093, 'lp510': 510871}[case]
        for metric in ('tree', 'deep', 'backbone', 'boundary'):
            a, b = map(int, r['metrics'][metric+'_hit'].split('/'))
            field = 'tree_acc' if metric == 'tree' else metric
            assert abs(100*a/b - r['metrics'][field]) < 1e-9
    published = [r['metrics']['Published'] for (name, ext, _), r in main.items()
                 if ext == 'CUDA' and name != 'XiD4' and 'Published' in r['metrics']]
    genes = [r['metrics']['IQ-TREE'] for (name, _, _), r in main.items() if '__' in name]
    assert len(published) == 10 and len(genes) == 90
    print(f'{len(main)} main cells and {len(grid)} grid cells match Stage 5. {len(PAIRS)} exact backend pairs.')
    print('Published AA mean', mean(published), 'gene IQ-TREE mean', mean(genes))
    return main, grid, luca, controls, prev


def tables(rows):
    main, grid, luca, controls, prev = complete(rows)
    grid5 = {key(r): r for r in table('grid')}
    out = {'records.jsonl': ''.join(json.dumps(r, separators=(',', ':'))+'\n' for r in rows)}

    def save(name, columns, items):
        stream = StringIO()
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        for item in items:
            writer.writerow('NA' if v is None or v == '' else v for v in item)
        out[name+'.tsv'] = stream.getvalue()

    runs = {**main, **luca}
    for name, data, base in (('runs', runs, {**controls, **prev}),
                             ('pairs_after_qp', group(rows, 'pairs'), prev), ('grid', grid, grid5),
                             ('grid_after_qp', group(rows, 'recheck'), grid5)):
        results = []
        for k, r in sorted(data.items()):
            ref = base.get(k)
            t = float(ref['seconds']) if ref else None
            results.append([*k, r['selected'], r['host'], r['revision'], r['taxa'], r['sites'], r['patterns'],
                            t, r['seconds'], round(t/r['seconds'], 4) if t else None,
                            r['rss_mib'], r['vram_mib'], r['native_g4'], r['gamma20'], r['sha256']])
        save(name, 'case backend threads selected host revision taxa sites patterns stage5_s stage6_s speedup rss_mib vram_mib native_g4 gamma20 sha256'.split(), results)
    fields = 'case backend threads host suite revision seconds rss_mib vram_mib sha256'.split()
    save('controls', fields,
         ([r[k] for k in fields] for r in rows if r['suite'] in ('control', 'trial')))
    save('wide_cpu', [*fields, *PHASES],
         ([*(r[k] for k in fields), *(r['phases'][p] for p in PHASES)]
          for r in rows if r['suite'].startswith('wide')))
    save('phases', ['case', 'backend', *PHASES],
         ([*k[:2], *(r['phases'][p] for p in PHASES)] for k, r in sorted(runs.items())))
    for name, fields, required in (('gtdb', GTDB, 'nrf'),
                                   ('viral', VIRAL+['backbone_hit', 'boundary_hit'], 'tree_acc'),
                                   ('zhou', ['Published', 'IQ-TREE', 'RAxML'], 'IQ-TREE')):
        save(name, ['case', 'backend', *fields],
             ([*k[:2], *(r['metrics'].get(p) for p in fields)]
              for k, r in sorted(runs.items()) if required in r['metrics']))
    return out


def check_validation(rows):
    def read(stem):
        with (ROOT/(stem+'.tsv')).open() as f:
            return list(csv.DictReader(f, delimiter='\t'))

    tests = read('tests')
    assert read('tests_after_qp') == tests
    passed = {(r['suite'], r['target']): r for r in tests}
    assert len(passed) == len(tests) == 34
    common = {'profile_reductions', 'deterministic_math', 'gamma_tree'}
    cuda = {'cuda_gamma', 'cuda_likelihood', 'cuda_minimum', 'cuda_joining'}
    for name, targets in (
        ('release', common | cuda | {'determinism', 'cuda_parity', 'cuda_quartets'}),
        ('avx2', common), ('sanitized', common),
        ('memcheck', cuda | {'nt', 'aa'}), ('synccheck', cuda | {'nt', 'aa'}),
        ('avx2-cli', {'nt', 'aa', 'gene'}), ('san-cli', {'nt', 'aa', 'gene'}),
    ):
        for test in targets:
            result = passed[name, test]
            assert result['result'] == ('0 errors' if name in ('memcheck', 'synccheck') else 'pass')
    gold = {r['case']: r['sha256'] for r in table('grid')}
    for label in ('san-cli', 'avx2-cli'):
        assert passed[label, 'nt']['sha256'] == gold['nt']
        assert passed[label, 'gene']['sha256'] == gold['WhelA7__Gene_0975.aln']
    for case in ('nt', 'aa'):
        assert passed['memcheck', case]['sha256'] == passed['synccheck', case]['sha256']
    for label in ('san-cli', 'avx2-cli'):
        assert passed[label, 'aa']['sha256'] == passed['memcheck', 'aa']['sha256']
    kernels = read('kernels')
    assert {(r['revision'], r['kernel']) for r in kernels} == {
        ('52c5e46', 'propagate'), ('52c5e46', 'differentiate'),
        ('f6d7862', 'propagate'), ('f6d7862', 'differentiate'), ('f6d7862', 'expandMatrices')}
    events = read('landmarks')
    original = [r['event'] for r in table('bac_timing')
                if r['build'] == 'stage5' and r['event'].startswith('G4 ')]
    actual = [r['event'] for r in events if r['event'].startswith('G4 ')]
    assert actual == original
    assert [r['event'] for r in read('trial_landmarks') if r['event'].startswith('G4 ')] == original
    for case, suite, markers, usage in (('bac120', 'main', 'landmarks', 'activity'),
                                        ('lp510', 'luca', 'events510', 'activity510')):
        record = group(rows, suite)[case, 'CUDA', 16]
        trace = [r['event'] for r in read(markers) if r['event'].startswith('G4 ')]
        digest = hashlib.sha256(''.join(line+'\n' for line in trace).encode()).hexdigest()
        assert digest == record['g4_trace_sha256']
        samples = read(usage)
        assert {r['phase'] for r in samples} == {'NJ', 'ME', 'CAT', 'G4', 'scaling'}
        assert all(0 <= int(r['gpu_pct']) <= 100 for r in samples)
        seconds = [float(r['seconds']) for r in samples]
        assert seconds == sorted(set(seconds)) and seconds[-1] <= record['seconds']
    stopped, = read('memory_stop')
    assert stopped['case'] == 'lp510' and int(stopped['status']) < 0
    assert float(stopped['rss_mib']) >= 1024*int(stopped['guard_gib'])
    assert stopped['last_event'] in {r['event'] for r in read('events510')}
    print('34 test records per build and both large CUDA event traces verified.')


if __name__ == '__main__':
    cli()
    source = [Path(p) for p in sys.argv[1:]] or [ROOT/'records.jsonl']
    rows = sorted((json.loads(line) for path in source for line in path.read_text().splitlines()),
                  key=lambda r: (r['suite'], *key(r)))
    check_validation(rows)
    for name, value in tables(rows).items():
        path = ROOT/name
        if len(sys.argv) == 1:
            assert path.read_text() == value, name
        else:
            path.write_text(value)
    print('68 CLI registrations unchanged. Tables verified.')
