"""Export complete worker records, recomputing executable, input and Newick digests."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


REVISIONS = {'base': '52c5e46', 's9': '52c5e46', 'v4': '4282ef4', 'v5': 'e145b2f', 'v6': 'f6d7862', 'v7': '111f4d5'}


def record(folder, suite, host, case, backend, threads):
    info = json.loads((folder/'run.json').read_text())
    log = (folder/'stderr').read_text()
    cmd = info['command']
    assert info['status'] == 0 and not info['memory_stop'] and 'TreeCompleted' in log
    assert info['binary'] == sha(cmd[0])
    assert info['sha256'] == sha(folder/'out.nwk')
    assert cmd[cmd.index('-ext')+1] == backend
    assert int(cmd[cmd.index('-threads')+1]) == threads
    assert all(x in cmd for x in ('-double-precision', '-gamma', '-threads-level'))
    assert cmd[cmd.index('-threads-level')+1] == '4'
    assert ('-wag' if case in ('bac120', 'ar53') else
            '-gtr' if case in ('nt', 'XiD4') else '-lg') in cmd
    assert all(math.isfinite(info[k]) for k in ('g4', 'gamma20'))
    selected = re.search(r'Double precision(?: with (\S+))?', log).group(1) or 'NONE'
    alpha = float(re.search(r'G4 final LogLk \S+ alpha (\S+)', log).group(1))
    visits = list(map(int, re.findall(r'G4 SPR walks \d+ visits (\d+)', log)))
    patterns, sites = map(int, re.search(r'G4 patterns (\d+)/(\d+)', log).groups())
    unique, taxa = map(int, re.search(r'Unique: (\d+)/(\d+)', log).groups())
    row = dict(revision=REVISIONS[Path(cmd[0]).name], case=case, backend=backend, threads=threads, host=host, suite=suite,
               seconds=round(info['seconds'], 3), rss_mib=round(info['rss_mib'], 2),
               vram_mib=info['vram_mib'], taxa=taxa, unique=unique, sites=sites, patterns=patterns,
               selected=selected, alpha=alpha, sweeps=len(visits), max_visits=max(visits, default=0),
               native_g4=info['g4'], gamma20=info['gamma20'], sha256=info['sha256'],
               binary=info['binary'], input_sha256=sha(cmd[-1]))
    trace = ''.join(line for line in log.splitlines(keepends=True) if line.startswith('G4 '))
    row['g4_trace_sha256'] = hashlib.sha256(trace.encode()).hexdigest()
    row['phases'] = {k: float(v) for k,v in re.findall(r'SFT timing (\w+) ([\d.]+)',log)}
    if suite not in ('grid', 'recheck'):
        row['metrics'] = json.loads((folder/'score.json').read_text())
    print(json.dumps(row, separators=(',', ':')))


if __name__ == '__main__':
    root, host, *builds = sys.argv[1:]
    root = Path(root)
    for arg in builds:
        trial = arg.startswith('trial/')
        build, _, selector = arg.removeprefix('trial/').partition('/')
        if build == 'pairs':
            folder = root/'v7-pairs'
            for path in sorted(folder.glob('*/*/*/run.json')):
                case, backend, threads, _ = path.relative_to(folder).parts
                record(path.parent, 'pairs', host, case, backend, int(threads))
            continue
        if build == 'wide':
            for name in ('s9', 'v7'):
                for backend in ('AVX512', 'AVX2'):
                    record(root/(name+'-wide')/'BoroA6'/backend/'16',
                           'wide5' if name=='s9' else 'wide6', host, 'BoroA6', backend, 16)
            continue
        if build in ('lp161_final', 'lp510_final'):
            record(root/build, 'luca', host, build.split('_')[0], 'CUDA', 16)
            continue
        if build in ('lp161', 'lp161_base', 'lp510', 'lp510_base'):
            record(root/build, 'trial' if trial else 'control' if build.endswith('_base') else 'luca',
                   host, build.split('_')[0], 'CUDA', 16)
            continue
        for suffix, suite in (('-runs', 'main'), ('-grid-runs', 'grid')):
            if suite == 'grid' and build == 'v7':
                suite = 'recheck'
            folder = root/(build+suffix)
            for path in sorted(folder.glob('*/*/*/run.json')):
                case, backend, threads, _ = path.relative_to(folder).parts
                if selector and case != selector:
                    continue
                if build == 'base':
                    suite = 'control'
                record(path.parent, 'trial' if trial else suite, host, case, backend, int(threads))
