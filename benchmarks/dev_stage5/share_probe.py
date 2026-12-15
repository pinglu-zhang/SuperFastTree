"""Build instrumented variants of just the host scheduler in a private scratch copy."""
from pathlib import Path
import shlex
import shutil
import subprocess as sp

base = Path('../build_dev/s5/final').resolve()
commands = sp.check_output(['ninja', '-t', 'commands', 'superFastTree'], cwd=base, text=True).splitlines()
file = 'VeryFastTreeDoubleCuda.cpp'
cmd = shlex.split(next(c for c in commands if c.endswith('/' + file)))
obj = cmd[cmd.index('-o') + 1]
for weight in (24, 12, 6, 4):
    dst = base.parent / f'share{weight}'
    shutil.copytree(Path(cmd[cmd.index('-c')+1]).parents[1], dst / 'src')
    waves = dst / 'src/CudaWaves.tcc'
    source = waves.read_text()

    def replace(old, new):
        global source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    lengths = 12 if weight == 4 else 24
    replace('workers + 24', f'workers + (nni ? {weight} : {lengths})')
    replace('    transferML(missing, false);', '''    double fetched = omp_get_wtime();
    transferML(missing, false);
    double start = omp_get_wtime(), gpuDone = 0, cpuDone = 0;''')
    replace('stats, done, changes, maxDelta); }', '''stats, done, changes, maxDelta);
          gpuDone = omp_get_wtime(); }''')
    replace('#pragma omp for schedule(dynamic, 1)', '#pragma omp for schedule(dynamic, 1) nowait')
    replace('hostDone += completed + pending;', '''if (completed + pending) cpuDone = std::max(cpuDone, omp_get_wtime());
            hostDone += completed + pending;''')
    replace('    transferML(owned, true);', '''    double publish = omp_get_wtime();
    transferML(owned, true);
    log << "Share probe " << (nni ? "nni" : "len")
        << " cuts " << count << "/" << cuts.size() << " owned " << owned.size()
        << " missing " << missing.size() << " download " << start - fetched
        << " cpu " << cpuDone - start << " gpu " << gpuDone - start
        << " upload " << omp_get_wtime() - publish << std::endl;''')
    waves.write_text(source)
    sp.run(cmd[:cmd.index('-MD')] + ['-c', dst/'src/impl'/file, '-o', dst/'probe.o'], cwd=base, check=True)
    link = shlex.split(commands[-1])[2:-2]
    link[link.index(obj)] = dst/'probe.o'
    link[link.index('-o')+1] = dst/'superFastTree'
    sp.run(link, cwd=base, check=True)
    sp.run(['sha256sum', dst/'superFastTree'], check=True)
