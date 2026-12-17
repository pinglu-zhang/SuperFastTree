"""Profile fixed-topology shape basins in a separate, instrumented executable."""
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys

import monitor
from viral import dataset

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ['x'])
BUILD = WORK/'b'


def compile_probe():
    # Reuse all release object files except the instrumented G4 translation unit.
    commands = sp.check_output(['ninja','-t','commands','superFastTree'],cwd=BUILD,text=True).splitlines()
    obj = 'CMakeFiles/superFastTree.dir/src/GammaTree.cpp.o'
    source = (ROOT/'src/GammaTree.cpp').read_text()
    start = 'double current=fit(9,.01,pilot);'
    assert source.count(start)==1
    code = source.replace(start, r'''
        Tree input=tree, best=tree;
        double bestShape=1.0, current=-std::numeric_limits<double>::infinity();
        for (double seed : {0.5,1.,2.,4.}) {
            tree=input;
            alpha=seed;
            double fitted=fit(12,.001,1);
            log << "Shape trial seed " << seed << " alpha " << alpha << " LogLk " << fitted << std::endl;
            if (fitted>current) {
                best=tree;
                bestShape=alpha;
                current=fitted;
            }
        }
        tree=best;
        alpha=bestShape;
        prepare();''')
    cxx=shlex.split(next(c for c in commands if ' -o '+obj+' -c ' in c))
    flags=cxx[1:cxx.index('-MD')]
    sp.run([cxx[0],*flags,'-I'+str(ROOT/'src'),'-x','c++','-c','-','-o',str(WORK/'probe.o')],
           cwd=BUILD,input=code,text=True,check=True)
    link=shlex.split(commands[-1].split('&&')[1])
    link[link.index(obj)] = str(WORK/'probe.o')
    link[link.index('-o')+1] = str(WORK/'probe')
    sp.run(link,cwd=BUILD,check=True)


if __name__ == '__main__':
    compile_probe()
    for case in sys.argv[1:]:
        tree = WORK/'s3-runs'/case/'CUDA/16/out.nwk'
        cmd=[str(WORK/'probe'),'-threads','16','-threads-level','4','-ext','CUDA',
             '-double-precision','-lg','-gamma','-nome','-mllen','-nosupport','-intree',
             str(tree),str(dataset(case))]
        sp.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv'],check=True)
        sp.run(['ps','-ef'],stdout=(WORK/'probe.ps').open('w'),check=True)
        if monitor.main(WORK/'shapes'/case,cmd):
            raise RuntimeError(case)
