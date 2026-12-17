"""Build the single-rotation ablation in worker scratch using release object files."""
import os
from pathlib import Path
import shlex
import subprocess as sp

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ['x'])
BUILD = WORK/'b'

def variant():
    import extended
    src = extended.source()
    begin = src.index('        int n=tree.tips;', src.index('    void run('))
    end = src.index('        current=fit(6,.001);', begin)
    return src[:begin]+r'''        // Use full gradients and a full-data acceptance test throughout.
        // Each of three passes visits one of the rotating cut partitions.
        double current=fit(9,.01);
        log << "G4 initial LogLk " << current << " alpha " << alpha << " stride 1" << std::endl;
        const int passes=std::min(3,rounds);
        for (int j=0; j<passes; ++j) {
            auto nni=neighbors(1);
            auto picks=disjoint(nni,true);
            if (accept(current,1,int(picks.size()),[&](int k){interchange(picks[k]);})) {
                log << "G4 NNI pass " << j+1 << " LogLk " << current << std::endl;
                if (radius) nni=neighbors(1);
            }
            if (radius && sweep(current,1,nni,radius,j))
                log << "G4 SPR sweep " << j+1 << " stride 1 LogLk " << current << std::endl;
            if (j+1<passes) current=fit(3,.01);
        }
        current=fit(5,.005);
        if (rounds && refineSplits(current,1))
            log << "G4 five-branch NNI LogLk " << current << std::endl;
        log << "G4 incumbent LogLk " << current << std::endl;
''' +src[end:]


def compile_ablation(name='rotation',source=None):
    commands=sp.check_output(['ninja','-t','commands','superFastTree'],cwd=BUILD,text=True).splitlines()
    obj='CMakeFiles/superFastTree.dir/src/GammaTree.cpp.o'
    cxx=shlex.split(next(c for c in commands if ' -o '+obj+' -c ' in c))
    flags=cxx[1:cxx.index('-MD')]
    sp.run([cxx[0],*flags,'-I'+str(ROOT/'src'),'-x','c++','-c','-','-o',str(WORK/(name+'.o'))],
           cwd=BUILD,input=variant() if source is None else source,text=True,check=True)
    link=shlex.split(commands[-1].split('&&')[1])
    link[link.index(obj)]=str(WORK/(name+'.o'))
    link[link.index('-o')+1]=str(WORK/name)
    sp.run(link,cwd=BUILD,check=True)


if __name__=='__main__':
    compile_ablation()
