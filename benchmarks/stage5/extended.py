"""Reconstruct the earlier full pilot, repeated NNI and perturbation experiment."""
from pathlib import Path
import hashlib

ROOT=Path(__file__).resolve().parents[2]


def source():
    t=(ROOT/'src/GammaTree.cpp').read_text()
    begin=t.index('    // The three cut partitions share')
    inner=t.index('        int n=tree.tips;', t.index('    double completeSearch('))
    end=t.index('        return current;',inner)
    init=t.index('public:\n    Search(',end)
    choose=t.index('        const bool rotating=',init)
    final=t.index('        current=fit(6,.001);',choose)
    t=t[:begin]+t[init:choose]+t[inner:end]+t[final:]
    t=t.replace('constexpr int cutPartitions = 3;\n','').replace('(q/3+sweep)%cutPartitions','(q/3+sweep)%3')
    i=t.index('            } else break;',t.index('    double climb('))
    t=t[:i]+'''            } else if (number<sweeps && !exhaustiveWalks(tree.tips,S)) {
                // A quiet partition does not imply that the other cuts
                // have been visited.
                continue;
'''+t[i:]
    t=t.replace('            other=climb(other,1,std::min(4,rounds),1,radius);',
                '''            // Complete a rotation after the quartet fits have changed
            // which neighboring components can be profitably moved.
            int passes=!exhaustiveWalks(n,S) ? std::min(3,sweeps) : 1;
            other=climb(other,1,std::min(4,rounds),passes,radius);
            if (passes>1) refineSplits(other,1);''')
    assert hashlib.sha256(t.encode()).hexdigest()=='64b29384a90accfc5170d890ed84dc85a35cc19f0696902127a455631867917a'
    return t


if __name__=='__main__':
    from rotation import compile_ablation
    compile_ablation('extended',source())
