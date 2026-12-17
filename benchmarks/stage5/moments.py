"""Print the alternative CAT method-of-moments initialization for an ablation."""
from pathlib import Path
from difflib import unified_diff
import sys


def change(path, old, new):
    original=Path(path).read_text()
    assert original.count(old)==1
    after=original.replace(old,new)
    sys.stdout.writelines(unified_diff(original.splitlines(True),after.splitlines(True),
                                      'a/'+path,'b/'+path))


change('src/GammaTree.h','    bool cuda = false;', '''    bool cuda = false;
    double shape = 1.;''')
change('src/GammaTree.cpp','        size_t observed=0;', '''        alpha=in.shape;
        size_t observed=0;''')
change('src/NeighbourJoining.tcc','    tree.sites = int(nPos);','''    tree.sites = int(nPos);
    // Assigned CAT rates have mean one. For Gamma(a,a), variance is 1/a.
    if (rates.rates.size()>1) {
        double sum=0.;
        for (auto c : rates.ratecat) {
            const double d=double(rates.rates[c])-1.;
            sum+=d*d;
        }
        tree.shape=std::max(.02,1./std::max(.01,sum/nPos));
        log << "CAT moment shape " << tree.shape << std::endl;
    }''')
