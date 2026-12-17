"""Print a diagnostic patch against e625f07 for a disposable benchmark build."""
from difflib import unified_diff
from pathlib import Path
from subprocess import check_output
import sys

variant = sys.argv[1]
def original(path):
    return check_output(['git', 'show', 'e625f07:'+str(path)], text=True)

def emit(path,code):
    changes=unified_diff(original(path).splitlines(True),code.splitlines(True),
                         'a/'+str(path),'b/'+str(path))
    sys.stdout.writelines(changes)

path = Path('src/VeryFastTreeImpl.tcc')
code = original(path)
start = code.index('            // For a short alignment')
end = code.index('            if (options.verbose > 0)',start)
code = code[:start]+'''            const bool gammaSearch = (MLnniToDo > 0 || options.MLlen) && nj.useGammaSearch();
            std::ofstream names("tips");
            for (size_t i=0; i<aln.names.size(); ++i) names << unique.alnToUniq[i] << " " << aln.names[i] << "\\n";
            names.close();
'''+('            sprRemaining = 1;\n' if variant=='raw' else '')+code[end:]
if variant=='cat':
    code=code.replace('if (gammaSearch) {','if (false) {')
    code=code.replace('nj.testSplitsML(splitcount);','nj.refineGamma(int(MLnniToDo), splitcount);')
emit(path,code)
path = Path('src/NeighbourJoining.tcc')
emit(path,original(path).replace('nSeqs > 3 &&\n           GammaTree::fits(nSeqs, nPos, options.nCodes);','nSeqs > 3;'))
path = Path('src/GammaTree.cpp')
code = original(path)
code='#include <fstream>\n'+code
code=code.replace('    void run(int rounds,', '''    void dump(const std::string &tag) {
        std::ofstream out("phase-"+tag);
        for (int i : tree.order) out << i/3 << " " << tree.mate[i]/3 << "\\n";
    }
    void run(int rounds,''')
code=code.replace('double current=fit(9', 'dump("0-start");\n        double current=fit(9')
code=code.replace('        if (pilot>1)', '        dump("1-climb");\n        if (pilot>1)')
code=code.replace('        log << "G4 incumbent', '        dump("2-refine");\n        log << "G4 incumbent')
code=code.replace('            if (other>current+.001)', '            dump("3-perturb");\n            if (other>current+.001)')
if variant in ('floor','cat'):
    code=code.replace('std::max(1.0 / in.sites, e.length)','std::max(minLength, e.length)')
emit(path,code)
