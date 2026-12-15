"""Build an isolated development ablation from a fixed dev revision on gpu1."""
from pathlib import Path
import subprocess as sp
import sys
import shlex
import gzip

repo = Path(__file__).resolve().parents[2]
build = repo.parent / 'build_dev'
test = build/'s3/test'
label = sys.argv[1]
dst = build/'s4'/label
dst.mkdir(exist_ok=True)
def edit(name, old, new):
    f = dst/'src'/name
    code = f.read_text()
    assert code.count(old) == 1
    f.write_text(code.replace(old,new))

with sp.Popen(['git','archive','58d063a','src'],cwd=repo,stdout=sp.PIPE) as src:
    sp.run(['tar','xf','-'],cwd=dst,stdin=src.stdout,check=True)
if label == 'jump':
    # Change only the ML path search from the 6-edge candidate.
    test = build/'s4/deep'
    patch = gzip.decompress((repo/'benchmarks/dev_stage4/profiles/deep.patch.gz').read_bytes())
    sp.run(['git','apply','--include=src/*','-'],cwd=dst,input=patch,check=True)
    (dst/'src/operations/SiteProduct.h').write_bytes((repo/'src/operations/SiteProduct.h').read_bytes())
    edit('MLRefinement.tcc','constexpr int radius = 6;', 'constexpr int radius = 10;')
    edit('MLRefinement.tcc','(depth == 1 ? 1 : depth + 1) * Constants::closeLogLkLimit;',
         'Constants::closeLogLkLimit;')
    edit('MLRefinement.tcc','if ((depth == 1 ? stats[v].support : support) > limit) break;',
         'if (depth == 1 && stats[v].support > limit) break;')
elif label == 'loggap':
    edit('MLRefinement.tcc','Constants::treeLogLkDelta * votes[j] / (1.0 + votes[j]);',
          '0.5 * deterministic_log(1.0 + votes[j]);')
elif label == 'retention':
    edit('NeighbourJoining.h', 'std::vector<GapBlock> gapDown, gapUp;',
         'std::vector<GapBlock> gapDown, gapUp;\n        std::vector<uint64_t> retained;')
    edit('MLRefinement.tcc', '    for (auto it = work.nodes.rbegin();', """    if (retained.empty()) {
        retained.resize(stride);
        auto tally = [](uint64_t word, int *out) {
            while (word) {
                ++out[__builtin_ctzll(word)];
                word &= word - 1;
            }
        };
        int keep = 0;
        for (int k = 0; k < stride; ++k) {
            int changes[64] = {}, yes[64] = {}, no[64] = {};
            for (int j = 0; j < nSeqs; ++j) {
                tally(down(j)[k].boundary, yes);
                tally(down(j)[k].match, no);
            }
            auto steps = [&](GapBlock l, GapBlock r) {
                tally((l.match & r.boundary) | (r.match & l.boundary), changes);
            };
            for (auto node : work.nodes)
                steps(down(child[node].child[0])[k], down(child[node].child[1])[k]);
            GapBlock joined;
            auto l = down(child[root].child[0])[k], r = down(child[root].child[1])[k];
            steps(l, r);
            const auto x = l.boundary | r.boundary, y = l.match | r.match;
            joined = {x & ~y, y & ~x};
            steps(joined, down(child[root].child[2])[k]);
            for (int j = 0; j < 64; ++j)
                if (2 * (changes[j] - 1) < std::min(yes[j], no[j]) - 1 && changes[j]) {
                    retained[k] |= (1ULL << j);
                    ++keep;
                }
        }
        log << "Gap characters with majority retention " << keep << " of " << nPos << "\\n";
    }
    for (auto it = work.nodes.rbegin();""")
    edit('MLRefinement.tcc','auto count = [](GapBlock','auto count = [&](GapBlock')
    edit('MLRefinement.tcc','return std::bitset<64>(split).count();',
         'return std::bitset<64>(split).count() + 65536 * std::bitset<64>(split & retained[k]).count();')
    edit('MLRefinement.tcc','votes[j] = Constants::treeLogLkDelta * votes[j] / (1.0 + votes[j]);',
         '''votes[j] = Constants::treeLogLkDelta * (int(votes[j]) % 65536) / (1.0 + int(votes[j]) % 65536)
                   + 0.5 * deterministic_log(1.0 + int(votes[j]) / 65536);''')
elif label == 'latecat':
    edit('VeryFastTreeImpl.tcc','if (!options.MLlen && options.nCodes == 20 && options.nRateCats > 1)', 'if (false)')
elif label == 'nogap':
    edit('NeighbourJoining.tcc','rates.rates.size() > 1) gapProfiles();','false) gapProfiles();')
elif label == 'noR2':
    edit('VeryFastTreeImpl.tcc','nj.tryMLReattachments(nni_stats);','')
elif label in ('weighted','clade','bridge'):
    edit('VeryFastTreeImpl.tcc', '                        nj.logMLRates();\n                    }\n                    nj.optimizeAllBranchLengths();', """                        nj.logMLRates();
                        nj.rateSPR();
                    }
                    nj.optimizeAllBranchLengths();""")
    edit('NeighbourJoining.h','        void tryMLReattachments', """        std::vector<double> column;
        std::vector<int> leavesBelow;
        void rateSPR();
        void tryMLReattachments""")
    path=dst/'src/NeighbourJoining.tcc'
    source=path.read_text()
    start=source.index('::profileDist(Profile')
    end=source.index('\n}', start)
    region=source[start:end]
    import re
    replacement=re.sub(r'const double weight = (.*?);',r'const double weight = (\1) * (column.empty() ? 1.0 : column[i]);',region)
    path.write_text(source[:start]+replacement+source[end:])
    edit('NeighbourJoining.tcc','        int64_t starts[2] = {parent[move], sibling(move)};', """        if (!column.empty() && leavesBelow[move] < options.maxSPRLength) continue;
        int64_t starts[2] = {parent[move], sibling(move)};""")
    edit('NeighbourJoining.tcc','AbsNeighbourJoining(void)::SPR(int64_t iRound, int64_t nRounds) {', """AbsNeighbourJoining(void)::rateSPR() {
    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    leavesBelow.assign(maxnode, 1);
    for (auto node : work.nodes)
        leavesBelow[node] = leavesBelow[child[node].child[0]] + leavesBelow[child[node].child[1]];
    column.resize(nPos);
    for (int64_t i = 0; i < nPos; ++i) {
        int64_t covered = 0;
        for (int64_t j = 0; j < nSeqs; ++j) covered += profiles[j].codes[i] != NOCODE;
        column[i] = (double(covered) / nSeqs) / (1.0 + rates.rates[rates.ratecat[i]]);
    }
    recomputeProfiles(distanceMatrix);
    SPR(0,1);
    column.clear();
    recomputeMLProfiles();
}

AbsNeighbourJoining(void)::SPR(int64_t iRound, int64_t nRounds) {""")
    if label != 'weighted':
        edit('NeighbourJoining.tcc', 'leavesBelow[move] < options.maxSPRLength',
             'leavesBelow[move] < 2 * options.maxSPRLength')
        edit('NeighbourJoining.tcc', '            while (length > best) {',
             '            if (!column.empty() && best <= 2) best = 0;\n            while (length > best) {')
    if label == 'bridge':
        edit('VeryFastTreeImpl.tcc','                        nj.rateSPR();','')
        edit('VeryFastTreeImpl.tcc','                        nj.tryMLReattachments(nni_stats);',
             '                        nj.tryMLReattachments(nni_stats);\n                        nj.rateSPR();')
else:
    raise ValueError(label)
commands = sp.check_output(['ninja','-t','commands','superFastTree'],cwd=test,text=True).splitlines()
file = 'VeryFastTreeDoubleAVX512.cpp'
cmd = shlex.split(next(c for c in commands if c.endswith('/'+file)))
obj = cmd[cmd.index('-o')+1]
sp.run(cmd[:cmd.index('-MD')]+['-c',dst/'src/impl'/file,'-o',dst/'test.o'],cwd=test,check=True)
link = shlex.split(commands[-1])[2:-2]
link[link.index(obj)] = dst/'test.o'
link[link.index('-o')+1] = dst/'superFastTree'
sp.run(link,cwd=test,check=True)
