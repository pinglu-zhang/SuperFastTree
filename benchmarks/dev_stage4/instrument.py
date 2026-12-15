"""Generate a counting-only copy of the quartet code in a scratch build."""
from pathlib import Path
import sys
src, out = map(Path,sys.argv[1:])
p = src / 'src/operations'
q = (p/'CudaQuartet.cuh').read_text().replace('struct Block {','''struct Ops { int posterior, searches, evaluations; };
__device__ Ops *ops;
struct Block {''')
q = q.replace('        double *expA = scratch', '''        if (!threadIdx.x && ops) ++ops[blockIdx.x].posterior;
        double *expA = scratch''')
q = q.replace('        preparePair(a, b);','''        if (!threadIdx.x && ops) ++ops[blockIdx.x].searches;
        preparePair(a, b);''')
q = q.replace('return -block.pair<true>', 'if (!threadIdx.x && ops) ++ops[blockIdx.x].evaluations;\n            return -block.pair<true>')
(out/'CudaQuartet.cuh').write_text(q)
s = (p/'CudaSupport.cu').read_text()
for name in ('optimizeNNI','optimizeLengths','testSplits'):
    i = s.index('    quartet::'+name+'<<<')
    j = s.index('    s.receive(count);', i)
    end = s.index('\n',j)
    s = s[:i]+'''    auto &dev = scratchOps(s.host.size());
    auto *addr = dev.data();
    cudaCheck(cudaMemcpyToSymbolAsync(quartet::ops, &addr, sizeof(addr), 0, cudaMemcpyHostToDevice, s.stream));
    cudaCheck(cudaMemsetAsync(addr,0,count*sizeof(*addr),s.stream));
'''+s[i:end]+'''
    std::vector<quartet::Ops> stats(count);
    cudaCheck(cudaMemcpy(stats.data(),addr,count*sizeof(*addr),cudaMemcpyDeviceToHost));
    int post = 0, searches = 0, evals = 0, stars = 0;
    for (int i=0; i<count; ++i) {
        post += stats[i].posterior;
        searches += stats[i].searches;
        evals += stats[i].evaluations;
        if ('''+str(name=='optimizeNNI').lower()+''' && s.host.data()[i].star) ++stars;
    }
    addr=nullptr;
    cudaCheck(cudaMemcpyToSymbol(quartet::ops, &addr, sizeof(addr)));
    fprintf(stderr, "WAVE '''+name+''' %d %d %zu %d %d %d %d %d %d %d %d\\n",count,
            s.block.tree.sites,s.shared,post,searches,evals,stars,s.block.tree.leaves,
            s.block.tree.resident,s.block.upCapacity,s.block.upLimit);'''+s[end:]
s=s.replace('void CudaQuartets::optimizeLengths', '''static DeviceBuffer<quartet::Ops> &scratchOps(int n) {
    static DeviceBuffer<quartet::Ops> buf(n);
    buf.grow(n,0);
    return buf;
}
void CudaQuartets::optimizeLengths''')
(out/'CudaSupport.cu').write_text('#include <cstdio>\n'+s)
