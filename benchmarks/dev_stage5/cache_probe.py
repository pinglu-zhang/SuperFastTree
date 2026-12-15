"""Compare a partial shared product array with the original kernel in private builds."""
from pathlib import Path
import shlex
import shutil
import subprocess as sp

base = Path('../build_dev/s5/final').resolve()
commands = sp.check_output(['ninja', '-t', 'commands', 'superFastTree'], cwd=base, text=True).splitlines()
cmd = shlex.split(next(c for c in commands if '/CudaSupport.cu -o ' in c))
obj = cmd[cmd.index('-o')+1]
for kind in ('cacheall', 'cachetwo'):
    dst = base.parent/kind
    shutil.copytree(Path(cmd[cmd.index('-c')+1]).parents[1], dst/'src')
    folder = dst/'src/operations'
    block = folder/'CudaQuartet.cuh'
    file = folder/'CudaSupport.cu'
    scheduling = file.read_text()
    if kind == 'cachetwo':
        # Cache two 128-site tiles. Remaining lanes use the preallocated device scratch.
        work = block.read_text().replace('bool sharedProducts;', 'int sharedProducts;')
        work = work.replace('double *products() const', 'double *products(int pos) const')
        work = work.replace('return sharedProducts ?', 'return pos < sharedProducts ?')
        work = work.replace('        double *product = products();\n', '')
        work = work.replace('            if (left == tree.model->freq[20] && right == tree.model->freq[20]) {\n                product[p]',
                            '''            double *product = products(p);
            const int stride = p < sharedProducts ? sharedProducts : tree.sites;
            if (left == tree.model->freq[20] && right == tree.model->freq[20]) {
                product[p]''')
        work = work.replace('const double *product = products() + p;', '''const double *product = products(p) + p;
                const int stride = p < sharedProducts ? sharedProducts : tree.sites;''')
        assert work.count('product[k * tree.sites') == 2 and work.count('products(p)') == 2
        block.write_text(work.replace('product[k * tree.sites', 'product[k * stride'))
        scheduling = scheduling.replace('const int cached = 20 * (n + sites)', '''const int columns = std::min(2 * 128, sites);
    const int cached = 20 * (n + columns)''')
        scheduling = scheduling.replace('s.block.sharedProducts = cached <= limit;', 's.block.sharedProducts = cached <= limit ? columns : 0;')
    # The occupancy API counts resident blocks, not achieved throughput.
    token = '    if (s.block.sharedProducts) s.shared = std::max(s.shared, size_t(cached));'
    assert scheduling.count(token)==1
    scheduling = scheduling.replace(token, token + r'''
    int resident;
    cudaCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, quartet::optimizeNNI, 128, s.shared));
    fprintf(stderr, "Cache probe sites %d categories %d dynamic %zu blocks_per_sm %d\n", sites, n, s.shared, resident);''')
    file.write_text('#include <cstdio>\n' + scheduling)
    sp.run(cmd[:cmd.index('-MD')] + ['-Xptxas=-v', '-x', 'cu', '-c', file, '-o', dst/'probe.o'], cwd=base, check=True)
    link = shlex.split(commands[-1])[2:-2]
    link[link.index(obj)] = dst/'probe.o'
    link[link.index('-o')+1] = dst/'superFastTree'
    sp.run(link, cwd=base, check=True)
    sp.run(['sha256sum', dst/'superFastTree'], check=True)
