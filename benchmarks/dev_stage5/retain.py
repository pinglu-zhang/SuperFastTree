"""Move the measured first build and its private outputs aside before a new build."""
from queue_panel import work,trees,tmp
from pathlib import Path
import sys

host=sys.argv[1]
assert host in trees
assert work.resolve()==Path('/personal_fast_storage/MUSCLE5-GPU/vft_opt/build_dev/s5')
assert tmp==Path('/dev/shm/sft_s5_build')
assert trees['gpu1']==Path('/dev/shm/sft_large_work/stage5')
def retain(root, names):
    save=root/'prebalance'
    save.mkdir(exist_ok=True)
    for name in names.split():
        source=root/name
        if not source.exists(): continue
        assert source.resolve()==root/name and not (save/name).exists()
        source.rename(save/name)
        print(source,'saved')
if host=='gpu1':
    dirs='single multi grid medium regression'
    retain(work, dirs + ' final test-final.txt test-cpu.txt test-san.txt verify1.txt san-5k.log single.log multi.log grid.log medium.log regression.log medium-verify.log check.log')
    retain(trees[host],dirs+' sanitized.nwk')
else:
    dirs='formal trace cross'
    retain(work,dirs+' checkpoint checkpoint.log test3.log cross.log')
    retain(tmp,'final')
    retain(trees[host],dirs+' nj.nwk me.nwk ml.nwk')
    retain(tmp,'nj.data me.data ml.data stage5-gpu3-t3_global_510k_std-T-CUDA-16.data')
