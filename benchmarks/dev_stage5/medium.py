"""Complete the three roughly 10K grids at low priority on shared gpu1."""
import os,time,subprocess as sp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue_panel import perform,work,backends,now

def usage():
    return int(Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines()[0].split()[1])/1e6

def headroom(device):
    while True:
        first=usage()
        time.sleep(2)
        load=(usage()-first)/2
        if device:
            free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))
            if free>=10000: return
        elif load<18: return
        time.sleep(20)

def queue(engines,widths):
    for t in widths:
        for i in (3,6,2):
            for m in 'TS':
                for engine in engines:
                    if t==16 and engine=='CUDA': continue # in the regression queue
                    headroom(engine in ('CUDA','AUTO'))
                    perform(work/'medium','gpu1','stage5',i,m,engine,t)

if __name__=='__main__':
    (work/'medium/logs').mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(queue,backends[:2],(4,8,16,32,1)),
               pool.submit(queue,backends[2:],(1,)),pool.submit(queue,backends[2:],(16,4,8,32))]
        for t in tasks: t.result()
    print(now(),'medium grid complete',flush=True)
