"""Complete the gpu3 correctness grid after all uncontended timing work."""
import fcntl
from concurrent.futures import ThreadPoolExecutor
from queue_panel import work,tmp,perform,backends,now

def task(job):
    i,m,backend,t=job
    perform(work/'cross','gpu3','stage5',i,m,backend,t)


if __name__=='__main__':
    (work/'cross/logs').mkdir(parents=True,exist_ok=True)
    lock=(tmp/'serial.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX)
    # The correctness queue has no performance claims. Limit simultaneous
    # CPU jobs to a total of 16 requested workers except for 32t cases.
    gpu=[(i,m,e,t) for t in (16,1,4,8,32) for i in (0,1) for m in 'TS' for e in backends[:2]]
    with ThreadPoolExecutor(max_workers=1) as device:
        pending=[device.submit(task,x) for x in gpu]
        for t in (1,4,8,16,32):
            with ThreadPoolExecutor(max_workers=max(1,16//t)) as cpu:
                list(cpu.map(task,[(i,m,e,t) for i in (0,1) for m in 'TS' for e in backends[2:]]))
        for p in pending: p.result()
    print(now(),'cross-server grid complete',flush=True)
