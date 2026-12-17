"""Time one inference, sample its VRAM and RSS, and enforce headroom on a 200 GiB host."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import socket
import subprocess
import sys
import time

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def main(work, cmd):
    work.mkdir(parents=True, exist_ok=False)
    tree = work/'out.nwk'
    cmd = [*cmd[:-1], '-out', str(tree), cmd[-1]]
    meta = dict(binary=sha(cmd[0]), command=cmd, host=socket.gethostname())
    (work/'command.json').write_text(json.dumps(meta))
    gpu = work/'gpu.csv'
    stopped = False
    with (work/'stderr').open('w') as log, gpu.open('w') as f, (work/'memory.tsv').open('w') as trace:
        smi = subprocess.Popen(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                '--format=csv,nounits,noheader', '-lms', '100'], stdout=f)
        try:
            start = time.monotonic()
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
                done = threading.Event()
                def sample():
                    nonlocal stopped
                    while not done.is_set():
                        try:
                            pages = int(Path(f'/proc/{child.pid}/statm').read_text().split()[1])
                            group = Path('/sys/fs/cgroup/memory.stat').read_text().splitlines()
                            used = sum(int(s.split()[1]) for s in group if s.split()[0] in ('anon','shmem','kernel'))
                            rss = pages * os.sysconf('SC_PAGE_SIZE')
                            print(round(time.monotonic()-start, 2), rss, used, sep='\t', file=trace, flush=True)
                            if rss >= (179 << 30) or used >= (187 << 30):
                                os.kill(child.pid, 15)
                                stopped = True
                        except FileNotFoundError:
                            pass
                        done.wait(.2)
                watcher = threading.Thread(target=sample)
                watcher.start()
                pid,status,usage = os.wait4(child.pid,0)
                done.set()
                watcher.join()
                child.returncode = os.waitstatus_to_exitcode(status)
            wall = time.monotonic() - start
        finally:
            smi.terminate()
            smi.wait()
    vram = [int(v) for p, v in csv.reader(gpu.read_text().splitlines()) if p == str(pid)]
    log = (work/'stderr').read_text()
    def score(pattern):
        match = re.search(pattern, log)
        return float(match[1]) if match else None
    meta.update(status=child.returncode, memory_stop=stopped, seconds=wall, rss_mib=usage.ru_maxrss/1024,
                vram_mib=max(vram, default=0), sha256=sha(tree) if tree.is_file() else None,
                g4=score(r'G4 final LogLk (\S+)'), gamma20=score(r'Gamma\(20\) LogLk\s*=\s*(\S+)'))
    (work/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta, flush=True)
    return child.returncode

if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
