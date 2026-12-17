"""Execute the Stage 5 determinism grid. Only the low-thread CPU cells overlap."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stage5'))
import panel

CPU = ('NONE', 'AVX2', 'AVX512')
GPU = ('CUDA', 'AUTO')
CASES = ('rvmt5T', 'WhelA7', 'nt', 'WhelA7__Gene_0975.aln')


def run(binary, root, part):
    def cell(job):
        case, backend, threads = job
        panel.run(binary, root, case, backend, threads)

    if part == 'low':
        # Six single-threaded searches plus at most three four-thread runs.
        # The four-thread jobs share a queue. The longer single-thread
        # searches have a separate queue to keep the peak at 18 workers.
        with ThreadPoolExecutor(6) as single, ThreadPoolExecutor(3) as four:
            jobs = [pool.submit(cell, (case, backend, threads))
                    for pool, threads in ((single, 1), (four, 4))
                    for case in CASES if case != 'nt' for backend in CPU]
            for result in jobs:
                result.result()
        for backend in CPU:
            for threads in (1, 4):
                cell(('nt', backend, threads))
    elif part in ('high', 'device'):
        for case in CASES:
            for backend in CPU if part == 'high' else GPU:
                for threads in (16, 32) if part == 'high' else (1, 4, 16, 32):
                    cell((case, backend, threads))
    else:
        raise ValueError(part)


if __name__ == '__main__':
    build, part = sys.argv[1:]
    root = Path(os.environ['x'])
    run(str(root/build), root/(build+'-grid-runs'), part)
