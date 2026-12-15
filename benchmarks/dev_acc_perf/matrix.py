"""Reproduce the four-input backend grid on one host in a fresh run directory.

python3 matrix.py gpu1 /absolute/path/to/superFastTree
python3 matrix.py wsl /absolute/path/to/superFastTree
The full final run supplies the CUDA 16-thread rows on gpu1.
"""
from pathlib import Path
import subprocess
import sys

cases = ("t1_5k_std_r1_T", "t1_5k_std_r1_S", "t2_L2_rvmt_r1_T", "t2_L2_rvmt_r1_S")
grid = {"gpu1": {"AVX512": [1, 4, 16], "AVX2": [16], "NONE": [16],
                 "AUTO": [1, 4, 8, 16, 32], "CUDA": [1, 4, 8, 16, 32]},
        "wsl": {"AVX512": [1, 8, 16, 32], "AVX2": [1, 4, 8, 32], "NONE": [1, 4, 8, 32]}}

if __name__ == "__main__":
    host, executable = sys.argv[1:]
    here = Path(__file__).resolve().parent
    for backend, counts in grid[host].items():
        for count in counts:
            if (backend, count) == ("CUDA", 16):
                continue
            tag = f"{host}-{backend}-{count}"
            subprocess.run([sys.executable, here / "measure.py", executable, tag, "r1",
                            backend, str(count), *cases], check=True)
            subprocess.run([sys.executable, here / "score.py", tag], check=True)
