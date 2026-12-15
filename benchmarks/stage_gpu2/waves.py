"""Test actual ML wave dispatch on the 1/4/8/16/32-thread synthetic matrix."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from determinism import alignment

binary = Path(sys.argv[1]).resolve()
collector = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
backends = ["NONE", "AVX2", "AVX512"]
if collector:
    backends.extend(["CUDA", "AUTO"])
expected = None
print("ext\tthreads\tlength_launches\tcenter_launches\tsha256")
with tempfile.TemporaryDirectory() as work:
    path = Path(work) / "wave.fa"
    alignment(path, "ACDEFGHIKLMNPQRSTVWY---.", 480, 96)
    for backend in backends:
        env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
        gpu = backend in ("CUDA", "AUTO")
        if gpu:
            env["CUDA_INJECTION64_PATH"] = str(collector)
        for threads in (1, 4, 8, 16, 32):
            cmd = [binary, "-lg", "-gamma", "-double-precision", "-mlnni", "3", "-nni", "4",
                   "-threads", str(threads), "-boot", "30", "-ext", backend, path]
            result = subprocess.run(cmd, env=env, capture_output=True, cwd=work, check=True)
            log = result.stderr.decode()
            if expected is None:
                expected = result.stdout
            if not expected.rstrip().endswith(b";") or expected != result.stdout or "TreeCompleted" not in log:
                raise ValueError(f"Tree mismatch for {backend} with {threads} threads")
            launches = ["", ""]
            if gpu:
                if "with CUDA" not in log or "CUPTI dropped 0" not in log:
                    raise ValueError(f"Incomplete CUDA trace for {backend} with {threads} threads")
                launches = [re.search(r"CUPTI kernel ([1-9]\d*) \d+ .*::" + name + r"\(", log)[1]
                            for name in ("optimizeLengths", "centerNNI")]
            print(backend, threads, *launches, hashlib.sha256(result.stdout).hexdigest(), sep="\t", flush=True)
