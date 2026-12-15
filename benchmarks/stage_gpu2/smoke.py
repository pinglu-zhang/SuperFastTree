"""Exercise branch caching, sparse profiles and repeated SPR cuts under sanitizers."""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from determinism import alignment

binary = Path(sys.argv[1]).resolve()
environment = dict(os.environ, ASAN_OPTIONS="detect_leaks=1", UBSAN_OPTIONS="halt_on_error=1",
                   OMP_WAIT_POLICY="PASSIVE")
with tempfile.TemporaryDirectory() as tmp:
    for name, gaps, count, length in [("protein", "---.", 97, 51), ("sparse", "-" * 60, 67, 322),
                                      ("cuts", "---", 257, 31)]:
        msa = Path(tmp) / (name + ".fa")
        alignment(msa, "ACDEFGHIKLMNPQRSTVWY" + gaps, count, length)
        flags = ["-sprlength", "2"] if name == "cuts" else []
        trees = []
        for ext in ("NONE", "AVX512"):
            result = subprocess.run([binary, "-threads", "4", "-boot", "30", "-nni", "4", "-mlnni", "2",
                                     "-lg", "-gamma", "-double-precision", "-ext", ext, *flags, msa],
                                    cwd=tmp, env=environment, capture_output=True)
            if result.returncode or b"TreeCompleted" not in result.stderr or not result.stdout.rstrip().endswith(b";"):
                raise RuntimeError(result.stderr.decode())
            trees.append(result.stdout)
            print(name, ext, hashlib.sha256(result.stdout).hexdigest(), flush=True)
        if trees[0] != trees[1]:
            raise RuntimeError(f"{name} Newick mismatch")
