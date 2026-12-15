"""Run one isolated tree. Write logs and timing JSON in the scratch working directory."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess as sp
import sys
import time


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


class Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used", ct.c_uint64), ("gpu", ct.c_uint), ("compute", ct.c_uint)]


def monitor():
    nv = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    assert nv.nvmlInit_v2() == 0
    assert nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)) == 0
    processes = (Process * 128)()

    def sample(pid):
        count = ct.c_uint(len(processes))
        assert nv.nvmlDeviceGetComputeRunningProcesses_v3(handle, ct.byref(count), processes) == 0
        return next((p.used for p in processes[:count.value] if p.pid == pid), 0)
    return sample


exe, revision, host, case, msa, backend, threads = sys.argv[1:]
name = "-".join(sys.argv[2:])
panel = Path(os.environ["PANEL"]) / case
src = panel / dict(T="true_msa_f90.afa", S="sm_none0_gap90.afa")[msa]
tree = Path(os.environ["TREES"]) / (name + ".nwk")
log = Path("logs") / (name + ".log")
env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
cmd = [exe, "-lg", "-gamma", "-double-precision", "-threads", threads]
if backend != "AUTO":
    cmd += ["-ext", backend]
cmd += ["-out", str(tree), str(src)]
row = dict(rev=revision, host=host, case=case, msa=msa, backend=backend, threads=threads,
           input_sha256=digest(src), binary_sha256=digest(exe))
with log.with_suffix(".load").open("x") as load:
    sp.run(["nvidia-smi"], stdout=load, check=True)
    sp.run("ps -eo pid,pcpu,pmem,comm --sort=-pcpu | head", shell=True, stdout=load, check=True)
gpu = host in ("gpu1", "gpu3") and backend in ("AUTO", "CUDA")
sample = monitor() if gpu else None
peak = 0
with log.open("xb") as output:
    start = time.monotonic()
    proc = sp.Popen(cmd, stderr=output, env=env)
    if os.environ.get("SFT_PERF"):
        perf = sp.Popen([os.environ["SFT_PERF"], "record", "-q", "-e", "cpu-clock:u", "-F", "149",
                         "--clockid", "mono", "-o", os.environ["TMPDIR"] + "/" + name + ".data",
                         "-p", str(proc.pid)])
        log.with_suffix(".start").write_text(str(start)+"\n")
    while gpu and proc.poll() is None:
        peak = max(peak, sample(proc.pid))
        time.sleep(.05)
    rc = proc.wait()
    wall = time.monotonic() - start
if os.environ.get("SFT_PERF"):
    print("perf status",perf.wait(),flush=True)
if rc:
    raise SystemExit(f"{name} failed ({rc})")
lines = log.read_text()
row.update(wall_s=round(wall, 6), rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
           started_monotonic=start, vram_mib=round(peak / 2**20, 1) if peak else None, sha256=digest(tree),
           selected=re.search(r"Double precision(?: with (\S+))?", lines)[1] or "NONE",
           gamma_lk=re.search(r"Gamma\(20\) LogLk = (\S+)", lines)[1])
row.update({p: float(s) for p, s in re.findall(r"SFT timing (\w+) (\S+)", lines)})
log.with_suffix(".json").write_text(json.dumps(row) + "\n")
print(name, round(wall, 2), row["sha256"], flush=True)
