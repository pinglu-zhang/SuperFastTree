"""Run both staged 5K panels, or the original RVMT 77K panel.

python3 panel.py BINARY PANEL OUTPUT 5k AVX512-16 CUDA-16
python3 panel.py BINARY PANEL OUTPUT 77k AUTO-16
"""
import csv
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PHASES = "top_hits nj me_nni me_spr ml_len ml_nni site_lk support gamma".split()
DATA = {"5k": ["lp_5k_std_r1", "rvmt_5k_L2_r1"], "77k": ["rvmt_77k_std"]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_log(log, ext, threads):
    banner = re.search(r"Double precision(?: with (\w+))?(?: using threads\((\d+)\))?", log)
    selected, count = banner.groups(default=None)
    selected = selected or "NONE"
    if (count or "1") != threads or selected != ("CUDA" if ext == "AUTO" else ext):
        raise ValueError(f"Unexpected run settings: {banner.group()}")
    unique, total = re.findall(r"Unique: (\d+)/(\d+)", log)[-1]
    gamma = re.findall(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+)", log)[-1]
    timings = dict(re.findall(r"SFT timing (\w+) ([0-9.]+)", log))
    if "TreeCompleted" not in log or not set(PHASES).issubset(timings):
        raise ValueError("Incomplete timing log")
    return dict(selected=selected, unique=unique, total=total, gamma_lk=gamma, **timings)


def monitor(pid, path, stop):
    """Read only this process's samples. Each nvidia-smi command exits on its own."""
    peak, count = 0, 0
    with path.open("w", buffering=1) as out:
        out.write("timestamp,pid,used_mib\n")
        while not stop.is_set():
            start = time.monotonic()
            report = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=timestamp,pid,used_gpu_memory",
                 "--format=csv,noheader,nounits"], text=True)
            for stamp, process, mib in csv.reader(report.splitlines(), skipinitialspace=True):
                if process == str(pid):
                    out.write(f"{stamp},{process},{mib}\n")
                    peak = max(peak, int(mib))
                    count += 1
            stop.wait(max(0, 0.1 - (time.monotonic() - start)))
    return peak, count


def execute(cmd, prefix, device):
    env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
    stop = threading.Event()
    if device:
        prefix.with_suffix(".gpu.csv").write_bytes(subprocess.check_output([
            "nvidia-smi", "--query-gpu=timestamp,index,name,memory.total,memory.used,memory.free",
            "--format=csv"]))
    with prefix.with_suffix(".log").open("xb") as log, ThreadPoolExecutor(1) as sampler:
        start = time.perf_counter()
        with subprocess.Popen(cmd, stderr=log, env=env) as proc:
            if device:
                sample = sampler.submit(monitor, proc.pid, prefix.with_suffix(".memory.csv"), stop)
            try:
                prefix.with_suffix(".pid").write_text(str(proc.pid))
                status = proc.wait()
                wall = time.perf_counter() - start
            finally:
                stop.set()
        if status:
            raise subprocess.CalledProcessError(status, cmd)
        peak, samples = sample.result() if device else ("", "")
    return dict(wall_s=f"{wall:.6f}", pid=proc.pid, peak_mib=peak, samples=samples,
                cupti=int(device and bool(env.get("CUDA_INJECTION64_PATH"))))


def main():
    binary, panel, output = (Path(p).resolve() for p in sys.argv[1:4])
    scale = sys.argv[4]
    output.mkdir(exist_ok=True, parents=True)
    sys.dont_write_bytecode = True
    script = panel / "eval_harness.py"
    spec = importlib.util.spec_from_file_location("score", script)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    tax = panel / "rdrp.taxALL.220102.mod.tab"
    score.ID_TO_PHYLUM.clear()
    with tax.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                score.ID_TO_PHYLUM[fields[0]] = fields[1]
    common = dict(binary_sha256=digest(binary), scorer_sha256=digest(script), tax_sha256=digest(tax))
    for case in sys.argv[5:]:
        ext, threads = case.split("-")
        for key in DATA[scale]:
            suite, directory, mid, deep = score.DATASETS[key]
            if scale == "5k":
                directory = panel / directory.name
            prefix = output / (case + "-" + key)
            msa = directory / "true_msa_f90.afa"
            tree = prefix.with_suffix(".nwk")
            row = dict(dataset=key, ext=ext, threads=threads, **common,
                       msa_sha256=digest(msa), truth_sha256=digest(directory / "true_tree.nwk"),
                       mid_cut=mid, deep_cut=deep)
            for name in ("leaf_meta", "backbone_splits"):
                row[name + "_sha256"] = digest(directory / (name + ".tsv")) if suite == "lucaprot" else ""
            cmd = [str(binary), "-lg", "-gamma", "-double-precision", "-threads", threads,
                   "-ext", ext, "-out", str(tree), str(msa)]
            row.update(execute(cmd, prefix, ext in {"CUDA", "AUTO"}))
            row.update(parse_log(prefix.with_suffix(".log").read_text(), ext, threads))
            row.update(bytes=tree.stat().st_size, sha256=digest(tree))
            row.update(score.score_tree_unified(tree, directory, suite, mid, deep))
            with prefix.with_suffix(".tsv").open("w", newline="") as out:
                writer = csv.DictWriter(out, row, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerow(row)
            print(prefix.name, row["selected"], row["wall_s"], row["gamma_lk"], row["sha256"],
                  row["tree_acc"], row["peak_mib"], flush=True)


if __name__ == "__main__":
    main()
