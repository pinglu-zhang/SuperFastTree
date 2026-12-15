"""Run the two staged 5K alignments, one process per measurement."""
import csv
import hashlib
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path

binary, panel, output = map(Path, sys.argv[1:4])
binary, panel, output = binary.resolve(), panel.resolve(), output.resolve()
output.mkdir(exist_ok=True, parents=True)
spec = importlib.util.spec_from_file_location("score", panel / "eval_harness.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
score.ID_TO_PHYLUM.clear()
with (panel / "rdrp.taxALL.220102.mod.tab").open() as tax:
    for line in tax:
        fields = line.rstrip("\n").split("\t")
        if len(fields) >= 2:
            score.ID_TO_PHYLUM[fields[0]] = fields[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


exe_hash = digest(binary)
for case in sys.argv[4:]:
    ext, threads = case.split("-")
    for key in ["lp_5k_std_r1", "rvmt_5k_L2_r1"]:
        suite, directory, middle, deep = score.DATASETS[key]
        directory = panel / directory.name
        msa = directory / "true_msa_f90.afa"
        prefix = output / (case + "-" + key)
        tree, log = prefix.with_suffix(".nwk"), prefix.with_suffix(".log")
        cmd = [str(binary), "-lg", "-gamma", "-double-precision", "-threads", threads,
               "-ext", ext, "-out", str(tree), str(msa)]
        with log.open("wb") as err:
            start = time.perf_counter()
            with subprocess.Popen(cmd, stderr=err) as proc:
                prefix.with_suffix(".pid").write_text(str(proc.pid))
                status = proc.wait()
            if status:
                raise subprocess.CalledProcessError(status, cmd)
            wall = time.perf_counter() - start
        stderr = log.read_text()
        if ext in ("AUTO", "CUDA") and "with CUDA" not in stderr:
            raise RuntimeError(f"CUDA not selected in {log}")
        gamma = re.findall(r"Gamma\(20\) LogLk\s*=\s*([-0-9.]+)", stderr)[-1]
        row = dict(dataset=key, ext=ext, threads=threads, wall_s=f"{wall:.6f}",
                   bytes=tree.stat().st_size, sha256=digest(tree), gamma_lk=gamma,
                   **score.score_tree_unified(tree, directory, suite, middle, deep))
        for name, value in re.findall(r"SFT timing (\w+) ([0-9.]+)", stderr):
            row[name] = value
        row.update(binary_sha256=exe_hash, msa_sha256=digest(msa), pid=proc.pid)
        with prefix.with_suffix(".tsv").open("w", newline="") as out:
            writer = csv.DictWriter(out, row, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
        print(prefix.name, row["wall_s"], gamma, row["sha256"], flush=True)
