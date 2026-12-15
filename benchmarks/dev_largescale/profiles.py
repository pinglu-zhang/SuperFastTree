"""Collect process evidence without packing temporary trees or sampled perf stacks."""
import csv
import json
from pathlib import Path
import re
import sys
import tarfile


def write(name, header, rows):
    with open(name, "w", newline="") as out:
        tsv = csv.writer(out, delimiter="\t", lineterminator="\n")
        tsv.writerow(header.split())
        tsv.writerows(rows)


base = Path(sys.argv[1])
reports = [("nj", "abafc7d", "sg_rep_03_SG018", "T", 40, 199),
           ("njS", "abafc7d", "sg_rep_03_SG018", "S", 35, 99),
           ("dev77", "dev", "t1_77k_std", "T", 45, 99)]
cpu, kernels, moves = [], [], []
with tarfile.open("logs.tar.gz", "w:gz") as archive:
    for name, rev, case, msa, seconds, hz in reports:
        report = base / (name + ".report")
        archive.add(report, arcname="perf/" + report.name)
        for line in report.read_text().splitlines():
            if not re.match(r"\s*[\d.]+%", line):
                continue
            fields = line.split("\t")[:3 if hz == 99 else 2]
            symbol = fields[-1].strip()
            method = re.search(r"Operations>::(\w+)\(", symbol)
            cpu.append([rev, case, msa, seconds, hz,
                        fields[0].strip().rstrip("%") if len(fields) == 3 else "",
                        fields[-2].strip().rstrip("%"), method[1] if method else symbol[:90]])
    for folder in (base, base / "remote", base / "prior", base / "final"):
        for path in sorted((folder / "logs").glob("*.json")):
            r = json.loads(path.read_text())
            run = folder.name + "/" + path.stem
            for ext in (".json", ".log", ".load"):
                src = path.with_suffix(ext)
                if src.exists():
                    archive.add(src, arcname=run + ext)
            log = path.with_suffix(".log").read_text()
            rows = re.findall(r"^CUPTI kernel (\d+) (\d+) (.+)$", log, re.M)
            if rows:
                drops = re.search(r"CUPTI dropped (\d+)", log)[1]
                total = sum(int(x[1]) for x in rows)
                for calls, ns, kernel in sorted(rows, key=lambda x: -int(x[1])):
                    kernels.append([run, kernel, calls, ns, total, f"{int(ns) * 100 / total:.4f}", drops])
            for msg in re.findall(r"^ML radius-2: (.+)$", log, re.M):
                moves.append([run, r["rev"], r["case"], r["msa"], msg])
write("perf.tsv", "rev case msa duration_s hz inclusive_pct self_pct symbol", cpu)
write("kernels.tsv", "run kernel calls ns total_ns share_pct dropped", kernels)
write("moves.tsv", "run rev case msa radius_two", moves)
