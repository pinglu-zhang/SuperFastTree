"""Audit the published TSVs against each other and the archived run records."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import tarfile


def rows(name):
    with Path(name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


inputs = {name: h for h, name in (line.split() for line in Path("inputs.sha256").read_text().splitlines())}
msas = dict(T="true_msa_f90.afa", S="sm_none0_gap90.afa")
results = rows("results.tsv")
trials = rows("ablations.tsv")
groups = defaultdict(list)
with tarfile.open("logs.tar.gz") as archive:
    names = set(archive.getnames())
    assert not any(name.endswith(".nwk") for name in names)
    assert len(results) + len(trials) == len([name for name in names if name.endswith(".json")])
    for row in results + trials:
        stem = row["run"]
        record = json.load(archive.extractfile(stem + ".json"))
        log = archive.extractfile(stem + ".log").read()
        for field in ("input_sha256", "binary_sha256", "sha256", "case", "msa", "host",
                      "backend", "threads", "gamma_lk", "selected", "wall_s", "rss_kib", "vram_mib"):
            assert row[field] == ("" if record.get(field) is None else str(record[field])), (stem, field)
        if row["archive_log_sha256"]:
            assert sha256(log).hexdigest() == row["archive_log_sha256"]
        else:
            assert stem + ".load" in names
        assert b"TreeCompleted" in log and row["gamma_lk"].encode() in log
        if row["panel"] != "5K guard":
            assert row["input_sha256"] == inputs[row["case"] + "/" + msas[row["msa"]]]
        bands = [list(map(int, row[name + "_hit"].split("/"))) for name in ("shallow", "mid", "deep")]
        assert [sum(col) for col in zip(*bands)] == list(map(int, row["tree_hit"].split("/")))
        if row["rev"] == "dev":
            groups[row["case"], row["msa"]].append(row)

print(len(results), "standard observations and", len(trials), "ablation records verified")
assert {r["run"] for r in results} == {r["run"] for r in rows("parity.tsv")}
for key, group in groups.items():
    assert len({(r["input_sha256"], r["sha256"], r["gamma_lk"]) for r in group}) == 1, key
    settings = {(r["backend"], int(r["threads"])) for r in group}
    if key == ("t1_5k_std_r1", "T"):
        expected = {(b, n) for b in ("CUDA", "AUTO", "AVX512", "AVX2", "NONE")
                    for n in (1, 4, 8, 16, 32)}
        assert expected <= settings, expected - settings
        assert {r["host"] for r in group} == {"wsl", "gpu1"}
    if len(group) > 1:
        print(*key, len(group), "runs,", len(settings), "settings, one SHA-256", group[0]["sha256"])
