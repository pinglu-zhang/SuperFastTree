"""Time five additional invocations per completed gpu1 dev alignment above 77K."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def main(scratch):
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("run", "sha256", "trial", "score_s", "tree_hit", "mid_hit", "deep_hit"))
    with Path("results.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    for row in records:
        if row["rev"] != "dev" or row["score_origin"] != "gpu1" or int(row["n_seqs"]) < 77000:
            continue
        tree = scratch / "recap/sft3/remote/trees" / (row["run"].split("/")[1] + ".nwk")
        reference = Path("/dev/shm/sft_large_panel") / row["case"]
        for trial in range(1, 6):
            start = perf_counter()
            observed = json.loads(subprocess.check_output(
                [scratch / "fast_score_unified", tree, reference, row["suite"]]))
            elapsed = perf_counter() - start
            for k, v in observed.items():
                assert row[k] == ("" if v is None else str(v)), (row["run"], k)
            writer.writerow([row["run"], row["sha256"], trial, f"{elapsed:.6f}",
                             row["tree_hit"], row["mid_hit"], row["deep_hit"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
