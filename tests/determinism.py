"""Compare unmodified Newick bytes and Gamma summaries in an AVX512 build.

Run with python3 tests/determinism.py /path/to/superFastTree [thread counts...].
"""

import hashlib
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def alignment(path, alphabet, count, length):
    rng = random.Random(971)
    with path.open("w") as out:
        for i in range(count):
            row = "".join(rng.choice(alphabet) for _ in range(length))
            out.write(f">s{i}\n{row}\n")
            if i % 13 == 0:
                out.write(f">copy{i}\n{row}\n")


def check(binary, work, threads, name, msa, flags):
    reference = None
    rounds = [] if "-noml" in flags else ["-mlnni", "2"]
    # The serial SPR implementation is a reference for both accepted moves
    # and the profile updates performed when a candidate is rejected.
    cases = [("NONE", [1], ["-threads-level", "3"])] if "-threads-level" not in flags else []
    cases.extend((ext, threads, []) for ext in ("NONE", "SSE3", "AVX2", "AVX512", "AUTO"))
    for extension, counts_to_run, level in cases:
        for count in counts_to_run:
            cmd = [binary, "-threads", str(count), "-ext", extension, "-boot", "30",
                   "-nni", "4", *rounds, *flags, *level, str(msa)]
            result = subprocess.run(cmd, capture_output=True, cwd=work)
            if result.returncode or not result.stdout.rstrip().endswith(b";"):
                raise RuntimeError(f"{cmd}\n{result.stderr[-1500:]!r}")
            gamma = re.findall(rb"Gamma\(\d+\) LogLk\s*=\s*([-0-9.]+)", result.stderr)
            if "-gamma" in flags and not gamma:
                raise AssertionError(f"missing Gamma likelihood for {cmd}")
            counts = re.findall(rb"(?:Bad splits: |Violating constraints: )[^\r\n]+", result.stderr)
            g4 = re.findall(rb"G4 final LogLk ([^\r\n]+)", result.stderr)
            if "-gamma" in flags and not g4:
                raise AssertionError(f"missing Gamma4 search for {cmd}")
            observed = (result.stdout, gamma, counts, g4)
            if reference is None:
                reference = observed
            if reference != observed:
                first = next((i for i, (a, b) in enumerate(zip(reference[0], result.stdout))
                              if a != b), min(len(reference[0]), len(result.stdout)))
                raise AssertionError(f"{name} differs at byte {first}, {reference[1:]} vs {observed[1:]}: {cmd}")
    print(name, hashlib.sha256(reference[0]).hexdigest(), reference[1], flush=True)


def main():
    binary = str(Path(sys.argv[1]).resolve())
    threads = list(map(int, sys.argv[2:])) or [1, 3, 8]
    threads.append(threads[-1])
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        aa, nt = work / "aa.fa", work / "nt.fa"
        alignment(aa, "ACDEFGHIKLMNPQRSTVWY---.", 97, 51)
        alignment(nt, "ACGTU-N.", 43, 37)
        constraints = work / "constraints.fa"
        constraints.write_text("".join(f">s{i}\n{i % 2}0-{int(i % 3 == 0)}\n"
                                       for i in range(20)))
        check(binary, work, threads, "protein", aa, ["-lg", "-gamma", "-double-precision"])
        # A divergent, short alignment must reach the same Gamma4 code
        # irrespective of NJ speed and profile storage.
        for mode in (["-fastest"], ["-disk-computing-path", str(work)]):
            result = subprocess.run([binary, "-threads", "1", "-ext", "NONE", "-lg",
                                     "-gamma", "-double-precision", "-mlnni", "2",
                                     "-nosupport", *mode, str(aa)], cwd=work,
                                    capture_output=True, check=True)
            if b"G4 final LogLk " not in result.stderr:
                raise AssertionError(f"missing Gamma4 search for {mode}")
        # GTR estimation also optimizes lengths. A CAT handoff must keep
        # its fitted model, while a fixed topology needs its own fit.
        for mode in (["-mlnni", "2"], ["-nome", "-mllen"]):
            result = subprocess.run([binary, "-threads", "1", "-ext", "NONE",
                                     "-nt", "-gtr", "-gamma", "-double-precision",
                                     "-nosupport", *mode, str(nt)], cwd=work,
                                    capture_output=True, check=True)
            if result.stderr.count(b"GTR rates(") != 1 or b"G4 final LogLk " not in result.stderr:
                raise AssertionError(f"expected one GTR fit before G4 for {mode}")
        # Several complete pattern groups, a tail and local branch fits.
        wide = work / "wide.fa"
        alignment(wide, "ACDEFGHIKLMNPQRSTVWY---", 12, 1739)
        check(binary, work, threads, "gamma-tiles", wide,
              ["-threads-level", "4", "-lg", "-gamma", "-double-precision"])
        sparse = work / "sparse.fa"
        alignment(sparse, "ACDEFGHIKLMNPQRSTVWY" + "-" * 60, 67, 322)
        check(binary, work, threads, "sparse", sparse,
              ["-double-precision", "-lg", "-cat", "1", "-sprlength", "4"])
        # A short move radius leaves multiple independent interiors even on
        # this small tree. Compare deferred swaps and collar refreshes with
        # the serial, eagerly recomputed level-3 traversal.
        spr = work / "spr.fa"
        alignment(spr, "ACDEFGHIKLMNPQRSTVWY---", 257, 31)
        check(binary, work, threads, "spr-cuts", spr,
              ["-double-precision", "-sprlength", "2", "-noml", "-nosupport"])
        check(binary, work, threads, "second", aa, ["-fastest", "-2nd", "-threads-mode", "0"])
        check(binary, work, threads, "nucleotide", nt, ["-nt", "-gamma", "-notop"])
        check(binary, work, threads, "constraints", nt,
              ["-nt", "-gtr", "-double-precision", "-constraints", str(constraints)])
        check(binary, work, threads, "bionj-spr", aa,
              ["-threads-level", "4", "-sprlength", "1", "-bionj", "-noml"])
        ties = work / "ties.fa"
        ties.write_text("".join(f">t{i}\n{'A' * i}C{'A' * (15 - i)}\n" for i in range(16)))
        check(binary, work, threads, "ties", ties, ["-nt", "-slow", "-seed", "987"])


if __name__ == "__main__":
    main()
