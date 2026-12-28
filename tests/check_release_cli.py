# SPDX-License-Identifier: GPL-3.0-only
"""Check the SuperFastTree CLI, NEXUS selection, starting trees and output handling."""

import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    for flag in ("--help", "--version"):
        info = subprocess.run([binary, flag], check=True, capture_output=True, text=True, timeout=10)
        assert not info.stderr and "SuperFastTree 1.0.0" in info.stdout, info
        if flag == "--help":
            assert "superfasttree -nt" in info.stdout and "--version" in info.stdout, info
        else:
            assert len(info.stdout.splitlines()) == 1 and "based on VeryFastTree 4.0.5" in info.stdout, info

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def run(*args, fail=False):
            result = subprocess.run([binary, "-threads", "1", "-nt", *args],
                                    cwd=root, capture_output=True, text=True, timeout=60)
            if fail:
                assert result.returncode > 0 and "superfasttree: error:" in result.stderr, result
            else:
                assert result.returncode == 0, result
            return result.stdout

        data = {"Aa": "ACGTACGTACGT", "Bb": "ACGTACGTACGA",
                "Cc": "TCGTACGTACGA", "Dd": "TCGTAGGTACGA"}
        fa, nex = root / "input.fa", root / "case.nex"
        fa.write_text("".join(f">{key}\n{value}\n" for key, value in data.items()))
        def check_options(*args, valid=False):
            proc = subprocess.run([binary, "-threads", "1", *args, fa], cwd=root,
                                  capture_output=True, text=True, timeout=60)
            assert (proc.returncode == 0 if valid else proc.returncode > 0), proc
            if not valid:
                assert proc.stderr.startswith("superfasttree: error:"), proc
            return proc.stderr

        for flag in ("-close", "-refresh"):
            for value in ("0", "1", "0.4bad", "nan"):
                assert flag in check_options(flag, value)
        for value in ("0", "4", "bad"):
            assert "-mlacc" in check_options("-mlacc", value)
        assert "-cat" in check_options("-cat", "abc")
        for args in (("-nt", "-lg"), ("-nt", "-wag"), ("-lg", "-wag"), ("-gtr",),
                     ("-ext", "NONE", "-gpu-device", "0"), ("-gpu-device", "-1")):
            assert "superfasttree: error:" in check_options(*args)
        short_out = root / "short.nwk"
        proc = subprocess.run([binary, "-t", "1", "-nt", "-o", short_out, fa], cwd=root,
                              capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0 and short_out.read_text().strip().endswith(";"), proc
        assert "with CUDA" not in proc.stderr, proc.stderr

        # -gpu without a visible GPU (or in a CPU-only build) must warn and fall back cleanly to CPU
        env_nogpu = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES="")
        proc_gpu_fb = subprocess.run([binary, "-t", "1", "-nt", "-gpu", fa], cwd=root,
                                     env=env_nogpu, capture_output=True, text=True, timeout=60)
        assert proc_gpu_fb.returncode == 0 and proc_gpu_fb.stdout.strip() == short_out.read_text().strip(), proc_gpu_fb
        assert "falling back to CPU" in proc_gpu_fb.stderr, proc_gpu_fb

        # Lowercase RNA 'u' must match uppercase DNA 'T' without unknown-character warnings
        rna_fa = root / "rna_lower.fa"
        rna_fa.write_text("".join(f">{k}\n{v.lower().replace('t', 'u')}\n" for k, v in data.items()))
        proc_rna = subprocess.run([binary, "-t", "1", "-nt", rna_fa], cwd=root,
                                  capture_output=True, text=True, timeout=60)
        assert proc_rna.returncode == 0 and "Ignored unknown character u" not in proc_rna.stderr, proc_rna
        assert proc_rna.stdout.strip() == short_out.read_text().strip(), (proc_rna.stdout, short_out.read_text())

        # Unaligned FASTA error should clearly mention alignment requirement
        unaligned = root / "unaligned.fa"
        unaligned.write_text(">A\nACGTACGT\n>B\nACGT\n>C\nACGTAC\n>D\nACGTA\n")
        proc_unaligned = subprocess.run([binary, "-t", "1", "-nt", unaligned], cwd=root,
                                        capture_output=True, text=True, timeout=60)
        assert proc_unaligned.returncode > 0 and "aligned to equal length" in proc_unaligned.stderr, proc_unaligned
        for flag in ("-logdist", "-exactml", "-mlexact"):
            err = check_options("-nt", "-close", "0.7", "-refresh", "0.8",
                                "-mlacc", "3", flag, valid=True)
            assert "superfasttree: warning:" in err and flag in err and "deprecated" in err, err

        matrix = "".join(f"{key} {value}\n" for key, value in data.items())
        nex.write_text("#NEXUS\nBegin Data;\nDimensions ntax=4 nchar=12;\nFormat datatype=dna;\nMatrix\n"
                       + matrix + ";\nEnd;\nBegin Trees;\nTree First = [&U] ((Aa,Bb),Cc,Dd);\n"
                       "Tree Other = ((Aa,Cc),\nBb,Dd);\nEnd;\n")
        fixed = ["-nome", "-noml", "-nosupport", "-intree"]
        first = run(*fixed, "*", nex)
        assert all(label in first for label in data), first
        assert first == run(*fixed, "*fIrSt", nex)
        assert first != run(*fixed, "*OTHER", nex)
        run(*fixed, "*missing", nex, fail=True)
        run(*fixed, "*", fa, fail=True)
        tree = root / "start.nwk"
        run(*fixed, tree, fa, fail=True)
        for text in ("", "((Aa,Bb),Cc,Dd", "((Aa,Bb,Cc),Dd);", "(Aa,Bb,Cc,Dd);",
                     "((((((Aa,Bb),Cc),Dd))));", "((Aa,Bb),Cc);"):
            tree.write_text(text)
            run(*fixed, tree, fa, fail=True)
        tree.write_text("((Aa,Bb),Cc,Dd);")
        assert run(*fixed, tree, fa) == first

        original = fa.read_bytes()
        conflict_cases = [("-out", fa), ("-out", "file", "-log", "./file")]
        alias = root / "alias"
        try:
            alias.symlink_to(fa)
            conflict_cases.append(("-log", alias))
        except OSError:
            pass  # Unprivileged Windows hosts may disallow symlinks
        for args in conflict_cases:
            run(*args, fa, fail=True)
        assert fa.read_bytes() == original
        distances = root / "distances.txt"
        assert not run("-makematrix", "-out", distances, fa).strip()
        assert all(label in distances.read_text() for label in data)
        if Path("/dev/full").exists():
            for flag in ("-out", "-log"):
                run("-makematrix", flag, "/dev/full", fa, fail=True)


if __name__ == "__main__":
    main()
