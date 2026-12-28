# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end CUDA GPU verification for SuperFastTree (exits 77 if no GPU unless --require-gpu)."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(cmd, *, env=None, cwd=None):
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=120)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Path to unified CUDA-enabled superfasttree binary")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--require-gpu", action="store_true",
                        help="Fail instead of skipping (exit 77) if no compatible GPU is available")
    args = parser.parse_args()

    binary = args.binary.resolve(strict=True)
    repo_root = Path(__file__).resolve().parent.parent
    demo_aa = repo_root / "examples" / "demo_aligned.afa"

    ver = _run([str(binary), "--version"])
    if ver.returncode != 0:
        print(f"superfasttree --version failed: {ver.stderr}", file=sys.stderr)
        return 1
    if "CUDA" not in ver.stdout.upper():
        msg = f"{binary} was built without CUDA support: {ver.stdout.strip()}"
        print(msg, file=sys.stderr)
        return 1 if args.require_gpu else 77

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        aa_in = demo_aa if demo_aa.is_file() else (root / "aa.afa")
        if not aa_in.is_file():
            aa_in.write_text(
                ">Taxon_A1\nMKTLLVAVLLALVSAQPKLVGGHQARTGTPDSKIVYFDVE\n"
                ">Taxon_A2\nMKTLLVAVLL-ALVSAPKLIGGHQARTGTPDSKIVYFDVE\n"
                ">Taxon_B1\nMKTFLIAVLL-LVSAQPKLVGGHKARTGNPESKIVYYDVE\n"
                ">Taxon_B2\nMKTFLIAVLL-LVSAQPKLVGGHRARTGNPESKIVYYDIE\n"
                ">Taxon_C1\nMKTVLVVVLA-LVSAQPKLAGGHEVRAGTPDSRIVYFDIE\n"
                ">Taxon_C2\nMKTVLVVVLA-LVSAQPKLAGGHQVRAGTPDSRIVYFDIE\n",
                encoding="utf-8",
            )
        nt_in = root / "dna.afa"
        nt_in.write_text(
            ">S1\nACGTACGTACGTACGTACGTACGT\n"
            ">S2\nACGTACGTACGTACGTACGTACGA\n"
            ">S3\nTCGTACGTACGTACGTTCGTACGA\n"
            ">S4\nTCGTACGTACGTACGTTCGTACGC\n"
            ">S5\nTGGTACGTACGAACGTTCGAACGC\n"
            ">S6\nTGGTACGTACGAACGTTCGAACGG\n",
            encoding="utf-8",
        )

        # 1. CPU default check (must NOT invoke CUDA)
        cpu_nwk = root / "cpu_aa.nwk"
        p_cpu = _run([str(binary), "-lg", "-gamma", "-double-precision", "-t", str(args.threads),
                      "-o", str(cpu_nwk), str(aa_in)])
        assert p_cpu.returncode == 0 and cpu_nwk.read_text().strip().endswith(";"), p_cpu.stderr
        assert "with CUDA" not in p_cpu.stderr, f"Default run unexpectedly used CUDA:\n{p_cpu.stderr}"

        # 2. Protein GPU run (-gpu)
        gpu_nwk = root / "gpu_aa.nwk"
        p_gpu = _run([str(binary), "-lg", "-gamma", "-double-precision", "-t", str(args.threads),
                      "-gpu", "-o", str(gpu_nwk), str(aa_in)])
        assert p_gpu.returncode == 0 and gpu_nwk.read_text().strip().endswith(";"), p_gpu.stderr
        if "falling back to CPU" in p_gpu.stderr or "with CUDA" not in p_gpu.stderr:
            msg = "No compatible NVIDIA GPU available on this host for CUDA E2E test."
            print(msg, file=sys.stderr)
            return 1 if args.require_gpu else 77

        # 3. Nucleotide GPU run (-nt -gtr -gamma -gpu)
        gpu_nt = root / "gpu_nt.nwk"
        p_nt = _run([str(binary), "-nt", "-gtr", "-gamma", "-double-precision", "-t", str(args.threads),
                     "-gpu", "-o", str(gpu_nt), str(nt_in)])
        assert p_nt.returncode == 0 and gpu_nt.read_text().strip().endswith(";"), p_nt.stderr
        assert "with CUDA" in p_nt.stderr, p_nt.stderr

        # 4. Graceful CPU fallback when CUDA_VISIBLE_DEVICES="" or invalid -gpu-device
        env_nogpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        fb1_nwk = root / "fb1.nwk"
        p_fb1 = _run([str(binary), "-lg", "-gamma", "-double-precision", "-t", str(args.threads),
                      "-gpu", "-o", str(fb1_nwk), str(aa_in)], env=env_nogpu)
        assert p_fb1.returncode == 0 and "falling back to CPU" in p_fb1.stderr, p_fb1.stderr
        assert fb1_nwk.read_text().strip() == cpu_nwk.read_text().strip()

        fb2_nwk = root / "fb2.nwk"
        p_fb2 = _run([str(binary), "-lg", "-gamma", "-double-precision", "-t", str(args.threads),
                      "-gpu-device", "99", "-o", str(fb2_nwk), str(aa_in)])
        assert p_fb2.returncode == 0 and "falling back to CPU" in p_fb2.stderr, p_fb2.stderr
        assert fb2_nwk.read_text().strip() == cpu_nwk.read_text().strip()

    print("SuperFastTree CUDA E2E + CPU-default + fallback checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
