"""Package Release builds from a Windows CMake toolchain."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

binary = "superFastTree"
variants = {
    "OpenMP": [],
    "OpenMP-AVX2": ["-DUSE_AVX2=ON"],
    "OpenMP-AVX512": ["-DUSE_AVX512=ON"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    version = parser.parse_args().version
    if not version or any(c not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-_" for c in version):
        parser.error("invalid version")
    source = Path(__file__).resolve().parents[1]
    for name, options in variants.items():
        with tempfile.TemporaryDirectory() as td:
            build = Path(td) / "build"
            release = Path(td) / "release"
            release.mkdir()
            subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                            *options], check=True)
            subprocess.run(["cmake", "--build", build, "--config", "Release",
                            "--target", binary], check=True)
            exe = binary + ".exe"
            target = build / "Release" / exe
            shutil.copy2(target if target.is_file() else build / exe, release)
            for doc in ("README.md", "LICENSE"):
                shutil.copy2(source / doc, release)
            shutil.make_archive(f"{binary}-{version}-Win64-{name}", "zip", release)


if __name__ == "__main__":
    main()
