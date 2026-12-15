#!/usr/bin/env bash
# Private extraction only, using the gpu1 Ubuntu 22.04 package index.
set -eu
t=$(realpath ../build_dev)/s4/tools
mkdir -p "$t"
cd "$t"
apt-get download linux-tools-5.15.0-208 libelf1 libdw1 libunwind8 libslang2 libnuma1
for pkg in ./*.deb; do dpkg-deb -x "$pkg" .; done
cat >perf <<'PERF'
#!/bin/bash
dir=$(dirname "$0")/usr/lib
export LD_LIBRARY_PATH=$dir/x86_64-linux-gnu:$LD_LIBRARY_PATH
exec "$dir"/linux-tools-*/perf "$@"
PERF
chmod +x perf
./perf --version
