#!/usr/bin/env bash
# Run against the GPFS release builds from the checkout root on gpu1.
set -eu
b=$(realpath ../build_dev)
for stage in s4 s5; do
    exe=$b/$stage/final/superFastTree
    {
        sha256sum "$exe"
        cuobjdump --dump-resource-usage "$exe" | c++filt | grep -A1 -E '::(optimizeNNI|testCenter|optimizeLengths|leafPairs|shortPairs|profilePairs)\('
    } > "$b/s5/$stage-registers.log"
done
sym=$(nm "$exe" | awk '/[0-9]scanFourE/ && /AVX512/ && /JoiningId/ {print $3;exit}')
objdump --disassemble="$sym" --no-show-raw-insn -M intel "$exe" > "$b/s5/scan-four.log"
grep -q 'vmulpd zmm' "$b/s5/scan-four.log"
