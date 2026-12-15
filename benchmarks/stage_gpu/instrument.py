"""Add only the release phase timers to an unpacked 4eec615 source tree."""
from pathlib import Path
import sys

old = Path(sys.argv[1]) / "src"
current = Path(__file__).resolve().parents[2] / "src"
source = (current / "NeighbourJoining.h").read_text()
header = old / "NeighbourJoining.h"
text = header.read_text()
for start, end, anchor in [
    ("        void reportTimings()", "        Debug statistics()", "        Debug statistics()"),
    ("        struct PhaseTimer {", "#if USE_CUDA", "        Operations<Precision> operations;"),
]:
    code = source[source.index(start):source.index(end, source.index(start))]
    assert anchor in text
    text = text.replace(anchor, code + anchor)
header.write_text("#include <chrono>\n" + text)
path = old / "NeighbourJoining.tcc"
text = path.read_text()
for name, field in [("fastNJ", "nj"), ("DoNNI", "nni"), ("testSplitsML", "support"),
                    ("SPR", "me_spr"), ("setAllLeafTopHits", "top_hits"),
                    ("optimizeAllBranchLengths", "ml_len"), ("MLSiteLikelihoodsByRate", "site_lk"),
                    ("rescaleGammaLogLk", "gamma")]:
    signature = ("\n" if name == "rescaleGammaLogLk" else "::") + name + "("
    start = text.index("{", text.index(signature)) + 1
    target = "useML ? timing.ml_nni : timing.me_nni" if field == "nni" else "timing." + field
    text = text[:start] + "\n    PhaseTimer timer(" + target + ");" + text[start:]
path.write_text(text)
path = old / "VeryFastTreeImpl.tcc"
path.write_text(path.read_text().replace("            nj.printNJ(output,",
                                         "            if (options.verbose > 0) nj.reportTimings();\n"
                                         "            nj.printNJ(output,"))
