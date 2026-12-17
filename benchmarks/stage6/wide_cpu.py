"""Run a same-node wide CPU control and final build without changing search flags."""
from pathlib import Path
import json
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stage5'))
import panel

if __name__ == '__main__':
    x = Path(os.environ['x'])
    case = 'BoroA6'
    for backend, binaries in [('AVX512', ('s9', 'v7')), ('AVX2', ('v7', 's9'))]:
        for build in binaries:
            out = x/(build+'-wide')
            panel.run(str(x/build), out, case, backend, 16)
            folder = out/case/backend/'16'
            if backend == 'AVX2':
                (folder/'score.json').write_text(json.dumps(panel.score(case, folder))+'\n')
