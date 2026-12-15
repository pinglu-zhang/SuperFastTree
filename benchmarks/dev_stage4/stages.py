"""Score the ordered tree stream produced by the existing -log option on gpu1."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
build = here.parents[2] / 'build_dev'
panel = Path('/dev/shm/sft_large_panel')
scratch = Path('/dev/shm/sft_large_work/stage4')
rows = []
for case, suite in [('sg_rep_03_SG018', 'lucaprot'), ('t1_77k_std', 'rvmt')]:
    path = scratch / (case + '.rounds')
    if not path.exists():
        continue
    seq = []
    with path.open('rb') as stream:
        for line in stream:
            key, sep, tree = line.partition(b'\t')
            if not re.fullmatch(rb'NJ|ME_NNI\d+|ME_SPR\d+|ME_Lengths|ML_NNI\d+', key) or not tree.endswith(b';\n'):
                continue
            name = key.decode()
            temp = scratch / f'{case}.{name}.nwk'
            temp.write_bytes(tree)
            cached = temp.with_suffix('.json')
            if not cached.exists():
                cached.write_bytes(subprocess.check_output([build / 's3/fast_score_unified',temp,panel / case,suite]))
            score = json.loads(cached.read_text())
            seq.append(dict(case=case, msa='S', stage='', iteration=name, **score,
                            snapshot_sha256=hashlib.sha256(tree).hexdigest()))
    if not seq:
        continue
    seq[0]['stage'] = 'NJ'
    spr = [i for i, row in enumerate(seq) if row['iteration'].startswith('ME_SPR')]
    if spr:
        seq[spr[0]-1]['stage'] = 'ME-NNI'
        seq[spr[-1]]['stage'] = 'ME-SPR'
    for row in seq:
        if row['iteration'] == 'ME_Lengths':
            row['stage'] = 'ME-final'
    if seq[-1]['iteration'].startswith('ML_NNI'):
        seq[-1]['stage'] = 'ML-NNI'
    rows.extend(seq)
for file, records in [('stage_diag.tsv',[r for r in rows if r['stage']]), ('rounds.tsv',rows)]:
    with (here / file).open('w') as f:
        out = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        out.writeheader()
        out.writerows(records)
