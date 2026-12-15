"""Extract complete ML round end records, and start records if progress printed them."""
import csv
import json
import re
import sys
from pathlib import Path
from queue_panel import here, work

root = Path(sys.argv[1]) if len(sys.argv) > 1 else work
columns = ['case','msa','backend','round','final','swaps','max_delta','log_lk','start_s','end_s',
           'observed_round_s','previous_end_to_start_s','end_to_end_s','run']
records = {}
with (here/'profiles/ml_rounds.tsv').open('w') as dst:
    writer = csv.DictWriter(dst, columns, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    for meta in sorted((root/'formal/logs').glob('*.json')):
        row = json.loads(meta.read_text())
        text = meta.with_suffix('.log').read_text()
        # Progress messages are rate limited and can skip the start of a short round.
        start = {i:float(t) for t,i in re.findall(
            r'([\d.]+) seconds: ML NNI round (\d+) of \d+, \d+ splits$', text, re.M)}
        ends = re.findall(r'^ML-NNI round (\d+): LogLk = (\S+) NNIs (\d+) max delta (\S+) Time ([\d.]+)(.*)$',
                          text, re.M)
        assert ends and [int(x[0]) for x in ends] == list(range(1,len(ends)+1)), meta
        key = (row['case'], row['msa'])
        values = [e[:4] for e in ends]
        assert records.setdefault(key, values) == values, meta
        previous = None
        for i,lk,swaps,delta,end,label in ends:
            a,b = start.get(i),float(end)
            writer.writerow(dict(case=key[0], msa=key[1], backend=row['backend'], round=i,
                final=int('(final)' in label), swaps=swaps, max_delta=delta, log_lk=lk,
                start_s=a, end_s=b, observed_round_s=None if a is None else f'{b-a:.2f}',
                previous_end_to_start_s=None if a is None or previous is None else f'{a-previous:.2f}',
                end_to_end_s=None if previous is None else f'{b-previous:.2f}', run=meta.stem))
            previous = b
print('Paired per-round NNI counts, max deltas and log likelihoods agree on all available pairs.')
