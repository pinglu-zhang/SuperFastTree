"""Verify inputs used by the split scorers independently of the Newick checks."""
import csv
import hashlib
from pathlib import Path
import os
import sys

from verify import table, PREV


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def truth_inputs():
    sys.path.insert(0, str(PREV))
    from viral import dataset
    data = Path(os.environ['data'])
    for r in table('inputs'):
        # collect_runs.py checks individual alignments. panel.py records
        # the reference hashes for each Zhou matrix and gene.
        if r['role'] == 'alignment':
            continue
        if r['role'] in ('taxonomy', 'GTDB'):
            path = data/'gtdb_r232'/r['file']
        else:
            base = dataset(r['case']+'T').parent
            if r['case'].startswith('rvmt') and r['role'] == 'annotations':
                base = base.parent
            path = base/r['file']
        assert path.stat().st_size == int(r['bytes']) and digest(path) == r['sha256']
        yield [r['case'], r['role'], path.name, r['bytes'], r['sha256']]
    root = Path('/projects/a02012502/buckets/zenith-a02012502/MUSCLE5-GPU')/'data/sim_phylo/lucaprot-twin-sim-v2.1/data'
    for name, location in (('lp161', 't3_global_species90_std'), ('lp510', 't3_global_510k_std')):
        for file in ('true_msa_f90.afa', 'true_tree.nwk', 'leaf_meta.tsv', 'backbone_splits.tsv'):
            path = root/location/file
            role = 'alignment' if file.endswith('.afa') else 'truth' if file.endswith('.nwk') else 'annotations'
            yield [name, role, file, path.stat().st_size, digest(path)]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    writer.writerow(['case', 'role', 'file', 'bytes', 'sha256'])
    writer.writerows(truth_inputs())
