"""Reproduce Supplementary Table S1 from the Figure 3 inputs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[4] / 'hippocampus_mergeon_spatial'))
from analyze import expression_graph, kruskal, candidates, select_optimal_components

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inputs', type=Path, required=True, help='Path to official_results containing d54 and d57 counts.npz and modules.json')
inputs = parser.parse_args().inputs
rows = []
for day in ['d54', 'd57']:
    src = inputs / day
    data = np.load(src / 'counts.npz')
    counts = data['counts'].astype(float)
    old = json.loads((src / 'modules.json').read_text())
    for k in [None, 5, 10, 20, 30, 50, 100]:
        _, corr, w = expression_graph(counts, k or counts.shape[1]-1)
        if k is None:
            w = np.maximum(corr, 0)
            np.fill_diagonal(w, 0)
        tree = kruskal(sparse.csr_matrix(w))
        edges = np.count_nonzero(np.triu(w, 1))
        if k is None:
            ref, total, baseline = tree, edges, {}
        children = all(np.array_equal(getattr(tree, key), getattr(ref, key))
                       for key in ['left', 'right', 'kind'])
        delta = np.nanmax(np.abs(np.asarray(tree.height) - ref.height)) if children else np.nan
        row = dict(day=day, k=k or 'full', edges=edges, reduction_pct=100*(total-edges)/total,
                   same_children=children, max_height_delta=delta)
        for lo, hi in [(5, 50), (10, 30)]:
            tab, idx = candidates(tree, nmin=lo, nmax=hi, pmin=.001, bmin=.1)
            nodes, _, _ = select_optimal_components(tree, tab)
            sets = sorted(sorted(data['genes'][idx.genes(n)].tolist()) for n in nodes)
            label = f'{lo}_{hi}'
            if k is None:
                baseline[label] = sets
                assert sets == sorted(sorted(v) for v in old['mergeon_'+label].values())
            row['sizes_'+label] = '/'.join(map(str, sorted(map(len, sets))))
            row['same_'+label] = sets == baseline[label]
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(out / 'k_sensitivity.csv', index=False)
print(df.to_string(index=False))
