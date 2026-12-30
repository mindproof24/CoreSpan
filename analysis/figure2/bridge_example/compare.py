"""Constructed module-boundary examples using exact sample correlations."""
from pathlib import Path
from itertools import combinations
import sys

import numpy as np
import pandas as pd
from scipy import sparse

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / 'expression_hierarchy_atlas'))
from hierarchy_algorithms import kruskal, average_linkage
from mergeon_core_atlas.core_components import candidates, select_optimal_components

genes = [f'G{k}' for k in range(1, 16)]
groups = np.repeat(list('ABC'), 5)
pairs = list(combinations(range(15), 2))
truth = {(i,j) for i,j in pairs if groups[i] == groups[j]}

# This tolerance applies only to the constructed S2 examples.
ZERO_ATOL = 1e-12


def expression(dense, bridge):
    # Structural labels are fixed before introducing cross-group correlations.
    target = np.where(groups[:,None] == groups[None,:], .60, 0.0)
    np.fill_diagonal(target, 1.)
    if dense:
        target[:5,5:10] = target[5:10,:5] = .36
    else:
        target[4,5] = target[5,4] = .42
    target[9,10] = target[10,9] = bridge
    noise = np.random.default_rng(42).normal(size=(40,15))
    basis, _ = np.linalg.qr(noise - noise.mean(axis=0))
    values = basis @ np.linalg.cholesky(target).T
    values = (values-values.min()) / np.ptp(values)
    np.testing.assert_allclose(np.corrcoef(values.T),target,rtol=0,atol=ZERO_ATOL)
    return pd.DataFrame(values, columns=genes)

def compare(case, data):
    corr = data.corr().to_numpy()
    # Suppress rounding residuals after CSV round-trip before either method runs.
    corr[np.abs(corr) < ZERO_ATOL] = 0.0
    graph = np.maximum(corr,0)
    np.fill_diagonal(graph,0)
    records = pd.DataFrame([dict(source=genes[i],target=genes[j],
        pearson=corr[i,j],within_group=(i,j) in truth) for i,j in pairs])
    rows = []
    for method,build in [('CoreSpan',kruskal),('Average linkage',average_linkage)]:
        tree = build(sparse.csr_matrix(graph))
        table,index = candidates(tree,5,50,.001,.1)
        selected,labels,total = select_optimal_components(tree,table)
        predicted = {(i,j) for i,j in pairs if graph[i,j]>0 and labels[i]>=0 and labels[i]==labels[j]}
        records[method] = [(i,j) in predicted for i,j in pairs]
        tp = len(predicted & truth)
        fp = len(predicted - truth)
        rows.append(dict(case=case,method=method,groups=' | '.join(
            ' '.join(genes[i] for i in sorted(index.genes(u))) for u in selected),
            root=tree.height[tree.root],score=total,TP=tp,FP=fp,FN=len(truth-predicted),
            TN=len(pairs)-len(truth|predicted),precision=tp/len(predicted) if predicted else np.nan))
    return rows,records

if __name__ == '__main__':
    results = []
    for case,dense,bridge in [('dense_cross',True,.32),('weak_bridge',True,.08),('single_cross',False,.08)]:
        path = OUT / f'{case}_expression.csv'
        expression(dense,bridge).to_csv(path,index=False)
        rows,records = compare(case,pd.read_csv(path))
        records.to_csv(OUT/f'{case}_pairs.csv',index=False,float_format='%.8g')
        results.extend(rows)
    summary = pd.DataFrame(results).round(6)
    print(summary.to_string(index=False))
    expected_fp = {"dense_cross": (0, 25), "weak_bridge": (25, 25), "single_cross": (1, 0)}
    for case, expected in expected_fp.items():
        scores = summary[summary.case == case].set_index("method").loc[["CoreSpan", "Average linkage"]]
        np.testing.assert_array_equal(scores.TP, [30, 30])
        np.testing.assert_array_equal(scores.FP, expected)
    summary.to_csv(OUT/'summary.csv',index=False)
