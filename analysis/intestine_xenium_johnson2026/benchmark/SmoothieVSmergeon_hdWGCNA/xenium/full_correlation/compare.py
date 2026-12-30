from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[4] / 'hippocampus_mergeon_spatial'))
from analyze import expression_graph, kruskal, candidates, select_optimal_components, gene_support, spatial_graph, moran

rows, audit, memberships = [], [], {}
for day in ['d54','d57']:
    src = out.parents[2] / 'official_results' / day
    data = np.load(src / 'counts.npz')
    cells = pd.read_csv(src / 'cells.csv', index_col='cell_id').loc[data['cell_ids']]
    x, r, knn = expression_graph(data['counts'].astype(float), 50)
    full = np.maximum(r, 0)
    np.fill_diagonal(full, 0)
    support, _ = gene_support(x)
    adj = spatial_graph(cells[['x_centroid','y_centroid']].to_numpy(), k=8, radius=200)
    old = json.loads((src/'modules.json').read_text())
    for graph, weights in [('k50', knn), ('full', full)]:
        tree = kruskal(sparse.csr_matrix(weights))
        if graph == 'k50':
            baseline = tree
        delta = np.abs(np.asarray(tree.height) - np.asarray(baseline.height))
        audit.append(dict(day=day,graph=graph,edges=np.count_nonzero(np.triu(weights,1)),
                          max_height_difference=np.nanmax(delta),changed_above_tol_1em12=np.sum(delta>1e-12),same_children=np.array_equal(tree.left,baseline.left) and np.array_equal(tree.right,baseline.right),
                          same_heights=np.array_equal(tree.height,baseline.height,equal_nan=True)))
        for lo,hi in [(5,50),(10,30)]:
            tab, index = candidates(tree,nmin=lo,nmax=hi,pmin=.001,bmin=.1)
            nodes, _, _ = select_optimal_components(tree,tab)
            members = {}
            for number,node in enumerate(nodes,1):
                idx = index.genes(node)
                name = f'C{number}'
                members[name] = data['genes'][idx].tolist()
                v = support[:,idx].mean(1)
                means = pd.Series(v,index=cells.index).groupby(cells.annotation).transform('mean')
                rows.append(dict(day=day,graph=graph,bounds=f'{lo}-{hi}',module=name,size=len(idx),
                                 Moran=moran(v,adj),eta2=np.var(means)/np.var(v)))
            memberships[f'{day}/{graph}/{lo}-{hi}'] = members
            print(day,graph,lo,hi,'matches prior gene sets:',members==old[f'mergeon_{lo}_{hi}'])
metrics = pd.DataFrame(rows)
metrics.to_csv(out/'modules.csv',index=False)
summary = []
for key, group in metrics.groupby(['day','graph','bounds']):
    for top, selected in [('off',group),('on',group.sort_values(['size','module'],ascending=[False,True]).head(3))]:
        summary.append([*key,top,len(selected),selected['size'].sum(),selected.Moran.mean(),selected.eta2.mean()])
table = pd.DataFrame(summary,columns=['day','graph','bounds','top3','modules','genes','Moran','eta2'])
table.to_csv(out/'comparison.csv',index=False)
pd.DataFrame(audit).to_csv(out/'graph_audit.csv',index=False)
(out/'gene_sets.json').write_text(json.dumps(memberships,indent=2))
print(pd.DataFrame(audit)); print(table.round(4))
