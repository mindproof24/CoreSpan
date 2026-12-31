"""Controlled 5–50 vs 10–30 comparison: reuse graph, cells and q99 exactly."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corespan import kruskal, candidates, select_optimal_components, spatial_graph, moran

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'five_cluster_mergeon'
OUT=BASE/'bounds_comparison'
OUT.mkdir(exist_ok=True)
a=ad.read_h5ad(ROOT/'full_spatial_inventory/full_raw_genes.h5ad')
groups=pd.read_csv(BASE/'cell_groups.csv.gz',index_col=0,dtype={'cell_id':str}).loc[a.obs_names]
previous=pd.read_csv(BASE/'projection_metrics.csv')
summary=pd.read_csv(BASE/'group_summary.csv')
rows=[];comparison=[]
for rec in summary.itertuples():
    name=rec.group; number=int(name[1:]); mask=groups.spatial_group.eq(number).to_numpy()
    ids=a.obs_names[mask]; labels=a.obs.loc[ids,'gene_expression_graphclust'].astype(int).to_numpy()
    norm=pd.read_csv(BASE/name/'gene_normalization_assignment.csv')
    names=a.var['name'].tolist(); indices=[names.index(g) for g in norm.gene]
    raw=a.X[mask][:,indices].toarray().astype(float)
    x=np.log1p(raw*1e4/np.maximum(raw.sum(1,keepdims=True),1))
    q=norm.positive_q99.to_numpy();p=np.clip(np.divide(x,q,out=np.zeros_like(x),where=np.isfinite(q)&(q>0)),0,1)
    w=sparse.load_npz(BASE/name/'expression_graph.npz');tree=kruskal(w)
    adj=spatial_graph(a.obsm['spatial'][mask])
    old=previous[previous.group.eq(name)]
    # Confirm the graph and score reproduce the prior 5–50 modules exactly.
    t0,i0=candidates(tree,nmin=5,nmax=50,pmin=.001,bmin=.1)
    s0,_,_=select_optimal_components(tree,t0)
    m0={f'C{i+1}':norm.gene.iloc[i0.genes(node)].tolist() for i,node in enumerate(s0)}
    assert m0==json.loads((BASE/name/'modules.json').read_text())
    for r in old.itertuples():
        rows.append(dict(group=name,bounds='5–50',component=r.component,n_genes=len(m0[r.component]),moran_I=r.moran_I,eta_squared=r.cluster_eta_squared,highest_mean_cluster=r.highest_mean_cluster))
    table,idx=candidates(tree,nmin=10,nmax=30,pmin=.001,bmin=.1)
    selected,assigned,score=select_optimal_components(tree,table)
    dest=OUT/name;dest.mkdir(exist_ok=True)
    table['selected']=table.node_id.isin(selected);table.to_csv(dest/'tree_candidates_10_30.csv',index=False)
    modules={f'C{i+1}':norm.gene.iloc[idx.genes(node)].tolist() for i,node in enumerate(selected)}
    (dest/'modules_10_30.json').write_text(json.dumps(modules,indent=2))
    activity=pd.DataFrame(index=ids); activity.index.name='cell_id'
    for component,genes in modules.items():
        v=p[:,norm.gene.isin(genes)].mean(1);activity[component]=v
        means={k:float(v[labels==k].mean()) for k in np.unique(labels)}
        ss=np.square(v-v.mean()).sum()
        eta=sum(np.sum(labels==k)*(m-v.mean())**2 for k,m in means.items())/ss if ss>0 else np.nan
        rows.append(dict(group=name,bounds='10–30',component=component,n_genes=len(genes),moran_I=moran(v,adj),eta_squared=eta,highest_mean_cluster=max(means,key=means.get)))
    activity.to_csv(dest/'activity_10_30.csv.gz')
    comparison.append(dict(group=name,clusters=rec.clusters,n_cells=rec.n_cells))
metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'component_metrics.csv',index=False)
wide=pd.DataFrame(comparison)
for bounds in ['5–50','10–30']:
    sub=metrics[metrics.bounds.eq(bounds)]
    for field in ['n_genes','moran_I','eta_squared']:
        mapping={g:', '.join(str(int(v)) if field=='n_genes' else f'{v:.3f}' for v in d[field]) for g,d in sub.groupby('group',sort=False)}
        wide[f'{bounds} {field}']=wide.group.map(mapping).fillna('—')
wide.to_csv(OUT/'comparison.csv',index=False)
page='<!doctype html><meta charset="utf-8"><title>Size bounds comparison</title><style>body{font:15px sans-serif;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}</style><h1>5–50 versus 10–30</h1><p>Each list follows local component order C1, C2, ... . Same cell groups, expression graph, linear score, q99 and spatial graph. Only minimum and maximum module size change. Moran I uses spatial kNN8 capped at 200 micrometers. Eta² uses the five original expression clusters, not independent anatomical truth. Dash means no selected component. Component IDs need not match across settings.</p>'+wide.to_html(index=False)+'<h2>Per-component metrics</h2>'+metrics.round(4).to_html(index=False)
(OUT/'index.html').write_text(page)
(OUT/'validation.json').write_text(json.dumps(dict(all_5_50_modules_reproduced=True,same_graphs=True,same_q99=True,only_changed='nmin=10,nmax=30',components_5_50=int((metrics.bounds=='5–50').sum()),components_10_30=int((metrics.bounds=='10–30').sum())),indent=2))
print(wide.to_string(index=False))
