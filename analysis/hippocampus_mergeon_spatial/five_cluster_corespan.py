"""Disjoint spatial-contact groups of five original clusters, then CoreSpan.
Spatial partition is a reproducible heuristic, NOT anatomical atlas registration.
"""
from pathlib import Path
import sys
import json, time, resource, html
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corespan import expression_graph, gene_support, kruskal, candidates, select_optimal_components

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'five_cluster_mergeon'
OUT.mkdir(exist_ok=True)
start=time.perf_counter()
config=dict(spatial_neighbors=20,max_distance_um=50,group_size=5,group_restarts=100,
            seed=42,gene_knn=50,min_genes=5,max_genes=50,persistence_min=.001,balance_min=.1,
            score='size * persistence (linear)',exclude_singleton_attachment=True,
            activity='mean clip(log1p(total-normalized counts)/within-group positive q99,0,1)',
            note='Groups are sets of original expression clusters, not contiguous anatomical ROIs. Gene modules may overlap across groups; cell/cluster membership cannot.')
(OUT/'config.json').write_text(json.dumps(config,indent=2))
a=ad.read_h5ad(ROOT/'full_spatial_inventory/full_raw_genes.h5ad')
xy=np.asarray(a.obsm['spatial']); labels=a.obs.gene_expression_graphclust.astype(int).to_numpy()-1
assert set(labels)==set(range(50))
# Union spatial kNN, restricted to 50 micrometers; deduplicate undirected pairs.
dist,near=cKDTree(xy).query(xy,k=21,workers=2)
rows=np.repeat(np.arange(len(xy)),20)
cols=near[:,1:].ravel()
ds=dist[:,1:].ravel()
valid=(ds<=50)&(rows!=cols)
pairs=np.unique(np.sort(np.column_stack([rows[valid],cols[valid]]),axis=1),axis=0)
u,v=labels[pairs[:,0]],labels[pairs[:,1]]
contacts=np.zeros((50,50),dtype=np.int64)
np.add.at(contacts,(u,v),1); np.add.at(contacts,(v,u),1)
degree=contacts.sum(1)
affinity=contacts/np.sqrt(np.maximum(degree[:,None]*degree[None,:],1))
np.fill_diagonal(affinity,0)
pd.DataFrame(contacts,index=np.arange(1,51),columns=np.arange(1,51)).to_csv(OUT/'spatial_contacts.csv')
pd.DataFrame(affinity,index=np.arange(1,51),columns=np.arange(1,51)).to_csv(OUT/'normalized_contact_affinity.csv')

def partition(A, seed):
    rng=np.random.default_rng(seed); left=set(range(len(A))); groups=[]
    while left:
        first=int(rng.choice(sorted(left))); g=[first]; left.remove(first)
        while len(g)<5:
            nxt=max(sorted(left),key=lambda j: (A[j,g].sum(),-j))
            g.append(nxt); left.remove(nxt)
        groups.append(g)
    # Deterministic best improving cross-group swaps preserve exact size five.
    for iteration in range(200):
        best=(1e-12,None)
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                for x in groups[i]:
                    for y in groups[j]:
                        gi=[z for z in groups[i] if z!=x]; gj=[z for z in groups[j] if z!=y]
                        gain=A[y,gi].sum()+A[x,gj].sum()-A[x,gi].sum()-A[y,gj].sum()
                        if gain>best[0]: best=(gain,(i,j,x,y))
        if best[1] is None: break
        i,j,x,y=best[1]; groups[i].remove(x);groups[i].append(y);groups[j].remove(y);groups[j].append(x)
    score=sum(A[np.ix_(g,g)].sum()/2 for g in groups)
    return score,groups

results=[partition(affinity,42+i) for i in range(100)]
def all_connected(groups):
    return all(connected_components(sparse.csr_matrix(contacts[np.ix_(g,g)]>0),directed=False)[0]==1 for g in groups)
feasible=[result for result in results if all_connected(result[1])]
if not feasible:
    raise RuntimeError('No fully connected five-cluster partition found; do not silently use disconnected groups')
best_score,groups=max(feasible,key=lambda v:v[0])
groups=sorted([sorted(g) for g in groups],key=lambda g:min(g))
assert sorted(sum(groups,[]))==list(range(50)) and all(len(g)==5 for g in groups)
pd.DataFrame({'seed':np.arange(42,142),'objective':[v[0] for v in results],'all_groups_connected':[all_connected(v[1]) for v in results]}).to_csv(OUT/'partition_restarts.csv',index=False)
group_id=np.zeros(len(a),int); summary=[]; module_rows=[]
symbols=a.var['name'].to_numpy()
excluded=pd.Series(symbols).str.match(r'(?i)^(mt-|rpl|rps)').to_numpy()|np.isin(np.char.upper(symbols.astype(str)),['RACK1','EEF1A1'])
annotations=pd.read_csv(ROOT/'anatomy_annotation/cluster_annotations.csv').set_index('cluster')
gene_list=[]
for number,g in enumerate(groups,1):
    name=f'G{number:02d}'; directory=OUT/name;directory.mkdir(exist_ok=True)
    mask=np.isin(labels,g); group_id[mask]=number
    raw=a.X[mask].toarray().astype(float)
    keep=(raw.var(0)>1e-12)&~excluded
    genes=symbols[keep]; raw=raw[:,keep]
    logexpr,r,w=expression_graph(raw,50)
    tree=kruskal(sparse.csr_matrix(w))
    table,idx=candidates(tree,nmin=5,nmax=50,pmin=.001,bmin=.1)
    selected,assigned,total_selection_score=select_optimal_components(tree,table)
    table['selected']=table.node_id.isin(selected);table.to_csv(directory/'tree_candidates.csv',index=False)
    sparse.save_npz(directory/'expression_graph.npz',sparse.csr_matrix(w))
    modules={f'C{i+1}':genes[idx.genes(node)].tolist() for i,node in enumerate(selected)}
    (directory/'modules.json').write_text(json.dumps(modules,indent=2))
    p,q=gene_support(logexpr)
    activity=pd.DataFrame({c:p[:,np.isin(genes,gs)].mean(1) for c,gs in modules.items()},index=a.obs_names[mask])
    activity.index.name='cell_id';activity.to_csv(directory/'activity.csv.gz')
    pd.DataFrame({'gene':genes,'positive_q99':q,'component_index':assigned}).to_csv(directory/'gene_normalization_assignment.csv',index=False)
    activity.assign(cluster=labels[mask]+1).groupby('cluster').mean().to_csv(directory/'cluster_mean_activity.csv')
    # Every selected node must equal a component at its own birth threshold.
    for node in selected:
        descendants=idx.genes(node)
        _,membership=connected_components(sparse.csr_matrix((w>0)&(w>=tree.height[node]-1e-12)),directed=False)
        recovered=np.flatnonzero(membership==membership[descendants[0]])
        assert set(recovered)==set(descendants), 'Selected module disagrees with threshold connectivity'
    for c,gs in modules.items():
        module_rows.append(dict(group=name,component=c,n_genes=len(gs),genes=';'.join(gs)))
    ncc=connected_components(sparse.csr_matrix(contacts[np.ix_(g,g)]>0),directed=False)[0]
    summary.append(dict(group=name,clusters=','.join(str(z+1) for z in g),n_cells=int(mask.sum()),n_genes=len(genes),modules=len(modules),module_sizes=','.join(str(len(v)) for v in modules.values()),total_selection_score=total_selection_score,contact_graph_components=ncc,within_affinity=float(affinity[np.ix_(g,g)].sum()/2)))
    fig,axes=plt.subplots(max(1,int(np.ceil(len(modules)/3))),3,figsize=(17,5*max(1,int(np.ceil(len(modules)/3)))),squeeze=False)
    for ax in axes.flat:ax.set_visible(False)
    for ax,(c,gs) in zip(axes.flat,modules.items()):
        ax.set_visible(True); ax.scatter(*xy.T,s=.1,c='#dedede',linewidths=0,rasterized=True)
        sc=ax.scatter(*xy[mask].T,c=activity[c],s=1,cmap='viridis',vmin=0,vmax=1,linewidths=0,rasterized=True)
        ax.set_aspect('equal');ax.invert_yaxis();ax.set_title(f'{name}/{c}: {len(gs)} genes')
        fig.colorbar(sc,ax=ax,shrink=.7,label='Within-group normalized activity')
    if not modules:
        axes.flat[0].set_visible(True);axes.flat[0].text(.1,.5,'No eligible antichain component',transform=axes.flat[0].transAxes)
    fig.suptitle(f'{name}: clusters '+','.join(str(z+1) for z in g));fig.tight_layout()
    fig.savefig(directory/'activity_panorama.png',dpi=150);plt.close(fig)
    print(name,summary[-1],flush=True)

summary=pd.DataFrame(summary);summary.to_csv(OUT/'group_summary.csv',index=False)
pd.DataFrame(module_rows).to_csv(OUT/'component_genes.csv',index=False)
cells=a.obs[['x_centroid','y_centroid','gene_expression_graphclust']].copy();cells['spatial_group']=group_id;cells.to_csv(OUT/'cell_groups.csv.gz')
lookup=[]
for i,g in enumerate(groups,1):
    for k in g:lookup.append(dict(group=f'G{i:02d}',cluster=k+1,**annotations.loc[k+1,['cell_type_candidate','region_candidate']].to_dict()))
pd.DataFrame(lookup).to_csv(OUT/'group_cluster_annotations.csv',index=False)
fig,axes=plt.subplots(5,2,figsize=(17,22))
for i,ax in enumerate(axes.flat,1):
    mask=group_id==i; ax.scatter(*xy.T,s=.08,c='#dddddd',linewidths=0,rasterized=True)
    for k in groups[i-1]:
        m=labels==k;ax.scatter(*xy[m].T,s=.45,linewidths=0,label=str(k+1),rasterized=True)
    ax.set_title(f'G{i:02d} — {mask.sum():,} cells');ax.set_aspect('equal');ax.invert_yaxis();ax.legend(title='Original clusters',markerscale=4,fontsize=7)
fig.tight_layout();fig.savefig(OUT/'spatial_groups.png',dpi=140);plt.close(fig)
links=''.join(f'<section><h2>{r.group}: clusters {r.clusters}</h2><p>{r.n_cells} cells; {r.modules} components; sizes {r.module_sizes}</p><a href="{r.group}/modules.json">Genes</a> | <a href="{r.group}/cluster_mean_activity.csv">Cluster mean activities</a><br><img loading="lazy" src="{r.group}/activity_panorama.png" style="width:100%"></section>' for r in summary.itertuples())
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Five-cluster CoreSpan</title><style>body{font:16px sans-serif;max-width:1400px;margin:30px auto}section{border-top:1px solid #ccc;margin-top:30px}</style><h1>Disjoint five-cluster spatial contact groups</h1><p>Exploratory graph partition, not anatomical regions. All 50 clusters and 162,033 cells used exactly once. Each group has an independent gene hierarchy. Component IDs and q99 activity normalization are local to each group; colors are not absolute cross-group expression comparisons. Grey points are outside the group, not zero activity.</p><a href="group_summary.csv">Summary</a> | <a href="group_cluster_annotations.csv">Candidate annotations</a><br><img src="spatial_groups.png" style="width:100%">'+links)
(OUT/'run_summary.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,n_cells=len(a),groups=len(groups),modules=len(module_rows),partition_score=float(best_score),all_clusters_once=True,all_cells_once=bool((group_id>0).all())),indent=2))
