"""Restore historical eta-squared and Moran diagnostics on five-cluster results.
Descriptive in-sample diagnostics, not independent anatomical validation.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corespan import spatial_graph, moran

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'five_cluster_mergeon'
a=ad.read_h5ad(ROOT/'full_spatial_inventory/full_raw_genes.h5ad')
groups=pd.read_csv(OUT/'cell_groups.csv.gz',index_col=0,dtype={'cell_id':str})
assert groups.index.is_unique and set(groups.index)==set(a.obs_names)
groups=groups.loc[a.obs_names]
xy=a.obsm['spatial']; all_metrics=[]; group_metrics=[]
for number in sorted(groups.spatial_group.unique()):
    name=f'G{number:02d}'; directory=OUT/name
    mask=groups.spatial_group.eq(number).to_numpy(); ids=a.obs_names[mask]
    activity=pd.read_csv(directory/'activity.csv.gz',index_col=0,dtype={'cell_id':str})
    assert activity.index.is_unique and set(activity.index)==set(ids)
    activity=activity.loc[ids]
    labels=a.obs.loc[ids,'gene_expression_graphclust'].astype(int)
    raw=a.X[mask]
    cov=np.column_stack([np.ones(len(ids)),np.log1p(np.asarray(raw.sum(1)).ravel()),np.asarray((raw>0).sum(1)).ravel()])
    # Same historical spatial_graph defaults: k=8, radius=200 micrometers.
    adjacency=spatial_graph(xy[mask])
    means=activity.assign(cluster=labels.to_numpy()).groupby('cluster').mean()
    metrics=[]
    for component in activity:
        v=activity[component].to_numpy(); grand=v.mean(); ss=np.square(v-grand).sum()
        between=sum(np.sum(labels.to_numpy()==k)*(means.loc[k,component]-grand)**2 for k in means.index)
        residual=v-cov@np.linalg.lstsq(cov,v,rcond=None)[0]
        rank=means[component].sort_values(ascending=False)
        metrics.append(dict(group=name,component=component,cluster_eta_squared=between/ss if ss>0 else np.nan,
            moran_I=moran(v,adjacency),moran_residual_depth_detected=moran(residual,adjacency),
            highest_mean_cluster=int(rank.index[0]),highest_mean_activity=float(rank.iloc[0]),
            second_mean_activity=float(rank.iloc[1]),top_minus_second=float(rank.iloc[0]-rank.iloc[1]),
            corr_log_total_counts=np.corrcoef(v,cov[:,1])[0,1],corr_detected_genes=np.corrcoef(v,cov[:,2])[0,1]))
    frame=pd.DataFrame(metrics);frame.to_csv(directory/'projection_metrics.csv',index=False);all_metrics.extend(metrics)
    corr=activity.corr();corr.to_csv(directory/'component_activity_correlations.csv')
    top=frame.highest_mean_cluster
    group_metrics.append(dict(group=name,components=len(frame),distinct_top_clusters=top.nunique(),
        repeated_top_count=len(top)-top.nunique(),top_cluster_coverage=top.nunique()/len(means),
        mean_cluster_eta_squared=frame.cluster_eta_squared.mean()))
    n=len(activity.columns);fig,axes=plt.subplots(max(1,int(np.ceil(n/3))),3,figsize=(17,5*max(1,int(np.ceil(n/3)))),squeeze=False)
    for ax in axes.flat: ax.set_visible(False)
    modules=json.loads((directory/'modules.json').read_text())
    for ax,row in zip(axes.flat,frame.itertuples()):
        ax.set_visible(True);ax.scatter(*xy.T,s=.1,c='#dedede',linewidths=0,rasterized=True)
        sc=ax.scatter(*xy[mask].T,c=activity[row.component],s=1,cmap='viridis',vmin=0,vmax=1,linewidths=0,rasterized=True)
        ax.set_aspect('equal');ax.invert_yaxis()
        ax.set_title(f'{name}/{row.component}: {len(modules[row.component])} genes\nCluster eta²={row.cluster_eta_squared:.3f}; Moran I={row.moran_I:.3f}\nTop cluster={row.highest_mean_cluster}; margin={row.top_minus_second:.3f}',fontsize=10)
        fig.colorbar(sc,ax=ax,shrink=.65)
    fig.tight_layout();fig.savefig(directory/'activity_panorama_metrics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(max(5,n*1.3),4))
    im=ax.imshow(means.to_numpy(),vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(n),means.columns);ax.set_yticks(range(len(means)),means.index)
    for i in range(len(means)):
        for j in range(n):ax.text(j,i,f'{means.iloc[i,j]:.2f}',ha='center',va='center',color='white' if means.iloc[i,j]<.5 else 'black')
    ax.set(ylabel='Original cluster',title=f'{name}: mean component activity')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(directory/'cluster_activity_heatmap.png',dpi=160);plt.close(fig)
metrics=pd.DataFrame(all_metrics);metrics.to_csv(OUT/'projection_metrics.csv',index=False)
diagnostics=pd.DataFrame(group_metrics);diagnostics.to_csv(OUT/'projection_matching_summary.csv',index=False)
sections=[]
for name in diagnostics.group:
    table=metrics[metrics.group.eq(name)]
    sections.append(f'<h2>{name}</h2><img src="{name}/activity_panorama_metrics.png"><img style="max-width:700px" src="{name}/cluster_activity_heatmap.png">'+table.round(3).to_html(index=False))
page='''<!doctype html><meta charset="utf-8"><title>Projection diagnostics</title><style>body{font:16px sans-serif;margin:30px auto;max-width:1450px}img{width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ccc}</style>
<h1>Component spatial projection: historical diagnostics</h1>
<p>Cluster eta² = between-cluster activity sum of squares / total sum of squares. Higher means better activity separation across the five original clusters, NOT exclusivity of components. Moran I measures local spatial autocorrelation. Residual Moran removes linear associations with log total counts and detected genes. Neither is independent anatomical validation: the original clusters and modules use the same expression data.</p>
<p>All measurements are descriptive in-sample; no significance claims. Each group uses its own q99 normalization. Grey cells are outside the group. Repeated top count counts components sharing the highest-mean cluster; it is not a full overlap score. Top cluster coverage depends on the number of components. Correlation CSVs provide complementary overlap diagnostics.</p>
<a href="index.html">Original overview</a> | <a href="projection_metrics.csv">All metrics CSV</a>
'''+diagnostics.round(3).to_html(index=False)+''.join(sections)
(OUT/'projection_metrics.html').write_text(page)
index=OUT/'index.html';text=index.read_text()
link='<p><a href="projection_metrics.html">Quantitative projection diagnostics: eta², Moran I, activity heatmaps</a></p>'
if link not in text: index.write_text(text.replace('<h1>',link+'<h1>',1))
assert metrics.cluster_eta_squared.between(-1e-10,1+1e-10).all()
assert len(metrics)==30
print(diagnostics.to_string(index=False))
