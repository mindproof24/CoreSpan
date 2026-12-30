from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[4]/'hippocampus_mergeon_spatial'))
from analyze import expression_graph,gene_support,spatial_graph,moran
rows=[]
for day in ['d54','d57']:
    src=root.parents[2]/'official_results'/day
    z=np.load(src/'counts.npz')
    obs=pd.read_csv(src/'cells.csv',index_col='cell_id').loc[z['cell_ids']]
    x,_,_=expression_graph(z['counts'].astype(float),50)
    p,_=gene_support(x)
    xy=obs[['x_centroid','y_centroid']].to_numpy()
    adj=spatial_graph(xy)
    assignments=pd.read_csv(root/f'{day}_modules.csv')
    assert set(assignments.gene)==set(z['genes'])
    groups=assignments.query('module>0').groupby('module')
    fig,axes=plt.subplots((len(groups)+2)//3,3,figsize=(10,3*((len(groups)+2)//3)),squeeze=False,layout='constrained')
    for ax in axes.flat: ax.axis('off')
    for ax,(name,g) in zip(axes.flat,groups):
        v=p[:,pd.Index(z['genes']).get_indexer(g.gene)].mean(1)
        means=pd.Series(v,index=obs.index).groupby(obs.annotation).transform('mean')
        I=moran(v,adj)
        eta=np.var(means)/np.var(v)
        rows.append([day,'CS-CORE',str(name),len(g),I,eta])
        ax.scatter(*xy.T,c=v,s=1,vmin=0,vmax=1,cmap='viridis')
        ax.invert_yaxis();ax.set_aspect('equal');ax.set_title(f'M{name} ({len(g)} genes)\nI={I:.3f}, η²={eta:.3f}')
    fig.savefig(root/f'{day}_maps.png',dpi=150);plt.close(fig)
metrics=pd.DataFrame(rows,columns=['day','method','module','genes','Moran','eta2'])
metrics.to_csv(root/'module_metrics.csv',index=False)
metrics=pd.concat([metrics,pd.read_csv(root.parent/'modules.csv')])
summary=[]
for (day,method),g in metrics.groupby(['day','method']):
    for k in [2,3,len(g)]:
        t=g.sort_values(['genes','module'],ascending=[False,True]).head(k)
        summary.append([day,method,k,len(t),t.genes.sum(),t.Moran.mean(),t.eta2.mean()])
pd.DataFrame(summary,columns=['day','method','requested_k','n','genes','Moran','eta2']).drop_duplicates().to_csv(root/'comparison.csv',index=False)
print(metrics.query("method=='CS-CORE'").round(4))
