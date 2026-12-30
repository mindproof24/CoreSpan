"""Figure 1 from the archived G07 10–30-gene analysis."""
from pathlib import Path
import json

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from umap import UMAP

root = Path(__file__).resolve().parent
base = root / 'five_cluster_mergeon'
out = base / 'bounds_comparison/G07'
modules = json.loads((out/'modules_10_30.json').read_text())
activities = pd.read_csv(out/'activity_10_30.csv.gz', dtype={'cell_id':str}).set_index('cell_id',verify_integrity=True)
cells = pd.read_csv(base/'cell_groups.csv.gz',dtype={'cell_id':str}).set_index('cell_id',verify_integrity=True)
cells = cells[cells.spatial_group == 7].loc[activities.index]
adata = ad.read_h5ad(root/'full_spatial_inventory/full_raw_genes.h5ad',backed='r')
norm = pd.read_csv(base/'G07/gene_normalization_assignment.csv').set_index('gene')
counts = adata[activities.index].X.toarray()[:,pd.Index(adata.var['name']).get_indexer(norm.index)].astype(float)
assert norm.index.isin(adata.var['name']).all()
adata.file.close()
x = np.log1p(counts*1e4/counts.sum(axis=1,keepdims=True))
p = np.minimum(x/norm.positive_q99.to_numpy(),1)
graph = sparse.load_npz(base/'G07/expression_graph.npz').toarray()
xy = cells[['x_centroid','y_centroid']].to_numpy()
clusters = cells.gene_expression_graphclust.to_numpy()
names = {13:'DG granule',15:'Microglia',20:'Astrocyte',27:'CA1 pyramidal',42:'CA3 pyramidal'}
colors = ['#0072B2','#B94224','#00846B','#9863AD','#9D7400']
assert set(clusters)==set(names) and len(clusters)==15048
umap_path = out/'figure1_g07_umap.csv.gz'
if umap_path.exists():
    cached = pd.read_csv(umap_path,dtype={'cell_id':str}).set_index('cell_id').loc[activities.index]
    np.testing.assert_array_equal(cached.cluster,clusters)
    emb = cached[['UMAP1','UMAP2']].to_numpy()
else:
    pcs = PCA(n_components=30,svd_solver='randomized',random_state=42).fit_transform(x.astype('float32'))
    emb = UMAP(n_neighbors=15,min_dist=.3,random_state=42,n_jobs=1).fit_transform(pcs)
    assert np.isfinite(emb).all()
    pd.DataFrame(dict(cluster=clusters,UMAP1=emb[:,0],UMAP2=emb[:,1]),index=activities.index).to_csv(umap_path)
metrics = pd.read_csv(base/'bounds_comparison/component_metrics.csv')
metrics = metrics[(metrics.group=='G07') & (metrics.bounds=='10–30')].set_index('component')
edges = []
panels = []
for core,genes in modules.items():
    idx = norm.index.get_indexer(genes)
    v = p[:,idx]
    np.testing.assert_allclose(v.mean(1),activities[core],atol=1e-10)
    ref = graph[np.ix_(idx,idx)]
    a,b = np.where(np.triu(ref,1)>0)
    r = ref[a,b]
    np.testing.assert_allclose(r,np.corrcoef(x[:,idx],rowvar=False)[a,b],atol=1e-8)
    means = activities[core].groupby(clusters).mean()
    low,high = means.idxmin(),means.idxmax()
    weights = {}
    vertices = {}
    for c in names:
        vc = v[clusters==c]
        vertices[c] = vc.mean(axis=0)
        weights[c] = r*(vc.T@vc/len(vc))[a,b]
    panels.append((genes,a,b,low,high,weights,vertices))
    for i,j,k,w in zip(range(len(a)),a,b,r):
        edges.append(dict(core=core,source=genes[j],target=genes[k],reference_r=w,
                          **{f'activity_cluster_{c}':weights[c][i] for c in names}))
pd.DataFrame(edges).to_csv(out/'figure1_g07_edges.csv',index=False)
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
# Write the standalone G07 viewer before embedding a browser capture of its default view.
from matplotlib.colors import to_hex
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--html-only',action='store_true')
args=parser.parse_args()
group_order=list(names)
display_idx=np.array([group_order.index(c) for c in clusters])
viewer_networks=[]
for number,(genes,a,b,lo,hi,weights,vertices) in enumerate(panels,1):
    pooled=np.average([weights[c] for c in group_order],axis=0,weights=[sum(clusters==c) for c in group_order])
    edge_array=np.column_stack([a,b,pooled,*[weights[c] for c in group_order]])
    viewer_networks.append(dict(id=f'C{number}',genes=genes,edges=edge_array.round(6).tolist()))
payload=dict(labels=list(names.values()),ids=group_order,colors=colors,
    cells=np.column_stack([emb,xy,display_idx,activities]).round(5).tolist(),
    centres=[np.median(emb[clusters==c],axis=0).tolist() for c in group_order],
    palette=[to_hex(plt.cm.inferno(i/255)) for i in range(256)],cores=viewer_networks,
    max=max(np.max(e[2:]) for n in viewer_networks for e in n['edges']))
html=(root/'g07_atlas_template.html').read_text().replace('__PAYLOAD__',json.dumps(payload,separators=(',',':')))
(out/'figure1_g07_atlas.html').write_text(html)
if args.html_only:
    raise SystemExit
fig=plt.figure(figsize=(10,10.4))
gs=fig.add_gridspec(3,1,height_ratios=[1,.68,1.27],left=.05,right=.958,bottom=.068,top=.966,hspace=.23)
ax=fig.add_subplot(gs[0])
ax.imshow(plt.imread(out/'figure1_g07_atlas_view.png'));ax.set_axis_off()
ax.text(-.018,.98,'A',transform=ax.transAxes,ha='right',va='top',weight='bold',fontsize=11)
top=gs[1].subgridspec(1,3,wspace=.24)
for i in range(1,4):
    ax=fig.add_subplot(top[i-1])
    ax.set_aspect('equal');ax.set_axis_off()
    core=f'C{i}'
    score=activities[core].to_numpy()
    order=np.argsort(score)
    im=ax.scatter(*xy[order].T,c=score[order],s=.76,vmin=0,vmax=1,linewidths=0,cmap='inferno',rasterized=True)
    ax.invert_yaxis()
    ax.set_title(f'{chr(65+i)}   {core} · tissue activity',loc='left',weight='bold',fontsize=10,pad=5)
    m=metrics.loc[core]
    ax.text(.5,-.09,f'Moran’s I = {m.moran_I:.3f}    η² = {m.eta_squared:.3f}',transform=ax.transAxes,ha='center',va='top',fontsize=8.5)
    if i==1:
        left,bottom_y=xy[:,0].min(),xy[:,1].max()
        ax.plot([left,left+1000],[bottom_y,bottom_y],color='black',lw=2)
        ax.text(left,bottom_y-180,'1 mm',fontsize=8)
    if i==3:
        cb=fig.colorbar(im,cax=ax.inset_axes([1.02,.2,.032,.60]),ticks=[0,.5,1])
        cb.ax.tick_params(labelsize=7)
bottom=gs[2].subgridspec(2,3,wspace=.19,hspace=.32)
maximum=max(max(w[lo].max(),w[hi].max()) for _,_,_,lo,hi,w,_ in panels)
def width(w):
    return .08+3.2*(w/maximum)**1.35
for col,(genes,a,b,lo,hi,weights,vertices) in enumerate(panels):
    theta=np.pi/2-2*np.pi*np.arange(len(genes))/len(genes)
    pos=np.column_stack([np.cos(theta),np.sin(theta)])
    for row,c in enumerate((lo,hi)):
        ax=fig.add_subplot(bottom[row,col]);ax.set_aspect('equal');ax.set_axis_off()
        weight=weights[c]
        order=np.argsort(weight)
        segments=np.stack([pos[a[order]],pos[b[order]]],axis=1)
        color=plt.cm.Blues(.21+.76*(weight[order]/maximum)**.65)
        ax.add_collection(LineCollection(segments,linewidths=width(weight[order]),colors=color))
        ax.scatter(*pos.T,s=14,c=vertices[c],cmap='viridis',vmin=0,vmax=1,edgecolors='#314350',linewidth=.25,zorder=3)
        if row:
            for (xx,yy),gene in zip(pos,genes):
                ax.text(1.07*xx,1.085*yy,gene,ha='left' if xx>.05 else 'right' if xx<-.05 else 'center',va='center',fontsize=5.7)
        ax.set(xlim=(-1.63,1.63),ylim=(-1.2,1.2))
        if not row:
            ax.set_title(f'{chr(69+col)}   C{col+1} · {len(genes)} genes, {len(a)} edges',fontsize=9.5,weight='bold')
        ax.text(.5,-.02,('Highest' if row else 'Lowest')+f' mean core activity: cluster {c}\n{names[c]}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
fig.text(.06,.024,'Edge activity',weight='bold',fontsize=8)
for i,value in enumerate([.05,.15,.30]):
    xpos=.165+i*.085
    fig.add_artist(Line2D([xpos,xpos+.023],[.029,.029],transform=fig.transFigure,lw=width(value),color='#2166a2'))
    fig.text(xpos+.028,.024,f'{value:.2f}',fontsize=7.5)
fig.text(.47,.024,'Vertex activity',weight='bold',fontsize=8)
cax=fig.add_axes([.6,.026,.17,.009])
fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='viridis'),cax=cax,orientation='horizontal',ticks=[0,.5,1]).ax.tick_params(labelsize=7)
for ext in ['png','pdf']:
    fig.savefig(out/f'figure1_g07_panorama.{ext}',dpi=300)
print([(len(g),len(a),lo,hi) for g,a,b,lo,hi,_,_ in panels])
