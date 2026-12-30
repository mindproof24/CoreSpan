from pathlib import Path
import json
import numpy as np,pandas as pd,anndata as ad
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import networkx as nx
root=Path(__file__).resolve().parent
base=root/'five_cluster_mergeon';out=base/'bounds_comparison/G07'
D=json.loads((out/'figure1_g07_atlas.html').read_text().split('const D=',1)[1].split(', core=',1)[0])
cells=np.array(D['cells']);act=pd.read_csv(out/'activity_10_30.csv.gz',dtype={'cell_id':str}).set_index('cell_id')
raw=ad.read_h5ad(root/'full_spatial_inventory/full_raw_genes.h5ad')
norm=pd.read_csv(base/'G07/gene_normalization_assignment.csv').set_index('gene')
ix=pd.Index(raw.var['name']).get_indexer(norm.index);assert min(ix)>=0
x=raw[act.index].X[:,ix].toarray().astype(float);x=np.clip(np.log1p(x*10000/x.sum(1)[:,None])/norm.positive_q99.values,0,1)
with PdfPages(out/'G07_component_cluster.pdf') as pdf:
 for k,c in enumerate(D['cores']):
  genes=c['genes']; expr=x[:,norm.index.get_indexer(genes)];assert np.allclose(expr.mean(1),cells[:,5+k],atol=.000006)
  e=np.array(c['edges']);pairs=e[:,:2].astype(int);graph=nx.Graph();graph.add_nodes_from(range(len(genes)));graph.add_edges_from(pairs);pos=np.array(list(nx.circular_layout(graph).values()))
  fig,axes=plt.subplots(5,3,figsize=(8,10));fig.subplots_adjust(top=.90,bottom=.08,hspace=.43,wspace=.12)
  fig.suptitle('G07 hippocampus-containing group  |  '+c['id'],fontsize=17)
  for j,title in enumerate(['Expression UMAP','Tissue core activity','Within-core gene network']):axes[0,j].set_title(title)
  for i,label in enumerate(D['labels']):
   mask=cells[:,4]==i
   for j in [0,1]:
    ax=axes[i,j];v=cells[:,2*j:2*j+2];ax.scatter(*v.T,s=.3,c='#dedede',rasterized=True);ax.scatter(*v[mask].T,s=.7,c=cells[mask,5+k] if j else D['colors'][i],**({'cmap':'inferno','vmin':0,'vmax':1} if j else {}),rasterized=True);ax.set_aspect('equal')
    if j:ax.invert_yaxis()
   axes[i,0].text(0,-.08,f'{i+1}  {label} ({D["ids"][i]})',transform=axes[i,0].transAxes,fontsize=8)
   ax=axes[i,2];ax.add_collection(LineCollection(pos[pairs],colors='#367393',linewidths=.08+2.8*(e[:,3+i]/D['max'])**1.35));ax.scatter(*pos.T,c=expr[mask].mean(0),cmap='inferno',vmin=0,vmax=1,s=14);ax.set_aspect('equal')
   for name,(u,v) in zip(genes,pos):ax.text(u*1.10,v*1.10,name,fontsize=4.8,ha='left' if u>=0 else 'right',va='center')
   for ax in axes[i]:ax.axis('off')
  fig.text(.08,.038,'Tissue and node colour: mean scaled expression (0–1). Edge width: cluster edge activity (shared scale).',fontsize=8)
  fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap='inferno'),cax=fig.add_axes([.38,.06,.2,.007]),orientation='horizontal',ticks=[0,1])
  pdf.savefig(fig);fig.savefig(out/f'g07_unfold_{k}.png',dpi=220);plt.close(fig)
