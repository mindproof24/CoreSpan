"""Exploratory manual annotations: marker evidence + reviewed spatial panels.
Not atlas registration, reference label transfer, or validated anatomy.
Run cell by cell (# %%); original data and cluster labels remain unchanged.
"""
# %% Read raw counts and build reproducible evidence
from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'anatomy_annotation'
OUT.mkdir(exist_ok=True)
a = ad.read_h5ad(ROOT/'full_spatial_inventory/full_raw_genes.h5ad')
cl = a.obs.gene_expression_graphclust.astype(int)
x = a.X.astype(float)
total = np.asarray(x.sum(1)).ravel()
x = x.multiply((1e4/np.maximum(total,1))[:,None]).tocsr()
x.data = np.log1p(x.data)
global_mean = np.asarray(x.mean(0)).ravel()
evidence=[]
for k in range(1,51):
    mask=cl.eq(k).to_numpy()
    mean=np.asarray(x[mask].mean(0)).ravel()
    detected=np.asarray((a.X[mask]>0).mean(0)).ravel()
    evidence.extend(dict(cluster=k,gene=g,mean_log=float(m),difference=float(m-z),detected_fraction=float(d))
                    for g,m,z,d in zip(a.var['name'],mean,global_mean,detected))
ev=pd.DataFrame(evidence)
ev.to_csv(OUT/'cluster_gene_evidence.csv',index=False)

# %% Explicit editable annotation rules, not automated atlas-derived labels
rules={}
def assign(ids,celltype,markers,region='Unresolved / multi-region',basis='Marker-based cell class; anatomy not assigned'):
    for k in ids:
        rules[k]=dict(cell_type_candidate=celltype,marker_basis=markers,region_candidate=region,
                      rationale=basis,type_status='provisional marker-based',region_status='unresolved')
assign([1,11,19,24,50],'Oligodendrocyte-like','Sox10 Gjc3 Opalin')
assign([14,16,20,25,26,31,35,41],'Astrocyte','Aqp4 Slc39a12 Ntsr2 Rfx4 Acsbg1')
assign([6,29,32,36,38,43],'Endothelial-like','Cldn5 Pecam1 Kdr Adgrl4 Emcn')
assign([15,44,46,47],'Microglia','Siglech Trem2 Laptm5 Cd68 Spi1')
assign([17,34],'Meningeal / perivascular fibroblast-like','Dcn Col1a1 Aldh1a2 Igf2','Meningeal / vascular interfaces (candidate)','Collagen/ECM markers and surface/vascular spatial distribution')
assign([18],'Vascular / stromal mixed profile','Igf2 Dcn Cldn5 Pecam1','Vascular interfaces (candidate)','Endothelial and stromal markers coexist; do not infer doublets from cluster averages')
assign([21],'Ventricular-associated unresolved','Igf2 Slc13a4 Spag16','Ventricular interface (candidate)','Thin periventricular distribution; limited panel cannot resolve exact epithelial/stromal identity')
assign([22],'Ependymal / ciliated-like','Cd24a Spag16 Trp73','Ventricular lining (candidate)','Ciliated markers and thin ventricular-border distribution; not registered')
assign([49],'Stromal / myeloid mixed profile','Dcn Col1a1 Lyz2 Cd68','Meningeal / vascular interfaces (candidate)','ECM and myeloid markers coexist; unresolved identity')
assign([7,23],'GABAergic neuron-like','Gad1 Gad2','Distributed neuronal territories','GABAergic markers; cluster is not a unique anatomical region')
assign([45],'Pvalb GABAergic neuron-like','Pvalb Gad1 Gad2','Lateral subcortical territory (unresolved)','Restricted bilateral distribution; nucleus not assigned')
assign([8],'Striatal projection-neuron-like','Ppp1r1b Penk Meis2 Gad1 Gad2','Striatum (candidate)','Bilateral subcortical patches plus striatal projection-neuron markers')
assign([48],'Astrocytic / striatal mixed profile','Aqp4 Slc39a12 Ntsr2 Ppp1r1b Penk','Striatum-associated (candidate)','Spatially similar to cluster 8 but strong astrocyte markers; not called striatal neurons')
assign([3,33],'Telencephalic neuron-like','Bhlhe22 Bcl11b Cpne6','Cortical / pallial territory (unresolved)','Bilateral peripheral territories; exact cortical area/layer unresolved')
assign([4,9,10,12,40],'Cortical excitatory neuron-like','Satb2 Neurod6 Slc17a7','Cortex (candidate)','Peripheral laminar distribution and excitatory cortical markers; no exact layer assignment')
assign([5],'Deep cortical excitatory neuron-like','Neurod6 Fezf2 Tle4 Rprm','Deep cortex (candidate)','Inner cortical band and deep projection-neuron marker combination')
assign([2],'Slc17a6 Calb2 neuron-like','Slc17a6 Calb2','Diencephalic territory (unresolved)','Central territory; marker panel insufficient to distinguish nuclei reliably')
assign([28,30,37],'Thalamic glutamatergic neuron-like','Slc17a6 Nell1 Rnf152 Tmem163','Thalamus (candidate)','Central bilateral territory adjacent to hippocampus; exact nuclei unresolved')
assign([39],'Slc17a6 Syt6 neuron-like','Slc17a6 Syt6 Nwd2','Midline diencephalic / habenular candidate','Small bilateral midline population; habenula is a hypothesis requiring atlas registration')
assign([13],'DG granule neuron','Prox1 Bhlhe22 Calb1','DG','Prior InSTAnT mapping of graphclust 13; not newly independently validated')
assign([27],'CA1 pyramidal neuron','Wfs1 Pou3f1 Neurod6','CA1','Prior InSTAnT mapping of graphclust 27; not newly independently validated')
assign([42],'CA3 pyramidal neuron','Neurod6 Cpne4 Cabp7','CA3','Prior InSTAnT mapping of graphclust 42; not newly independently validated')
assert set(rules)==set(range(1,51))
for k,r in rules.items():
    if k in [13,27,42]:
        r['region_status']='published approximate cluster mapping'
    elif 'candidate' in r['region_candidate'].lower():
        r['region_status']='exploratory spatial inference; not atlas-registered'
    if 'mixed' in r['cell_type_candidate'] or 'unresolved' in r['cell_type_candidate']:
        r['type_status']='ambiguous; review required'
    top=ev[ev.cluster.eq(k)].nlargest(10,'difference')
    r.update(cluster=k,n_cells=int(cl.eq(k).sum()),top_enriched_genes='; '.join(top.gene),
             evidence_method='Mean log1p(count/total*10000) minus all-cell mean; descriptive, not DE significance',
             limitations='248-gene panel; cluster-level labels not individually validated; no atlas registration; no exact region boundary')
table=pd.DataFrame(rules.values()).sort_values('cluster').set_index('cluster')
table.to_csv(OUT/'cluster_annotations.csv')

# %% Cell-level lookup (inherited cluster candidates, not independent cell calls)
cells=a.obs[['x_centroid','y_centroid','gene_expression_graphclust']].copy()
for key in ['cell_type_candidate','region_candidate','type_status','region_status']:
    cells[key]=cl.map(table[key])
assert not cells.isna().any().any() and len(cells)==162033
cells.to_csv(OUT/'cell_annotations.csv.gz')
# Labels can be joined to any AnnData by these cell IDs; no duplicated count matrix.

# %% Overview by provisional cell class and by region candidate
xy=a.obsm['spatial']
for key in ['cell_type_candidate','region_candidate']:
    names=list(dict.fromkeys(table[key])); cmap=plt.get_cmap('tab20',len(names))
    fig,ax=plt.subplots(figsize=(17,10))
    for j,name in enumerate(names):
        mask=cells[key].eq(name).to_numpy()
        ax.scatter(*xy[mask].T,s=.45,color=cmap(j),linewidths=0,label=name,rasterized=True)
    ax.set_aspect('equal'); ax.invert_yaxis()
    ax.set(xlabel='x (µm)',ylabel='y (µm)',title=f'{key}: provisional labels, NOT atlas registration')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8,markerscale=5)
    fig.tight_layout(); fig.savefig(OUT/f'{key}.png',dpi=160); plt.close(fig)

# %% Readable 10-cluster pages, every cell retained as spatial background
for start in range(1,51,10):
    fig,axes=plt.subplots(5,2,figsize=(16,20))
    for k,ax in zip(range(start,start+10),axes.flat):
        mask=cl.eq(k).to_numpy(); r=rules[k]
        ax.scatter(*xy.T,s=.07,c='#dddddd',linewidths=0,rasterized=True)
        ax.scatter(*xy[mask].T,s=.6,c='#286c9c',linewidths=0,rasterized=True)
        ax.set_title(f'{k}: {r["cell_type_candidate"]}\n{r["region_candidate"]}\nMarkers: {r["marker_basis"]}',fontsize=9)
        ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Exploratory annotations — anatomy requires independent registration',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.98]); fig.savefig(OUT/f'clusters_{start:02d}_{start+9:02d}.png',dpi=130); plt.close(fig)
print(table[['cell_type_candidate','region_candidate','n_cells']].to_string())
