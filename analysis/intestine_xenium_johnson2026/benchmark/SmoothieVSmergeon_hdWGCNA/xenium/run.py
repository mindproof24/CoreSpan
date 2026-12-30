from pathlib import Path
import json, sys, subprocess
import numpy as np
import pandas as pd
from scipy import io,sparse
import anndata as ad
root=Path(__file__).resolve().parent
base=root.parent/'cerebellum'
sys.path.insert(0,str(base/'python_packages'))
sys.path.insert(0,str(root.parents[3]/'hippocampus_mergeon_spatial'))
from analyze import expression_graph,gene_support,spatial_graph,moran
import smoothie
import matplotlib.pyplot as plt

def run(day):
    src=root.parents[1]/'official_results'/day
    out=root/day
    data=out/'data'
    results=out/'results'
    for folder in (data,results):
        folder.mkdir(parents=True,exist_ok=True)
    z=np.load(src/'counts.npz')
    genes=pd.Index(z['genes'])
    counts=z['counts']
    obs=pd.read_csv(src/'cells.csv',index_col='cell_id').loc[z['cell_ids']]
    xy=obs[['x_centroid','y_centroid']].to_numpy()
    assert obs.index.is_unique and genes.is_unique and np.isfinite(xy).all()
    assert np.array_equal(obs.selected_total,counts.sum(1))
    io.mmwrite(data/'counts.mtx',sparse.coo_matrix(counts.T))
    pd.Series(genes).to_csv(data/'genes.txt',header=False,index=False)
    pd.DataFrame(xy,index=obs.index,columns=['x','y']).to_csv(data/'spots.csv')
    r=(base/'run_hdwgcna.R').read_text().splitlines()
    r[0]=f"root <- '{out}'"
    r[1]=r[1].replace("file.path(root,'Rlib')",repr(str(base/'Rlib')))
    script=out/'run_hd.R'
    script.write_text('\n'.join(r).replace("'cerebellum'",repr(day)).replace('scale.factor=1000)','scale.factor=10000)')+'\n')
    hdfile=results/'hdwgcna_modules.csv'
    if not hdfile.exists():
        with (out/'hd.log').open('w') as log:
            subprocess.run(['Rscript',str(script)],stdout=log,stderr=subprocess.STDOUT,check=True)
    x,_,_=expression_graph(counts.astype(float),50)
    a=ad.AnnData(sparse.csr_matrix(x.astype('float32')),obs=pd.DataFrame(index=obs.index),var=pd.DataFrame(index=genes))
    a.obsm['spatial']=xy
    sm=smoothie.run_parallelized_smoothing(a,False,30,100,num_processes=4,num_data_splits=8)
    assert sm.var_names.equals(genes) and set(sm.obs_names)==set(obs.index)
    print(day,'zero smoothing rows',int((np.asarray(sm.X.sum(1)).ravel()==0).sum()),flush=True)
    corr,_=smoothie.compute_correlation_matrix(sm.X)
    _,nodes=smoothie.make_spatial_network(corr,genes,.35,4,output_folder=str(results/'smoothie'),random_seed=0)
    mods={k:v for k,v in json.loads((src/'modules.json').read_text()).items() if k.startswith('mergeon')}
    mods['Smoothie']={str(k):g.name.tolist() for k,g in nodes.groupby('module_label') if k>=0 and len(g)>=3}
    hd=pd.read_csv(hdfile)
    mods['hdWGCNA']={k:g.gene_name.tolist() for k,g in hd.groupby('module') if k!='grey'}
    (out/'modules.json').write_text(json.dumps(mods,indent=2))
    p,_=gene_support(x)
    adj=spatial_graph(xy,k=8,radius=200)
    rows=[]
    for method,modules in mods.items():
        for name,members in modules.items():
            idx=genes.get_indexer(members)
            assert min(idx)>=0
            v=p[:,idx].mean(1)
            means=pd.Series(v,index=obs.index).groupby(obs.annotation).transform('mean')
            eta=np.var(means)/np.var(v)
            rows.append([day,method,name,len(idx),moran(v,adj),eta])
    return pd.DataFrame(rows,columns=['day','method','module','genes','Moran','eta2'])

if __name__=='__main__':
    metrics=pd.concat([run(day) for day in ('d54','d57')])
    metrics.to_csv(root/'modules.csv',index=False)
    table=metrics.groupby(['day','method']).agg(modules=('module','count'),genes=('genes','sum'),Moran=('Moran','mean'),eta2=('eta2','mean'))
    table.to_csv(root/'comparison.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for metric,ax in zip(['Moran','eta2'],axes):
        table[metric].unstack().plot.bar(ax=ax,title=metric,ylim=(0,1),rot=0)
    fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=160)
    print(table)
