"""Within-day sample-held-out module discovery. Run prepare(), hd.R, then evaluate()."""
from pathlib import Path
import json, sys
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, io
from scipy.stats import rankdata
from sklearn.decomposition import PCA
SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE/"da_author"
BASE=SOURCE.parent
sys.path.insert(0,str(BASE/'cs_core_benchmark/benchmark_v1'))
sys.path.insert(0,str(BASE/'cs_core_benchmark/software/CS-CORE_python'))
from methods import estimate,paper_adjacency,cut_tom
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corespan import positive_knn, kruskal, candidates, select_optimal_components
DATA=BASE.parent/'data/GSE168323/GSE168323.h5ad'
NGENES=500

def normalize(x,depth):
    z=x.multiply((1e4/depth)[:,None]).tocsr()
    z.data=np.log1p(z.data)
    return z

def panel(z,symbols):
    mean=z.mean(0).A1
    var=z.power(2).mean(0).A1-mean**2
    valid=(z.getnnz(0)>=.05*z.shape[0]) & ~symbols.str.match(r'^(MT-|MRP[LS]|RP[LS])')
    ix=np.flatnonzero(valid & (var>1e-12))
    return ix[np.lexsort((symbols[ix].to_numpy(),-var[ix]))[:NGENES]]

def modules(r,k=None):
    w=np.maximum(r,0) if k is None else positive_knn(r,k)
    t=kruskal(sparse.csr_matrix(w));tab,idx=candidates(t,5,50,.001,.1)
    nodes=select_optimal_components(t,tab)[0]
    return [idx.genes(u).tolist() for u in nodes]

def correlation(x):
    r=np.nan_to_num(np.corrcoef(x,rowvar=False));np.fill_diagonal(r,0)
    return r

def prepare():
    a=ad.read_h5ad(DATA,backed='r')
    assert a.var_names.is_unique and a.obs_names.is_unique
    labels=pd.read_csv(SOURCE.parents[1]/'data/GSE168323/GSE168323_author_labels.csv.gz',index_col=0)
    da=a.obs_names.isin(labels.index[labels.label.eq('Dopamine neurons')])
    jobs=[]
    for day in (30,60):
        take=np.flatnonzero(da & (a.obs.protocol=='standard') & (a.obs.day.astype(str)==str(day)) & (a.obs.n_genes>=250))
        obs=a.obs.iloc[take]; x=a.X[take].tocsr().astype(float); x.eliminate_zeros()
        depth=x.sum(1).A1
        np.testing.assert_allclose(depth,obs.n_counts)
        sample=obs['sample'].astype(str).to_numpy(); names=np.unique(sample)
        z=normalize(x,depth)
        rng=np.random.default_rng(42+day)
        equal_n=min((sample==s).sum() for s in names)
        equal=np.sort(np.concatenate([rng.choice(np.flatnonzero(sample==s),equal_n,replace=False) for s in names]))
        for mode,subset in [('all',np.arange(len(obs)))]:
            for hold in names:
                folder=ROOT/'fits'/mode/f'd{day}'/hold
                folder.mkdir(parents=True,exist_ok=True)
                train=subset[sample[subset]!=hold]; test=subset[sample[subset]==hold]
                ix=panel(z[train],a.var_names);genes=a.var_names[ix]
                assert len(ix)==NGENES and not set(train)&set(test)
                pd.Series(genes).to_csv(folder/'genes.txt',index=False,header=False)
                for part,j in [('train',train),('test',test)]:
                    dest=folder/part;dest.mkdir(exist_ok=True)
                    counts=x[j][:,ix]; norm=z[j][:,ix].toarray()
                    pd.DataFrame(dict(cell=obs.index[j],sample=sample[j],depth=depth[j])).to_csv(dest/'cells.csv',index=False)
                    io.mmwrite(dest/'counts.mtx',counts.T.astype(int))
                    pcs=PCA(n_components=20,svd_solver='randomized',random_state=42).fit_transform(norm)
                    np.savetxt(dest/'pcs.txt',pcs,fmt='%.8g')
                    r=correlation(norm)
                    models={'Mergeon':modules(r),'Mergeon-k50':modules(r,50)}
                    cs,p,_=estimate(counts.toarray(),depth[j],'CS-CORE')
                    labels=cut_tom(paper_adjacency(cs,p))
                    models['CS-CORE+TOM']=[np.flatnonzero(labels==i).tolist() for i in np.unique(labels) if i>=0]
                    (dest/'modules.json').write_text(json.dumps(models))
                    if part=='test':
                        np.savez_compressed(dest/'validation.npz',corr=r,mean=norm.mean(0),detection=(norm>0).mean(0),var=norm.var(0))
                    jobs.append(str(dest))
                    pending=ROOT/'jobs.tmp'
                    pending.write_text('\n'.join(jobs)+'\n')
                    pending.replace(ROOT/'jobs.txt')
    a.file.close()

def read_modules(d):
    m=json.loads((d/'modules.json').read_text())
    hd=pd.read_csv(d/'hd_modules.csv')
    genes=pd.read_csv(d.parent/'genes.txt',header=None)[0]
    assert set(hd.gene_name)==set(genes)
    m['hdWGCNA']=[pd.Index(genes).get_indexer(v.gene_name).tolist() for name,v in hd.groupby('module') if name!='grey']
    return m

def evaluate():
    rows=[];summary=[]
    for folder in sorted((ROOT/'fits').glob('*/*/*')):
        mode,day,hold=folder.parts[-3:]
        train=read_modules(folder/'train');test=read_modules(folder/'test')
        v=np.load(folder/'test/validation.npz');r=v['corr']
        # Joint marginal-rank bins, 4 by 4. Draw without replacement within each bin.
        bins=sum((4**i)*np.minimum(3,(4*(rankdata(v[key])-1)/len(r)).astype(int)) for i,key in enumerate(['mean','detection']))
        def cohesion(g):
            u=np.triu_indices(len(g),1);return r[np.asarray(g)[u[0]],np.asarray(g)[u[1]]].mean()
        for method,mods in train.items():
            entries=[]
            for k,g in enumerate(sorted(mods,key=lambda g:(-len(g),min(g))),1):
                j=max((len(set(g)&set(q))/len(set(g)|set(q)) for q in test[method]),default=0.)
                rng=np.random.default_rng([42,*sorted(g)])
                counts=pd.Series(bins[g]).value_counts().sort_index()
                eligible={b:np.flatnonzero(bins==b) for b in counts.index}
                bg=np.mean([cohesion(np.concatenate([rng.choice(eligible[b],n,replace=False) for b,n in counts.items()])) for _ in range(100)])
                score=cohesion(g)
                entries.append(dict(mode=mode,day=day,hold=hold,method=method,rank=k,genes=len(g),r=score,null=bg,delta_r=score-bg,jaccard=j))
            rows.extend(entries)
            for group,part in [('all',entries),('top2',entries[:2])]:
                summary.append(dict(mode=mode,day=day,hold=hold,method=method,group=group,modules=len(part),genes=sum(e['genes'] for e in part),**{k:np.mean([e[k] for e in part]) if part else np.nan for k in ('r','delta_r','jaccard')}))
    pd.DataFrame(rows).to_csv(ROOT/'module_results.csv',index=False)
    folds=pd.DataFrame(summary);folds.to_csv(ROOT/'fold_results.csv',index=False)
    results=folds.groupby(['mode','day','group','method']).agg(folds=('hold','size'),scored=('jaccard','count'),modules=('modules','mean'),genes=('genes','mean'),delta_r=('delta_r','mean'),jaccard=('jaccard','mean')).reset_index()
    results.to_csv(ROOT/'benchmark.csv',index=False)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,((day,metric)) in zip(axes.flat,[(d,m) for d in ['d30','d60'] for m in ['delta_r','jaccard']]):
        view=folds.query("mode=='all' and group=='all' and day==@day")
        for i,(name,f) in enumerate(view.groupby('method')):
            ax.scatter(i+np.linspace(-.12,.12,len(f)),f[metric],s=22)
            ax.plot([i-.2,i+.2],[f[metric].mean()]*2,color='black')
        ax.set_xticks(range(4),sorted(view.method.unique()),rotation=15);ax.set_title(f'{day} · {metric}')
    fig.savefig(ROOT/'benchmark.png',dpi=155)
    import html
    style='<style>body{font:16px system-ui;max-width:1050px;margin:3rem auto;color:#20343d}table{border-collapse:collapse}th,td{padding:.4em .7em;border-bottom:1px solid #ddd}img{max-width:100%}</style>'
    tables=[]
    for mode in ('all',):
        table=results[results['mode']==mode].drop(columns='mode').round(3)
        tables.append('<h2>'+html.escape(mode)+' cells</h2>'+table.to_html(index=False))
    (ROOT/'index.html').write_text('<!doctype html><meta charset=utf-8>'+style+
        '<h1>GSE168323 · held-out sample benchmark</h1><p><a href="atlas.html">Five-day reference atlas</a> · <a href="fold_results.csv">Fold results</a> · <a href="module_results.csv">Module results</a> · <a href="README.md">Protocol</a></p>'+
        '<p>Each dot is one held-out sample. Lines show the mean across folds. Delta r subtracts an expression- and detection-matched null. Jaccard compares a training module with the most similar independently discovered test module.</p><img src="benchmark.png" alt="Performance across five samples per day">'+''.join(tables))
if __name__=='__main__':{'prepare': prepare, 'evaluate': evaluate}[sys.argv[1]]()
