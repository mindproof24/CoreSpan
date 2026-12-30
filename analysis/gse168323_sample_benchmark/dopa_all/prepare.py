from da_benchmark import DATA,ad,np,pd,normalize,panel,modules,SOURCE,PCA
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

a=ad.read_h5ad(DATA,backed='r')
l=pd.read_csv(SOURCE/'../../data/GSE168323/GSE168323_author_labels.csv.gz',index_col=0)
ix=np.flatnonzero(l.label.reindex(a.obs_names)=='Dopamine neurons')
o=a.obs.iloc[ix].copy()
o['day']=o.day.astype(int)
o['sample']=o['sample'].astype(str)
assert len(o)==14606 and o['sample'].nunique()==20
tr=np.ones(len(o),dtype=bool)
s=o['sample'].values
d=o.day.values
x=a.X[ix].astype(float).tocsr()
z=normalize(x,x.sum(1).A1)
from scipy import io,sparse
out=SOURCE/'dopa_all'
v=z[tr].power(2).mean(0).A1-z[tr].mean(0).A1**2
j=np.where((v>1e-12) & ((z[tr]>0).sum(0).A1>=.05*tr.sum()) & ~a.var_names.str.match(r'^(MT-|MRP[LS]|RP[LS])'))[0]
print(len(j),flush=True)
pd.Series(a.var_names[j]).to_csv(out/'genes.txt',index=False,header=False)
o.to_csv(out/'obs.csv')
sparse.save_npz(out/'z.npz',z[:,j])
