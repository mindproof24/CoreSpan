from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
out=Path(__file__).resolve().parent
o=pd.read_csv(out/'cells.csv.gz',index_col=0)
tr=np.ones(len(o),dtype=bool)
genes=pd.Index((out/'genes.txt').read_text().splitlines())
x=sparse.load_npz(out/'z.npz').tocsc()
w=1/o[tr].groupby('sample').day.transform('size').values
w/=w.sum()
days=np.array([15,30,60,90,120])
weights=[]
if True:
 for day in days:
    mask=o.day.eq(day).values
    weight=mask/o.groupby('sample').day.transform('size').values
    weights.append(weight/weight.sum())
weights=np.array(weights)
def score(g):
    z=x[:,g].toarray()
    ref=z[tr]
    mu=w@ref
    sd=np.sqrt(w@(ref**2)-mu**2)
    scaled=z/np.array([np.quantile(a[a>0],.99) for a in ref.T])
    np.minimum(scaled,1,out=scaled)
    nodes=weights@scaled
    cov=(ref.T*w)@ref-np.outer(mu,mu)
    u,v=np.where(np.triu(cov,1)>0)
    r=cov[u,v]/(sd[u]*sd[v])
    curves=[]
    for weight in weights:
        use=weight>0
        a=scaled[use]
        curves.append(r*((a.T*weight[use])@a)[u,v])
    return nodes,u,v,np.array(curves).T
