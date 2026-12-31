from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from corespan import kruskal, candidates, select_optimal_components
from scipy.sparse.csgraph import minimum_spanning_tree
out=Path(__file__).resolve().parent
o=pd.read_csv(out/'obs.csv',index_col=0)
z=sparse.load_npz(out/'z.npz')
tr=np.ones(len(o),dtype=bool)
x=z[tr].tocsc()
w=1/o[tr].groupby('sample').day.transform('size').values
w/=w.sum()
mu=x.T@w
sd=np.sqrt(x.power(2).T@w-mu**2)
y=x.multiply(np.sqrt(w)[:,None]).toarray(order="C")
n=x.shape[1]
blocks=[]
for start in range(0,n,500):
 sl=slice(start,start+500)
 a=(y[:,sl].T@y)
 a-=mu[sl,None]*mu
 a/=sd[sl,None]*sd
 blocks.append(sparse.csr_matrix(np.triu(np.maximum(a,0),start+1)))
A=sparse.vstack(blocks,format='csr')
del blocks
print(A.nnz,flush=True)
tree=-minimum_spanning_tree(-A)
t=kruskal(tree+tree.T)
tab,idx=candidates(t,10,60,.001,.1)
g=[idx.genes(u).tolist() for u in select_optimal_components(t,tab)[0]]
print(len(g),flush=True)
(out/'merge.json').write_text(json.dumps(g))
