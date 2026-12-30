from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA

out = Path(__file__).resolve().parent
o = pd.read_csv(out / "obs.csv", index_col=0)
d = o.day.values
# Use all retained genes, including the three cores, for the pooled trajectory.
x = sparse.load_npz(out / "z.npz")
assert x.shape == (len(o), len((out / "genes.txt").read_text().splitlines()))
pc = PCA(25, random_state=42, svd_solver="arpack").fit(x).transform(x)
b = ad.AnnData(pc)
sc.pp.neighbors(b,n_neighbors=35,method='gauss',transformer='sklearn',use_rep='X')
sc.tl.diffmap(b)
early=np.where(d==15)[0]
b.uns['iroot']=int(early[np.linalg.norm(pc[early]-pc[early].mean(0),axis=1).argmin()])
sc.tl.dpt(b)
o['raw']=b.obs.dpt_pseudotime.values
assert np.isfinite(o.raw).all()
o[['DC1','DC2']]=b.obsm['X_diffmap'][:,1:3]
o.to_csv(out/'cells.csv.gz')
