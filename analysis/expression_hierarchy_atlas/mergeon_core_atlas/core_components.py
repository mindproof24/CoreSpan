"""Positive-lifetime Kruskal components; deterministic maximum-weight antichain."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tree_lca_index import LCAIndex

def candidates(tree,nmin=10,nmax=300,pmin=.001,bmin=.1,exclude_singletons=True,tie_tol=1e-12):
 idx=LCAIndex(tree)
 d=tree.table()
 height=np.array(tree.height)
 size=np.array(tree.size)
 parent=idx.parent
 persistence=np.full(len(size),np.nan)
 balance=np.zeros(len(size))
 n_merging_components=np.zeros(len(size),int)
 singleton=np.zeros(len(size),bool)
 censored=np.ones(len(size),bool)

 for u in range(tree.n,len(size)):
  if tree.kind[u]!='real':continue
  p=parent[u]
  censored[u]=p<0 or tree.kind[p]!='real'

  if not censored[u]:persistence[u]=max(0.,height[u]-height[p])

  # Collapse same-height merge plateau; binary ordering within a tie is arbitrary.
  children=[];stack=[tree.left[u],tree.right[u]]
  while stack:
   v=stack.pop()
   if v>=tree.n and tree.kind[v]=='real' and abs(height[v]-height[u])<=tie_tol:stack.extend([tree.left[v],tree.right[v]])
   else:children.append(v)

  sizes=size[children]
  r=len(sizes)
  n_merging_components[u]=r
  balance[u]=r/(r-1)*(1-np.square(sizes/size[u]).sum()) if r>1 else 0
  singleton[u]=r==2 and sizes.min()==1 and sizes.max()>=2

 eligible=(size>=nmin)&(size<=nmax)&(persistence>pmin)&(balance>bmin)&(~censored)
 if exclude_singletons:eligible&=~singleton
 d['parent']=parent;d['persistence']=persistence;d['plateau_balance']=balance;d['n_merging_components']=n_merging_components;d['singleton_attachment']=singleton;d['right_censored']=censored;d['eligible']=eligible
 d['score']=np.where(eligible,size*persistence,0.)
 return d,idx

def select_optimal_components(t,table):
 best=np.zeros(len(t.size));take=np.zeros(len(best),bool)

 for u in range(t.n,len(best)):
  descendants=best[t.left[u]]+best[t.right[u]]
  own=float(table.score.iloc[u])
  if table.eligible.iloc[u] and own>descendants+1e-15:
   best[u]=own
   take[u]=True
  else:best[u]=descendants

 selected=[]
 stack=[t.root]

 while stack:
  u=stack.pop()
  if take[u]:selected.append(u)
  elif u>=t.n:stack.extend([t.right[u],t.left[u]])

 idx=LCAIndex(t)
 selected.sort(key=lambda u:idx.lo[u])
 assigned=np.full(t.n,-1,int)

 for k,u in enumerate(selected):
  g=idx.genes(u)
  assert (assigned[g]<0).all()
  assigned[g]=k

 total_selection_score=float(best[t.root])
 return selected,assigned,total_selection_score

# Compatibility for callers using the original function name.
select_antichain = select_optimal_components

def correlation_map(profiles):
 """Classical MDS of sqrt(2(1-r)); 1-r is half squared chord distance."""
 z=np.asarray(profiles,float)
 z=z-z.mean(0)
 norm=np.linalg.norm(z,axis=0)
 valid=norm>1e-12

 z=np.divide(z,norm,out=np.zeros_like(z),where=norm>0)
 corr=np.clip(z.T@z,-1,1)
 np.fill_diagonal(corr,1)

 k=len(corr)
 H=np.eye(k)-np.ones((k,k))/k

 gram=H@corr@H
 val,vec=np.linalg.eigh(gram)
 order=np.argsort(-val)
 xy=np.zeros((k,2))

 for axis,j in enumerate(order[:2]):
  v=vec[:,j];v*=1 if v[np.argmax(abs(v))]>=0 else -1;xy[:,axis]=v*np.sqrt(max(val[j],0))

 d=np.sqrt(np.maximum(0,2*(1-corr)));f=np.linalg.norm(xy[:,None]-xy[None,:],axis=2);upper=np.triu_indices(k,1)
 stress=float(np.sqrt(np.square((f-d)[upper]).sum()/np.square(d[upper]).sum())) if np.square(d[upper]).sum()>0 else 0.
 return xy,corr,dict(method='classical MDS on correlation chord distance sqrt(2*(1-r)); positions fixed across cells and regions',stress=stress,invalid_constant_profiles=np.flatnonzero(~valid).tolist(),explained_positive_eigenvalue_fraction=float(np.maximum(val[order[:2]],0).sum()/max(np.maximum(val,0).sum(),1e-15)))

def compressed_tree(t,selected):
 """Prune unselected branches, suppress unary chains; retain actual merge IDs/heights."""
 active={u:{'id':u,'core':k,'height':t.height[u],'size':t.size[u],'children':[]} for k,u in enumerate(selected)}
 for u in range(t.n,len(t.size)):
  if u in active:continue
  a=active.get(t.left[u]);b=active.get(t.right[u])
  if a and b:active[u]=dict(id=u,core=-1,height=t.height[u],size=t.size[u],children=[a,b])
  elif a or b:active[u]=a or b
 return active.get(t.root)
