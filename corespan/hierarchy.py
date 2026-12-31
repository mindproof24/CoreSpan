"""Exact positive-edge Kruskal, zero-filled average linkage, diffusion heuristic."""
import heapq
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from numba import njit

#Disjoint Set Union
class DSU:
 def __init__(self,n):self.p=list(range(n));self.size=[1]*n

 def find(self,x):
  while self.p[x]!=x:
      self.p[x]=self.p[self.p[x]]
      x=self.p[x]
  return x

 def join(self, a, b):
  a, b = self.find(a), self.find(b)

  if a == b:
    return None

  if self.size[a] < self.size[b]:
    a, b = b, a

  self.p[b] = a
  self.size[a] += self.size[b]

  return a, b
def validate_graph(W):
 W=sparse.csr_matrix(W,dtype=np.float64);W.sum_duplicates();W.setdiag(0);W.eliminate_zeros();W.sort_indices()
 if not np.isfinite(W.data).all() or (W.data<0).any():raise ValueError('Graph must be finite nonnegative')
 if (W-W.T).nnz and np.max(np.abs((W-W.T).data))>1e-10:raise ValueError('Graph must be symmetric')
 return W

class Tree:
 def __init__(self,n,method):
  self.n=n
  self.method=method
  self.left=[-1]*n
  self.right=[-1]*n
  self.size=[1]*n
  self.height=[np.nan]*n
  self.kind=['leaf']*n
  self.edge_id=[-1]*n
  self.conductance=[np.nan]*n
  self.sparsity=[np.nan]*n
  self.reason=['']*n
 def add(self,a,b,height=np.nan,kind='real',edge=-1,conductance=np.nan,sparsity=np.nan,reason=''):
  j=len(self.size)
  self.left.append(a)
  self.right.append(b)
  self.size.append(self.size[a]+self.size[b])
  self.height.append(height)
  self.kind.append(kind)
  self.edge_id.append(edge)
  self.conductance.append(conductance)
  self.sparsity.append(sparsity)
  self.reason.append(reason)
  return j

 def finish(self,roots):
  self.real_roots=list(roots)
  while len(roots)>1:
   roots=[self.add(roots[i],roots[i+1],height=0,kind='artificial',reason='disconnected components') if i+1<len(roots) else roots[i] for i in range(0,len(roots),2)]
  self.root=roots[0]
  return self

 def table(self):
  import pandas as pd
  nL=[self.size[a] if a>=0 else 0 for a in self.left];nR=[self.size[b] if b>=0 else 0 for b in self.right]
  return pd.DataFrame(dict(node_id=range(len(self.size)),left=self.left,right=self.right,size=self.size,height=self.height,kind=self.kind,
   n_L=nL,n_R=nR,pair_count=np.array(nL)*nR,balance=4*np.array(nL)*nR/np.square(self.size),merge_contribution=np.array(self.height)*np.array(nL)*nR,reference_edge_id=self.edge_id,conductance=self.conductance,sparsity=self.sparsity,reason=self.reason))
 def save(self,path):
  self.table().to_parquet(path,index=False)
 @classmethod
 def load(cls,path,method='loaded'):
  import pandas as pd
  d=pd.read_parquet(path);n=int((d.kind=='leaf').sum());t=cls(n,method)
  for field,col in [('left','left'),('right','right'),('size','size'),('height','height'),('kind','kind'),('edge_id','reference_edge_id'),('conductance','conductance'),('sparsity','sparsity'),('reason','reason')]:setattr(t,field,d[col].tolist())
  t.root=len(d)-1;t.real_roots=[];return t

def kruskal(W):

 W=validate_graph(W)
 n=W.shape[0]

 t=Tree(n,'kruskal')
 d=DSU(n)
 nodes=list(range(n))

 e=sparse.triu(W,k=1).tocoo()

 for k in np.lexsort((e.col,e.row,-e.data)):
  a = d.find(int(e.row[k]))
  b = d.find(int(e.col[k]))

  if a==b:
        continue
  j=t.add(
  nodes[a],
  nodes[b],
  float(e.data[k]),
  edge=int(k)
  )

  a,b=d.join(a,b);nodes[a]=j
 return t.finish(
        [nodes[i] for i in range(n)
        if d.find(i)==i]
 )

def average_linkage(W):
 """Exact s(A,B)=cross mass/(|A||B|); absent edges zero. Stop at zero."""
 W=validate_graph(W);n=W.shape[0];t=Tree(n,'average');adj={i:{int(j):float(v) for j,v in zip(W[i].indices,W[i].data)} for i in range(n)}
 heap=[(-v,i,j) for i in range(n) for j,v in adj[i].items() if i<j];heapq.heapify(heap)
 while heap:
  neg,a,b=heapq.heappop(heap)
  if a not in adj or b not in adj or b not in adj[a]:continue
  score=adj[a][b]/(t.size[a]*t.size[b])
  # IDs are never reused; active cluster pairs have immutable masses.
  if not np.isclose(-neg,score,rtol=1e-12,atol=1e-15):continue
  j=t.add(a,b,score);da=adj.pop(a);db=adj.pop(b);merged={}
  for v in set(da)|set(db):
   if v in (a,b):continue
   mass=da.get(v,0)+db.get(v,0)
   adj[v].pop(a,None);adj[v].pop(b,None);adj[v][j]=mass;merged[v]=mass
   heapq.heappush(heap,(-mass/(t.size[v]*t.size[j]),v,j))
  adj[j]=merged
  if len(heap)>max(50000,8*sum(len(x) for x in adj.values())):
   heap=[(-mass/(t.size[i]*t.size[j]),i,j) for i in adj for j,mass in adj[i].items() if i<j];heapq.heapify(heap)
 return t.finish(sorted(adj))

@njit
def sweep(indptr,indices,data,order,degree,min_size):
 n=len(order);seen=np.zeros(n,np.uint8);total=degree.sum();vol=0.;cut=0.;best=np.inf;pos=-1;bestphi=np.nan
 for q in range(n-1):
  u=order[q];inside=0.
  for z in range(indptr[u],indptr[u+1]):
   if seen[indices[z]]:inside+=data[z]
  cut=max(0.,cut+degree[u]-2*inside);vol+=degree[u];seen[u]=1
  a=q+1;b=n-a
  if a<min_size or b<min_size or min(vol,total-vol)<=1e-14:continue
  score=cut/(a*b)
  if score<best-1e-15:best=score;pos=a;bestphi=cut/min(vol,total-vol)
 return pos,best,bestphi

def diffusion_tree(W,min_size=1,seed=42,scales=(4,12,32),seeds=3,truncation=1e-8):
 """Truncated lazy walks + degree-normalized sweeps; no approximation guarantee."""
 W=validate_graph(W);t=Tree(W.shape[0],f'diffusion_min{min_size}');rng=np.random.default_rng(seed)
 def complete(U,reason):
  # Explicit deterministic full-tree completion, NOT a discovered partition.
  if len(U)==1:return int(U[0])
  a,b=np.array_split(np.sort(U),2);return t.add(complete(a,reason),complete(b,reason),kind='completion',reason=reason)
 def recurse(U):
  if len(U)==1:return int(U[0])
  G=W[U][:,U].tocsr();count,lab=connected_components(G,directed=False)
  if count>1:
   roots=[recurse(U[lab==i]) for i in range(count)]
   while len(roots)>1:roots=[t.add(roots[i],roots[i+1],0,kind='artificial',reason='disconnected induced components') if i+1<len(roots) else roots[i] for i in range(0,len(roots),2)]
   return roots[0]
  if len(U)<2*min_size:return complete(U,'minimum-size stopping; ID-balanced completion')
  degree=np.asarray(G.sum(1)).ravel();best=None
  chosen=np.unique(np.r_[int(np.argmax(degree)),rng.choice(len(U),min(seeds-1,len(U)),replace=False)])
  for s in chosen:
   v=np.zeros(len(U));v[s]=1.
   for step in range(1,max(scales)+1):
    v=.5*v+.5*(G@(v/degree));v[v<truncation]=0
    if step not in scales:continue
    order=np.lexsort((U,-v/degree)).astype(np.int64)
    pos,score,phi=sweep(G.indptr,G.indices,G.data,order,degree,min_size)
    if pos>0 and (best is None or score<best[0]-1e-15):best=(score,phi,order[:pos].copy(),order[pos:].copy(),int(s),step,float(v.sum()))
  if best is None:return complete(U,'no valid diffusion sweep; ID-balanced completion')
  score,phi,a,b,s,step,mass=best
  return t.add(recurse(U[a]),recurse(U[b]),conductance=phi,sparsity=score,
   reason=f'lazy walk seed_gene={U[s]}; steps={step}; retained_mass={mass:.8g}; eps={truncation}')
 # Recursion can be highly unbalanced; Python recursion limit is explicit.
 import sys
 sys.setrecursionlimit(max(sys.getrecursionlimit(),4*W.shape[0]+100))
 root=recurse(np.arange(W.shape[0]));t.root=root;t.real_roots=[root];return t
