import numpy as np
class LCAIndex:
 def __init__(self,t):
  self.tree=t;N=len(t.size);self.parent=np.full(N,-1,int);self.depth=np.zeros(N,int);self.lo=np.zeros(N,int);self.hi=np.zeros(N,int)
  self.order=[];stack=[(t.root,False)]
  while stack:
   u,done=stack.pop()
   if done:self.hi[u]=len(self.order);continue
   self.lo[u]=len(self.order)
   if u<t.n:self.order.append(u);self.hi[u]=len(self.order);continue
   stack.append((u,True))
   for v in (t.right[u],t.left[u]):
    self.parent[v]=u;self.depth[v]=self.depth[u]+1;stack.append((v,False))
  self.order=np.array(self.order);self.rank=np.argsort(self.order)
  self.up=np.empty((max(1,N.bit_length()),N),int);self.up[0]=np.where(self.parent<0,np.arange(N),self.parent)
  for k in range(1,len(self.up)):self.up[k]=self.up[k-1,self.up[k-1]]
 def query(self,a,b):
  a=np.asarray(a,int).copy();b=np.asarray(b,int).copy();swap=self.depth[a]<self.depth[b];a,b=np.where(swap,b,a),np.where(swap,a,b)
  diff=self.depth[a]-self.depth[b]
  for k in range(len(self.up)):a=np.where((diff>>k)&1,self.up[k,a],a)
  for k in range(len(self.up)-1,-1,-1):
   mask=self.up[k,a]!=self.up[k,b];a,b=np.where(mask,self.up[k,a],a),np.where(mask,self.up[k,b],b)
  return np.where(a==b,a,self.up[0,a])
 def genes(self,node):return self.order[self.lo[node]:self.hi[node]]
 def save(self,path):
  np.savez_compressed(path,parent=self.parent,depth=self.depth,leaf_order=self.order,leaf_rank=self.rank,lo=self.lo,hi=self.hi,up=self.up)
def frontier(t,target=128):
 result=[];stack=[t.root]
 while stack:
  u=stack.pop()
  if t.size[u]<=target or u<t.n:result.append(u)
  else:stack.extend([t.right[u],t.left[u]])
 return result
