"""CS-CORE comparison adapters; original antichain implementation is reused unchanged."""
from pathlib import Path
import sys, subprocess,tempfile,time,contextlib,io
import numpy as np
from scipy import sparse,stats
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score,average_precision_score,precision_recall_curve
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent/'expression_hierarchy_atlas'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'mergeon_core_atlas'))
from hierarchy_algorithms import kruskal
from core_components import candidates,select_optimal_components


def bh(p):
 p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)

def estimate(x,s,method):
 t=time.perf_counter();x=np.asarray(x,float);s=np.asarray(s,float)
 valid=np.var(x,axis=0)>1e-12
 if method=='Pearson':
  y=np.log1p(x/s[:,None]*1e4)
  r=np.nan_to_num(np.corrcoef(y,rowvar=False),nan=0.)
  # Conventional exact t test; differs from paper's normal approximation.
  stat=np.abs(r)*np.sqrt((len(x)-2)/np.maximum(1-r*r,1e-15))
  p=2*stats.t.sf(stat,df=len(x)-2)
 else:
  r=np.zeros((x.shape[1],x.shape[1]));p=np.ones_like(r)
  if valid.sum()>1:
   from CSCORE import CSCORE_IRLS
   with contextlib.redirect_stdout(io.StringIO()):rr,pp,_=CSCORE_IRLS(x[:,valid],s)
   r[np.ix_(valid,valid)]=rr;p[np.ix_(valid,valid)]=pp
 r=(r+r.T)/2;p=(p+p.T)/2
 if not np.isfinite(r).all() or not np.isfinite(p).all():raise ValueError('nonfinite estimator output')
 r=np.clip(r,-1,1);p=np.clip(p,0,1);np.fill_diagonal(r,1);np.fill_diagonal(p,1)
 return r,p,time.perf_counter()-t

def positive_knn(r,k=50):
 a=np.maximum(r,0).copy();np.fill_diagonal(a,0);n=len(a)
 # Stable ID tie breaking.
 order=np.argsort(-a,axis=1,kind='stable')[:,:min(k,n-1)]
 b=np.zeros_like(a);rows=np.arange(n)[:,None];b[rows,order]=a[rows,order]
 return np.maximum(b,b.T)

def paper_adjacency(r,p):
 ij=np.triu_indices(len(r),1);keep=bh(p[ij])<.05;a=np.zeros_like(r)
 a[ij]=np.abs(r[ij])*keep;a+=a.T;return a

def tom(a):
 a=np.array(a,float,copy=True);np.fill_diagonal(a,0)
 deg=a.sum(1);den=np.minimum(deg[:,None],deg[None,:])+1-a
 z=(a@a+a)/den;np.fill_diagonal(z,1)
 return np.clip((z+z.T)/2,0,1)

def cut_tom(a):
 if not np.any(a):return np.full(len(a),-1,int)
 d=1-tom(a);np.fill_diagonal(d,0)
 with tempfile.TemporaryDirectory() as t:
  f=Path(t)/'distance.csv';out=Path(t)/'labels.txt';np.savetxt(f,d,delimiter=',',fmt='%.15g')
  z=subprocess.run(['Rscript',str(ROOT/'dynamic_cut.R'),str(ROOT.parent/'R_library'),str(f),str(out)],capture_output=True,text=True)
  if z.returncode:raise RuntimeError(z.stderr)
  return np.loadtxt(out,dtype=int).reshape(-1)-1 # R grey=0 -> unassigned=-1

def modules(r,p):
 w=positive_knn(r);t=time.perf_counter();tree=kruskal(sparse.csr_matrix(w));tab,_=candidates(tree,nmin=10,nmax=300,pmin=.001,bmin=.1)
 selected,lab,score=select_optimal_components(tree,tab)
 result={'mergeon':(lab,time.perf_counter()-t,w)}
 t=time.perf_counter();lab=cut_tom(w);result['tom_common']=(lab,time.perf_counter()-t,w)
 a=paper_adjacency(r,p);t=time.perf_counter();lab=cut_tom(a);result['tom_paper']=(lab,time.perf_counter()-t,a)
 return result

def pair_labels(lab):
 ij=np.triu_indices(len(lab),1);return (lab[ij[0]]==lab[ij[1]])&(lab[ij[0]]>=0)

def singleton_completion(lab):
 z=lab.copy();u=np.flatnonzero(z<0);z[u]=np.arange(len(u))+int(z.max())+1;return z

def pair_scores(a,b):
 tp=np.sum(a&b);precision=tp/a.sum() if a.any() else np.nan;recall=tp/b.sum() if b.any() else np.nan
 return dict(pair_precision=float(precision),pair_recall=float(recall),pair_f1=float(2*tp/(a.sum()+b.sum())) if a.sum()+b.sum() else np.nan)

def module_metrics(lab,a,truth=None):
 groups=[np.flatnonzero(lab==g) for g in np.unique(lab) if g>=0];deg=a.sum(1);total=deg.sum();phi=[]
 for g in groups:
  vol=deg[g].sum();cut=vol-a[np.ix_(g,g)].sum();den=min(vol,total-vol)
  if den>1e-12:phi.append(max(0,cut)/den)
 r=dict(coverage=float(np.mean(lab>=0)),n_modules=len(groups),median_size=float(np.median([len(g) for g in groups])) if groups else np.nan,mean_conductance=float(np.mean(phi)) if phi else np.nan)
 if truth is not None:
  mask=lab>=0;r.update(pair_scores(pair_labels(lab),pair_labels(truth)))
  r['ARI_singleton_completion']=adjusted_rand_score(truth,singleton_completion(lab))
  r['ARI_assigned_only']=adjusted_rand_score(truth[mask],lab[mask]) if mask.sum()>1 else np.nan
 return r

def stability(a,b):
 pa,pb=pair_labels(a),pair_labels(b);common=(a>=0)&(b>=0)
 def match(a,b):
  sets=[set(np.flatnonzero(b==g)) for g in np.unique(b) if g>=0];total=0.;n=0
  for g in np.unique(a):
   if g<0:continue
   s=set(np.flatnonzero(a==g));total+=len(s)*max([len(s&t)/len(s|t) for t in sets] or [0]);n+=len(s)
  return total/n if n else np.nan
 return dict(coassignment_jaccard=float(np.sum(pa&pb)/np.sum(pa|pb)) if np.any(pa|pb) else np.nan,best_module_jaccard=float(np.nanmean([match(a,b),match(b,a)])) if np.any(a>=0) or np.any(b>=0) else np.nan,common_coverage=float(common.mean()),ARI_common=adjusted_rand_score(a[common],b[common]) if common.sum()>1 else np.nan)
