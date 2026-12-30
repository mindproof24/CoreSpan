"""Run beside plot.py with the Figure 5 input files."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from matplotlib import pyplot as plt, colors
from matplotlib.collections import LineCollection
out=Path(__file__).resolve().parent
from activity import genes, x, w, days, score
dest=out/'S4'
dest.mkdir(exist_ok=True)
for k,q in pd.read_csv(out/'CoreSpan.csv').groupby('module'):
 pairs=['NHLH1 NEUROD4,HES6 NHLH1,EEF1A1 CRABP1','SCG2 VGF,SCG2 CALY','GAP43 STMN2,NEFM NEFL'][k-1].split(',')
 names=list(dict.fromkeys((' '.join(pairs).split()+['NEUROG1']*(k==1)+list(q.gene))))
 g=genes.get_indexer(names)
 assert min(g)>=0
 n,u,v,y=score(g)
 z=x[:,g].toarray()
 cov=(z.T*w)@z-np.outer(w@z,w@z)
 r=cov[u,v]/np.sqrt(cov.diagonal()[u]*cov.diagonal()[v])
 assert len(r)==[362,78,45][k-1]
 ix=[list(zip(u,v)).index(tuple(sorted(names.index(t) for t in pair.split()))) for pair in pairs]
 print(k,r.max(),y.max(),n.max(),y[ix])
 pd.DataFrame(y,index=[names[a]+'–'+names[b] for a,b in zip(u,v)],columns=days).assign(r=r).to_csv(dest/f'C{k}_edges.csv')
 pd.DataFrame(n.T,index=names,columns=days).to_csv(dest/f'C{k}_vertices.csv')
 c=['#bd521a','#1767aa','#138265'][k-1]
 ink='#192e40'
 cm=colors.LinearSegmentedColormap.from_list('activity',['#ffffff',c])
 f=plt.figure(figsize=(8,9.5))
 f.text(.02,.965,'ABC'[k-1]+'    C'+str(k)+'   '+['Neurogenesis and translation','Secretion and vesicle trafficking','Axonal development'][k-1],color=c,weight='bold',size=15)
 f.text(.02,.94,f'{len(g)} genes    /    {len(r)} positive edges',color=ink,size=10)
 a=np.pi/2-(np.arange(len(g))+.5)*2*np.pi/len(g)
 pos=np.c_[np.cos(a),np.sin(a)]
 if k==1:
  yy=np.linspace(.975,-.975,14);xx=np.sqrt(1-yy**2);pos=np.c_[np.r_[xx,-xx],np.r_[yy,yy[::-1]]]
 for j in range(6):
  ax=f.add_axes([.005+.5*(j%2),.658-.267*(j//2),.49,.248])
  ax.set(xlim=(-1.69,1.69),ylim=(-1.28,1.28))
  ax.axis('off')
  ax.text(0,.998,'Pooled reference' if not j else 'Day '+str(days[j-1]),transform=ax.transAxes,weight='bold',color=ink,size=10)
  if j==0:
   ids=np.argsort(r)
   refmap=colors.LinearSegmentedColormap.from_list('reference',['#e6edf2','#192e40'])
   ax.add_collection(LineCollection(pos[np.c_[u[ids],v[ids]]],linewidths=.72,colors=refmap(r[ids])))
  else:
   for h in [False,True]:
    ids=[i for i in range(len(r)) if (i in ix)==h]
    t=y[ids,j-1]
    ax.add_collection(LineCollection(pos[np.c_[u[ids],v[ids]]],linewidths=.13+8*t,colors='#ac215b' if h else '#42596f',alpha=np.clip((.055 if not h else .45)+2*t,0,1)))
  ax.scatter(*pos.T,s=53 if k==1 else 105,c='#dfe6eb' if not j else cm(n[j-1]),edgecolors=ink,linewidth=.6,zorder=4)
  for i,(xx,yy) in enumerate(pos):
   ax.text(xx+np.sign(xx)*.09,yy*1.035,names[i],ha='left' if xx>=0 else 'right',va='center',size=8 if k==1 else 9,color=c if names[i] in ' '.join(pairs).split()+['NEUROG1'] else ink,weight='bold' if i< len(set(' '.join(pairs).split())) else 'normal')
 ax=f.add_axes([.02,.095,.96,.03]);ax.axis('off')
 ax.text(0,.5,'Pooled Pearson $r$',va='center',size=9,color=ink)
 ax.imshow(np.linspace(0,1,256)[None,:],extent=(.19,.34,.49,.91),aspect='auto',cmap=refmap)
 for t in [0,.5,1]:ax.text(.19+.15*t,.04,str(t),ha='center',size=8)
 ax.text(.39,.5,'Daily vertex',va='center',size=9,color=ink)
 for i in range(6):ax.scatter(.535+.021*i,.5,s=54,color=cm(i/5),edgecolors=ink,lw=.4)
 ax.text(.66,.5,'0–1',va='center',size=9)
 ax.text(.735,.5,'Daily edge',va='center',size=9,color=ink)
 for i,t in enumerate([.05,.2,.35]):
  b=.865+.065*i
  ax.plot([b,b+.035],[.72,.72],lw=.13+8*t,color=ink)
  ax.text(b+.0175,.04,str(t),ha='center',size=8)
 ax.set(xlim=(0,1.03),ylim=(0,1))
 for h,row in enumerate([['Highlighted edges',*days]]+[[p.replace(' ','–'),*['<0.001' if 0<t<.0005 else f'{t:.3f}' for t in y[i]]] for p,i in zip(pairs,ix)]):
  for col,t in enumerate(row):f.text(.02 if not col else .19+.144*col,.074-.02*h,str(t),ha='center' if col else 'left',size=9,color=ink if col else '#ac215b',weight='bold' if not h else 'normal')
 f.savefig(dest/f'S4{"ABC"[k-1]}.png',dpi=340)
 plt.close(f)
