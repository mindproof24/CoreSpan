import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
SOURCE = Path(__file__).resolve().parent.parent
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
out=SOURCE/'dopa_all'
from activity import o, tr, genes, x, w, days, weights, score
def models(method):
 if method=='CoreSpan':return json.loads((out/'merge.json').read_text())
 if method=='hdWGCNA':
    frame=pd.read_csv(out/'train/hd_modules.csv')
    return [genes.get_indexer(v.gene_name.str.replace('-','-',regex=False)).tolist() for k,v in frame.groupby('module') if k!='grey']
 a=np.loadtxt(out/'cs.txt',dtype=int)
 return [np.where(a==i)[0].tolist() for i in np.unique(a) if i>0]
method=sys.argv[1]
groups=models(method)
assert min(map(min,groups))>=0
print(method,len(groups),max(map(len,groups)),flush=True)
markers=['TH','DDC','SLC18A2','SLC6A3']
groups.sort(key=lambda g:(-len(set(genes[g])&set(markers)),-len(g)))
if sys.argv[2]=="0":pd.DataFrame([(k+1,genes[i]) for k,g in enumerate(groups) for i in g],columns=['module','gene']).to_csv(out/f'{method}.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
for start in range(0,len(groups) if method=='CoreSpan' else min(4,len(groups)),4):

 chunk=groups[start:start+4]
 fig=plt.figure(figsize=(13,15))
 gs=fig.add_gridspec(len(chunk)+3,5,height_ratios=[.68]+[1.36]*len(chunk)+[1,1.1],hspace=.48,wspace=.06,left=.105,right=.98,top=.94,bottom=.06)
 fig.suptitle(f'{method}    /    Dopaminergic neurons      ·      Modules {start+1}–{start+len(chunk)} of {len(groups)}',weight='bold',fontsize=16)
 heat=fig.add_subplot(gs[0,1:4].subgridspec(1,5)[0,1:4])
 left=fig.add_subplot(gs[-2,:2]);right=fig.add_subplot(gs[-2,2:].subgridspec(1,12)[0,1:])
 last=gs[-1,:].subgridspec(1,len(chunk),wspace=.35)
 means=[]
 for k,g in enumerate(chunk):
    g=np.asarray(g)
    c=['#bd521a','#1767aa','#138265','#8649a1'][k]
    name=('C' if method=='CoreSpan' else 'M')+str(start+k+1)
    nodes,u,v,curves=score(g)
    means.append(nodes.mean(1))
    left.plot(days,means[-1],'-o',color=c,label=name)
    if not len(u):continue
    ix=np.argsort(-np.ptp(curves[:,:5],axis=1))
    rep=ix[0];y=curves
    pair=f'{genes[g[u[rep]]]}–{genes[g[v[rep]]]}'
    print(name,len(u),pair,means[-1],y[rep])
    right.plot(days,y[rep],'-o',color=c,label=f'{name}  {pair}')
    sel=ix if len(g)<=12 else ix[:12]
    verts=np.unique(np.r_[u[sel],v[sel]])
    angles=np.arange(len(verts))*2*np.pi/len(verts)
    xy=np.c_[np.cos(angles),np.sin(angles)]
    for j,day in enumerate(days):
        ax=fig.add_subplot(gs[k+1,j]);ax.axis('off');ax.set_aspect('equal')
        for edge in sel:
            coords=xy[np.searchsorted(verts,[u[edge],v[edge]])]
            strength=y[edge,j]/max(y[sel].max(),1e-12)
            ax.plot(*coords.T,lw=.35+4*strength,color=c,alpha=.14+.86*strength)
        colors=1-(1-np.array(to_rgb(c)))*nodes[j,verts,None]
        ax.scatter(*xy.T,c=colors,s=37,edgecolors=c,zorder=4)
        for coord,gene in zip(xy,genes[g[verts]]):
            angle=np.degrees(np.arctan2(coord[1],coord[0]))
            flip=abs(angle)>90
            ax.text(*(coord*1.17),gene,ha='right' if flip else 'left',va='center',
                    rotation=angle+180 if flip else angle, rotation_mode='anchor',
                    fontsize=min(8,12*7/len(gene)),zorder=6)
        ax.set(xlim=(-2.14,2.14),ylim=(-2.14,2.14))
        if k==0:ax.set_title(f'Day {day}',fontsize=10,pad=2)
        if j==0:ax.text(-.48,.5,f'{name}\n{len(g)} genes\n{len(u):,} pairs',color=c,transform=ax.transAxes)
    ax=fig.add_subplot(last[k])
    span=np.ptp(y,axis=1)
    alpha=.05+.84*(span/max(span.max(),1e-10))**2
    for i in range(0,len(y),30000):
        block=y[i:i+30000]
        seg=np.stack([np.broadcast_to(days,block.shape),block],axis=-1)
        ax.add_collection(LineCollection(seg,colors=np.tile(to_rgb(c),(len(block),1)),alpha=alpha[i:i+len(block)],lw=.65))
    ax.plot(days,y[rep],'-o',ms=3,color=c);ax.autoscale()
    ax.set(title=f'{name}   ·   all positive edges',xticks=days,xlabel=pair)
 image=heat.imshow(means,aspect='auto',cmap='YlOrRd',vmin=0,vmax=max(np.max(means),1e-8))
 for row,values in enumerate(means):
    for col,value in enumerate(values):
        heat.text(col,row,f'{value:.3f}',ha='center',va='center',fontsize=8,color='white' if image.norm(value)>.58 else '#202731')
 heat.set(xticks=range(5),xticklabels=days,yticks=range(len(chunk)),yticklabels=[('C' if method=='CoreSpan' else 'M')+str(i+1) for i in range(start,start+len(chunk))],title='Module means')
 for ax,title in [(left,'Module activity'),(right,'Representative edge activity')]:
    ax.set(title=title,xticks=days)
    ax.legend(ncol=2,frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,.99))
    ax.title.set_y(1.37)
    ax.set_title(title,pad=37)
 def letters():
    for tag,row in [('C',0),('D',1),('E',-2),('F',-1)]:
        offset=.032 if tag=='E' else .006
        fig.text(.018,gs[row,0].get_position(fig).y1+offset,tag,fontsize=16,weight='bold')
 letters()
 fig.text(.5,.012,'Culture day   •   Equal weight per sample   •   D and F use within-module scales   •   Circles in F mark the pair with largest observed range',ha='center')
 fig.savefig(out/f'{method}_{start:04}.png',dpi=180)


 if method=='CoreSpan':
    fig._suptitle.set_visible(False)
    fig.texts[-1].set_visible(False)
    for t in fig.texts:
        if t.get_text() in ['C','D','E','F']:t.set_visible(False)
    fig.set_size_inches(13,17)
    gs.update(top=.805,bottom=.042)
    letters()
    top=fig.add_gridspec(1,4,left=.04,right=.96,top=.965,bottom=.86,wspace=.27)
    for k in range(4):
        ax=fig.add_subplot(top[k])
        if k==0:
            values=o.raw.values
            title='Diffusion pseudotime'
        else:
            expr=x[:,groups[k-1]].toarray()
            values=np.minimum(1,expr/np.array([np.quantile(v[v>0],.99) for v in expr.T])).mean(1)
            title=f'C{k} activity'
        order=np.argsort(values)
        im=ax.scatter(o.DC1.values[order],o.DC2.values[order],c=values[order],s=2,vmin=0,vmax=1,cmap='viridis' if k==0 else 'magma')
        if k in [0,3]:fig.colorbar(im,ax=ax,shrink=.76,ticks=[0,.5,1])
        ax.set(xticks=[],yticks=[],xlabel='DC1',title=title)
        if k==0:ax.set_ylabel('DC2')
        if k<2:fig.text(top[k].get_position(fig).x0-.022,.973,'AB'[k],fontsize=16,weight='bold')
    fig.savefig(out/'Figure5.png',dpi=240)
    fig.savefig(out/'trajectory.png',bbox_inches=plt.matplotlib.transforms.Bbox.from_extents(0,14.1,13,17),dpi=180)
 plt.close(fig)
