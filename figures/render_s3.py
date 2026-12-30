"""Render S3 from the archived Figure 3B/D edge selection in rank order."""
from pathlib import Path
import csv,gzip
import numpy as np
import networkx as nx
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from itertools import permutations
root=Path(__file__).resolve().parent
methods=[('mergeon_5_50','CoreSpan','5–50 genes','#ce6c27'),('mergeon_10_30','CoreSpan','10–30 genes','#ce6c27'),('hdWGCNA','hdWGCNA','TOM','#b44750'),('Smoothie','Smoothie','Smoothed PCC','#a37709')]
ink='#192e42';muted='#425a6c'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':10})
def panel(ax,edges,color):
    g=nx.Graph()
    g.add_nodes_from(sorted({e[k] for e in edges for k in ('source','target')}))
    for e in edges:
        if e['displayed']=='True':
            g.add_edge(e['source'],e['target'],weight=float(e['weight']))
    hubs=sorted(g,key=lambda v:(-g.degree(v),v))[:4]
    pos=nx.spring_layout(g,seed=42,iterations=220)
    x=np.array(list(pos.values()))
    x=x@np.linalg.svd(x,full_matrices=False)[2].T
    x=(x-x.min(0))/np.ptp(x,axis=0)-.5
    x*=np.array([.60,.84])
    x+=.5
    # Separate nearby nodes in display coordinates without changing connectivity.
    scale=np.array([196.,108.])
    x*=scale
    radius=np.array([4.6 if v in hubs else (2.7 if len(g)>55 else 3.6) for v in g])
    for _ in range(90):
        delta=x[:,None,:]-x[None,:,:]
        distance=np.maximum(np.linalg.norm(delta,axis=2),1e-8)
        overlap=np.maximum(radius[:,None]+radius[None,:]-distance,0)
        x+=.31*np.sum(delta*(overlap/distance)[:,:,None],axis=1)
        x=np.clip(x,[37,6],[159,102])
    x/=scale
    pos=dict(zip(g,x))
    links=sorted(g.edges(data='weight'),key=lambda e:e[2])
    w=np.array([e[2] for e in links]);w=w/max(w)
    for (a,b,_),v in zip(links,w):
        ax.plot(*zip(pos[a],pos[b]),color='#42647a',lw=.26+1.32*v,alpha=.25+.55*v,zorder=1)
    ax.scatter(*x.T,s=21 if len(g)>55 else 36,c=color,edgecolors='white',linewidths=.45,zorder=2)
    spots=[(.16,.73),(.16,.27),(.84,.73),(.84,.27)]
    order=min(permutations(hubs),key=lambda perm:sum(np.linalg.norm(pos[v]-s) for v,s in zip(perm,spots)))
    for v,(xx,yy) in zip(order,spots):
        a,b=pos[v]
        # Keep d57 Rank 1 callouts on the same side of the gap as their nodes.
        if edges[0]['day']=='d57':
            offsets={('mergeon_5_50','C2','SI'):(.102,-.066),
                     ('mergeon_10_30','C1','TAGLN'):(.102,-.074)}
            offset=offsets.get((edges[0]['method'],edges[0]['module'],v))
            if offset:
                xx,yy=a+offset[0],b+offset[1]
        ax.plot([a,xx],[b,yy],lw=1.6,color='white',zorder=3)
        ax.plot([a,xx],[b,yy],lw=.68,color=ink,zorder=4)
        ax.scatter(a,b,s=43,c=ink,edgecolors='white',linewidths=.6,zorder=5)
        ax.text(xx,yy,v,ha='right' if xx<.5 and not (edges[0]['day']=='d57' and offset) else 'left',va='center',color=ink,size=8.6,weight='bold')
    ax.set(xlim=(-.085,1.085),ylim=(0,1))
    name=edges[0]['module']
    ax.set_title(f'{name}   ·   {len(g)} genes   ·   {len(links)}/{len(edges)} edges',size=9.8,color=ink,pad=3)
def render(out):
    data={}
    with gzip.open(root/'Figure_S3_network_edges.csv.gz','rt') as f:
        for e in csv.DictReader(f):
            data.setdefault((e['day'],e['method']),{}).setdefault(e['module'],[]).append(e)
    with PdfPages(out/'Figure_S3_networks.pdf') as pdf:
        for day,letter,main in [('d54','A','B'),('d57','B','D')]:
            fig=plt.figure(figsize=(8,10.8))
            def label(x,y,t,size=10,c=ink,b=False,ha='left'):
                fig.text(x,y,t,fontsize=size,color=c,weight='bold' if b else 'normal',va='center',ha=ha)
            def line(y):
                fig.add_artist(Line2D([.015,.985],[y,y],transform=fig.transFigure,color='#bdcbd4',lw=.75))
            label(.015,.972,'Supplementary Figure S3'+letter,12,ink,True)
            label(.985,.972,'Human fetal intestine   /   Figure 3'+main,10,muted,False,'right')
            label(.015,.929,day+'   Gene networks ranked by annotation η²',17,ink,True)
            for j,t in enumerate(['Method','Rank 1','Rank 2']):
                label([.015,.375,.79][j],.884,t,11,muted,True,'center' if j else 'left')
            for i,(m,title,detail,color) in enumerate(methods):
                top=.863-i*.184
                line(top)
                fig.add_artist(Rectangle((.015,top-.119),.005,.055,transform=fig.transFigure,color=color))
                label(.031,top-.080,title,10.6,ink,True)
                label(.031,top-.104,detail,9,muted)
                mods=list(data[day,m].values())
                for j in range(2):
                    ax=fig.add_axes([.175+.415*j,top-.177,.40,.139]);ax.axis('off')
                    if j<len(mods):panel(ax,mods[j],color)
                    else:ax.text(.5,.5,'Only one eligible module',ha='center',va='center',color=muted,fontsize=10)
            line(.127)
            # Explanatory text is in the manuscript legend.
            bounds=mpl.transforms.Bbox.from_extents(0,1.2,8,10.8)
            pdf.savefig(fig,bbox_inches=bounds)
            fig.savefig(out/f'network_{day}.png',dpi=320,bbox_inches=bounds)
            plt.close(fig)
if __name__=='__main__':render(root)
