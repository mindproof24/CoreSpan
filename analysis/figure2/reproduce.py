"""Reconstruct the illustrated example from the archived Figure 2 heatmap."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "expression_hierarchy_atlas"))
from hierarchy_algorithms import kruskal
from mergeon_core_atlas.core_components import candidates, select_optimal_components

genes = [f"G{i+1}" for i in range(10)]
cells = [f"Cell{i+1:02}" for i in range(20)]

def digitize():
    with Image.open(HERE.parents[1] / "figures/Figure_2.png") as image:
        assert image.size == (3780, 3288)
        rgb = np.asarray(image.convert("RGB"))
    palette = rgb[1470, 460:1320].astype(float)
    colors = rgb[375 + 45*np.arange(20)[:, None], 318 + 132*np.arange(10)]
    return np.linalg.norm(colors[:, :, None] - palette, axis=-1).argmin(2) / len(palette)

def reconstruct(x=None):
    # Snap the approximate block correlations to the simple levels suggested
    # by the digitized heatmap. Only the three merge levels are captioned.
    target = np.full((10,10), -0.06)
    for offset, level in [(0,.64),(5,.54)]:
        block = target[offset:offset+5,offset:offset+5]
        block[:] = level
        block[:3,:3] = .84
        block[3:,3:] = .78
    target[4,5] = target[5,4] = .20
    np.fill_diagonal(target,1)
    if x is None:
        # A deterministic synthetic realization with the same target correlations.
        basis = np.eye(20, 10) - 1/20
        q, _ = np.linalg.qr(basis)
        y = q @ np.linalg.cholesky(target).T
        return (y-y.min())/np.ptp(y)
    assert np.max(abs(np.corrcoef(x.T)-target)) < .03
    # Symmetric whitening and recolouring preserve the cell ordering.
    def power(a, exponent):
        values, vectors = np.linalg.eigh(a)
        assert values.min() > 0
        return (vectors * values**exponent) @ vectors.T
    z = (x-x.mean(0))/x.std(0)
    y = z @ power(np.corrcoef(x.T),-.5) @ power(target,.5)
    y = y*x.std(0)+x.mean(0)
    return (y-y.min())/np.ptp(y)

def analyze(x):
    corr = np.corrcoef(x.T)
    graph = np.maximum(corr,0)
    np.fill_diagonal(graph,0)
    tree = kruskal(sparse.csr_matrix(graph))
    table, index = candidates(tree,5,50,.001,.1)
    selected, labels, total = select_optimal_components(tree,table)
    groups = sorted((sorted(index.genes(u)),u) for u in selected)
    assert [g for g,u in groups] == [list(range(5)),list(range(5,10))]
    np.testing.assert_allclose([tree.height[u] for g,u in groups]+[tree.height[tree.root],total],[.64,.54,.20,3.90])
    row,col = np.where(np.triu(graph,1)>0)
    forest = set(tree.edge_id[10:])
    edges = pd.DataFrame([dict(source=genes[i],target=genes[j],pearson=graph[i,j],
        component='bridge' if labels[i]!=labels[j] else f'C{1+i//5}',in_tree=k in forest)
        for k,(i,j) in enumerate(zip(row,col))])
    assert list(edges.query("component=='bridge'").source)==['G5']
    assert list(edges.query("component=='bridge'").target)==['G6']
    for name in ('C1','C2'):
        sub = edges[edges.component==name]
        assert len(sub)==10 and sub.in_tree.sum()==4
    edges.to_csv(HERE/'edges.csv',index=False)
    summary = pd.DataFrame([dict(core=f'C{k}',genes=' '.join(genes[i] for i in g),
        formation=tree.height[u],parent=tree.height[table.parent.iloc[u]],
        persistence=table.persistence.iloc[u],score=table.score.iloc[u]) for k,(g,u) in enumerate(groups,1)])
    summary.round(8).to_csv(HERE/'cores.csv',index=False)
    print(summary.to_string(index=False))
    return graph,tree,summary

def draw(x,graph,tree,summary):
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    a,b,c,d=axes.flat
    a.imshow(x,cmap='Blues',aspect='auto')
    a.set(xticks=range(10),xticklabels=genes,yticks=[0,9,19],yticklabels=[1,10,20],ylabel='Cell')
    angles=np.arange(5)*2*np.pi/5
    xy=np.c_[np.cos(angles),np.sin(angles)]
    xy=np.vstack([xy,xy+[2.85,0]])
    xy[[0,4]]=xy[[4,0]]
    xy[[5,7]]=xy[[7,5]]
    for ax in (b,d):
        ax.axis('off')
        ax.set_aspect('equal')
        ax.margins(.12)
        for i,j in zip(*np.where(np.triu(graph,1)>0)):
            if ax is d and i//5!=j//5:continue
            color='#29455c' if ax is b else ['#007c88','#bf5218'][i//5]
            ax.plot(*xy[[i,j]].T,lw=3*graph[i,j],color=color)
        for i,(xx,yy) in enumerate(xy):
            ax.text(xx,yy,genes[i],ha='center',va='center',color='white',
                    bbox=dict(boxstyle='circle',fc='#18384d',ec='white'))
    linkage=np.array([[tree.left[u],tree.right[u],1-tree.height[u],tree.size[u]] for u in range(10,len(tree.size))])
    dendrogram(linkage,labels=genes,ax=c,orientation='bottom',color_threshold=.6,above_threshold_color='#345268')
    c.set(yticks=[0,.36,.46,.8],yticklabels=['1.00','0.64','0.54','0.20'],ylabel='Pearson threshold')
    c.set_xlabel('     '.join(f'{r.core} score = {r.score:.2f}' for r in summary.itertuples()))
    for ax,title in zip(axes.flat,['A   Synthetic expression','B   Positive Pearson edges','C   Threshold hierarchy','D   Induced subgraphs']):
        ax.set_title(title,loc='left',weight='bold',pad=20)
    fig.savefig(HERE/'Figure_2_reconstructed.pdf')
    plt.close(fig)

if __name__=='__main__':
    raw = digitize() if '--digitize' in sys.argv else None
    if raw is not None:
        pd.DataFrame(raw,index=cells,columns=genes).to_csv(HERE/'digitized.csv')
    pd.DataFrame(reconstruct(raw),index=cells,columns=genes).to_csv(HERE/'expression.csv')
    x=pd.read_csv(HERE/'expression.csv',index_col=0).to_numpy()
    draw(x,*analyze(x))
