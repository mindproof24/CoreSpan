"""Figure 4 for author-annotated dopamine neurons. Run after da_benchmark and da_hd."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parent / "da_author"

def score():
    from da_benchmark import read_modules
    labels = pd.read_csv(ROOT.parents[2]/'data/GSE168323/GSE168323_author_labels.csv.gz', index_col=0)
    records, examples = [], []
    for folder in sorted((ROOT/'fits/all').glob('*/*')):
        day, hold = folder.parts[-2:]
        train, test = [pd.read_csv(folder/k/'cells.csv') for k in ('train','test')]
        assert set(train.cell).isdisjoint(test.cell) and set(test['sample']) == {hold}
        eligible = labels[(labels.label=='Dopamine neurons') & (labels.day==int(day[1:]))]
        assert set(train.cell)|set(test.cell)==set(eligible.index) and hold not in set(train['sample'])
        genes = (folder/'genes.txt').read_text().splitlines()
        matrices = []
        for part,meta in [('train',train),('test',test)]:
            x = mmread(folder/part/'counts.mtx').T.toarray()
            norm = np.log1p(x * 1e4 / meta.depth.to_numpy()[:,None])
            matrices.append(np.corrcoef(norm.T))
        for method, modules in read_modules(folder/'train').items():
            for k,g in enumerate(modules):
                a,b = np.triu_indices(len(g),1)
                i,j = np.array(g)[a],np.array(g)[b]
                x,y = [mat[i,j] for mat in matrices]
                valid = np.isfinite(x) & np.isfinite(y)
                rho = spearmanr(x[valid],y[valid]).statistic if valid.sum()>1 else np.nan
                records.append([day,hold,method,k,len(g),len(i),valid.sum(),rho,len(test)])
                if day=='d60' and method=='Mergeon':
                    examples.append((len(g),hold,k,pd.DataFrame(dict(source=np.array(genes)[i],target=np.array(genes)[j],discovery=x,holdout=y))))
    scores=pd.DataFrame(records,columns=['day','hold','method','module','genes','pairs','valid_pairs','rho','cells'])
    scores.to_csv(ROOT/'rank_modules.csv',index=False)
    avg=scores.groupby(['day','hold','method']).rho.mean().reset_index()
    folds=pd.read_csv(ROOT/'fold_results.csv').query("group=='all'").merge(avg,how='left',validate='1:1')
    folds.to_csv(ROOT/'rank_folds.csv',index=False)
    size,hold,k,example=min(examples,key=lambda e:e[:3])
    example.to_csv(ROOT/'example.csv',index=False)
    print(hold,size,example,folds.groupby(['day','method'])[['delta_r','jaccard','rho','genes']].mean().round(4),scores.isna().sum(),(scores.pairs-scores.valid_pairs).sum(),sep='\n')

def plot():
    folds=pd.read_csv(ROOT/'rank_folds.csv')
    example=pd.read_csv(ROOT/'example.csv')
    fig=plt.figure(figsize=(8.4,9.2))
    grid=fig.add_gridspec(4,2,left=.085,right=.98,bottom=.06,top=.96,wspace=.23,hspace=.65,height_ratios=[1,1,1.3,1])
    methods=['Mergeon','Mergeon-k50','hdWGCNA','CS-CORE+TOM']
    colors=['#D98837','#D98837','#BF6164','#C4A124']
    def panel(row,col,day,metric,title):
        ax=fig.add_subplot(grid[row,col])
        for index,method in enumerate(methods):
            f=folds[(folds.day==day)&(folds.method==method)].sort_values('hold')
            assert len(f)==5
            ax.scatter(index+np.linspace(-.14,.14,5),f[metric],s=21,c=colors[index])
            ax.hlines(f[metric].mean(),index-.24,index+.24,color='#273640',lw=1.4)
        ax.set_xticks(range(4),['CoreSpan','CoreSpan\nk = 50','hdWGCNA','CS-CORE\n+ TOM'],fontsize=8)
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
        lo,hi=folds[metric].agg(['min','max'])
        ax.set_ylim(min(0,lo-.04),hi+.04)
    for d,day in enumerate(['d30','d60']):
        for j,(metric,title) in enumerate([('delta_r','Excess correlation Δr'),('jaccard','Best Jaccard overlap')]):
            panel(d,j,day,metric,f'{"ABCD"[2*d+j]}    {day} · {title}')
        panel(3,d,day,'rho',('G    ' if d==0 else '')+day+' · Mean within-module Spearman ρ')
    genes=sorted(set(example.source)|set(example.target))
    angles=np.linspace(0,2*np.pi,len(genes),endpoint=False)
    xy=dict(zip(genes,zip(np.cos(angles),np.sin(angles))))
    def edge_width(r):
        return 6.5 * abs(r)

    for j,field in enumerate(['discovery','holdout']):
        ax=fig.add_subplot(grid[2,j])
        for edge in example.itertuples():
            r=getattr(edge,field)
            ax.plot(*zip(xy[edge.source],xy[edge.target]),color='#32719C' if r>=0 else '#BE604C',lw=edge_width(r))
        for gene,(x,y) in xy.items():
            ax.scatter(x,y,s=18,color='#243746',zorder=3)
            ax.text(1.12*x,1.14*y,gene,fontsize=8,ha='left' if x>0 else 'right',va='center')
        ax.set(aspect='equal',xlim=(-1.95,1.95),ylim=(-1.15,1.15))
        ax.axis('off')
        ax.set_title(['E    d60 · Discovery (4 samples)','F    d60 · Held out (1 sample)'][j],fontsize=10,weight='bold')
        # Apply exactly the same linear mapping to both networks and their keys.
        box=grid[2,j].get_position(fig)
        center=(box.x0+box.x1)/2
        y=box.y0-.034
        fig.text(center-.15,y,'Pearson $r$',ha='left',va='center',fontsize=8.5)
        for index,value in enumerate((.1,.3,.5)):
            x=center-.068+.079*index
            fig.add_artist(Line2D([x,x+.038],[y,y],transform=fig.transFigure,
                                  color='#32719C',lw=edge_width(value)))
            fig.text(x+.046,y,f'{value:.1f}',va='center',fontsize=8)
    fig.savefig(ROOT/'Figure_4.png',dpi=350)
    fig.savefig(ROOT/'Figure_4.pdf')

if __name__=='__main__':
    score()
    plot()
