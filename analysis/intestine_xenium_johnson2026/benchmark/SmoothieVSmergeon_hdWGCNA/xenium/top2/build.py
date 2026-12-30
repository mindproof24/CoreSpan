from pathlib import Path
import base64, json, io
from html import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
root=out.parent
metrics=pd.read_csv(root/'modules.csv')
full=json.loads((root/'full_correlation/gene_sets.json').read_text())
records=[]
panels=[]
options=[]
images={}
for day in ['d54','d57']:
    src=root.parents[1]/'official_results'/day
    z=np.load(src/'counts.npz')
    genes=pd.Index(z['genes'])
    xy=pd.read_csv(src/'cells.csv',index_col='cell_id').loc[z['cell_ids'],['x_centroid','y_centroid']].to_numpy()
    x=z['counts'].astype(float)
    x=np.log1p(x*10000/x.sum(1,keepdims=True))
    p=np.clip(x/np.array([np.quantile(v[v>0],.99) for v in x.T]),0,1)
    sets=json.loads((root/day/'modules.json').read_text())
    for bounds in ['5-50','10-30']:
        method='mergeon_'+bounds.replace('-','_')
        assert sets[method]==full[f'{day}/full/{bounds}']
    for rank in ['genes','Moran','eta2']:
        key=day+'_'+rank
        options.append(f'<option value="{key}">{day} · {rank}</option>')
        cards=[]
        for method,g in metrics[metrics.day==day].groupby('method'):
            top=g.sort_values([rank,'module'],ascending=[False,True]).head(2)
            records.append([day,rank,method,','.join(top.module),len(top),top.genes.sum(),top.Moran.mean(),top.eta2.mean()])
            cards.append(f'<h3>{method}</h3><div class="grid">')
            for row in top.itertuples():
                members=sets[method][row.module]
                idx=genes.get_indexer(members)
                assert min(idx)>=0
                name=f'{day}_{method}_{row.module}'
                if name not in images:
                    fig,ax=plt.subplots(figsize=(4.1,3))
                    artist=ax.scatter(*xy.T,c=p[:,idx].mean(1),s=2,cmap='viridis',vmin=0,vmax=1,linewidths=0)
                    ax.set_aspect('equal');ax.invert_yaxis();ax.axis('off')
                    fig.colorbar(artist,ax=ax,shrink=.7,label='Activity')
                    buf=io.BytesIO();fig.savefig(buf,format='png',bbox_inches='tight',dpi=105);plt.close(fig)
                    images[name]=base64.b64encode(buf.getvalue()).decode()
                cards.append(f'<article><b>{row.module} · {row.genes} genes</b><br>I {row.Moran:.4f} · η² {row.eta2:.4f}<img data-map="{name}" alt="세포별 공간 activity"><details><summary>유전자 목록</summary>{escape(", ".join(members))}</details></article>')
            cards.append('</div>')
        panels.append(f'<section id="{key}" {"" if len(panels)==0 else "hidden"}>'+''.join(cards)+'</section>')
table=pd.DataFrame(records,columns=['day','rank','method','selected','n','genes','Moran','eta2'])
table.to_csv(out/'comparison.csv',index=False)
(out/'index.html').write_text('''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Xenium top 2</title><style>body{font:16px/1.55 system-ui;max-width:950px;margin:auto;padding:2em;color:#17393b;background:#f6f9f8}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1em}article{background:white;padding:1em;border:1px solid #c8d9d7;border-radius:8px}img{width:100%;display:block}select{font:inherit}</style><h1>Xenium · 대표 모듈 2개</h1><p>genes는 크기순, Moran은 공간 연속성순, eta2는 annotation 설명률순입니다. 모든 지도는 같은 날짜 내 동일 좌표 및 activity 범위 0–1을 사용합니다. d54 Mergeon 10–30은 모듈이 하나입니다.</p><label>날짜와 선택 기준 <select id="pick">'''+''.join(options)+'</select></label>'+''.join(panels)+'<script>const maps='+json.dumps(images)+';function render(){for(const s of document.querySelectorAll("section")){s.hidden=s.id!==pick.value;if(!s.hidden)for(const i of s.querySelectorAll("img"))if(!i.src)i.src="data:image/png;base64,"+maps[i.dataset.map]}}pick.onchange=render;render()</script></html>')
print(table[table['rank']!='eta2'].round(4).to_string(index=False))
