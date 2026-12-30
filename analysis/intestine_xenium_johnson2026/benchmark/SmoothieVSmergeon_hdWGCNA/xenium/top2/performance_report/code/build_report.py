"""Reconstruct the published-in-workspace Xenium top-two comparison."""
from pathlib import Path
from html import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
TOP = OUT.parent
XENIUM = TOP.parent
METHODS = {
    "mergeon_5_50": "CoreSpan 5–50",
    "hdWGCNA": "hdWGCNA",
    "Smoothie": "Smoothie",
    "mergeon_10_30": "CoreSpan 10–30",
}
COLORS = ["#E5A164", "#C77874", "#E5C665", "#E5A164"]

def collect():
    modules = pd.read_csv(XENIUM / "modules.csv", dtype={"module": str})
    records = []
    for (day, method), group in modules.groupby(["day", "method"]):
        for rank in ["genes", "Moran", "eta2"]:
            chosen = group.sort_values([rank, "module"], ascending=[False, True]).head(2)
            records.append(dict(day=day, rank=rank, method=method, selected=",".join(chosen.module),
                                n=len(chosen), genes=chosen.genes.sum(), Moran=chosen.Moran.mean(),
                                eta2=chosen.eta2.mean()))
    key = ["day", "rank", "method"]
    table = pd.DataFrame(records).set_index(key).sort_index()
    reference = pd.read_csv(TOP / "comparison.csv").set_index(key).sort_index()
    pd.testing.assert_frame_equal(table, reference, atol=1e-12, rtol=0)
    table.to_csv(OUT / "tables/top2.csv")
    return table

def draw_networks(fig, source):
    """Figure 3I uses the same d54 edge subset as Supplementary Figure S3A."""
    import json
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib import patheffects
    modules = json.loads((source / "modules.json").read_text())["mergeon_5_50"]
    archive = next(p for p in XENIUM.parents if (p/"figures/Figure_S3_network_edges.csv.gz").is_file())
    edges = pd.read_csv(archive/"figures/Figure_S3_network_edges.csv.gz")
    edges = edges.query("day == 'd54' and method == 'mergeon_5_50'")
    fig.text(.705,.239,"I    d54 co-expression networks",ha="center",weight="bold")
    for j,(core,col) in enumerate([("C1","#a04823"),("C3","#2c6288")]):
        genes = modules[core]
        raw = edges[edges.module.eq(core)]
        shown = raw[raw.displayed].sort_values("weight")
        assert set(shown.source) | set(shown.target) == set(genes)
        assert (len(genes),len(shown),len(raw)) == [(9,12,36),(29,54,402)][j]
        # Fixed coordinates give marker labels room without changing vertex membership.
        if core == "C1":
            pos = dict(COL1A1=(.32,.56),COL1A2=(.53,.85),COL3A1=(.64,.51),
                       VIM=(.78,.79),COL6A2=(.82,.34),DCN=(.22,.36),
                       FNDC1=(.39,.22),FIBIN=(.65,.12),SHISA3=(.28,.07))
            labels = dict(COL1A1=(-.025,.04),COL1A2=(0,.09),COL3A1=(.038,.04),
                          VIM=(.04,.02),COL6A2=(0,-.087),DCN=(-.036,0),
                          FNDC1=(.035,.04),FIBIN=(.034,0),SHISA3=(-.025,0))
        else:
            pos = dict(SI=(.45,.42),VIL1=(.56,.61),EPCAM=(.58,.32))
            ring = "CDX2 EREG CFTR RNF43 KRT19 PDX1 SHH IHH LRP5 LGR4 FZD5 ERBB2 FABP2 CD68 RBP2 LGALS2 ID2 ASCL2 LGR5 RFX6 REG4 CDH1 ERBB3 MET TFF3 AMHR2".split()
            for gene,angle in zip(ring,np.arange(len(ring))*2*np.pi/len(ring)):
                pos[gene]=(.5+.335*np.cos(angle),.5+.402*np.sin(angle))
            labels = dict(SI=(-.045,-.01),VIL1=(.025,.052),EPCAM=(.008,-.061),
                          CDX2=(.022,0),KRT19=(.023,.043),SHH=(0,.069),
                          FABP2=(-.02,0),LGR5=(-.02,-.036),CDH1=(.026,-.04))
        assert set(pos)==set(genes)
        mid = .556+.287*j
        ax = fig.add_axes([mid-.136,.036,.272,.158])
        ax.axis("off")
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.add_collection(LineCollection([[pos[a],pos[b]] for a,b in zip(shown.source,shown.target)],
                                        linewidths=2.15*shown.weight.to_numpy(),colors="#567187",alpha=.67))
        ax.scatter(*zip(*pos.values()),s=32 if j==0 else 21,c=col,edgecolors="white",linewidths=.58,zorder=3)
        for name,(u,v) in labels.items():
            x,y=pos[name]
            ax.text(x+u,y+v,name,ha="left" if u>0 else "right" if u<0 else "center",va="center",
                    fontsize=6.45,color="#162b3b",zorder=5,
                    path_effects=[patheffects.withStroke(linewidth=2.0,foreground="white")])
        fig.text(mid,.207,f"{core}  ·  {len(shown)}/{len(raw)} edges",ha="center",fontsize=8,weight="bold",color=col)
    fig.text(.613,.013,"Pearson r",fontsize=7.2,ha="right",va="center")
    for j,w in enumerate((.2,.5,.8)):
        x=.629+.091*j
        fig.add_artist(Line2D([x,x+.038],[.013,.013],lw=2.15*w,color="#567187",alpha=.67,transform=fig.transFigure))
        fig.text(x+.046,.013,str(w),va="center",fontsize=7)


def figure(table):
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.linewidth": .7})
    fig = plt.figure(figsize=(7.5, 8.1))
    grid = fig.add_gridspec(2, 2, left=.085, right=.98, bottom=.60, top=.96,
                            wspace=.25, hspace=.65)
    for i, day in enumerate(("d54", "d57")):
        for j, (metric, title) in enumerate([("Moran", "Moran’s I"), ("eta2", "Annotation η²")]):
            ax = fig.add_subplot(grid[i, j])
            ax.set_title(f"{'ABCD'[2*i+j]}    {day} · {title}", loc="left", weight="bold", fontsize=10)
            for k, method in enumerate(METHODS):
                row = table.loc[(day, metric, method)]
                value = row[metric]
                ax.bar(k, value, width=.62, color=COLORS[k], edgecolor="#43515C",
                       linewidth=.6)
                ax.text(k, value+.024, f"{value:.3f}" + ("¹" if row.n == 1 else ""), ha="center", fontsize=8)
            ax.set_ylim(0,1.03)
            ax.set_yticks([0,.5,1])
            ax.set_xticks(range(4), ["CoreSpan\n5–50","hdWGCNA","Smoothie","CoreSpan\n10–30"])
            ax.tick_params(axis="x", length=0, labelsize=8, labelbottom=True)
            ax.spines[["right","top"]].set_visible(False)
    source = XENIUM.parents[1] / "official_results/d54"
    cells = pd.read_csv(source/"cells.csv", index_col="cell_id")
    activity = pd.read_csv(source/"mergeon_5_50_activity.csv.gz",index_col="cell_id").loc[cells.index]
    for x, y, core, title in [(.365,.333,"C1","F    C1 · 9 genes"),(.685,.333,"C3","G    C3 · 29 genes")]:
        ax = fig.add_axes([x,y,.27,.185])
        order = activity[core].sort_values().index
        ax.scatter(cells.loc[order,"x_centroid"], cells.loc[order,"y_centroid"], c=activity.loc[order,core],
                   cmap="magma_r",vmin=0,vmax=1,s=1,linewidths=0,rasterized=True)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(x+.135,y+.201,title,ha="center",weight="bold")
        ax.add_artist(AnchoredSizeBar(ax.transData,250,"250 µm",loc="lower right",frameon=False,size_vertical=9,fontproperties={"size":7}))
    labels=["1: Crypt (proliferating-high)","1: EC (mid-villus)","1: ECs","2: FABP5","2: PDGFRA/SHISA3 (lo)","2: SHISA3, VIM-lo"]
    means=activity.groupby(cells.annotation).mean().loc[labels,["C1","C3"]]
    fig.text(.205,.239,"H    Mean activity by annotation",ha="center",weight="bold")
    ax=fig.add_axes([.5,.026,.153,.174])
    image=ax.imshow(means,cmap="magma_r",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks([0,1],["C1","C3"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(6),labels,fontsize=7)
    ax.tick_params(length=0)
    annotation_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#5B509E"]
    # Mark each row with its corresponding spatial-map colour.
    for row, color in enumerate(annotation_colors):
        ax.scatter(-.06, row, transform=ax.get_yaxis_transform(), marker="s",
                   color=color, s=20, clip_on=False)
    ax.tick_params(axis="y", pad=11)
    spatial = fig.add_axes([.045,.333,.27,.185])
    fig.text(.18,.534,"E    Author annotation · d54",ha="center",weight="bold")
    spatial.scatter(cells.x_centroid, cells.y_centroid, s=1, color="#DADDE0",
                    linewidths=0, rasterized=True)
    for label, color in zip(labels, annotation_colors):
        group = cells.loc[cells.annotation.eq(label)]
        spatial.scatter(group.x_centroid, group.y_centroid, s=1, color=color,
                        linewidths=0, rasterized=True)
    spatial.invert_yaxis()
    spatial.set_aspect("equal")
    spatial.axis("off")
    spatial.add_artist(AnchoredSizeBar(spatial.transData, 250, "250 µm", loc="lower right",
                                      frameon=False, size_vertical=9, fontproperties={"size":7}))
    fig.text(.18,.310,"Grey: other author annotations",ha="center",fontsize=7,color="#555B60")
    for (i,j),v in np.ndenumerate(means.to_numpy()):
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>.44 else "black",fontsize=8)
    fig.colorbar(image,cax=fig.add_axes([.597,.318,.126,.008]),orientation="horizontal",ticks=[0,.5,1]).set_label("Core activity",fontsize=8,labelpad=0)
    # Centre the entire H panel, including the annotation names to its left.
    fig.canvas.draw()
    bounds = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    ax.set_position([pos.x0 + .205 - (bounds.x0 + bounds.x1)/2, pos.y0, pos.width, pos.height])
    draw_networks(fig, source)
    for suffix in ["png","pdf"]:
        fig.savefig(OUT/f"figures/performance_top2.{suffix}",dpi=350)
    plt.close(fig)

def document(table):
    captions = {"genes":"유전자 수순", "Moran":"공간 연속성순", "eta2":"annotation 설명률순"}
    sections = []
    for rank in ["Moran","eta2","genes"]:
        rows = table.xs(rank,level="rank").reset_index()
        rows.method = rows.method.map(METHODS)
        rows = rows.rename(columns=dict(day="날짜",method="방법",selected="선택 모듈",n="모듈 수",genes="유전자 수",Moran="Moran’s I",eta2="η²"))
        sections.append(f'<h3>{escape(captions[rank])}</h3>'+rows.to_html(index=False,float_format=lambda v:f"{v:.4f}",border=0))
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>장 Xenium 상위 모듈 성능</title>
<style>body{max-width:960px;margin:3em auto;padding:0 18px;color:#19303a;font:16px/1.6 system-ui}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:.3em;border-bottom:1px solid #ddd}h2{margin-top:2em}a{color:#006f68}@media print{body{margin:0}table{break-inside:avoid}}</style>
<h1>태아 장 Xenium에서 상위 모듈의 공간 성능</h1>
<p>d54와 d57 모두에서 CoreSpan 5–50의 상위 두 모듈이 가장 높은 annotation 설명률을 보였다. 공간 연속성은 d54에서 CoreSpan 5–50이 두 비교 방법보다 높았고, d57에서는 hdWGCNA가 가장 높았다.</p>
<figure><img src="figures/performance_top2.png" alt="날짜별 Moran’s I와 annotation 설명률. 상세 수치는 아래 표에 제시."><figcaption>Figure 1. 각 패널은 해당 지표로 모듈을 정렬해 상위 두 개를 평균했다. 같은 방법에서도 좌우 패널은 서로 다른 모듈을 선택할 수 있다. d54의 CoreSpan 10–30은 하나만 발견되어 위첨자 ¹로 표시했다.</figcaption></figure>
<h2>평가 설계</h2><p>d54는 6,913세포 × 290유전자, d57은 9,363세포 × 288유전자이다. 각 날짜에서 독립적으로 발견한 모듈을 평가했다. CoreSpan 5–50과 10–30의 숫자는 후보 모듈당 유전자 수 범위다. hdWGCNA와 Smoothie에서는 기존 benchmark에 기록된 모든 평가 모듈을 후보로 삼았다. 추가적인 상한은 적용하지 않았다.</p>
<p>모듈 활동도는 각 유전자의 log 정규화 발현을 날짜별 양수 발현 99분위수로 나누어 [0,1]로 자른 뒤 모듈 내 평균으로 구했다. Moran’s I는 세포 중심 좌표의 대칭 8-최근접 이웃 그래프(최대 200 µm)에서 활동도의 공간 연속성을 측정한다. η²는 전체 활동도 분산 중 기존 annotation 간 차이가 설명하는 비율이다. 각 방법과 날짜 안에서 정렬하고 동점에서는 모듈 ID 오름차순을 사용했다.</p>
<h2>해석 범위</h2><p>d54에서 CoreSpan 5–50의 C3와 C1은 총 38개 유전자로 두 지표 모두에서 같은 방법의 상위 두 자리를 차지했다. 38개는 사전 지정한 총량이 아니다. d57에서는 공간 연속성과 annotation 분리도의 순위가 갈렸다. 지표별 최고 점수는 선택과 평가에 같은 조직을 사용한 기술 통계다. 독립 표본에서의 우위나 통계적 유의성은 이 비교에서 추정하지 않았다. CS-CORE + TOM을 포함한 별도 표에서는 크기순으로 평가했다.</p>
<h2>선택 기준별 모듈과 원점수</h2>"""
    page += "".join(sections) + """<h2>재현 및 출처</h2><p><a href="code/build_report.py">보고서 생성 코드</a> · <a href="tables/top2.csv">검증된 결과표</a> · <a href="../index.html">선택 모듈의 실제 조직 지도</a> · <a href="../../modules.csv">모듈별 원점수</a> · <a href="../build.py">기존 순위 및 지도 생성 코드</a> · <a href="../../run.py">공통 활동도와 지표 계산</a> · <a href="../../cscore/comparison.csv">CS-CORE 포함 크기순 비교</a></p>
<p>performance_report 폴더에서 실행</p><pre>python code/build_report.py</pre>
<p>기존 모듈별 점수에서 24개 순위 결과를 재집계하고, 선택 모듈 ID·개수·유전자 수·두 평균 지표를 기존 top2/comparison.csv와 대조한 뒤 그림을 생성한다.</p></html>"""
    (OUT/"index.html").write_text(page,encoding="utf-8")

if __name__=="__main__":
    (OUT/"tables").mkdir(exist_ok=True)
    (OUT/"figures").mkdir(exist_ok=True)
    results=collect()
    figure(results)
    document(results)
