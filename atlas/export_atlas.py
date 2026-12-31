"""Export a standalone interactive network atlas from prepared AnnData."""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

import anndata
import networkx as nx
import numpy as np
from scipy import sparse


def export_atlas(adata, output, title="Network atlas"):
    matrix = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["X_umap"])
    if coords.shape != (adata.n_obs, 2) or not np.isfinite(coords).all():
        raise ValueError("X_umap must contain two finite coordinates per cell")
    if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1:
        raise ValueError("X must contain scaled expression in [0, 1]")
    clusters = adata.obs["cluster"].astype(str).to_numpy()
    labels = adata.uns["cluster_labels"]
    ids = [str(key) for key in labels]
    if set(ids) != set(clusters) or set(ids) & {"all", "best"}:
        raise ValueError("cluster_labels must match observed clusters; all and best are reserved")
    networks, activities, columns = [], [], []
    for name, core in adata.uns["cores"].items():
        genes = list(core["genes"])
        indices = adata.var_names.get_indexer(genes)
        if (indices < 0).any():
            raise ValueError(f"Missing member genes in {name}")
        values = np.asarray(matrix[:, indices], dtype=float)
        edges = np.asarray(core["edges"])
        a, b = edges[:, :2].astype(int).T
        ref = edges[:, 2]
        graph = nx.Graph()
        graph.add_nodes_from(range(len(genes)))
        graph.add_weighted_edges_from(zip(a, b, ref))
        positions = nx.spring_layout(graph, seed=42)
        tree = nx.maximum_spanning_tree(graph)
        regions = {}
        for label in ["all", *ids]:
            rows = values if label == "all" else values[clusters == label]
            detected = (rows > 0).astype(float)
            support = (rows.T @ rows / len(rows))[a, b]
            regions[label] = dict(cells=len(rows), activity=rows.mean(), expression=rows.mean(0),
                                  coverage=detected.mean(0), support=support, weight=ref * support,
                                  joint=(detected.T @ detected / len(rows))[a, b])
        annotations = []
        if "annotations" in core:
            for row in core["annotations"].itertuples(index=False):
                source, target = int(row.source), int(row.target)
                if not (0 <= source < len(genes) and 0 <= target < len(genes)):
                    raise ValueError(f"Annotation endpoint outside core {name}")
                if row.layer not in {"tf", "kinase", "reactome"} or row.sign not in {"positive", "negative", "unknown"}:
                    raise ValueError(f"Unknown annotation layer or sign in {name}")
                annotations.append(dict(source=source, target=target, layer=row.layer, sign=row.sign))
        networks.append(dict(component=name, genes=genes, regions=regions, annotations=annotations,
                             best=max(ids, key=lambda label: regions[label]["activity"]),
                             coordinates=[positions[i] for i in range(len(genes))],
                             edges=[dict(source=i, target=j, reference=r, backbone=tree.has_edge(i,j))
                                    for i,j,r in zip(a,b,ref)]))
        activities.append(values.mean(1))
        columns.append(base64.b64encode(values.T.astype("<f4").tobytes()).decode())
    palette = ["#0072B2","#B94224","#00846B","#9863AD","#9D7400"]
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.expression_hierarchy_atlas.mergeon_core_atlas.core_components import correlation_map
    activity = np.column_stack(activities)
    xy, _, _ = correlation_map(activity)
    data = dict(ids=ids, labels=[str(labels[i]) for i in ids], colors=[palette[i % len(palette)] for i in range(len(ids))],
                cells=[dict(cell_id=name, leiden=cluster, phate1=x, phate2=y)
                       for name,cluster,(x,y) in zip(adata.obs_names,clusters,coords)],
                cores=[dict(component_id=n["component"], xy=pos) for n, pos in zip(networks, xy)],
                activity=activity, cell_p=columns, gene_networks=networks)
    template = Path(__file__).with_name("viewer.html.in").read_text()
    payload = json.dumps(data, default=lambda v: v.tolist(), separators=(",", ":"), allow_nan=False)
    Path(output).write_text(template.replace("__TITLE__",html.escape(title)).replace("__DATA__",payload.replace("<", r"\u003c")),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--title", default="Network atlas")
    args = parser.parse_args()
    export_atlas(anndata.read_h5ad(args.input), args.output, args.title)
