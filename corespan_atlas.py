"""Build an offline UMAP network atlas from a prepared atlas or a raw-count panel."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
from scipy import sparse

from atlas.export_atlas import export_atlas


def prepare_counts(adata, counts, cluster_key, min_genes, max_genes):
    if "X_umap" not in adata.obsm:
        raise ValueError("Supply a two-dimensional embedding in obsm['X_umap'].")
    if not adata.var_names.is_unique:
        raise ValueError("Gene names must be unique.")
    if cluster_key not in adata.obs or adata.obs[cluster_key].isna().any():
        raise ValueError(f"Supply complete cluster labels in obs[{cluster_key!r}].")
    if not 2 <= min_genes <= max_genes:
        raise ValueError("Expected 2 <= min_genes <= max_genes.")
    counts = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("Discovery requires nonnegative integer counts.")
    # Normalize across the complete supplied panel before removing constant genes.
    totals = counts.sum(axis=1, dtype=float)[:, None]
    expr = np.log1p(np.divide(counts * 1e4, totals, out=np.zeros(counts.shape), where=totals > 0))
    keep = expr.var(axis=0) > 1e-12
    if keep.sum() < min_genes:
        raise ValueError("Too few variable genes for the requested core size.")
    expr = expr[:, keep]
    names = adata.var_names[keep]
    corr = np.maximum(0, np.corrcoef(expr.T))
    np.fill_diagonal(corr, 0)
    neighbors = np.argsort(-corr, kind="stable")[:, :50]
    graph = np.zeros_like(corr)
    np.put_along_axis(graph, neighbors, np.take_along_axis(corr, neighbors, axis=1), axis=1)
    graph = np.maximum(graph, graph.T)

    source = Path(__file__).resolve().parent / "analysis/expression_hierarchy_atlas"
    sys.path.insert(0, str(source))
    from hierarchy_algorithms import kruskal
    from mergeon_core_atlas.core_components import candidates, select_optimal_components

    tree = kruskal(sparse.csr_matrix(graph))
    table, index = candidates(tree, nmin=min_genes, nmax=max_genes)
    selected, _, _ = select_optimal_components(tree, table)
    if len(selected) == 0:
        raise ValueError("No eligible core found with the specified gene panel and size bounds.")
    cores = {}
    for number, node in enumerate(selected, 1):
        members = np.asarray(index.genes(node))
        weights = graph[np.ix_(members, members)]
        a, b = np.nonzero(np.triu(weights, 1))
        cores[f"C{number}"] = dict(genes=names[members].tolist(),
                                   edges=np.column_stack((a, b, weights[a, b])))
    q99 = np.array([np.quantile(v[v > 0], .99) for v in expr.T])
    prepared = ad.AnnData(np.minimum(expr / q99, 1), obs=adata.obs[[cluster_key]].copy(),
                          var=adata.var.loc[names, []].copy())
    prepared.obs["cluster"] = adata.obs[cluster_key].astype(str)
    prepared.uns["cluster_labels"] = {c:c for c in prepared.obs["cluster"].unique()}
    prepared.uns["cores"] = cores
    prepared.obsm["X_umap"] = adata.obsm["X_umap"].copy()
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--counts", metavar="X_OR_LAYER", help="Discover cores using X or a named raw-count layer")
    parser.add_argument("--cluster-key", default="leiden")
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=30)
    parser.add_argument("--title", default="Network atlas")
    args = parser.parse_args()
    obj = ad.read_h5ad(args.input)
    if args.counts:
        counts = obj.X if args.counts == "X" else obj.layers[args.counts]
        obj = prepare_counts(obj, counts, args.cluster_key, args.min_genes, args.max_genes)
    elif "cores" not in obj.uns:
        parser.error("For discovery, specify --counts X or --counts LAYER and --cluster-key COLUMN.")
    export_atlas(obj, args.output, args.title)


if __name__ == "__main__":
    main()
