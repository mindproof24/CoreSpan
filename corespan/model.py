"""CoreSpan discovery from AnnData and recovery of induced subgraphs."""
import anndata as ad
import numpy as np
from scipy import sparse

from .components import candidates, select_optimal_components
from .graph import positive_graph
from .hierarchy import kruskal
from .preprocessing import _counts, gene_mask, validate_counts


def prepare_counts(adata, counts, cluster_key, min_genes, max_genes, *, log1p_cp10k=False,
                   min_detection=.05, keep_ribo=False, keep_mt=False, exclude_genes=()):
    validate_counts(adata, counts, cluster_key, min_genes, max_genes, log1p_cp10k=log1p_cp10k)
    mask = gene_mask(adata, counts, min_detection, keep_ribo, keep_mt, exclude_genes)
    # Preserve the full-panel denominator even when materializing only retained genes.
    subset = counts[:, mask]
    expr = subset.toarray() if sparse.issparse(subset) else np.asarray(subset)
    if log1p_cp10k:
        expr = expr.astype(float, copy=False)
    else:
        totals = np.asarray(counts.sum(axis=1, dtype=float)).reshape(-1, 1)
        expr = np.log1p(np.divide(expr * 1e4, totals, out=np.zeros(expr.shape), where=totals > 0))
    keep = expr.var(axis=0) > 1e-12
    if keep.sum() < min_genes:
        raise ValueError("Too few variable genes for the requested core size.")
    expr = expr[:, keep]
    names = adata.var_names[mask][keep]
    graph = positive_graph(expr)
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


def fit(adata, *, counts="counts", cluster_key="leiden", min_genes=10, max_genes=30,
        log1p_cp10k=False, min_detection=.05, keep_ribo=False, keep_mt=False, exclude_genes=()):
    """Discover cores and return prepared AnnData without writing files."""
    return prepare_counts(adata, _counts(adata, counts), cluster_key, min_genes, max_genes,
                          log1p_cp10k=log1p_cp10k, min_detection=min_detection,
                          keep_ribo=keep_ribo, keep_mt=keep_mt, exclude_genes=exclude_genes)
