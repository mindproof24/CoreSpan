"""Expression graphs and per-gene activity scaling."""
import numpy as np


def positive_graph(expr, k=50):
    """Union of the strongest positive Pearson neighbours per gene."""
    return positive_knn(np.corrcoef(expr.T), k)


def positive_knn(r, k=50):
    """Symmetrize the positive top-k graph by union, breaking ties by column order."""
    weights = np.maximum(r, 0)
    np.fill_diagonal(weights, 0)
    neighbors = np.argsort(-weights, axis=1, kind="stable")[:, :min(k, len(weights)-1)]
    graph = np.zeros_like(weights)
    rows = np.arange(len(weights))[:, None]
    graph[rows, neighbors] = weights[rows, neighbors]
    return np.maximum(graph, graph.T)


def expression_graph(counts, k):
    counts = np.asarray(counts)
    if counts.dtype.kind not in "f":
        counts = counts.astype(float)
    total = counts.sum(1, keepdims=True)
    x = np.log1p(np.divide(counts*1e4, total, out=np.zeros_like(counts), where=total>0))
    r = np.corrcoef(x, rowvar=False)
    assert np.isfinite(r).all()
    return x, r, positive_knn(r, k)


def gene_support(x):
    q = np.array([np.quantile(v[v>0], .99) if np.any(v>0) else np.nan for v in x.T])
    p = np.divide(x, q, out=np.zeros_like(x), where=np.isfinite(q) & (q>0))
    return np.clip(p, 0, 1), q
