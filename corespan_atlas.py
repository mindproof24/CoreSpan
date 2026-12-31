"""Build an offline UMAP network atlas from a prepared atlas or a raw-count panel."""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
from scipy import sparse

from atlas.annotations import BUNDLES, attach_annotations
from atlas.export_atlas import export_atlas


def _counts(adata, key):
    if key == "X":
        return adata.X
    if key not in adata.layers:
        raise ValueError(f"Missing counts layer {key!r}. Available layers: {list(adata.layers)}. "
                         "Use --counts X if X contains raw counts.")
    return adata.layers[key]


def validate_counts(adata, counts, cluster_key="leiden", min_genes=10, max_genes=30, *, log1p_cp10k=False):
    """Validate the discovery inputs without building dense pairwise matrices."""
    coords = adata.obsm.get("X_umap")
    if coords is None or coords.shape != (adata.n_obs, 2) or not np.isfinite(np.asarray(coords)).all():
        raise ValueError("Supply two finite coordinates per cell in obsm['X_umap'].")
    if not adata.var_names.is_unique:
        raise ValueError("Gene names must be unique.")
    if cluster_key not in adata.obs:
        raise ValueError(f"Missing cluster column {cluster_key!r}. Available columns: {list(adata.obs)}")
    labels = adata.obs[cluster_key]
    if labels.isna().any() or labels.astype(str).isin(["all", "best", ""]).any():
        raise ValueError("Provide complete labels. 'all' and 'best' are reserved cluster IDs.")
    if not 2 <= min_genes <= max_genes or adata.n_vars < min_genes:
        raise ValueError("Require 2 <= min_genes <= max_genes and enough input genes for min_genes.")
    if counts is None or counts.shape != adata.shape:
        raise ValueError("Counts must match the AnnData dimensions.")
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if log1p_cp10k:
        if not np.isfinite(values).all() or (values < 0).any() or (values > 9.211).any():
            raise ValueError("Expected finite log1p(CP10K) values.")
        for start in range(0, len(adata), 1024):
            block = counts[start:start+1024]
            totals = np.asarray(np.expm1(block.astype(float)).sum(axis=1)).ravel()
            if not np.allclose(totals[totals > 0], 10000, rtol=1e-5):
                raise ValueError("Nonempty cells must sum to 10,000 after expm1.")
        return
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Discovery requires raw nonnegative integer counts. Check --counts.")


def gene_mask(adata, counts, min_detection=.05, keep_ribo=False, keep_mt=False, exclude_genes=()):
    """Filter by detection across all supplied cells and uppercase symbol prefixes."""
    if not 0 <= min_detection <= 1:
        raise ValueError("--min-detection must be between 0 and 1.")
    symbols = adata.var_names.str.upper()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    mask = detected >= min_detection * adata.n_obs
    if not keep_ribo:
        mask &= ~symbols.str.startswith(("RPL", "RPS", "MRPL", "MRPS"))
    if not keep_mt:
        mask &= ~symbols.str.startswith("MT-")
    if isinstance(exclude_genes, str):
        exclude_genes = exclude_genes.split(",")
    return mask & ~symbols.isin([g.strip().upper() for g in exclude_genes])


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


def build_atlas(adata, output="atlas.html", *, counts="counts", cluster_key="leiden",
                min_genes=10, max_genes=30, title="CoreSpan network atlas", interactions=None, log1p_cp10k=False,
                min_detection=.05, keep_ribo=False, keep_mt=False, exclude_genes=()):
    """Discover components, write a standalone HTML and return the prepared AnnData."""
    result = prepare_counts(adata, _counts(adata, counts), cluster_key, min_genes, max_genes,
                            log1p_cp10k=log1p_cp10k, min_detection=min_detection, keep_ribo=keep_ribo,
                            keep_mt=keep_mt, exclude_genes=exclude_genes)
    if interactions is not None:
        attach_annotations(result, interactions)
    export_atlas(result, output, title)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output", nargs="?", help="Destination HTML file")
    parser.add_argument("--check", action="store_true", help="Check expression inputs without fitting")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--log1p-cp10k", metavar="X_OR_LAYER", help="Use existing natural log1p(CP10K) expression directly")
    mode.add_argument("--counts", metavar="X_OR_LAYER", help="Discover cores using X or a named raw-count layer")
    parser.add_argument("--cluster-key", default="leiden")
    parser.add_argument("--min-genes", type=int, default=10, help="Minimum genes per core (default 10)")
    parser.add_argument("--max-genes", type=int, default=30, help="Maximum genes per core (default 30)")
    parser.add_argument("--min-detection", type=float, default=.05, help="Minimum fraction of cells detecting a gene (default 0.05)")
    parser.add_argument("--keep-ribo", action="store_true", help="Keep RPL, RPS, MRPL and MRPS prefixes")
    parser.add_argument("--keep-mt", action="store_true", help="Keep MT- symbols")
    parser.add_argument("--exclude-genes", default="", help="Additional comma-separated symbols to remove")
    parser.add_argument("--title", default="Network atlas")
    parser.add_argument("--interactions", help="human (both layers), collectri, reactome, or a CSV[.gz] path")
    args = parser.parse_args()
    if args.interactions and args.interactions not in BUNDLES and args.output and Path(args.interactions).resolve() == Path(args.output).resolve():
        parser.error("Choose an output path different from the interaction table.")
    filters = dict(min_detection=args.min_detection, keep_ribo=args.keep_ribo,
                   keep_mt=args.keep_mt, exclude_genes=args.exclude_genes)
    matrix = args.counts or args.log1p_cp10k
    if args.check and not matrix:
        parser.error("Specify --counts or --log1p-cp10k with X or a layer name for --check.")
    if not args.check and not args.output:
        parser.error("Provide an output path, e.g. atlas.html.")
    if args.output and Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("Choose an output path different from the input.")
    obj = ad.read_h5ad(args.input)
    try:
        if args.check:
            validate_counts(obj, _counts(obj, matrix), args.cluster_key, args.min_genes, args.max_genes, log1p_cp10k=bool(args.log1p_cp10k))
            n = gene_mask(obj, _counts(obj, matrix), **filters).sum()
            if n < args.min_genes:
                raise ValueError("Too few genes after detection and symbol filters.")
            print(f"{n:,} genes pass detection and symbol filters before variance screening.")
            print(f"Input OK: {obj.n_obs:,} cells, {obj.n_vars:,} genes, "
                  f"{obj.obs[args.cluster_key].nunique()} clusters, 2D UMAP.")
            return
        if matrix:
            result = build_atlas(obj, args.output, counts=matrix, log1p_cp10k=bool(args.log1p_cp10k), cluster_key=args.cluster_key,
                                 min_genes=args.min_genes, max_genes=args.max_genes, title=args.title, interactions=args.interactions, **filters)
            print(f"Graph input: {result.n_vars:,} of {obj.n_vars:,} genes.")
        elif "cores" in obj.uns:
            result = obj
            if args.interactions:
                attach_annotations(obj, args.interactions)
            export_atlas(obj, args.output, args.title)
        else:
            parser.error("For discovery, specify --counts or --log1p-cp10k with X or a layer name and --cluster-key COLUMN.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.interactions:
        matches = sum(len(c["annotations"]) for c in result.uns["cores"].values())
        print(f"Matched {matches} within-core annotations.")
    print(f"Saved {len(result.uns['cores'])} components. Open {Path(args.output).resolve().as_uri()}")


if __name__ == "__main__":
    main()
