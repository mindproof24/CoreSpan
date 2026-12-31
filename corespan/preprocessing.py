"""Validate AnnData inputs and select eligible genes."""
import numpy as np
from scipy import sparse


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
