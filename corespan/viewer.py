"""Optional standalone atlas export."""
from atlas.annotations import attach_annotations
from atlas.export_atlas import export_atlas
from .model import fit


def build_atlas(adata, output="atlas.html", *, counts="counts", cluster_key="leiden",
                min_genes=10, max_genes=30, title="CoreSpan network atlas", interactions=None, log1p_cp10k=False,
                min_detection=.05, keep_ribo=False, keep_mt=False, exclude_genes=()):
    """Discover components, write a standalone HTML and return the prepared AnnData."""
    result = fit(adata, counts=counts, cluster_key=cluster_key, min_genes=min_genes, max_genes=max_genes,
                            log1p_cp10k=log1p_cp10k, min_detection=min_detection, keep_ribo=keep_ribo,
                            keep_mt=keep_mt, exclude_genes=exclude_genes)
    if interactions is not None:
        attach_annotations(result, interactions)
    export_atlas(result, output, title)
    return result
