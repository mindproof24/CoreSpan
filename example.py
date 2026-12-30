"""Offline smoke test using simulated counts and illustrative 2-D coordinates."""
from pathlib import Path
import anndata as ad
import numpy as np
from corespan_atlas import build_atlas


def main():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(3), 100)
    groups = np.repeat(np.arange(3), 12)
    rates = np.where(labels[:, None] == groups, 30, 1)
    background = np.full((len(labels), 8), 8)
    adata = ad.AnnData(rng.poisson(np.column_stack((rates, background))))
    adata.var_names = [f"G{i+1}" for i in range(adata.n_vars)]
    adata.obs["cluster"] = labels.astype(str)
    centres = np.array([[0, 0], [4, 0], [2, 3]])
    adata.obsm["X_umap"] = centres[labels] + rng.normal(0, .5, (len(labels), 2))
    target = Path("example.html")
    result = build_atlas(adata, target, counts="X", cluster_key="cluster",
                         min_genes=5, max_genes=15, title="CoreSpan · simulated panel")
    cores = result.uns["cores"]
    for key, core in cores.items():
        print(key, len(core["genes"]), "genes,", len(core["edges"]), "edges")
    print("Open", target.resolve().as_uri())


if __name__ == "__main__":
    main()
