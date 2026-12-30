"""Prepare the expression-only inputs for Figure 3 from the two Xenium sections."""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "hippocampus_mergeon_spatial"))
from analyze import candidates, expression_graph, gene_support, kruskal, select_optimal_components


def single(paths, description):
    files = list(paths)
    if len(files) != 1:
        raise ValueError(f"Expected one {description}, found {files}")
    return files[0]


def load(folder):
    h5 = single(folder.rglob("cell_feature_matrix.h5"), f"matrix under {folder}")
    with h5py.File(h5) as f:
        m = f["matrix"]
        ids = m["barcodes"].asstr()[:]
        genes = m["features/name"].asstr()[:]
        use = m["features/feature_type"].asstr()[:] == "Gene Expression"
        x = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                              shape=tuple(m["shape"][:])).T.tocsr()[:, use]
    genes = genes[use].astype(str)
    cells = pd.read_csv(h5.parent / "cells.csv.gz", dtype={"cell_id": str})
    cells = cells.set_index("cell_id", verify_integrity=True).loc[ids].copy()
    annotation = single((folder / "Annotations").glob("*annotations.csv"), "annotation file")
    labels = pd.read_csv(annotation, dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    if not labels.index.isin(cells.index).all() or not cells.index.is_unique:
        raise ValueError("Check that cell IDs and annotation IDs belong to the same section")
    cells["annotation"] = labels["group"].reindex(cells.index)
    mask = cells.annotation.notna().to_numpy() & (x.sum(axis=1).A1 >= 20)
    cells = cells.loc[mask].copy()
    counts = x[mask].toarray()
    exclude = pd.Series(genes).str.match(r"(?i)^(mt-|rpl|rps)").to_numpy()
    detected = (counts > 0).sum(axis=0)
    keep = ~exclude & (counts.var(axis=0) > 1e-12) & (detected >= 10)
    audit = pd.DataFrame(dict(gene=genes, excluded_mitoribo=exclude,
                              detected_cells=detected, selected=keep))
    order = np.argsort(genes[keep])
    genes = genes[keep][order]
    counts = counts[:, keep][:, order]
    if not pd.Index(genes).is_unique or len(genes) < 5:
        raise ValueError("Expected distinct gene symbols and at least five eligible genes")
    cells["selected_total"] = counts.sum(1)
    cells["selected_detected"] = (counts > 0).sum(1)
    return counts, genes, cells, audit


def prepare(folder, out):
    counts, genes, cells, audit = load(folder)
    # Match the original discovery order, then export rows in sorted cell-ID order.
    _, _, adjacency = expression_graph(counts.astype(float), 50)
    tree = kruskal(sparse.csr_matrix(adjacency))
    ids = np.sort(cells.index.to_numpy(dtype=str))
    counts = counts[cells.index.get_indexer(ids)]
    cells = cells.loc[ids]
    x, _, _ = expression_graph(counts.astype(float), 50)
    support, _ = gene_support(x)
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "cells.csv")
    audit.to_csv(out / "gene_filter.csv", index=False)
    np.savez_compressed(out / "counts.npz", counts=counts, genes=genes, cell_ids=ids)
    modules = {}
    for low, high in [(5, 50), (10, 30)]:
        table, index = candidates(tree, nmin=low, nmax=high, pmin=.001, bmin=.1)
        nodes, _, _ = select_optimal_components(tree, table)
        key = f"mergeon_{low}_{high}"  # retained for downstream file compatibility
        indices = {f"C{i}": index.genes(u) for i, u in enumerate(nodes, 1)}
        modules[key] = {name: genes[ix].tolist() for name, ix in indices.items()}
        activity = {name: support[:, ix].mean(axis=1) for name, ix in indices.items()}
        pd.DataFrame(activity, index=cells.index).to_csv(out / f"{key}_activity.csv.gz")
        print(folder.name, counts.shape, key, [len(ix) for ix in indices.values()])
    (out / "modules.json").write_text(json.dumps(modules, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "official_results")
    args = parser.parse_args()
    for day in ("d54", "d57"):
        prepare(args.data_dir / f"Xenium_fetal_{day}", args.output / day)
