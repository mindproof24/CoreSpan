"""Build the shared Figure 3I / S3 edge table from ranked Xenium modules."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / "analysis"
BENCH = ANALYSIS / "intestine_xenium_johnson2026/benchmark"
sys.path.insert(0, str(ANALYSIS / "hippocampus_mergeon_spatial"))
from analyze import expression_graph


def read_tom(path):
    # Pass file names as arguments so spaces and quotation marks are safe.
    code = """args <- commandArgs(TRUE)
    load(args[1])
    write.table(as.matrix(consTomDS),args[2],row.names=FALSE,col.names=FALSE)
    """
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "tom.txt"
        subprocess.run(["Rscript", "--vanilla", "-e", code, str(path), str(dest)], check=True)
        return np.loadtxt(dest)


def edges(members, genes, matrix, smoothie):
    graph = nx.Graph()
    graph.add_nodes_from(members)
    if matrix is None:
        for e in smoothie.itertuples():
            if e.source in graph and e.target in graph and e.source != e.target:
                graph.add_edge(e.source, e.target, weight=e.PCC)
    else:
        idx = genes.get_indexer(members)
        if (idx < 0).any():
            raise ValueError("Module contains genes absent from the count matrix")
        weights = matrix[np.ix_(idx, idx)]
        for a, b in zip(*np.nonzero(np.triu(weights, 1))):
            graph.add_edge(members[a], members[b], weight=weights[a, b])
    # Display the union of each member's two strongest links, retaining all rows.
    visible = nx.Graph()
    for gene in members:
        ranked = sorted(graph[gene].items(), key=lambda pair: (-pair[1]["weight"], pair[0]))
        visible.add_edges_from((gene, neighbor) for neighbor, _ in ranked[:2])
    for a, b, weight in graph.edges(data="weight"):
        yield a, b, weight, visible.has_edge(a, b)


def build(xenium, inputs, output):
    ranking = pd.read_csv(xenium / "top2/comparison.csv", dtype={"selected": str})
    ranking = ranking.loc[ranking["rank"] == "eta2"].set_index(["day", "method"], verify_integrity=True)
    rows = []
    for day in ("d54", "d57"):
        folder = xenium / day
        results = folder / "results"
        with np.load(inputs / day / "counts.npz") as raw:
            genes = pd.Index(raw["genes"])
            weights = expression_graph(raw["counts"].astype(float), 50)[2]
        modules = json.loads((folder / "modules.json").read_text())
        hd = pd.read_csv(results / "hdwgcna_modules.csv")
        tom = read_tom(results / "hd_TOM" / f"{day}_TOM.rda")
        if not (list(hd.gene_name) == list(genes) == (folder / "data/genes.txt").read_text().splitlines()
                and tom.shape == weights.shape):
            raise ValueError(f"{day}: inconsistent gene order or TOM dimensions")
        networks = list((results / "smoothie").glob("network*.csv"))
        if len(networks) != 1:
            raise ValueError(f"{day}: expected one Smoothie network, found {networks}")
        smoothie = pd.read_csv(networks[0])
        for method, matrix in [("mergeon_5_50", weights), ("mergeon_10_30", weights),
                               ("hdWGCNA", tom), ("Smoothie", None)]:
            selected = ranking.loc[(day, method), "selected"].split(",")
            for name in selected:
                for edge in edges(modules[method][name], genes, matrix, smoothie):
                    rows.append((day, method, name, *edge))
    columns = ["day", "method", "module", "source", "target", "weight", "displayed"]
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(output, index=False)
    print(f"Wrote {len(rows):,} edges to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xenium", type=Path, default=BENCH / "SmoothieVSmergeon_hdWGCNA/xenium")
    parser.add_argument("--inputs", type=Path, default=BENCH / "official_results")
    parser.add_argument("--output", type=Path, default=HERE / "Figure_S3_network_edges.csv.gz")
    args = parser.parse_args()
    build(args.xenium, args.inputs, args.output)
