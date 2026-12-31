# CoreSpan

**Explore gene co-expression networks on your UMAP.** Turn an AnnData file into a standalone HTML atlas. Select a cluster, click a gene or edge and inspect its activity in 2D or 3D.

![G07 mouse hippocampus showing the C1 gene network on the left and a 3D UMAP with the selected CA1 cells in teal on the right](docs/g07-atlas.png)

*Mouse hippocampus, G07. Selecting CA1 pyramidal cells (cluster 27, 2,360 cells) shows the C1 network and its activity over the UMAP. The demo below uses simulated data.*

[Try the demo](#try-the-demo) · [Use your own AnnData](#use-your-own-anndata) · [Find a figure](#manuscript-code-map)

## Try the demo

From a terminal with Python 3.12 and Git installed, run:

```bash
git clone https://github.com/mindproof24/CoreSpan.git
cd CoreSpan
python -m pip install -e .
python example.py
```

Open the printed file address in a browser. The demo generates `example.html` locally using simulated counts and illustrative coordinates. No study data or server is required.

1. Select a cluster on the map or use a cluster button. Switch components with **Core**.
2. Click a gene to map scaled expression, or an edge to map the product of the two scaled expression values weighted by the reference correlation.
3. Toggle **Height by activity** to switch between 2D and 3D. Use **Multi-select** to inspect several features together.

## Use your own AnnData

Run the commands below from the repository root. Replace `sample.h5ad` with your input path.

| Input | What CoreSpan expects | How to specify it |
| --- | --- | --- |
| Raw counts | Nonnegative integers in a layer or in X | `--counts counts` for `adata.layers["counts"]`, or `--counts X` |
| Clusters | One label per cell in an observation column | `--cluster-key leiden` or your column name |
| Embedding | Two finite coordinates per cell | `adata.obsm["X_umap"]` |
| Genes | Unique gene names | `adata.var_names` |

**Check the input** without computing a gene–gene matrix:

```bash
python corespan_atlas.py sample.h5ad --counts counts --cluster-key leiden --check
```

**Build the atlas** and open the printed file address in your browser:

```bash
python corespan_atlas.py sample.h5ad atlas.html --counts counts --cluster-key leiden
```

**Already normalized expression.** If X contains natural log1p values after normalization to 10,000 counts per cell across the supplied genes, use the following command. The CLI checks the inverse-transformed row sums and skips normalization. This option is unsuitable for scaled data or panels subset after normalization.

```bash
python corespan_atlas.py sample.h5ad atlas.html --log1p-cp10k X --cluster-key leiden --interactions human
```

The check validates the input format. Component discovery also requires sufficient variation and an eligible group of genes. The HTML contains cell identifiers and expression-derived scores. Review these before sharing.

### Gene filters and core selection

Discovery uses the Figure 5 gene filters by default. The full supplied panel determines each normalization total. Detection and symbol filters apply before Pearson correlations. Prepared atlases keep their existing cores.

| Option | Default | Effect |
|---|---|---|
| `--min-detection` | 0.05 | Require positive expression in at least this fraction of all input cells |
| `--keep-ribo` | off | Restore genes with RPL, RPS, MRPL or MRPS prefixes |
| `--keep-mt` | off | Restore genes with the MT- prefix |
| `--exclude-genes` | empty | Remove additional comma-separated gene symbols |
| `--min-genes` / `--max-genes` | 10 / 30 | Inclusive component size limits, independent of the 50-neighbour graph |

Symbol matching ignores case and uses gene names in `var_names`. Prefix filters do not recognize Ensembl IDs. To recover the previous discovery settings, add `--min-detection 0 --keep-ribo --keep-mt`. Constant genes are always removed.

Click a circle or activity bar in **Component map** to update the gene network and cell map. Positions use classical MDS of correlation distances between all-cell core activity profiles, with small adjustments for overlapping labels. Circle size reflects gene count. Colour and bars show mean activity for the selected cluster. Shift-click to combine cores.

### Python or Spyder

Install the checkout once with `python -m pip install -e .` from the repository root in the environment used by Spyder or your notebook. Then import `corespan` from any working directory.

```python
import corespan as cs

# adata contains raw counts in layers["counts"], Leiden labels and a 2D UMAP.
result = cs.fit(adata)
cs.export_atlas(result, "atlas.html")
```

For the underlying algorithms use `from corespan import expression_graph, kruskal, candidates, select_optimal_components`. See [graph construction](corespan/graph.py), [hierarchy](corespan/hierarchy.py), [component selection](corespan/components.py), [tree indexing](corespan/tree_index.py) and [induced subgraph recovery](corespan/model.py). The package does not import manuscript scripts. The following equivalent example reads a file and writes HTML in one call.

```python
import anndata as ad
from corespan import build_atlas

adata = ad.read_h5ad("sample.h5ad")
result = build_atlas(adata, "atlas.html", counts="counts", cluster_key="leiden")

for name, core in result.uns["cores"].items():
    print(name, len(core["genes"]), "genes,", len(core["edges"]), "edges")
```

<details>
<summary>Where are my counts, cluster labels and coordinates?</summary>

```python
print(adata.shape)
print(list(adata.layers))
print(list(adata.obs.columns))
print(list(adata.obsm))
```

If your raw counts are in X and cell types are in `adata.obs["cell_type"]`, use `counts="X", cluster_key="cell_type"`. Use a raw count layer when X is already normalized. The cluster labels `all` and `best` are reserved.

</details>

<details>
<summary>How do I compute a missing UMAP and Leiden clusters with Scanpy?</summary>

This optional example starts with raw counts in X. Install the additional packages with `python -m pip install scanpy leidenalg igraph`. It uses up to 2,000 highly variable genes as an example panel for large datasets. Panel selection changes the genes available for discovery and the normalization totals.

```python
import scanpy as sc

a = sc.read_h5ad("sample.h5ad")
a.layers["counts"] = a.X.copy()
sc.pp.normalize_total(a, target_sum=1e4)
sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=min(2000, a.n_vars))
a = a[:, a.var["highly_variable"]].copy()
sc.pp.pca(a)
sc.pp.neighbors(a)
sc.tl.umap(a)
sc.tl.leiden(a, key_added="leiden")
a.write_h5ad("prepared.h5ad")
```

Use `prepared.h5ad` in the check and build commands above.

</details>

### Optional human interaction overlays

For human gene symbols, add the bundled [CollecTRI and Reactome subsets](atlas/resources/README.md) offline:

```bash
python corespan_atlas.py sample.h5ad atlas.html --counts counts --cluster-key leiden --interactions human
```

In Python, pass `interactions="human"` to `build_atlas`. Use `collectri` or `reactome` for a single layer. The bundle includes 20,080 signed TF–target pairs and 18,097 undirected Reactome pairs. Kinase data require a local file because upstream redistribution terms vary.

Open **Additional DB context (faint)** to see annotations outside the top 15 displayed expression edges. The command reports the number of matches. Check gene symbols and capitalization if it returns zero.

For your own table, use `--interactions edges.csv.gz` (CSV or gzip). Supply `source,target,layer,sign` with exact gene symbols, layer `tf`, `kinase` or `reactome`, and optional sign `positive`, `negative` or `unknown`. The alternative column `regulatory_sign` accepts 1 and -1. TF and kinase pairs are directed. Reactome pairs are undirected. A supplied table replaces any previous annotations. Combine all desired layers in one file. Without this option, raw counts use expression alone and prepared inputs keep existing annotations.

Only within-core matches are shown. Annotation follows core selection and leaves expression scores and rankings unchanged.

### How discovery works

For raw counts, the CLI normalizes each cell to 10,000 counts, applies log1p and builds the union of the top 50 positive Pearson neighbours per gene. CoreSpan uses a maximum spanning forest to identify disjoint components that persist across thresholds and returns their original within-component graph edges. The independent size limits default to 10–30 genes. Use `--min-genes 5 --max-genes 50` to change them.

Dense arrays scale with cells × genes and genes squared. Start with a targeted panel. To reopen an already prepared CoreSpan AnnData file, omit `--counts`. The exporter expects scaled expression in [0, 1], `obs["cluster"]`, `obsm["X_umap"]`, `uns["cluster_labels"]` and `uns["cores"]`. Each edge row contains two zero-based indices into the component gene list and a reference correlation.

## Synthetic examples

```bash
python analysis/figure2/reproduce.py
python analysis/figure2/bridge_example/compare.py
```

The first command generates a deterministic 20-cell example with the illustrated target correlations. It reproduces the two five-gene components at 0.64 and 0.54 and their merger at 0.20. This is a reconstruction. The original cell matrix was unavailable. Optional `--digitize` requires the original 3780 × 3288 artwork at `figures/Figure_2.png`. The second command compares CoreSpan with average linkage on three constructed graphs and writes pair tables and a summary CSV. In these S2 examples only, unspecified cross-module correlations are set to zero. Both methods treat absolute sample correlations below 1e-12 as zero before graph construction to suppress rounding errors.

## Manuscript code map

**[Figure workflows and execution order](docs/figure-workflows.md)** · [1 + S1](docs/figure-workflows.md#figure-1) · [2 + S2](docs/figure-workflows.md#figure-2) · [3 + S3](docs/figure-workflows.md#figure-3) · [4](docs/figure-workflows.md#figure-4) · [5 + S4](docs/figure-workflows.md#figure-5)

| Analysis | Source |
| --- | --- |
| Graph hierarchy and component selection | [Kruskal hierarchy](corespan/hierarchy.py), [component scoring and selection](corespan/components.py) |
| Figure 1 and S1, mouse hippocampus | [Spatial analysis and G07 plots](analysis/hippocampus_mergeon_spatial) |
| Figure 2 and S2 | [Synthetic examples](analysis/figure2) |
| Figure 3 and Table S1, human intestine | [Xenium analyses](analysis/intestine_xenium_johnson2026/benchmark/SmoothieVSmergeon_hdWGCNA/xenium), including `full_correlation/k_sensitivity.py` and `top2/performance_report/code/build_report.py` |
| Figure S3 | [Build the shared Figure 3I / S3 edge table](figures/build_s3_edges.py), [render S3](figures/render_s3.py) |
| Figure 4, within-day sample holdout | [Benchmark](analysis/gse168323_sample_benchmark/da_benchmark.py), [plot](analysis/gse168323_sample_benchmark/da_figure4.py) |
| Figure 5 and S4, pooled dopaminergic neurons | [Trajectory, sample-weighted activity and network plots](analysis/gse168323_sample_benchmark/dopa_all) |

Some historical filenames and internal method keys retain the working name Mergeon for compatibility with intermediate files.

## Study inputs and scope

The requirements file covers the atlas and synthetic examples. Study scripts require additional dependencies and prepared inputs. Full regeneration from raw downloads has not been verified.

- [10x Genomics mouse brain Xenium](https://www.10xgenomics.com/datasets/fresh-frozen-mouse-brain-replicates-1-standard), replicate 1. The G07 scripts use a prepared `full_spatial_inventory/full_raw_genes.h5ad` and cluster assignments. The S1 plot requires the G07 activity, normalization and atlas outputs.
- [Human intestinal Xenium](https://doi.org/10.5281/zenodo.15838935). Start with [prepare_xenium.py](analysis/intestine_xenium_johnson2026/benchmark/prepare_xenium.py) to build section inputs. Follow the [Figure 3 workflow](docs/figure-workflows.md#figure-3) through the hdWGCNA and Smoothie comparison, ranking, shared edge export and rendering.
- [GSE168323](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168323) and [author annotations](https://doi.org/10.5281/zenodo.13765496). Prepare `data/GSE168323/GSE168323.h5ad` with sparse counts, gene symbols and observation columns day, sample, protocol, n_genes and n_counts. Supply `GSE168323_author_labels.csv.gz` in the same directory, indexed by matching cell IDs in the first column. Include both `label` (from `annotation_Fiorenzano`) and `day` (numeric culture day, e.g. 30 or 60, matching the H5AD). Figure 4 checks the union of train and test cell IDs against these day-specific labels. Both analyses use the author label `Dopamine neurons`.

### Figures 4 and 5

Install scikit-learn and Scanpy. Figure 4 additionally uses [CS-CORE Python](https://github.com/ChangSuBiostats/CS-CORE_python) and R with Seurat, Matrix, WGCNA, hdWGCNA and dynamicTreeCut. The R adapter checks the installed WGCNA function before applying a session-local dimensionality fix.

From `analysis/gse168323_sample_benchmark`, run the Figure 4 sample holdouts on 500 genes per split:

```bash
python da_benchmark.py prepare
Rscript da_hd.R
python da_benchmark.py evaluate
python da_figure4.py
```

From the same directory, Figure 5 pools all 14,606 labelled cells and uses the full positive sample-weighted graph on 9,555 retained genes. This step requires substantial memory. The trajectory uses all retained genes, including the selected cores.

```bash
export PYTHONPATH=.
python dopa_all/prepare.py
python dopa_all/merge.py
python dopa_all/dpt.py
python dopa_all/plot.py CoreSpan 0
python dopa_all/supplement_s4.py
```

S4 uses fixed-width reference edges shaded by Pearson correlation. Daily edge width reflects joint activity. The underlying vertex and edge tables are written under `dopa_all/S4/`.
