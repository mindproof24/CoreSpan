# CoreSpan

CoreSpan selects disjoint gene components that persist across co-expression thresholds. It uses a maximum spanning forest to build the hierarchy, then returns the positive edges of the input graph within each selected component, with their original weights.

This repository contains the analysis code and an offline UMAP viewer. Study data, intermediate matrices, generated figures and manuscripts are excluded.

## Try the viewer

Run from the repository root in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python example.py
```

Open `example.html` locally. Click a cluster on the map or use a cluster button. Select a gene or edge to see its activity across cells. Toggle **Height by activity** for a 3D view. The demo generates simulated counts and illustrative coordinates without downloading any data.

## Use your own AnnData

```bash
python corespan_atlas.py sample.h5ad atlas.html --counts counts --cluster-key leiden
```

Supply nonnegative integer counts in the named layer (or use `--counts X`), unique gene names, complete cluster labels in `obs`, and two coordinates per cell in `obsm["X_umap"]`. The exporter embeds the supplied cell identifiers and expression-derived scores in the HTML. Review them before sharing.

The CLI normalizes each cell to 10,000 counts, applies log1p and builds the union of the top 50 positive Pearson neighbours per gene. The independent size limits default to 10–30 genes. Set `--min-genes 5 --max-genes 50` to change them. Dense matrices require memory proportional to cells × genes and genes squared. Start with a targeted panel.

To inspect selected genes and edges in Python:

```python
import anndata as ad
from corespan_atlas import prepare_counts, export_atlas

a = ad.read_h5ad("sample.h5ad")
result = prepare_counts(a, a.layers["counts"], "leiden", 10, 30)
for name, core in result.uns["cores"].items():
    print(name, core["genes"], core["edges"].shape)
export_atlas(result, "atlas.html")
```

Each edge row contains two zero-based indices into the component's gene list and a reference correlation. To export a prepared object directly, omit `--counts` and provide scaled expression in [0, 1], `obs["cluster"]`, `obsm["X_umap"]`, `uns["cluster_labels"]` and `uns["cores"]` as above.

## Synthetic examples

```bash
python analysis/figure2/reproduce.py
python analysis/figure2/bridge_example/compare.py
```

The first command generates a deterministic 20-cell example with the illustrated target correlations. It reproduces the two five-gene components at 0.64 and 0.54 and their merger at 0.20. This is a reconstruction. The original cell matrix was unavailable. Optional `--digitize` requires the original 3780 × 3288 artwork at `figures/Figure_2.png`. The second command compares CoreSpan with average linkage on three constructed graphs and writes pair tables and a summary CSV.

## Manuscript code map

| Analysis | Source |
| --- | --- |
| Graph hierarchy and component selection | [Kruskal hierarchy](analysis/expression_hierarchy_atlas/hierarchy_algorithms.py), [component scoring and selection](analysis/expression_hierarchy_atlas/mergeon_core_atlas/core_components.py) |
| Figure 1 and S1, mouse hippocampus | [Spatial analysis and G07 plots](analysis/hippocampus_mergeon_spatial) |
| Figure 2 and S2 | [Synthetic examples](analysis/figure2) |
| Figure 3 and Table S1, human intestine | [Xenium analyses](analysis/intestine_xenium_johnson2026/benchmark/SmoothieVSmergeon_hdWGCNA/xenium), including `full_correlation/k_sensitivity.py` and `top2/performance_report/code/build_report.py` |
| Figure S3 | [Network renderer](figures/render_s3.py) |
| Figure 4, within-day sample holdout | [Benchmark](analysis/gse168323_sample_benchmark/da_benchmark.py), [plot](analysis/gse168323_sample_benchmark/da_figure4.py) |
| Figure 5 and S4, pooled dopaminergic neurons | [Trajectory, sample-weighted activity and network plots](analysis/gse168323_sample_benchmark/dopa_all) |

Some historical filenames and internal method keys retain the working name Mergeon for compatibility with intermediate files.

## Study inputs and scope

The requirements file covers the atlas and synthetic examples. Study scripts require additional dependencies and prepared inputs. Full regeneration from raw downloads has not been verified.

- [10x Genomics mouse brain Xenium](https://www.10xgenomics.com/datasets/fresh-frozen-mouse-brain-replicates-1-standard), replicate 1. The G07 scripts use a prepared `full_spatial_inventory/full_raw_genes.h5ad` and cluster assignments. The S1 plot requires the G07 activity, normalization and atlas outputs.
- [Human intestinal Xenium](https://doi.org/10.5281/zenodo.15838935). The benchmark expects prepared `official_results/d54` and `d57` inputs including counts, cells and module files. Figure 3I and S3 also require `figures/Figure_S3_network_edges.csv.gz`. These derived inputs are excluded. Comparators use Smoothie, hdWGCNA and CS-CORE.
- [GSE168323](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE168323) and [author annotations](https://doi.org/10.5281/zenodo.13765496). Prepare `data/GSE168323/GSE168323.h5ad` with sparse counts, gene symbols and observation columns day, sample, protocol, n_genes and n_counts. Supply `GSE168323_author_labels.csv.gz` in the same directory, indexed by matching cell IDs with column `label` from annotation_Fiorenzano. Both analyses use the author label `Dopamine neurons`.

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
