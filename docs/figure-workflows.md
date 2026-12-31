# CoreSpan figure workflows

[Figure 1](#figure-1) · [Figure 2](#figure-2) · [Figure 3](#figure-3) · [Figure 4](#figure-4) · [Figure 5](#figure-5) · [Setup and data sources](../README.md#study-inputs-and-scope)

Each chart follows the input files through the scripts to the manuscript panels. Solid arrows show computational dependencies. Dotted arrows mark manual steps, external preparations or manuscript assembly. Component IDs start again in each analysis. Historical file keys beginning with `mergeon_` identify CoreSpan results.

## Figure 1

**Mouse hippocampus · Figure 1, S1 and Table S2**

[Source directory](../analysis/hippocampus_mergeon_spatial) · [Independent interactive viewer](../README.md#use-your-own-anndata)

```mermaid
flowchart TD
    A["10x mouse brain replicate 1<br/>Matrix, cells and original cluster labels"] --> B["inspect_full_spatial.py --write-h5ad<br/>full_raw_genes.h5ad"]
    B --> C["annotate_full_brain.py<br/>Marker evidence and cluster labels"]
    B --> D["five_cluster_corespan.py<br/>50 clusters into 10 spatial groups"]
    C --> D
    D --> E["score_five_cluster_projection.py<br/>Cluster projection metrics"]
    E --> F["compare_five_cluster_bounds.py<br/>G07 modules and activity, 10–30 genes"]
    F --> G["plot_g07_panorama.py --html-only<br/>UMAP and cluster-specific edge weights"]
    G --> H["figure1_g07_edges.csv"]
    H -.-> I["Table S2 · C3<br/>Clusters 15 and 20"]
    G --> J["figure1_g07_atlas.html"]
    T["G07 manuscript template"] -.-> J
    J -.-> K["Capture figure1_g07_atlas_view.png"]
    K --> L["plot_g07_panorama.py<br/>Figure 1 · figure1_g07_panorama.png"]
    J --> M["plot_g07_supplement.py<br/>S1A–C · G07_component_cluster.pdf"]
    F --> M
```

Use `cell_feature_matrix.h5`, `cells.csv.gz` and `analysis.tar.gz` under the source directory's `data/`. Install scikit-learn and umap-learn. Run the scripts in the order shown. The G07 plot directory is `five_cluster_mergeon/bounds_comparison/G07/`. For Table S2, extract Siglech–Trem2 and Spi1–Trem2 from the C3 rows and report the cluster activity columns to three decimals.

**Rendering boundary.** The original manuscript scripts expect a separate `g07_atlas_template.html` and a browser capture. The template and capture are outside this code release. The edge CSV is written before template loading. The general viewer exports a different HTML format and cannot be passed to the historical S1 parser.

## Figure 2

**Synthetic examples · Figure 2 and S2**

[Reconstruction](../analysis/figure2/reproduce.py) · [Linkage comparison](../analysis/figure2/bridge_example/compare.py)

```mermaid
flowchart TD
    A["20 cells × 10 genes<br/>Target correlations"] --> B["reproduce.py<br/>Deterministic expression matrix"]
    B --> C["Positive Pearson graph<br/>Kruskal hierarchy and component selection"]
    C --> D["Induced edges<br/>cores.csv and edges.csv"]
    D --> E["Figure 2 · Figure_2_reconstructed.pdf"]
    F["40 cells × 15 genes<br/>Three planted modules"] --> G["bridge_example/compare.py<br/>Dense, weak-bridge and single-link cases"]
    G --> H["CoreSpan"]
    G --> I["Average linkage"]
    H --> J["Pair tables and summary.csv<br/>Selected modules, TP, FP and precision"]
    I --> J
    J -.-> K["S2A–C · manuscript artwork"]
```

Run the [two synthetic commands](../README.md#synthetic-examples). The reconstructed Figure 2 reproduces the illustrated merge thresholds. S2 has its own synthetic inputs and exports numerical results only. The S2 artwork is assembled separately.

## Figure 3

**Human fetal intestine · Figure 3, S3 and Table S1**

[Input preparation](../analysis/intestine_xenium_johnson2026/benchmark/prepare_xenium.py) · [Benchmark](../analysis/intestine_xenium_johnson2026/benchmark/SmoothieVSmergeon_hdWGCNA/xenium) · [Edge export](../figures/build_s3_edges.py) · [Network renderer](../figures/render_s3.py)

```mermaid
flowchart TD
    A["Xenium d54 and d57<br/>Counts, cell centroids and author annotations"] --> B["prepare_xenium.py<br/>Filter cells and genes, then select CoreSpan modules"]
    B --> C["official_results per day<br/>Counts, cells, modules and activities"]
    C --> D["full_correlation/k_sensitivity.py<br/>Table S1 · k_sensitivity.csv"]
    C --> E["full_correlation/compare.py<br/>Full versus k = 50 gene sets"]
    C --> F["xenium/run.py<br/>CoreSpan, hdWGCNA and Smoothie"]
    E --> G["top2/build.py<br/>Rank by Moran's I and annotation eta squared"]
    F --> G
    F --> H["hdWGCNA TOM and Smoothie PCC"]
    H --> I["figures/build_s3_edges.py<br/>Annotation-ranked modules"]
    G --> I
    C --> I
    I --> J["Figure_S3_network_edges.csv.gz"]
    J --> K["figures/render_s3.py<br/>S3A–B · Figure_S3_networks.pdf"]
    J --> L["build_report.py<br/>Figure 3I networks"]
    G --> L
    C --> L
    L --> M["Figure 3A–I · performance_top2.png and PDF"]
```

### Inputs

Extract the [intestinal Xenium archive](https://doi.org/10.5281/zenodo.15838935) into the following layout. Each section must have one matrix, a sibling cell table and a single matching annotation CSV.

```text
data/
  Xenium_fetal_d54/
    Xenium_fetal_d54_output_xenium/
      cell_feature_matrix.h5
      cells.csv.gz
    Annotations/
      Xenium_D54_final_annotations.csv
  Xenium_fetal_d57/
    ...same layout for day 57
```

The default data directory is `analysis/intestine_xenium_johnson2026/data/`. To use another directory, pass the parent of both section folders to `--data-dir`. Cell IDs link the count matrix, spatial coordinates and author labels. Preparation keeps annotated cells with at least 20 gene-expression counts, excludes mitochondrial and ribosomal prefixes and retains variable genes detected in at least 10 cells. CoreSpan uses the union of top-50 positive neighbours and two size ranges, 5–50 and 10–30.

### Run from the repository root

Use the [base Python requirements](../requirements.txt) plus h5py, scikit-learn and smoothie-st 1.0.2. Make Rscript available with Matrix, Seurat, WGCNA, hdWGCNA and jsonlite installed. Use a fresh output directory tree for a new dataset because the benchmark reuses existing hdWGCNA outputs.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
B=analysis/intestine_xenium_johnson2026/benchmark
X="$B/SmoothieVSmergeon_hdWGCNA/xenium"
python "$B/prepare_xenium.py" --data-dir "$B/../data"
python "$X/full_correlation/k_sensitivity.py" --inputs "$B/official_results"
python "$X/full_correlation/compare.py"
python "$X/run.py"
python "$X/top2/build.py"
python figures/build_s3_edges.py
python figures/render_s3.py
python "$X/top2/performance_report/code/build_report.py"
```

**Numerical reproducibility.** The reference check used NumPy 2.3.5 with OpenBLAS 0.3.30, SciPy 1.17.1, pandas 2.3.3, igraph 1.0.0, R 4.4.2, Seurat 5.1.0, WGCNA 1.74 and hdWGCNA 0.4.13. Set the thread counts before starting Python. Smoothie module membership can be sensitive to small differences in floating-point accumulation. Check the d57 Smoothie row for `eta2` in `top2/comparison.csv`. The reference selects modules 1 and 3 (158 genes). A single-thread run selected 1 and 2 (162 genes), changing the second Smoothie network in S3B. Keep the computed ranking when comparing environments.

The S3 exporter reads the ranked IDs, reconstructs CoreSpan Pearson weights and reads hdWGCNA topological overlap and Smoothie correlations. It keeps every within-module edge and flags the union of the two strongest edges per gene for display. Figure 3I uses the same d54 edge table. Rscript reads the TOM files. Use `--xenium`, `--inputs` and `--output` to reuse existing result directories. Downstream renderers look for the default table under `figures/`.

| Checkpoint | d54 | d57 |
| --- | --- | --- |
| Cells × genes | 6,913 × 290 | 9,363 × 288 |
| Core sizes, 5–50 | 9, 7, 29 | 46, 43, 5 |
| Core sizes, 10–30 | 29 | 25, 11 |
| Positive edges before and after k = 50 | 24,371 → 10,032 | 22,891 → 10,053 |

The manuscript comparison produced 20,585 edge rows across both sections. The final Figure 3 files are in `top2/performance_report/figures/` under the Xenium benchmark. S3 outputs are in the repository's `figures/` directory.

## Figure 4

**Dopaminergic neurons · sample holdout at days 30 and 60**

[Benchmark sources](../analysis/gse168323_sample_benchmark) · [Input schema and commands](../README.md#figures-4-and-5)

```mermaid
flowchart TD
    A["GSE168323 counts and Seurat annotations"] -.-> B["GSE168323.h5ad + author labels CSV<br/>Match cell IDs, label and numeric day"]
    B --> C["da_benchmark.py prepare<br/>Standard protocol, one sample held out within day"]
    C --> D["500 genes per split<br/>Discovery and held-out matrices"]
    D --> E["CoreSpan, CoreSpan k = 50<br/>CS-CORE with TOM"]
    D --> F["da_hd.R<br/>hdWGCNA on training and test samples"]
    E --> G["da_benchmark.py evaluate<br/>Excess correlation and best Jaccard overlap"]
    F --> G
    G --> H["da_figure4.py<br/>Check identities and compute edge rank agreement"]
    B --> H
    H --> I["A–D · fold summaries"]
    H --> J["E–F · day-60 edge weights"]
    H --> K["G · within-module Spearman correlation"]
    I --> L["da_author/Figure_4.png and PDF"]
    J --> L
    K --> L
```

Prepare the H5AD and annotation CSV externally. The plotting script checks that the discovery and held-out cells are disjoint and together match the labelled cells for that day. The independent unit held out is a sample.

## Figure 5

**Dopaminergic neurons · pooled development and S4**

[Source directory](../analysis/gse168323_sample_benchmark/dopa_all) · [Input schema and commands](../README.md#figures-4-and-5)

```mermaid
flowchart TD
    A["GSE168323 counts and author annotations"] -.-> B["Prepared H5AD and cell labels"]
    B --> C["prepare.py<br/>14,606 cells across 20 samples, 5% detection filter"]
    C --> D["z.npz, obs.csv and genes.txt<br/>9,555 genes"]
    D --> E["merge.py<br/>Full sample-weighted Pearson graph, 10–60 genes"]
    D --> F["dpt.py<br/>25 PCs, 35 neighbours, day-15 root"]
    E --> G["merge.json · C1, C2 and C3"]
    F --> H["cells.csv.gz · diffusion coordinates and pseudotime"]
    D --> I["activity.py<br/>Sample-weighted vertex and edge activity"]
    H --> I
    G --> J["plot.py CoreSpan 0"]
    I --> J
    J --> K["Figure5.png<br/>A–B trajectory maps, C–F activity and networks"]
    J --> L["CoreSpan.csv · component membership"]
    I --> M["supplement_s4.py"]
    L --> M
    M --> N["S4A–C · complete networks<br/>Three PNGs and six vertex and edge CSVs"]
```

The two branches use the same pooled cells. The trajectory includes all retained genes. Figure 5D displays a subset of edges for C1 and C2. S4 shows all 485 positive edges across three components. Reference edge colour represents Pearson correlation and daily width represents edge activity.
