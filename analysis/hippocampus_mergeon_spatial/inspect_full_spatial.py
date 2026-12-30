"""Inspect existing full Xenium data; no downloads, filtering or normalization.

Run with --write-h5ad to export raw gene counts and explicitly aligned metadata.
Region hints reproduce the previous subset convention, not anatomical ground truth.
"""
from pathlib import Path
import argparse
import json
import tarfile
import time
import resource
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent


def align(frame, ids):
    if not frame.index.is_unique or not pd.Index(ids).is_unique:
        raise ValueError('Duplicate cell IDs')
    missing = pd.Index(ids).difference(frame.index)
    extra = frame.index.difference(ids)
    if len(missing) or len(extra):
        raise ValueError(f'Cell ID mismatch: missing={len(missing)}, extra={len(extra)}')
    return frame.loc[ids].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data')
    ap.add_argument('--out', type=Path, default=ROOT/'full_spatial_inventory')
    ap.add_argument('--write-h5ad', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with h5py.File(args.data_dir/'cell_feature_matrix.h5') as f:
        m = f['matrix']
        ids = m['barcodes'].asstr()[:]
        features = pd.DataFrame({k: m['features'][k].asstr()[:] for k in ['id', 'name', 'feature_type']})
        x = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=tuple(m['shape'][:])).T.tocsr()
    obs = align(pd.read_csv(args.data_dir/'cells.csv.gz', dtype={'cell_id': str}).set_index('cell_id'), ids)
    original_columns = obs.columns.tolist()
    embeddings = {}
    provenance = {}
    with tarfile.open(args.data_dir/'analysis.tar.gz') as archive:
        members = archive.getnames()
        for name in members:
            if name.endswith('/clusters.csv'):
                frame = align(pd.read_csv(archive.extractfile(name), dtype={'Barcode': str}).set_index('Barcode'), ids)
                key = name.split('/')[-2]
                obs[key] = frame['Cluster'].astype(str).astype('category')
                provenance[key] = name
            elif name.endswith('/projection.csv'):
                frame = pd.read_csv(archive.extractfile(name), dtype={'Barcode': str}).set_index('Barcode')
                frame = align(frame, ids)
                key = 'X_' + name.split('/')[-2]
                embeddings[key] = frame.to_numpy()
                provenance[key] = name
    genes = features.feature_type.eq('Gene Expression').to_numpy()
    counts = x[:, genes].tocsr()
    obs['gene_counts_derived'] = np.asarray(counts.sum(axis=1)).ravel()
    obs['n_genes_detected_derived'] = np.asarray((counts > 0).sum(axis=1)).ravel()
    obs['hippocampus_hint'] = obs['gene_expression_graphclust'].astype(str).map({'13': 'DG', '27': 'CA1', '42': 'CA3'}).fillna('unassigned')
    obs.index.name = 'cell_id'
    embeddings['spatial'] = obs[['x_centroid', 'y_centroid']].to_numpy()
    if not all(np.isfinite(a).all() for a in embeddings.values()):
        raise ValueError('Non-finite coordinates/projections')
    features.to_csv(args.out/'features.csv', index=False)
    obs.to_csv(args.out/'obs.csv.gz')
    schema = []
    for key in obs:
        col = obs[key]
        row = dict(column=key, dtype=str(col.dtype), missing=int(col.isna().sum()), unique=int(col.nunique()), source='cells.csv.gz' if key in original_columns else provenance.get(key, 'derived'))
        if pd.api.types.is_numeric_dtype(col):
            row.update(min=float(col.min()), median=float(col.median()), max=float(col.max()))
        else:
            row['value_counts'] = json.dumps(col.value_counts().to_dict())
        schema.append(row)
    pd.DataFrame(schema).to_csv(args.out/'obs_schema.csv', index=False)
    obs.groupby('gene_expression_graphclust', observed=True).agg(n_cells=('gene_counts_derived', 'size'), median_counts=('gene_counts_derived', 'median'), median_detected=('n_genes_detected_derived', 'median'), median_x=('x_centroid', 'median'), median_y=('y_centroid', 'median'), hippocampus_hint=('hippocampus_hint', 'first')).to_csv(args.out/'graphclust_summary.csv')
    np.savez_compressed(args.out/'embeddings.npz', cell_ids=ids.astype(str), **embeddings)
    summary = dict(n_cells=len(ids), n_features=x.shape[1], n_genes=counts.shape[1], feature_types=features.feature_type.value_counts().to_dict(), nnz=int(counts.nnz), representation='CSR raw integer counts; no normalization, log1p, filtering or dense conversion', original_obs_columns=original_columns, obs_columns=obs.columns.tolist(), embeddings={k:list(v.shape) for k,v in embeddings.items()}, aligned_by='Exact cell ID set equality and explicit reindexing for every table', hippocampus_counts=obs.hippocampus_hint.value_counts().to_dict(), transcript_count_match=bool(np.array_equal(obs.transcript_counts, obs.gene_counts_derived)), analysis_members=members, provenance=provenance, warning='Cluster labels are vendor graphclust/kmeans, not newly computed Leiden or validated anatomical cell types. Hippocampus hints are the previous cluster-to-region convention. Unassigned means not annotated, not non-hippocampal.')
    if args.write_h5ad:
        import anndata as ad
        var = features.loc[genes].copy().set_index('id')
        var.index.name = 'gene_id'
        a = ad.AnnData(X=counts, obs=obs, var=var)
        for k, v in embeddings.items():
            a.obsm[k] = v
        a.uns['inventory_note'] = summary['warning']
        a.uns['expression_state'] = 'raw counts; not normalized or log transformed'
        a.write_h5ad(args.out/'full_raw_genes.h5ad', compression='gzip')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    labels = obs.gene_expression_graphclust.astype(str)
    levels = sorted(labels.unique(), key=int)
    codes = labels.map({s:i for i,s in enumerate(levels)}).to_numpy()
    xy = embeddings['spatial']
    axes[0].scatter(*xy.T, c=codes, cmap='turbo', s=.3, rasterized=True)
    for label in levels:
        center = np.median(xy[labels.eq(label)], axis=0)
        axes[0].text(*center, label, fontsize=6)
    axes[0].set_title(f'Original graphclust: {len(levels)} clusters')
    for ax, key in zip(axes[1:], ['gene_counts_derived','n_genes_detected_derived']):
        values = obs[key].to_numpy()
        sc = ax.scatter(*xy.T, c=values, s=.3, vmax=np.quantile(values,.99), rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=.6)
        ax.set_title(key + ' (color cap: p99)')
    for ax in axes:
        ax.set_aspect('equal'); ax.invert_yaxis()
        ax.set_xlabel('x centroid (µm)'); ax.set_ylabel('y centroid (µm)')
    fig.savefig(args.out/'full_spatial_overview.png', dpi=180)
    plt.close(fig)
    summary.update(seconds=time.perf_counter()-start, peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['analysis_members','provenance']}, indent=2))


if __name__ == '__main__':
    main()
