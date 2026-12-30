"""Expression-only mergeon discovery; post-hoc activity on real Xenium centroids.

Primary settings are unchanged. Explicit sensitivity conditions do not replace
the baseline. Regional labels select the paper's hippocampal subset, but neither
labels nor coordinates enter Pearson/Kruskal/antichain after subset selection.
"""
from pathlib import Path
import json
import sys
import tarfile
import time
import resource
import hashlib
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'expression_hierarchy_atlas'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'mergeon_core_atlas'))
from hierarchy_algorithms import kruskal
from core_components import candidates, select_optimal_components
# Historical benchmark snapshots import this name from analyze.
select_antichain = select_optimal_components

REGIONS = {13: 'DG', 27: 'CA1', 42: 'CA3'}
PREFIX = 'https://cf.10xgenomics.com/samples/xenium/1.0.2/Xenium_V1_FF_Mouse_Brain_MultiSection_1/Xenium_V1_FF_Mouse_Brain_MultiSection_1_'


def align_frame(frame, ids):
    """Strict explicit ID alignment, never a positional join."""
    if not frame.index.is_unique or len(set(ids)) != len(ids):
        raise ValueError('Duplicate cell IDs')
    missing = pd.Index(ids).difference(frame.index)
    if len(missing):
        raise ValueError(f'Missing cell IDs: {missing[:5].tolist()}')
    return frame.loc[ids].copy()


def load_data():
    with h5py.File(ROOT / 'data/cell_feature_matrix.h5') as f:
        m = f['matrix']
        ids = m['barcodes'].asstr()[:]
        genes = m['features/name'].asstr()[:]
        gene_ids = m['features/id'].asstr()[:]
        types = m['features/feature_type'].asstr()[:]
        x = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]),
                              shape=tuple(m['shape'][:])).T.tocsr()
    cells = pd.read_csv(ROOT / 'data/cells.csv.gz', dtype={'cell_id': str}).set_index('cell_id')
    with tarfile.open(ROOT / 'data/analysis.tar.gz') as t:
        clusters = pd.read_csv(t.extractfile('analysis/clustering/gene_expression_graphclust/clusters.csv'),
                               dtype={'Barcode': str}).set_index('Barcode')
    cells = align_frame(cells, ids)
    clusters = align_frame(clusters, ids)
    cells['cluster'] = clusters.Cluster.to_numpy()
    cells['region'] = cells.cluster.map(REGIONS).fillna('other')
    assert np.isfinite(cells[['x_centroid', 'y_centroid']]).all().all()
    subset = cells.cluster.isin(REGIONS).to_numpy()
    gene_mask = types == 'Gene Expression'
    counts = x[subset][:, gene_mask].toarray().astype(float)
    gene_table = pd.DataFrame({'gene': genes[gene_mask], 'gene_id': gene_ids[gene_mask]})
    # Match prior no-ribosomal/mitochondrial preference, explicitly record exclusions.
    excluded = gene_table.gene.str.match(r'(?i)^(mt-|rpl|rps)') | gene_table.gene.str.upper().isin(['RACK1', 'EEF1A1'])
    variable = counts.var(0) > 1e-12
    gene_table['selected'] = variable & ~excluded.to_numpy()
    gene_table['excluded_ribo_mt'] = excluded
    gene_table['constant'] = ~variable
    keep = gene_table.selected.to_numpy()
    if not gene_table.gene.is_unique:
        raise ValueError('Duplicate gene symbols')
    counts = counts[:, keep]
    assert np.isfinite(counts).all() and (counts >= 0).all()
    return counts, gene_table.loc[keep, 'gene'].to_numpy(), cells.loc[subset], cells, gene_table


def expression_graph(counts, k):
    total = counts.sum(1, keepdims=True)
    x = np.log1p(np.divide(counts*1e4, total, out=np.zeros_like(counts), where=total>0))
    r = np.corrcoef(x, rowvar=False)
    assert np.isfinite(r).all()
    w = np.maximum(r, 0)
    np.fill_diagonal(w, 0)
    order = np.argsort(-w, axis=1, kind='stable')[:, :min(k, len(w)-1)]
    a = np.zeros_like(w)
    row = np.arange(len(w))[:, None]
    a[row, order] = w[row, order]
    return x, r, np.maximum(a, a.T)


def gene_support(x):
    q = np.array([np.quantile(v[v>0], .99) if np.any(v>0) else np.nan for v in x.T])
    p = np.divide(x, q, out=np.zeros_like(x), where=np.isfinite(q) & (q>0))
    return np.clip(p, 0, 1), q


def spatial_graph(xy, k=8, radius=200):
    """Post-hoc binary symmetric kNN, capped at 200 um; no long hemisphere bridges."""
    dist, indices = cKDTree(xy).query(xy, k=min(k+1, len(xy)))
    rows = np.repeat(np.arange(len(xy)), indices.shape[1]-1)
    cols = indices[:, 1:].ravel()
    valid = dist[:, 1:].ravel() <= radius
    a = sparse.csr_matrix((np.ones(valid.sum()), (rows[valid], cols[valid])), shape=(len(xy), len(xy)))
    a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def moran(values, adjacency):
    z = np.asarray(values) - np.mean(values)
    if np.dot(z, z) <= 1e-20 or adjacency.sum() == 0:
        return np.nan
    return float(len(z)/adjacency.sum() * np.dot(z, adjacency @ z)/np.dot(z, z))


def evaluate(activity, counts, cells, adjacency, permutations=499):
    rng = np.random.default_rng(42)
    cov = np.column_stack([np.ones(len(cells)), np.log1p(counts.sum(1)), (counts>0).sum(1)])
    rows = []
    for name, value in activity.items():
        v = value.to_numpy()
        residual = v-cov@np.linalg.lstsq(cov, v, rcond=None)[0]
        I = moran(v, adjacency)
        residual_I = moran(residual, adjacency)
        null = [moran(rng.permutation(v), adjacency) for _ in range(permutations)]
        total_ss = np.square(v-v.mean()).sum()
        between_ss = sum(len(g)*(g[name].mean()-v.mean())**2 for _, g in activity.join(cells[['region']]).groupby('region'))
        means = activity.join(cells[['region']]).groupby('region')[name].mean()
        rows.append({'module': name, 'moran_I': I, 'moran_residual_depth_detected': residual_I,
                     'permutation_p_exploratory': (1+np.sum(np.array(null)>=I))/(permutations+1),
                     'region_eta_squared': between_ss/total_ss if total_ss>0 else np.nan,
                     'highest_mean_region': means.idxmax(),
                     'corr_log_total_counts': np.corrcoef(v, cov[:,1])[0,1],
                     'corr_detected_genes': np.corrcoef(v, cov[:,2])[0,1]})
    return pd.DataFrame(rows)


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def run():
    start = time.perf_counter()
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    counts, genes, cells, all_cells, gene_table = load_data()
    assert len(cells) == 7915, 'Paper-defined cluster selection does not match 7915; investigate before proceeding'
    cells.to_csv(out / 'cells.csv')
    all_cells[['x_centroid','y_centroid','region','cluster']].to_csv(out / 'all_cell_positions.csv')
    gene_table.to_csv(out / 'gene_filter.csv', index=False)
    np.savez_compressed(out / 'counts.npz', counts=counts.astype(np.int32), genes=genes.astype(str), cell_ids=cells.index.to_numpy(dtype=str))
    adjacency = spatial_graph(cells[['x_centroid','y_centroid']].to_numpy())
    sparse.save_npz(out / 'spatial_neighbors.npz', adjacency)
    settings = [('baseline',50,10,300), ('k30',30,10,300), ('k100',100,10,300),
                ('min5',50,5,300), ('cap50',50,10,50), ('cap30',50,10,30)]
    summaries = []
    for name,k,nmin,nmax in settings:
        directory = out / name
        directory.mkdir(exist_ok=True)
        x,r,w = expression_graph(counts,k)
        tree = kruskal(sparse.csr_matrix(w))
        table, idx = candidates(tree,nmin=nmin,nmax=nmax,pmin=.001,bmin=.1)
        selected, assigned, total_selection_score = select_optimal_components(tree,table)
        table['selected'] = table.node_id.isin(selected)
        table.to_csv(directory/'tree_candidates.csv',index=False)
        modules = {f'C{i+1}': genes[idx.genes(u)].tolist() for i,u in enumerate(selected)}
        (directory/'modules.json').write_text(json.dumps(modules,indent=2))
        sparse.save_npz(directory/'expression_graph.npz', sparse.csr_matrix(w))
        pd.DataFrame({'gene':genes,'component_index':assigned}).to_csv(directory/'gene_assignments.csv',index=False)
        p,q = gene_support(x)
        activity = pd.DataFrame({c:p[:,np.isin(genes,gs)].mean(1) for c,gs in modules.items()}, index=cells.index)
        coverage = pd.DataFrame({c:(counts[:,np.isin(genes,gs)]>0).mean(1) for c,gs in modules.items()}, index=cells.index)
        activity.to_csv(directory/'activity.csv')
        coverage.to_csv(directory/'coverage.csv')
        pd.DataFrame({'gene':genes,'positive_q99_log_expression':q}).to_csv(directory/'gene_normalization.csv',index=False)
        activity.join(cells[['region']]).groupby('region').mean().to_csv(directory/'region_mean_activity.csv')
        # Metrics on primary and two explicitly chosen visual diagnostics only.
        if name in ['baseline','min5','cap50','cap30'] and len(activity.columns):
            evaluate(activity, counts, cells, adjacency).to_csv(directory/'spatial_metrics.csv',index=False)
        summaries.append({'condition':name,'k':k,'nmin':nmin,'nmax':nmax,'modules':len(selected),
                          'sizes':','.join(str(len(gs)) for gs in modules.values()), 'covered_genes':int((assigned>=0).sum()),
                          'edges':int((w>0).sum()//2),'total_selection_score':total_selection_score})
    pd.DataFrame(summaries).to_csv(out/'conditions.csv',index=False)
    report = {'dataset':'Xenium_V1_FF_Mouse_Brain_MultiSection_1, Xenium 1.0.2',
              'full_cells':len(all_cells), 'hippocampal_cells':len(cells), 'genes':len(genes),
              'region_counts':cells.region.value_counts().to_dict(),
              'region_definition':'InSTAnT paper: graphclust 27=CA1,42=CA3,13=DG; approximations, not independent histology',
              'coordinates':'x_centroid,y_centroid in micrometers; real segmentation centroids, not UMAP; no cell z supplied',
              'discovery':'global Pearson across selected hippocampal cells; expression only, no coordinates or labels in hierarchy',
              'activity':'mean clip(log1p(total-normalized expression)/positive gene-wise q99,0,1)',
              'spatial_graph':'symmetric cell kNN k8, max edge 200 micrometers; used only for assessment',
              'seed':42,'permutations':499,'seconds':time.perf_counter()-start,
              'peak_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              'sources':{n:PREFIX+n for n in ['cell_feature_matrix.h5','cells.csv.gz','analysis.tar.gz']},
              'sha256':{p.name:sha256(p) for p in (ROOT/'data').iterdir() if p.is_file()}}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)
    return report


if __name__=='__main__':
    run()
