"""Spatial diagnostics computed after expression-based discovery."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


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
