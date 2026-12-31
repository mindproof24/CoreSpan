"""Small offline regression tests for the public API."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
from scipy import sparse

import corespan as cs


class CoreSpanTests(unittest.TestCase):
    def test_graph_and_hierarchy(self):
        r = np.array([[1., .7, .7], [.7, 1., .9], [.7, .9, 1.]])
        expected = np.array([[0., .7, 0.], [.7, 0., .9], [0., .9, 0.]])
        np.testing.assert_array_equal(cs.positive_knn(r, 1), expected)
        tree = cs.kruskal(sparse.csr_matrix(expected))
        table, index = cs.candidates(tree, 2, 2)
        nodes, _, _ = cs.select_optimal_components(tree, table)
        self.assertEqual([sorted(index.genes(n)) for n in nodes], [[1, 2]])

    def test_fit_and_export(self):
        rng = np.random.default_rng(42)
        labels = np.repeat(np.arange(3), 100)
        rates = np.where(labels[:, None] == np.repeat(np.arange(3), 12), 30, 1)
        counts = rng.poisson(np.column_stack((rates, np.full((300, 8), 8))))
        obj = ad.AnnData(sparse.csr_matrix(counts))
        obj.obs["leiden"] = labels.astype(str)
        obj.obsm["X_umap"] = rng.normal(size=(300, 2))
        result = cs.fit(obj, counts="X", min_genes=5, max_genes=15)
        cores = result.uns["cores"].values()
        self.assertEqual([(len(c["genes"]), len(c["edges"])) for c in cores],
                         [(9, 36), (6, 15), (11, 55)])
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "atlas.html"
            cs.export_atlas(result, output)
            self.assertIn('id="coreMap"', output.read_text(encoding="utf-8"))
