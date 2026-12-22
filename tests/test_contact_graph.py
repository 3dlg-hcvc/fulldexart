"""Contact regression checks without model weights or a GPU."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial import cKDTree

from fulldexart.hand_simulation.deformable_hand import learned_contact as contact


class ContactTests(unittest.TestCase):
    def test_edge_order(self):
        points = np.random.default_rng(42).normal(size=(200, 3))
        neighbors = cKDTree(points).query(points, k=13)[1][:, 1:]
        pairs = {(i, j) for i, row in enumerate(neighbors) for j in row}
        expected = sorted(pairs | {(j, i) for i, j in pairs})
        np.testing.assert_array_equal(contact.knn_graph(points, 12), np.array(expected).T)
        self.assertEqual(contact.knn_graph(points[:1], 0).shape, (2, 0))

    @patch.object(contact, 'DEV', torch.device('cpu'))
    def test_batch_order_and_offsets(self):
        model = contact.LearnedContact.__new__(contact.LearnedContact)
        model.hist = model.prev = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model.net = contact.L.GNN(16, 1, 39).eval()
            model._g = dict(
                X=torch.randn(12, 3) * .01, W=torch.randn(12, 2).softmax(1),
                J=torch.randn(2, 3) * .01, lab=torch.arange(12) % 2,
                stat=torch.randn(12, 28), canon=torch.randn(12, 3),
            )

        def graph(n):
            ids = torch.arange(n)
            return dict(keep=ids, verts=ids, keep_loc=ids, faces=ids.reshape(-1, 3),
                        ei=torch.stack([ids, ids.roll(1)]))

        def prep(x, idx):
            return x[:, :, 0], x, x * 2

        rotations = np.tile(np.eye(3), (5, 2, 1, 1))
        shifts = np.random.default_rng(1).normal(size=(5, 2, 3)) * .01
        for graphs in (graph(12), [graph(12), None, graph(9), graph(6), graph(12)]):
            def evaluate(limit):
                prepare = prep
                if isinstance(graphs, list) and limit > 12:
                    def callback(b):
                        def check(x, idx):
                            self.assertEqual(idx.tolist(), [b])
                            return prep(x, idx)
                        return check
                    prepare = [callback(b) if g else None for b, g in enumerate(graphs)]
                return model.evaluate_batch_t(rotations, shifts, graphs, prepare, max_nodes=limit)

            single = evaluate(12)
            for limit in (24, 100):
                batch = evaluate(limit)
                if isinstance(graphs, list):
                    def packed_prep(x, rows, keep):
                        self.assertEqual(len(keep), x.shape[1])
                        self.assertFalse((rows == 1).any())
                        return prep(x, rows)

                    packed = model.evaluate_batch_t(rotations, shifts, graphs, packed_prep,
                                                    max_nodes=limit, packed=True)
                    for original, combined in zip(batch, packed):
                        if original is None:
                            self.assertIsNone(combined)
                        else:
                            for key in original:
                                np.testing.assert_allclose(original[key], combined[key], atol=1e-5, rtol=1e-5)
                self.assertEqual(len(batch), 5)
                for a, b in zip(single, batch):
                    if a is None:
                        self.assertIsNone(b)
                        continue
                    for key in a:
                        np.testing.assert_allclose(a[key], b[key], atol=1e-5, rtol=1e-5)

    @patch.object(contact, 'DEV', torch.device('cpu'))
    def test_reference_halo(self):
        model = contact.LearnedContact.__new__(contact.LearnedContact)
        model.crop, model.n = 8., 30
        points = torch.arange(30.).reshape(-1, 1).expand(-1, 3).contiguous()
        idx = torch.arange(30)
        model._g = dict(canon=points, F=idx.reshape(-1, 3))
        for phi in (idx.float(), torch.full((30,), 10.)):
            full = model._graph_from(points, phi, idx, halo_mm=5.)
            crop = model._graph_from(points, phi, idx, halo_mm=5., halo_only=True)
            if full is None:
                self.assertIsNone(crop)
            else:
                self.assertEqual(list(crop), ['halo'])
                self.assertTrue(torch.equal(full['halo'], crop['halo']))
