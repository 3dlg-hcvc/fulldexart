"""Compare placement shortcuts against the reference computations."""
import os
import unittest

import numpy as np
from scipy.spatial import cKDTree
import torch


class PlacementTests(unittest.TestCase):
    def test_clipped_triangles(self):
        from fulldexart.grasp_synthesis import stance_coupling, validation_collision

        rng = np.random.default_rng(71)
        for vertices in [rng.uniform(-2, 2, (900, 3)), rng.integers(-2, 3, (900, 3)),
                         np.full((3, 3), 2.), np.array([[1., 2., 0.], [2., 1., 0.], [2., 2., 0.]])]:
            faces = np.arange(len(vertices)).reshape(-1, 3)
            args = vertices, faces, -np.ones(3), np.ones(3)
            ref = validation_collision.clip_to_box(*args)
            for a, b in zip(stance_coupling.clip_to_box(*args), ref):
                np.testing.assert_array_equal(a, b)

    def test_segment_clearance(self):
        from fulldexart.grasp_synthesis.stance_coupling import RingStances

        rng = np.random.default_rng(12)
        a, b = rng.random((2, 64, 3))
        a[0], b[0] = [0., 0., 0.], [1., 0., 0.]
        b[1] = a[1]
        gap, near = .05, .1
        tree = cKDTree(np.vstack([[0., gap, 0.], rng.random((300, 3))]))
        expected = []
        for x, y in zip(a, b):
            n = max(2, int(np.linalg.norm(y - x) / .02))
            p = x + np.linspace(0., 1., n)[:, None] * (y - x)
            expected.append((tree.query(p[np.linalg.norm(p - y, axis=1) > near])[0] > gap).all())
        np.testing.assert_array_equal(RingStances._seg_clear_many(a, b, tree, near, gap), expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_reach(self):
        from fulldexart.grasp_synthesis.chord_reach import _grow, _path_length

        rng = np.random.default_rng(21)
        for shape in [(23, 17, 19), (1, 11, 7)]:
            free = rng.random(shape) > .35
            seed = rng.random(shape) > .98
            start = np.where(seed, rng.uniform(0, .012, shape), np.inf)
            for length in (0., .001, .002, .0115):
                for fn, args in [(_grow, (seed, free)), (_path_length, (free, start))]:
                    expected = fn(*args, length, .001)
                    actual = fn(*args, length, .001, device='cuda')
                    np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_hand_depth(self):
        from fulldexart.grasp_synthesis import hand_depth

        if hand_depth.triton is None or torch.version.hip:
            self.skipTest('requires Triton on NVIDIA')
        rng = np.random.default_rng(4)
        samples = rng.normal(size=(5003, 3))
        groups = [rng.normal(size=(n, 3)) for n in [0, 1, 32, 33, 571]] + [samples[:120]]
        tree = cKDTree(samples)
        expected = [tree.query(p)[0].max(initial=0.) * 1000 for p in groups]
        actual = hand_depth.maximum_depths(torch.tensor(samples, device='cuda'), groups)
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv('FULLDEXART_SMPLX')
                         and os.getenv('FULLDEXART_MANO_SMPLX_IDS'), 'requires CUDA and SMPL-X assets')
    @torch.no_grad()
    def test_placement_forward(self):
        from fulldexart.scene import native_smplx_hand as hand

        context = dict(body_betas=[0.] * 300, gender='male', contract=hand.CONTRACT,
                       deformation='wrist_local_exact_v1')
        for right in (True, False):
            for shift in [0., .02, -.03, .09]:
                hp, go, tr = [torch.linspace(-.1, .2, n, device='cuda') + shift for n in (45, 3, 3)]
                params = dict(hand_pose=hp, global_orient=go, transl=tr, is_rhand=right,
                              native_smplx_hand=context)
                expected = hand.forward(params, 'cuda')
                actual = hand.placement_forward(params, 'cuda')
                for a, b in zip(actual, expected):
                    self.assertTrue(torch.equal(a, b))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_shared_surface_draws(self):
        import trimesh
        from fulldexart.grasp_synthesis.stance_coupling import _sample_surface_gpu

        mesh = trimesh.creation.icosphere(subdivisions=2)
        for count in [2000, 11317, 600000, 2000]:
            expected, _ = trimesh.sample.sample_surface(mesh, count, seed=0)
            actual = _sample_surface_gpu(mesh, count, 'cuda').cpu().numpy()
            np.testing.assert_array_equal(actual, expected)

    @staticmethod
    def _finger_example(device):
        from fulldexart.scene.finger_surface_collision import FingerSurfaceCollision

        # Two overlapping tetrahedra, then move the second one out of contact.
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        vertices = torch.tensor([[0., 0., 0.], [.04, 0., 0.], [0., .04, 0.], [0., 0., .04]], device=device)
        model = FingerSurfaceCollision(np.vstack([faces, faces + 4]), ['Thumb'] * 4 + ['Index'] * 4, device)
        return model, torch.cat([vertices, vertices + .004])

    def test_winding_replay_overflow(self):
        model, v = self._finger_example('cpu')
        expected = model._inside_pairs(model.surfaces(v))
        self.assertTrue(expected)
        for limit in (1, 1536):
            actual = model.replay_hits(v, lambda x: model.contact_mask(x, limit))
            self.assertEqual(actual.keys(), expected.keys())
            for pair, ids in expected.items():
                np.testing.assert_array_equal(actual[pair], ids.numpy())

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_closing_gradient(self):
        from fulldexart.grasp_synthesis.close_others import _finger_gradient
        from fulldexart.priors.models.fastgraph import Graphed

        model, v = self._finger_example('cuda')
        cache = {'mask': Graphed(model.contact_mask)}
        for offset in [0., .0002] * 4 + [.1, 0.]:
            x = v.clone()
            x[4:] += offset
            x.requires_grad_()
            depths = model.depths(x)
            ex = [torch.relu(d - .001) / .001 for d in depths.values()]
            loss = 10 * sum((e.square().max() + e.square().mean() for e in ex), x.sum() * 0.)
            expected, = torch.autograd.grad(loss, x)
            with torch.no_grad():
                grad, over = _finger_gradient(x.detach(), dict(model=model), cache)
            torch.testing.assert_close(grad, expected)
            self.assertEqual(float(over), max((float(e.detach().max()) for e in ex), default=0.))
