"""Regression tests for contact projection and grasp inside tests."""
import unittest

import numpy as np
import torch
import trimesh

from fulldexart.grasp_synthesis import winding
from fulldexart.scene.superquadric_material import oriented_projection, project_pins


class GraspFitTests(unittest.TestCase):
    def test_coarse_grid_reuse(self):
        from unittest.mock import patch
        from fulldexart.scene import non_target_contact as contact
        from fulldexart.scene import object_collision

        mesh = trimesh.creation.box(extents=[.04] * 3)
        geometry = (mesh.vertices, mesh.faces, {})
        cache = {}

        def field(pid, x, shared):
            return contact.NonTargetContact(
                'episode', pid, 'cpu', None, focus=[x, 0., 0.], focus_radius=.012,
                coarse_cache=shared,
            ).field

        with patch.object(contact, 'policy', return_value=.003), patch.object(
            object_collision, 'scene_geometry', return_value=geometry
        ) as load:
            first = field(1, -.02, cache)
            second = field(1, .02, cache)
            self.assertEqual(load.call_count, 1)
            self.assertIs(first._grid, second._grid)
            self.assertIsNot(first._fine, second._fine)
            self.assertIsNone(field(1, .1, cache)._fine)
            self.assertIsNot(first._grid, field(2, .02, cache)._grid)
            fresh = field(1, .02, None)
            np.testing.assert_array_equal(second._fine._grid, fresh._fine._grid)
            points = torch.tensor([[.018, 0., 0.], [-.018, 0., 0.], [.025, .005, .005]])
            self.assertTrue(torch.equal(second._grid_lookup(points), fresh._grid_lookup(points)))

    def test_pin_projection(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        rng = np.random.default_rng(11)
        points = rng.normal(size=(32, 3)).astype('f')
        normals = rng.normal(size=points.shape).astype('f')
        kwargs = dict(distance_weight=20000., normal_weight=1.)
        expected = oriented_projection(mesh, points, normals, **kwargs)
        actual = project_pins(mesh, points, normals, **kwargs)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            project_pins(mesh, points, normals * 0, **kwargs)

    def test_inside(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        rng = np.random.default_rng(61)
        samples = np.vstack([rng.normal(size=(130, 3)), mesh.triangles_center,
                             mesh.vertices, mesh.triangles_center + 1e-7])
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            points = torch.tensor(samples, dtype=torch.float32, device=device)
            triangles = torch.tensor(mesh.triangles, dtype=torch.float32, device=device)
            for unsigned in [True, False]:
                t = triangles.flip(1) if unsigned else triangles
                ref = torch.cat([winding.winding(p, t) for p in points.split(128)])
                expected = (ref.abs() if unsigned else ref) > .5
                actual = winding.inside(points, t, 128, unsigned=unsigned)
                self.assertTrue(torch.equal(expected, actual))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_hand_geometry_replay(self):
        import os
        if not os.getenv('FULLDEXART_SMPLX') or not os.getenv('FULLDEXART_MANO_SMPLX_IDS'):
            self.skipTest('requires SMPL-X model and hand vertex IDs')
        from fulldexart.scene import native_smplx_hand as hand
        context = dict(body_betas=[0.] * 300, gender='male', contract=hand.CONTRACT,
                       deformation='wrist_local_exact_v1')
        for right in (True, False):
            args = tuple(torch.linspace(-.1, .2, n, device='cuda', requires_grad=True) for n in (45, 3, 3))
            replay = hand.fit_vertices(context, right, args)
            for shift in [0., .02]:
                hp, go, tr = inputs = tuple(x + shift for x in args)
                params = dict(hand_pose=hp, global_orient=go, transl=tr, is_rhand=right,
                              native_smplx_hand=context)
                expected = hand.forward(params, 'cuda')[0]
                actual = replay(*inputs)
                self.assertTrue(torch.equal(expected, actual))
                ref = torch.autograd.grad(expected.square().sum(), inputs)
                result = torch.autograd.grad(actual.square().sum(), inputs)
                for a, b in zip(ref, result):
                    torch.testing.assert_close(a, b)

    def test_finger_pairs(self):
        from fulldexart.scene.finger_surface_collision import FingerSurfaceCollision, mesh_winding_inside

        # Interleaved empty, partial and full overlap exercise all split positions.
        mesh = trimesh.creation.icosphere(subdivisions=1)
        surfaces = {}
        for i, shift in enumerate([0., 3., .25, .25, -1.5]):
            samples = torch.tensor(mesh.vertices, dtype=torch.float32) * .6 + shift
            tris = torch.tensor(mesh.triangles, dtype=torch.float32) + shift
            surfaces[i] = samples, tris, None, len(tris)
        actual = FingerSurfaceCollision._inside_pairs(surfaces)
        expected = {}
        for i, (p, _, _, _) in surfaces.items():
            for j, (_, t, _, _) in surfaces.items():
                if i != j:
                    ids = torch.nonzero(mesh_winding_inside(p, t)).flatten()
                    if len(ids):
                        expected[i, j] = ids
        self.assertEqual(actual.keys(), expected.keys())
        for k, ids in expected.items():
            self.assertTrue(torch.equal(ids, actual[k]))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_fit_finger_replay(self):
        from fulldexart.priors.models.fastgraph import Graphed
        from fulldexart.scene.finger_surface_collision import FingerSurfaceCollision

        shape = trimesh.creation.icosphere(subdivisions=1)
        verts = torch.as_tensor(np.array(shape.vertices), device='cuda', dtype=torch.float32)
        faces = np.concatenate([shape.faces, shape.faces + len(verts)])
        model = FingerSurfaceCollision(faces, np.repeat(['Thumb', 'Index'], len(verts)), 'cuda')
        # The small capacity forces the exact fallback for overlapping fingers.
        for cap in (1536, 1):
            graph = Graphed(lambda v: model.contact_mask(v, capacity=cap), 'fit test')
            for shift in (3., .43, 2.5, .17):
                v = torch.cat((verts, verts + shift)).requires_grad_()
                ref = model.depths(v)
                actual = model.depths(v, mask_graph=graph)
                self.assertEqual(bool(ref), shift < 1.)
                self.assertEqual(ref.keys(), actual.keys())
                for pair in ref:
                    self.assertTrue(torch.equal(ref[pair], actual[pair]))
                grad = lambda depths: torch.autograd.grad(model.loss(v, depths=depths), v)[0]
                torch.testing.assert_close(grad(actual), grad(ref))
            self.assertTrue(any(entry is not None for entry in graph.cache.values()))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_changing_placement_wrist(self):
        import os
        if not os.getenv('FULLDEXART_SMPLX') or not os.getenv('FULLDEXART_MANO_SMPLX_IDS'):
            self.skipTest('requires SMPL-X model and hand vertex IDs')
        from fulldexart.scene import native_smplx_hand as hand

        context = dict(body_betas=[0.] * 300, gender='male', contract=hand.CONTRACT,
                       deformation='wrist_local_exact_v1')
        for shift in [0., .15]:
            hp = torch.linspace(-.2, .1, 45, device='cuda', requires_grad=True)
            params = dict(hand_pose=hp, global_orient=np.array([.1, shift, .2]),
                          transl=np.array([shift, 0., 0.]), is_rhand=False, native_smplx_hand=context)
            solve = hand.finger_vertices(params, 'cuda', hand.forward)
            expected = hand.forward(params, 'cuda')[0]
            result = solve(hp)
            self.assertTrue(torch.equal(expected, result))
            torch.testing.assert_close(torch.autograd.grad(expected.square().sum(), hp)[0],
                                       torch.autograd.grad(result.square().sum(), hp)[0])

    def test_maximum_penetration(self):
        from scipy.spatial import cKDTree
        from fulldexart.grasp_synthesis.stance_coupling import _max_depth

        rng = np.random.default_rng(99)
        samples = rng.normal(size=(8000, 3))
        tree = cKDTree(samples)
        for points in [samples[:512], samples[:12], rng.normal(size=(5000, 3)),
                       rng.normal(size=(1025, 3)) * .01]:
            self.assertEqual(_max_depth(tree, points), tree.query(points)[0].max() * 1000)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_fit_term_replay(self):
        from fulldexart.grasp_synthesis.grasp_optimization import _replay_scalar

        def term(x, y):
            return 5 * (x - y).square().mean() + y.abs().sum()

        fast = _replay_scalar(term)
        for i in range(5):
            args = [torch.randn(shape, device='cuda', requires_grad=True) for shape in ((19, 3), (3,))]
            actual, expected = fast(*args), term(*args)
            self.assertTrue(torch.equal(actual, expected))
            for a, b in zip(torch.autograd.grad(actual, args), torch.autograd.grad(expected, args)):
                self.assertTrue(torch.equal(a, b))
