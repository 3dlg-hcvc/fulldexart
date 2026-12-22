"""Collision field checks for single-use grasp fits."""
import unittest

import numpy as np
import torch

from fulldexart.scene.object_collision import SceneCollision, _distance_to, _triangle_surface_sample_chunks


class GridDistanceTests(unittest.TestCase):
    def test_clipped_samples_match_inside_grid(self):
        triangles = np.random.default_rng(24).uniform(-1, 1, (20, 3, 3))
        triangles[:3, :, 2] = np.array([-.32, .4, .95])[:, None]
        triangles[3] = 0.
        pitch = .04
        shape = np.array([17, 13, 19])
        low = np.array([-.3, -.25, -.32])

        def inside(bounds):
            points = np.concatenate(list(_triangle_surface_sample_chunks(
                triangles, pitch, max_points=4000, bounds=bounds)))
            voxel = np.rint((points - low) / pitch).astype(int)
            return points[((voxel >= 0) & (voxel < shape)).all(axis=1)]

        np.testing.assert_array_equal(inside(None), inside((low, low + (shape - 1) * pitch)))

    def test_closed_component(self):
        import trimesh
        mesh = trimesh.creation.box(extents=(.1, .1, .1))
        scene = SceneCollision(mesh.vertices, mesh.faces).build_grid(pitch=.005, pad=.02)
        self.assertLess(scene._grid[14, 14, 14], 0.)
        self.assertEqual(scene._grid[4, 14, 14], 0.)
        self.assertGreater(scene._grid[0, 0, 0], 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_distance(self):
        from fulldexart.scene import grid_distance

        if grid_distance.triton is None or torch.version.hip:
            self.skipTest('requires Triton on NVIDIA')
        rng = np.random.default_rng(77)
        surface = np.zeros((91, 137, 83), bool)
        self.assertIsNone(grid_distance.distance_to(surface, .004, 'cuda'))
        surface[-1, 0, -1] = True
        for pitch in (.00075, .004):
            expected = _distance_to(surface, pitch)
            actual = grid_distance.distance_to(surface, pitch, 'cuda')
            np.testing.assert_array_equal(actual, expected)
            surface |= rng.random(surface.shape) < .01

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_replayed_grid_gradient(self):
        import trimesh
        mesh = trimesh.creation.box(extents=(.1, .1, .1))
        scene = SceneCollision(mesh.vertices, mesh.faces, device='cuda')
        scene.build_grid(pitch=.005, pad=.02).refine([.05, 0., 0.], radius=.015, pitch=.001)

        def loss(points):
            return scene.loss(points, 100., .002)

        points = torch.tensor([[.048, .001, .003], [-.046, 0., .001], [.055, 0., .002]],
                              device='cuda', requires_grad=True)
        graph = torch.cuda.make_graphed_callables(loss, (points.detach().clone().requires_grad_(),))
        for delta in (0., .003, -.005):
            x = points + delta
            expected = loss(x)
            grad, = torch.autograd.grad(expected, x)
            actual = graph(x)
            replay_grad, = torch.autograd.grad(actual, x)
            self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(grad, replay_grad))

    def test_compressed_empty_planes(self):
        from scipy import ndimage
        from fulldexart.scene.object_collision import _interior

        class Coarse:
            _grid = True

            @staticmethod
            def _sign_is_outside(points):
                # A single free voxel within an otherwise collapsed boundary.
                return (points == [0, 8, 9]).all(axis=1)

        rng = np.random.default_rng(12)
        shell = np.zeros((21, 19, 23), bool)
        shell[2:15, 3:16, 4:17] = True
        shell[3:14, 4:15, 5:16] = False
        split = np.zeros_like(shell)
        split[11] = True
        for s in (shell, split, rng.random(shell.shape) < .55, np.zeros((1, 9, 5), bool)):
            labels, _ = ndimage.label(~s)
            for coarse in (None, Coarse()):
                outside = labels[0, 0, 0] if coarse is None else (
                    labels[0, 8, 9] if s.shape[2] > 9 else 0)
                expected = (labels != 0) & (labels != outside)
                actual = _interior(s, np.zeros(3), 1., coarse)
                np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_signed_distances_include_half_cell_before_rounding(self):
        from fulldexart.scene.scene_occupancy import _signed_distances
        occ = np.zeros((101, 107, 103), bool)
        occ[:10, 4:36, 1:75] = True
        occ[40:95, 12:70, 37:102] = True
        for pitch in (.01, .02):
            np.testing.assert_array_equal(_signed_distances(occ, pitch, 'cuda'),
                                          _signed_distances(occ, pitch, 'cpu'))

    def test_transformed_grids_share_storage_until_rebuilt(self):
        import trimesh
        mesh = trimesh.creation.box(extents=(.1, .1, .1))
        scene = SceneCollision(mesh.vertices, mesh.faces).build_grid(pitch=.005, pad=.02)
        moved = scene.transformed(lambda x: x + 1, inverse=lambda x: x - 1)
        points = torch.tensor([[0., 0., 0.], [.0625, 0., 0.]])
        old = scene.signed_distance(points)
        torch.testing.assert_close(moved.signed_distance(points + 1), old)
        self.assertIs(scene._grid_tensor, moved._grid_tensor)
        scene.build_grid(pitch=.01, pad=.03)
        scene.signed_distance(points)
        self.assertIsNot(scene._grid_tensor, moved._grid_tensor)
        torch.testing.assert_close(moved.signed_distance(points + 1), old)
