"""The gravity estimate depends on the exact voxel occupancy in solver space."""

import unittest

import numpy as np
import trimesh

from fulldexart.body_motion.part_volume import _surface, filled_volume


class VolumeTests(unittest.TestCase):
    def test_subdivision_and_cache(self):
        pitch = .005
        meshes = [trimesh.creation.box(extents=[.08, .06, .01]),
                  trimesh.creation.icosphere(subdivisions=1, radius=.023)]
        for mesh in meshes:
            for shift in [0., .0025, -.006]:
                mesh.apply_translation([shift, -shift, shift])
                ref = mesh.voxelized(pitch)
                surface = _surface(mesh, pitch)
                np.testing.assert_array_equal(ref.transform, surface.transform)
                np.testing.assert_array_equal(ref.matrix, surface.matrix)
                volume = ref.fill().volume
                self.assertEqual(volume, filled_volume(mesh, pitch))
                self.assertEqual(volume, filled_volume(mesh.copy(), pitch))
            mesh.update_faces(np.arange(len(mesh.faces) // 2))
            self.assertEqual(mesh.voxelized(pitch).fill().volume, filled_volume(mesh, pitch))

    def test_threshold(self):
        pitch = .005
        for length in [pitch, np.nextafter(pitch, np.inf), np.nextafter(pitch, 0.)]:
            mesh = trimesh.Trimesh([[0., 0., 0.], [length, 0., 0.], [.0025, .001, 0.]],
                                   [[0, 1, 2]], process=False)
            np.testing.assert_array_equal(mesh.voxelized(pitch).matrix, _surface(mesh, pitch).matrix)
