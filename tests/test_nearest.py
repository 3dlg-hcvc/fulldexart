"""The GPU contact projection must keep Torch's first face on ties."""
import unittest

import torch

from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf
from fulldexart.grasp_synthesis import nearest


class NearestTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and nearest.triton is not None and not torch.version.hip,
                         'requires CUDA and Triton')
    def test_tiles_and_ties(self):
        generator = torch.Generator(device='cuda').manual_seed(534)
        for scale in (.001, 1., 10.):
            triangles = torch.randn((517, 3, 3), device='cuda', generator=generator) * scale
            triangles[256] = triangles[0]
            triangles[-1, 1:] = triangles[-1, 0].clone()
            points = torch.randn((327, 3), device='cuda', generator=generator) * scale
            points[:3] = triangles[0]
            points[-1] = triangles[-1, 0]
            normals = torch.randn((517, 3), device='cuda', generator=generator)
            q, n, d, ids = primitive_sdf.nearest_surface_mesh(points, triangles, normals,
                                                               chunk=512, return_face_indices=True)
            actual, indices = nearest.closest(points, triangles)
            self.assertTrue(torch.equal(actual, q))
            self.assertTrue(torch.equal(indices, ids))
            for a, b in zip(nearest.detached_surface(points, triangles, normals), (q, n, d)):
                self.assertTrue(torch.equal(a, b))
