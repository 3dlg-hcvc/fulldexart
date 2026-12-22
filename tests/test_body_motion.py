"""Regression checks for the motion sampler and stance clearance."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fulldexart.body_motion import stance_clearance as clearance
from fulldexart.priors.models.model import MoGHead


class BodyMotionTests(unittest.TestCase):
    def test_conditioned_draw_and_log_density(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(89)
            head = MoGHead(16, 4, 3)
            h, x = torch.randn(10, 16), torch.randn(10, 4)
            temp = torch.rand(10, 1, 1)
            known = torch.arange(4)[None, :] < (torch.arange(10) % 5)[:, None]
            for mask in [known, torch.zeros_like(known), torch.ones_like(known)]:
                seed = torch.get_rng_state()
                expected = head.sample_given(h, x, mask, temp)
                density = head.log_marginal(h, x, mask)
                after = torch.get_rng_state()
                torch.set_rng_state(seed)
                sample, logp = head.sample_given(h, x, mask, temp, return_log_marginal=True,
                                                     all_known=bool(mask.all()))
                self.assertTrue(torch.equal(expected, sample))
                self.assertTrue(torch.equal(density, logp))
                self.assertTrue(torch.equal(after, torch.get_rng_state()))

    def test_stance_clearance(self):
        rng = np.random.default_rng(7)
        joints = np.zeros((22, 3))
        joints[::3, 1] = np.arange(len(joints[::3])) * .2
        labels = np.repeat([0, 3, 6, 9, 12, 15], 60)
        vertices = joints[labels] + rng.normal(size=(len(labels), 3)) * .08
        e = SimpleNamespace(E=None, seed=dict(smplx_vertices=vertices, smplx_joints=joints),
                            model=SimpleNamespace(lbs_weights=torch.eye(22)[labels]))
        points = rng.uniform(-1, 2, (4000, 3))
        head = vertices[labels == 15]
        center = head.mean(0)
        radius = np.percentile(np.linalg.norm(head - center, axis=1), 40)
        length = np.linalg.norm(center - joints[15])
        poses = joints + rng.uniform(-.4, .4, (24, 1, 3))
        with patch('fulldexart.scene.scene_environment_collision.load_environment_geometry',
                   return_value=(points, [[0, 1, 2]])), patch(
                'fulldexart.scene.object_collision._triangle_surface_samples', return_value=points), patch(
                'fulldexart.body_motion.approach_plan._object_meshes', return_value=(None, [])):
            gate = clearance.make_gate(e)
            for pose in poses:
                hc = pose[15] + np.array([0, length, 0])
                lo, hi = np.minimum(pose.min(0), hc) - .25, np.maximum(pose.max(0), hc) + .25
                q = points[np.all((points > lo) & (points < hi), axis=1)]
                worst = max(0., radius - np.linalg.norm(q - hc, axis=1).min())
                for a, b, _ in clearance.TRUNK:
                    r = np.percentile(clearance._seg(vertices[labels == a], joints[a], joints[b]), 40)
                    worst = max(worst, r - clearance._seg(q, pose[a], pose[b]).min())
                self.assertAlmostEqual(gate(pose[None]), worst * 1000, places=9)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.no_grad()
    def test_mixture_replay(self):
        from fulldexart.priors.models import fastsample

        with torch.random.fork_rng():
            torch.manual_seed(123)
            head = MoGHead(16, 3, 5).cuda()
            head.out.weight.normal_(std=.02)
            temp = torch.linspace(0., 1., 32, device='cuda')[:, None, None]
            for mode in ['sample', 'mean', 'argmax']:
                head.t0 = mode
                for _ in range(3):
                    h = torch.randn(32, 16, device='cuda')
                    before = torch.cuda.get_rng_state()
                    expected = head._sample_params(*head.params(h), temp)
                    state = torch.cuda.get_rng_state()
                    torch.cuda.set_rng_state(before)
                    actual = head.sample(h, temp)
                    fastsample.check()
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_approach_sweep_matches_scipy(self):
        from fulldexart.body_motion import approach_plan as ap

        rng = np.random.default_rng(48)
        field = (np.full(3, -.12), .01, rng.normal(0, .01, (24, 25, 26)).astype(np.float32))
        hand, opened, fore = (rng.uniform(-.1, .1, (n, 3)) for n in (191, 191, 12))
        hand[0] = field[0]
        hand[1] = field[0] + field[1] * (np.array(field[2].shape) - 1)
        args = field, hand, opened, fore, ap._fib(53), np.array([0., 0., 1.])
        for fixed in (False, True):
            expected = ap._sweep(*args, fixed_open=fixed)
            actual = ap._sweep(*args, fixed_open=fixed, device='cuda')
            np.testing.assert_array_equal(actual, expected)

    def test_self_collision_requested_pairs_keep_their_order(self):
        from fulldexart.body_motion.body_self_collision import BodySelfCollision

        sc = BodySelfCollision.__new__(BodySelfCollision)
        sc.deterministic = True
        sc.penetration_band = .25
        sc.surface_faces = {name: torch.arange(i * 9, i * 9 + 9).reshape(3, 3)
                            for i, name in enumerate('abc')}
        sc.surface_bary = {name: torch.full((3, 3), 1 / 3) for name in 'abc'}
        sc.pairs = [('a', 'b'), ('b', 'c'), ('a', 'c')]
        v = torch.rand(5, 27, 3, generator=torch.Generator().manual_seed(17))
        expected = sc.penetration_depths(v)[:, [2, 0]]
        self.assertTrue(torch.equal(sc.penetration_depths(v, [2, 0]), expected))
