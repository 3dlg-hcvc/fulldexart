"""Numerical regression tests for hand contact inference and planning."""
import unittest

import numpy as np
import torch

from fulldexart.hand_simulation.cosimulation.fields import _FieldMin
from fulldexart.hand_simulation.deformable_hand import learn_model, obstacles


class HandInferenceTests(unittest.TestCase):
    def check_distance(self, device):
        rng = np.random.default_rng(440)
        values = rng.normal(size=(17, 19, 15))
        grid = (np.zeros(3), .125, values)
        field = _FieldMin(grid, (np.zeros(3), .25, values[::-1].copy()))
        points = rng.uniform(-.5, 3, size=(4099, 3))
        points[:4] = [[0, 0, 0], [2, 1, .5], [1, 2.25, 1.75], [.25, .5, .125]]
        x = torch.tensor(points, device=device, dtype=torch.float32, requires_grad=True)
        weights = torch.tensor(rng.normal(size=len(x)), device=device, dtype=x.dtype)
        for obj in (obstacles.GridSDF(*grid), field):
            expected = obj.query_t(x)[0]
            actual = obj.distance_t(x)
            self.assertTrue(torch.equal(expected, actual))
            for g in (weights, torch.ones_like(weights)):
                ref = torch.autograd.grad(expected, x, g, retain_graph=True)[0]
                got = torch.autograd.grad(actual, x, g, retain_graph=True)[0]
                self.assertTrue(torch.equal(ref, got))

    def test_rigid_hand_points(self):
        from fulldexart.hand_simulation.cosimulation.approach_planner import ApproachPlanner

        plan = ApproachPlanner.__new__(ApproachPlanner)
        rng = torch.Generator().manual_seed(5)
        rand = lambda *shape: torch.randn(shape, generator=rng, dtype=torch.float64)
        plan.J = rand(16, 3)
        R, T = rand(2, 3, 16, 3, 3).requires_grad_(), rand(2, 3, 16, 3).requires_grad_()
        X, W, B = rand(14, 3), rand(14, 16), rand(7, 3)
        joints = torch.tensor([1, 1, 6, 6, 6, 7, 15])
        for rigid in (torch.full((14,), -1), torch.arange(14) // 3 - 1):
            actual = plan._points(R, T, X, W, rigid, B, joints)
            # Independent direct skinning reference, including repeated joints.
            full = torch.einsum('...jab,njb->...nja', R, X[:, None] - plan.J) + T[..., None, :, :]
            weights = W.clone()
            rows = rigid >= 0
            weights[rows] = torch.nn.functional.one_hot(rigid[rows], 16).double()
            skin = torch.einsum('...nja,nj->...na', full, weights)
            bone = (R[..., joints, :, :] @ (B - plan.J[joints])[..., None])[..., 0] + T[..., joints, :]
            expected = skin, bone
            torch.testing.assert_close(actual, expected)
            for values in (actual, expected):
                grads = torch.autograd.grad(sum(x.square().sum() for x in values), (R, T))
                if values is actual:
                    computed = grads
                else:
                    torch.testing.assert_close(computed, grads)

    def test_cpu_distance(self):
        self.check_distance('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_gpu_distance(self):
        self.check_distance('cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_contact_network(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest('requires CUDA bfloat16')
        prev = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with torch.random.fork_rng(), torch.no_grad():
                torch.manual_seed(14)
                net = learn_model.GNN(128, 3, 39).eval().cuda()
                x = torch.randn(137, 39, device='cuda')
                # Include empty rows and a partial final tile.
                dst = torch.randint(1, 132, (1729,), device='cuda').sort().values
                ei = torch.stack([dst, torch.randint_like(dst, len(x))])
                ef = torch.randn(len(dst), 8, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ref = net(x, ei, ef)
                    got = net(x, ei, ef, sorted_edges=True)
                self.assertTrue(torch.equal(ref, got))
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=warn)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_planner_replay(self):
        from fulldexart.hand_simulation.cosimulation.approach_planner import ApproachPlanner
        from fulldexart.hand_simulation.cosimulation.release_planner import ReleasePlanner

        rng = np.random.default_rng(17)
        K = 7
        R, p0, p1 = np.eye(3), np.zeros(3), np.array([.018, .01, 0.])
        h = rng.normal(0, .05, 45)
        grid = (np.full(3, -.08), .01, (np.indices((17, 17, 17))[2] - 7.5) * .01)
        ctx = dict(K=K, J=rng.normal(0, .01, (16, 3)), parents=[-1] + [0] * 15,
                   scale=1., is_r=False, Fm=np.tile(R, (15, 1, 1)), skin_X=rng.normal(0, .01, (32, 3)),
                   skin_W=np.tile(np.eye(16), (2, 1)), skin_rigid_joint=np.r_[np.arange(16), [-1] * 16],
                   skin_label=np.tile(np.arange(16), 2), bone_X=rng.normal(0, .01, (16, 3)),
                   bone_joint=np.arange(16), part_field=obstacles.GridSDF(*grid), fixed_field=grid,
                   part_poses=[(R, p0)] * (K + 1), h_pre=[h, h], h0=h, h1=h / 2,
                   root_R=np.tile(R, (K + 5, 1, 1)), root_p=np.linspace(p0, p1, K + 5),
                   goal_R=R, goal_p=p1, lo=-np.ones((15, 3)), hi=np.ones((15, 3)), n_digits=5,
                   digit_of_joint=np.arange(15) // 3, band_hz=3., margin_skin_mm=1., margin_bone_mm=2.,
                   p_pre=[p0, p0], p_post=[p1, p1], p0=p0, p1=p1, R0=R, R1=R,
                   R_pre=[R, R], R_post=[R, R], inits=[('even', None, None, 'even')],
                   rate_v_mm=67., rate_a_mm=20., rate_w_deg=21., want_cands=True)
        prev = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for cls, method, opts in [(ApproachPlanner, '_plan_once', dict(inits=['straight', 'open'])),
                                      (ReleasePlanner, 'plan_release', {})]:
                plan = cls(ctx, verbose=False)
                solve = getattr(plan, method)
                replay = plan._trajectory_replay
                plan._trajectory_replay = lambda fn, inputs, iters: fn
                expected = solve(iters=64, **opts)

                def checked(fn, inputs, iters):
                    result = replay(fn, inputs, iters)
                    self.assertIsNot(result, fn)
                    return result

                plan._trajectory_replay = checked
                actual = solve(iters=64, **opts)
                self.assertEqual(actual['order'], expected['order'])
                for a, b in zip(actual['cands'], expected['cands']):
                    for key in ('root_R', 'root_p', 'hand_pose'):
                        np.testing.assert_array_equal(a[key], b[key])
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=warn)
