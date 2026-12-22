"""Geometry and gradient equivalence for grasp re-sizing."""
import os
import unittest

import numpy as np
import torch

from fulldexart.grasp_synthesis.grasp_taxonomy import contact, primitive_sdf


class RegripTests(unittest.TestCase):
    def test_fixed_fields(self):
        primitives = [
            dict(type='box', center=[0.] * 3, rotation=np.eye(3), half_extents=[1.] * 3),
            dict(type='cylinder', center=[0.] * 3, axis=[0., 0., 1.], radius=.5, height=.3),
            dict(type='disk', center=[0.] * 3, axis=[.1, .2, .4], radius=.3, height=.1),
            dict(type='sphere', center=[0.] * 3, radius=.1),
        ]
        for dev in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            # Include ties in the box's nearest face and the cylinder axis fallback.
            points = torch.tensor([[.2, .2, .2], [.1, .4, .4], [2., 0., -.2], [0., 0., 0.]],
                                  device=dev, requires_grad=True)
            for p in primitives:
                ref = primitive_sdf.sdf(points, p)
                out = primitive_sdf.sdf(points, primitive_sdf.prepare_primitive(p, dev))
                self.assertTrue(torch.equal(ref, out))
                self.assertTrue(torch.equal(torch.autograd.grad(ref.sum(), points)[0],
                                            torch.autograd.grad(out.sum(), points)[0]))

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv('FULLDEXART_MANO'), 'requires CUDA and MANO')
    def test_fixed_hand(self):
        for right in [False, True]:
            betas = torch.linspace(-.1, .2, 10, device='cuda')
            args = tuple(torch.linspace(-.2, .3, n, device='cuda', requires_grad=True) for n in (45, 3, 3))
            hp, go, tr = args
            params = dict(betas=betas, is_rhand=right, hand_pose=hp, global_orient=go, transl=tr, scale=.98)
            expected = contact.mano_forward(params, 'cuda')[0]
            model = contact.get_model('cuda', right)
            forward = contact._fixed_mano(model, betas, .98)
            actual = forward(*args)
            self.assertTrue(torch.equal(actual, expected))
            ref = torch.autograd.grad(expected.square().sum(), args)
            grads = torch.autograd.grad(actual.square().sum(), args)
            for a, b in zip(ref, grads):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv('FULLDEXART_MANO')
                         and os.getenv('FULLDEXART_MANO_REGIONS') and os.getenv('CUBLAS_WORKSPACE_CONFIG'),
                         'requires deterministic CUDA, MANO and its region labels')
    def test_replay_and_eager_schedule(self):
        from unittest.mock import patch
        from fulldexart.grasp_synthesis import grasp_episode

        g = grasp_episode.load_grasp('small_diameter')

        def solve():
            return contact.solve_config_state(
                g['params'], g['prims'], dims=dict(radius=g['prims'][0]['radius'] * .8),
                virtual_fingers=g['virtual_fingers'], oppositions=g['oppositions'],
                contact_groups=g['contact_groups'], pins=grasp_episode.pins_from_contact_groups(g['contact_groups']),
                free_wrist=True, iters=80, resolve_iters=20, device='cuda')

        mode = torch.get_deterministic_debug_mode()
        self.addCleanup(torch.set_deterministic_debug_mode, mode)
        torch.use_deterministic_algorithms(True)
        with patch.object(torch.cuda, 'make_graphed_callables', side_effect=RuntimeError('test fallback')):
            expected, _, ref = solve()

        captured = []
        make_graph = torch.cuda.make_graphed_callables

        def capture(*args, **kwargs):
            fn = make_graph(*args, **kwargs)
            captured.append(True)
            return fn

        with patch.object(torch.cuda, 'make_graphed_callables', capture):
            actual, _, report = solve()
        self.assertTrue(captured)
        for k in ['hand_pose', 'global_orient', 'transl']:
            np.testing.assert_array_equal(actual[k], expected[k])
        self.assertEqual(report['anchor_rmse'], ref['anchor_rmse'])
