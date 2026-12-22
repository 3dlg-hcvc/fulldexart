"""CUDA regression checks using the production decoder and pose prior weights."""

import os
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('FULLDEXART_WEIGHTS') and os.getenv('FULLDEXART_SMPLX'),
                     'requires CUDA, FULLDEXART_WEIGHTS and FULLDEXART_SMPLX')
class MotionReplayTests(unittest.TestCase):
    def test_decoder_window(self):
        from fulldexart.priors.models import decoder

        model = decoder.load_ee_prior()
        batch, frames = 4, 16

        def zeros(*dims):
            return torch.zeros(batch, *dims, device='cuda')

        start = dict(h=zeros(1) + .96, tilt=zeros(2), rot=zeros(21, 3), pos=zeros(2), head=zeros())
        obs = decoder.normalize_obs({}, batch, frames, 'cuda')
        obs['pelvis_h_on'][:] = True
        obs['pelvis_h'][:] = .96
        obs['rot_on'][::2, :, 2] = True
        # Right upper arm and elbow. The same observed rotations constrain
        # reach, twist and swivel in each retry.
        obs['rot_on'][1::2, :, 16] = True
        obs['rot_on'][1::2, :, 18] = True
        obs['end_on'][::2, :, 1] = True
        obs['end_rot_on'][::2, :, 1] = True
        obs['end_rot'][::2, :, 1] = torch.eye(3, device='cuda')
        obs['end'][::2, :, 1] = torch.tensor([.2, .2, 1.1], device='cuda')
        obs['end_on'][1::2, :, 2] = True
        obs['end'][1::2, :, 2] = torch.tensor([.1, .1, .1], device='cuda')
        obs['budget_travel_on'][:] = True
        obs['budget_travel'][:] = .5

        def run():
            torch.manual_seed(7)
            stride = torch.ones(batch, dtype=torch.long, device='cuda')
            values = model.inbetween(start, start, frames, stride, model.ctx_mu.expand(batch, -1),
                                     obs=obs, n_try=4, n_try_max=12, refine=1,
                                     rom=dict(wrist=1.2, ankle=1., wrist_axes=.17))
            stats = model.last_stats
            self.assertGreater(stats['draw_batches'], stats['retry_batches'])
            self.assertGreaterEqual(stats['candidate_draws'], stats['draw_batches'])
            self.assertLessEqual(stats['candidate_draws'], stats['draw_batches'] * batch * 4)
            return values, torch.cuda.get_rng_state()

        original = decoder.Graphed

        def eager_window(fn, name, *args, **kwargs):
            if name in ('motion_window', 'decode_frame', 'leg_base', 'gate_excess', 'candidate_excess'):
                return fn
            return original(fn, name, *args, **kwargs)

        from fulldexart.priors.models.model import MoGHead

        def separate_draw(inc, t, temp):
            h = inc.at(t)
            return h, inc.ar.heads[inc.ordl[t]].sample(h, temp)

        def eager_sample(head, h, temp):
            return head._sample_params(*head.params(h), temp)

        known = model._known

        def separate_coordinates(j, d, fr, o, hm, coordinates):
            return known(j, d, fr, o, hm)

        with (torch.random.fork_rng(), patch.object(decoder, 'Graphed', eager_window),
              patch.object(model, '_known', separate_coordinates),
              patch.object(model, '_draw_gate', model._gate_eager),
              patch.object(decoder.DecHiddenKV, 'draw', separate_draw),
              patch.object(MoGHead, '_sample_cuda', eager_sample)):
            expected, state = run()
        model.__dict__.pop('_graph_cache_d', None)
        with torch.random.fork_rng():
            actual, final_state = run()
        self.assertTrue(torch.equal(state, final_state))
        for name in expected:
            self.assertTrue(torch.equal(expected[name], actual[name]), name)

    @torch.no_grad()
    def test_bend_scores(self):
        from fulldexart.priors.models.model import MoGHead

        with torch.random.fork_rng():
            torch.manual_seed(2)
            head = MoGHead(256, 4, 8).cuda()
            head.out.weight.normal_(std=.015)
            h = torch.randn(32, 256, device="cuda")
            for _ in range(3):
                candidates = torch.randn(32, 256, 4, device="cuda")
                expected = head.nll(h.repeat_interleave(256, 0), candidates.reshape(-1, 4)).view(32, 256)
                actual = head.candidate_nll(h, candidates)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_grouped_draws(self):
        from fulldexart.priors.models import decoder

        model = decoder.load_ee_prior()
        batch, frames = 4, 12
        def zeros(*shape):
            return torch.zeros(batch, *shape, device='cuda')

        start = dict(h=zeros(1) + .96, tilt=zeros(2), rot=zeros(21, 3), pos=zeros(2), head=zeros())
        obs = decoder.normalize_obs({}, batch, frames, 'cuda')
        obs['end_on'][:, :, 1] = True
        obs['end'][:, :, 1] = torch.tensor([.2, .2, 1.1], device='cuda')
        obs['end'][::2, :, 1, 0] += 2
        obs['end_rot_on'][1::2, :, 1] = True
        obs['end_rot'][1::2, :, 1] = torch.eye(3, device='cuda')
        obs['mid_on'][1::2, :, 1] = True

        def run():
            with torch.random.fork_rng():
                torch.manual_seed(7)
                values = model.inbetween(start, start, frames, torch.ones(batch, dtype=torch.long, device='cuda'),
                                         model.ctx_mu.expand(batch, -1), obs=obs, n_try=4, n_try_max=12, refine=1)
                return values, torch.cuda.get_rng_state(), dict(model.last_stats)

        # Compare with separate gate draws and a fresh kinematic solve for
        # every requested reach, swivel and orientation, including retries.
        prefill = model._prefill

        def uncached(*args, **kwargs):
            kwargs["bases"] = None
            return prefill(*args, **kwargs)

        with (patch.object(model, '_free_blocks', return_value={}),
              patch.object(model, '_draw_gate', model._gate_eager),
              patch.object(model, '_prefill', uncached)):
            expected, state, stats = run()
        self.assertGreater(stats['retry_batches'], 0)
        for _ in range(2):
            actual, final, counts = run()
            self.assertTrue(torch.equal(state, final))
            self.assertEqual(stats, counts)
            for key in actual:
                self.assertTrue(torch.equal(expected[key], actual[key]), key)
        self.assertTrue(any(getattr(s, 'free_draws', None) for s in model.net.frame_dec._kv_states.values()))

    def test_pose_prior_gradient(self):
        from fulldexart.body_motion.motion_generation import _ik_replay
        from fulldexart.body_motion.key_poses_gpu import _PriorEnergy
        from fulldexart.priors.models.api import PosePrior

        model = PosePrior.load()
        fast = _PriorEnergy(model, 'cuda')
        batch = 32
        go = torch.zeros(batch, 3, device='cuda')
        height = torch.full((batch, 1), .95, device='cuda')
        ctx = model.p.ctx_mu.expand(batch, -1).contiguous()

        def energy(pose):
            return fast.energy(go, pose, height, ctx)

        x = torch.zeros(batch, 63, device='cuda', requires_grad=True)
        replay = _ik_replay(energy, x, 'test')
        self.assertIsNot(replay, energy)
        for scale in (.03, .1):
            pose = (torch.randn_like(x) * scale).requires_grad_()
            expected = model.energy(go, pose, height, ctx)
            actual = replay(pose)
            self.assertTrue(torch.equal(actual, expected))
            grad = torch.autograd.grad(actual.sum(), pose)[0]
            ref = torch.autograd.grad(expected.sum(), pose)[0]
            torch.testing.assert_close(grad, ref)
