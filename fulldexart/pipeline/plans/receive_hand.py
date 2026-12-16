"""A second hand with a target of its own in a one-hand body motion: the receiving hand of a press-and-receive interaction
(one hand presses a dispenser's pump, the other is held cupped under the spout).

The receiving hand is a target of the body motion generation, with the pieces the bimanual plan uses for its second hand:
the stance planning scores both wrists, the key body poses carry both hands (two-arm IK with the pose prior, the arm's own
penetration of the body and the spine free; pelvis and legs stay the stance's), the motion generation gets the receiving
wrist as prompts over the hold, and the final smooth IK puts the palm on its target with the self-collision, scene and pose
prior terms.

Receive spec (written by plans.receive.receive_targets): {"pose": file next to the spec with X_world (C, 778, 3: the hand's
skin at each candidate target) and hp_left_smplx (45), "lead_frames": the hand arrives this long before the pressing hand's
contact, "after_s": it stays this long after that hand releases, "every": prompt spacing (frames), "ik_prior": weight of the
pose prior in the key body poses' IK}. The stance planning's choice of candidate is receive_choice.json next to the spec.
"""
import copy
import json
from pathlib import Path

import numpy as np

from fulldexart.body_motion import body_self_collision, episode_motion
from fulldexart.pipeline.plans import bottle_episode
from fulldexart.scene import body_model, episode_frame

SEEDS_DEG = (0., 25., 50.)      # the key pose IK's starts: the upper arm swung out from the hanging arm (the elbows go out to
#                                 the sides when two hands work in front of the body)
SELF_W = 25.                    # weight of the arm's penetration of the body (the smooth IK's self-collision weight)
OK_PALM_MM, OK_PEN_MM = 35., 20.    # a key pose arm is rejected past these: the palm off its target (the solve is soft and
#                                     trades the palm against the wrist's range; the final IK closes the rest), the arm in the body
TRUNK_ROWS = [2, 5, 8]          # spine1-3 in body_pose
APPROACH_FRAMES, APPROACH_M, APPROACH_RISE_M = 8, .08, .03     # the arrival: the hand comes in along its own length, a
#                                                                little above the target, over the last frames
# the smooth IK of the receiving arm (the body motion generation's own weights)
IK_STEPS, IK_W_PRIOR, IK_W_VEL, IK_W_KEEP, IK_W_HAND, IK_W_JERK, IK_GRASP_ARRIVE, IK_W_SELF = 500, .5, 1500., 1., 25., 1e4, 8, 25.
FPS = 30.


class Reject(Exception):
    """This target cannot be reached clear of the body from this stance."""


def _arm_pen(e, side):
    """The arm's penetration of everything outside it, on the body self-collision pairs. -> (loss(V) per batch item in cm^2,
    depth(V) -> (worst depth in mm, pair))."""
    sc = body_self_collision.BodySelfCollision(e.model, e.betas, device=e.dev, deterministic=e.deterministic)
    arm = {f'{side[0]}_arm_upper', f'{side[0]}_arm_lower', f'{side[0]}_hand'}
    keep = [i for i, (a_, b_) in enumerate(sc.pairs) if (a_ in arm) != (b_ in arm)]

    def loss(V):
        dp = sc.penetration_depths(V)[:, keep] * 100
        return SELF_W * dp.topk(min(8, dp.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1)

    def depth(V):
        dp = sc.penetration_depths(V)[:, keep].amax(-1)[0]
        k = int(dp.argmax())
        return float(dp[k]) * 1e3, list(sc.pairs[keep[k]])
    return loss, depth


def keyframe_arms(e, Xs, hp, side, prior, w_prior):
    """Both hands on their targets at the closed and open key body poses: two-arm IK with the spine free (a counter is below
    an upright person's reach; people lean), pelvis and legs the stance's. The closed key pose from a few starts, the likeliest
    arms (the pose prior's NLL of both) among those on the targets and clear of the body; the open one warm-started from it.
    -> {closed: K, open: K}, info. Reject when no start gets there: the target cannot be reached clear of the torso from this
    stance."""
    import torch
    from scipy.spatial.transform import Rotation as R
    loss, depth = _arm_pen(e, side)
    act = e.side
    sgn, sh = (1., 15) if side == 'left' else (-1., 16)
    Vc, Vo = np.asarray(e.ik_targets[0], np.float64), np.asarray(e.ik_targets[-1], np.float64)

    def solve(base, Va, bp):
        hands = {f'{side}_hand_pose': hp, f'{act}_hand_pose': np.asarray(base[f'{act}_hand_pose'], np.float32).reshape(45)}
        K, err = bottle_episode.two_arm_ik(e, dict(base, body_pose=bp.astype(np.float32)), {side: Xs, act: Va}, hands,
                                           **bottle_episode.IK_COMFORT, prior=prior, w_prior=w_prior, extra_loss=loss,
                                           extra_slots=TRUNK_ROWS)
        with torch.no_grad():
            pen, pair = depth(torch.tensor(np.asarray(K['smplx_vertices'], np.float32), device=e.dev)[None])
        lean = float(np.degrees(np.linalg.norm(R.from_rotvec(np.asarray(K['body_pose'], np.float64).reshape(21, 3)[TRUNK_ROWS]).as_rotvec()
                                               - np.asarray(base['body_pose'], np.float64).reshape(21, 3)[TRUNK_ROWS], axis=1).sum()))
        return K, dict(palm_mm=err[side], active_palm_mm=err[act], pen_mm=round(pen, 1), pair=pair,
                       arm_nll=round(err['arm_nll'][side] + err['arm_nll'][act], 2), spine_turn_deg=round(lean, 1))
    rows, best = [], None
    for th in SEEDS_DEG:
        bp = np.array(e.K[0]['body_pose'], np.float64, copy=True).reshape(21, 3)
        bp[sh] = (R.from_euler('z', sgn * th, degrees=True) * R.from_rotvec(bp[sh])).as_rotvec()
        K, row = solve(e.K[0], Vc, bp)
        row['start_deg'] = th
        rows.append(row)
        if max(row['palm_mm'], row['active_palm_mm']) <= OK_PALM_MM and row['pen_mm'] <= OK_PEN_MM and (best is None or row['arm_nll'] < best[0]['arm_nll']):
            best = (row, K)
    print(f'[receive] closed key pose, starts {json.dumps(rows)}', flush=True)
    if best is None:
        raise Reject(json.dumps(rows))
    bp = np.array(e.K[1]['body_pose'], np.float64, copy=True).reshape(21, 3)
    src = np.asarray(best[1]['body_pose'], np.float64).reshape(21, 3)
    keep = list(episode_motion.ARM_SLOTS[side]) + list(TRUNK_ROWS)
    bp[keep] = src[keep]
    K1, row1 = solve(e.K[1], Vo, bp)
    print(f'[receive] open key pose {json.dumps(row1)}', flush=True)
    if max(row1['palm_mm'], row1['active_palm_mm']) > OK_PALM_MM or row1['pen_mm'] > OK_PEN_MM:
        raise Reject(f'open key pose {json.dumps(row1)}')
    return dict(closed=best[1], open=K1), dict(closed=best[0], open=row1, starts=rows)


def extend_window(e, a, bw, prior, dev):
    """After the motion window is built: the receiving hand's key body poses and prompts (a.receive_spec). Sets e.receive for
    the fingers and the final IK. -> bw. bw['wrists'] stays the pressing side's (the selection's wrist checks read that side)."""
    sp = Path(a.receive_spec)
    spec = json.loads(sp.read_text(encoding='utf-8'))
    z = np.load(sp.parent / spec['pose'], allow_pickle=True)
    win = bw['win']
    F, f_c, f_o = int(bw['F']), int(bw['f_c']), int(bw['f_o'])
    side = 'left' if e.side == 'right' else 'right'
    W4 = np.asarray(episode_frame.world_to_solver(e.E), np.float64)
    Xw = np.asarray(z['X_world'], np.float64)
    Xw = Xw[None] if Xw.ndim == 2 else Xw                         # candidates, one per hand direction: the stance planning's
    cid = str(e.key).split(':')[2]                                #   choice first, then its neighbours
    ci = int(json.loads((sp.parent / 'receive_choice.json').read_text(encoding='utf-8'))[cid]['candidate']) if len(Xw) > 1 else 0
    used = e.base / e.run / (getattr(a, 'reuse_output', None) or a.out_run) / 'receive_used.json'
    hp = np.asarray(z['hp_left_smplx'], np.float32).reshape(45)
    f_a = max(f_c - int(spec['lead_frames']), 1)
    f_l = min(f_o + int(round(float(spec['after_s']) * FPS)), F - 2)
    if getattr(a, 'reuse_output', None):                          # the hand simulation reuses the body motion: the target
        cu = int(json.loads(used.read_text(encoding='utf-8'))['candidate'])       #   it was made for
        e.receive = dict(side=side, Xs=Xw[cu] @ W4[:3, :3].T + W4[:3, 3], hp=hp, f_a=f_a, f_l=f_l, spec=spec, bw=bw)
        return bw
    fails, Ks = [], None
    for cj in sorted(range(len(Xw)), key=lambda i: abs(i - ci)):
        Xs = Xw[cj] @ W4[:3, :3].T + W4[:3, 3]
        print(f'[receive] candidate {cj} of {len(Xw)}, hand direction {float(np.asarray(z["yaw_deg"]).reshape(-1)[cj]):.0f} deg, '
              f'drop {float(np.asarray(z["drop_offset_mm"]).reshape(-1)[cj]):.0f} mm off the hollow', flush=True)
        try:
            Ks, kinfo = keyframe_arms(e, Xs, hp, side, prior, float(spec['ik_prior']))
            break
        except Reject as exc:
            fails.append(dict(candidate=cj, why=str(exc)[:400]))
    if Ks is None:
        # no arm reaches the receiving target clear of the body from this stance: body motion generation stops, the plan records it
        from fulldexart.body_motion.motion_generation import BodyMotionStop
        raise BodyMotionStop('receive_unreachable', dict(rejected=fails))
    used.parent.mkdir(parents=True, exist_ok=True)
    used.write_text(json.dumps(dict(candidate=cj, stance_choice=ci, rejected=fails)), encoding='utf-8')
    e.receive = dict(side=side, Xs=Xs, hp=hp, f_a=f_a, f_l=f_l, spec=spec, bw=bw)
    K2 = Ks['closed']
    rows = list(episode_motion.ARM_SLOTS[side])
    moved = rows + list(episode_motion.ARM_SLOTS[e.side]) + list(TRUNK_ROWS)
    kf = win.get('keyframes')
    if kf is not None:
        fr = [int(x) for x in np.asarray(kf['frames']).reshape(-1)]
        bp = np.array(kf['body_pose'], np.float64, copy=True).reshape(len(fr), 21, 3)
        for i, f in enumerate(fr):
            if f_a <= f <= f_l:
                bp[i, moved] = np.asarray((Ks['open'] if f == f_o else K2)['body_pose'], np.float64).reshape(21, 3)[moved]
        kf = dict(kf, body_pose=bp)
        if kf.get('free_joints') is not None:                     # this arm is pinned at the key poses like the pressing one
            arm = {r + 1 for r in rows}
            kf['free_joints'] = [j for j in kf['free_joints'] if int(j) not in arm]
        win['keyframes'] = kf
    win.pop('still', None)                                        # the receiving wrist is not a free wrist
    # the prompts: the neutral wrist of that pose in the prior frame, every few frames over the hold (the pressing wrist's
    # prompts unchanged)
    ps = e.prior_state(K2, e.d_closed)
    Jn, Gn = e.neutral_joints(K2['global_orient'], K2['body_pose'], ps['pelvis'], rotations=True)
    wj = episode_motion.WRIST_JOINT[side]
    p, Rm = np.asarray(Jn[wj], np.float64), np.asarray(Gn[wj], np.float64)
    old = win.get('wrists') or {'frames': []}
    fr_old = [int(f) for f in old['frames']]
    add = sorted(set(range(f_a, f_l + 1, int(spec['every']))) | {f_a, f_l})
    # the arrival: the last frames come in along the hand's own length, a little above the target (the hand slides in under
    # the outlet)
    u = np.asarray(K2['smplx_joints'][wj], np.float64) - np.asarray(Xs, np.float64).mean(0)
    uz = np.array([u[0], -u[2], 0.])
    uz = uz / max(np.linalg.norm(uz), 1e-9)
    line = {f_a - j: p + (j / APPROACH_FRAMES) * (APPROACH_M * uz + np.array([0., 0., APPROACH_RISE_M]))
            for j in range(1, APPROACH_FRAMES + 1) if f_a - j > 0}
    add = sorted(set(add) | set(line))
    frs = sorted(set(fr_old) | set(add))
    wr = {'frames': frs}
    for s in ('left', 'right'):
        pa, ra = np.full((len(frs), 3), np.nan), np.full((len(frs), 3, 3), np.nan)
        po, ro = old.get(s), old.get(f'{s}_rot')
        for i, f in enumerate(fr_old):
            k = frs.index(f)
            if po is not None:
                pa[k] = np.asarray(po)[i]
            if ro is not None:
                ra[k] = np.asarray(ro)[i]
        if s == side:
            for f in add:
                pa[frs.index(f)], ra[frs.index(f)] = line.get(f, p), Rm
        wr[s], wr[f'{s}_rot'] = pa, ra
    win['wrists'] = wr
    bw.update(keyframes=win.get('keyframes'))
    bw['conditions'] = dict(bw.get('conditions') or {}, receive=dict(spec=str(sp), frames=[f_a, f_l], keyframe_arm=kinfo,
                                                                     prompts=len(add)))
    print(f'[receive] the {side} hand held f{f_a}-{f_l}, {len(add)} prompts; key poses {json.dumps(kinfo["closed"])}', flush=True)
    return bw


def fingers(e, hands, hblend, n_close=16):
    """The receiving hand's fingers: its own schedule toward the cup before the arrival, the cup over the hold, back after it."""
    R_ = e.receive
    key = f"{R_['side']}_hand_pose"
    F = len(hands[key])
    h0 = np.array(hands[key], np.float32, copy=True)
    a0, a1 = max(R_['f_a'] - n_close, 0), R_['f_a']
    b0, b1 = R_['f_l'], min(R_['f_l'] + n_close, F - 1)

    def ss(x):
        x = float(np.clip(x, 0., 1.))
        return x * x * (3. - 2. * x)
    for t in range(a0, b1 + 1):
        if t < a1:
            hands[key][t] = hblend(h0[t], R_['hp'], ss((t - a0) / max(a1 - a0, 1)))
        elif t <= b0:
            hands[key][t] = R_['hp']
        else:
            hands[key][t] = hblend(R_['hp'], h0[t], ss((t - b0) / max(b1 - b0, 1)))
    return dict(close_frames=[a0, a1], open_frames=[b0, b1])


def _scene_kwargs(e, a, go, bp, tl, lh, rh, ik_fn):
    """The scene terms of the bimanual plan's second-arm IK for this window."""
    ec = copy.copy(e)
    ec.bimanual = dict(bw=e.receive['bw'])
    return bottle_episode._ik_scene_kwargs(ec, a, go, bp, tl, lh, rh, ik_fn)


def second_arm_ik(e, a, go, bp, tl, lh, rh, prior, seq, ik_fn):
    """The receiving arm onto its palm target over the hold, by the pressing arm's smooth IK on a copy of the episode switched
    to that side, with the self-collision and scene terms (the pressing arm is not a variable). -> body_pose, info."""
    import torch
    R_ = e.receive
    cs = R_['side']
    ec = copy.copy(e)
    ec.side, ec.slots, ec.wrist_joint = cs, episode_motion.ARM_SLOTS[cs], episode_motion.WRIST_JOINT[cs]
    ec.rid = np.asarray(body_model.mano_smplx_vertex_ids(cs))
    f0, f1 = int(R_['f_a']), int(R_['f_l'])
    tg = np.repeat(np.asarray(R_['Xs'], np.float32)[None], f1 - f0 + 1, 0)
    W = e.model.lbs_weights.detach()
    rid_t = torch.as_tensor(ec.rid, device=e.dev).long()
    palm = torch.nonzero(W[rid_t][:, episode_motion.WRIST_JOINT[cs]] > 0.9).flatten()
    ikw_sc = _scene_kwargs(e, a, go, bp, tl, lh, rh, ik_fn)
    bp_new, info = ik_fn(ec, go, bp, tl, lh, rh, tg, palm, f0, f1, prior=prior, go_z=seq['global_orient'], h=seq['pelvis'][:, 2],
                         steps=IK_STEPS, w_prior=IK_W_PRIOR, w_vel=IK_W_VEL, w_keep=IK_W_KEEP, w_hand=IK_W_HAND, w_jerk=IK_W_JERK,
                         keep_palm=True, grasp_arrive=IK_GRASP_ARRIVE, free_arm=False, w_self=IK_W_SELF, **ikw_sc)
    return bp_new, info
