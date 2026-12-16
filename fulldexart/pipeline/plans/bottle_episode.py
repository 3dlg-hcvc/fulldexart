"""Body motion of the bimanual bottle opening: one hand picks the bottle up and holds it, the other unscrews the cap in several
twists (or pulls the cork), keeps the closure in its hand and drops its arm to its rest.

Body motion generation runs the pick episode with the bottle spec (bottle_spec.py). After the window of the default plan is built,
extend_window keeps its walk, its reach and the key pose of the grasp on the support, and replaces the rest by the timeline of
bottle_plan: the carry to the hold pose, the closing hand's reach, the twists and re-grasps (or the pull) and the closure taken
aside. The hold is chosen for the holding wrist's comfort, the closure grip's angle about the axis for the closing wrist's; the
key poses at the closure grasp and at the end are solved by a two-arm IK on the person's standing trunk. The closure is taken
aside by the closing arm's own drop to its rest, accepted only when the hand and the closure stay clear of the room, the bottle
and the body by a margin; otherwise body motion generation stops ('cap_aside_infeasible') and the closure grip is not used.

The other functions are called by body motion generation: the closing hand's fingers, the closing arm's IK onto its hand path
(the holding hand keeps the motion prior's own movement around the planned hold and the bottle rides it), the gaze targets and the
look's inputs, and the bottle's motion files.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R, Slerp

from fulldexart.body_motion import carried_part as LC, solver_case as FS, episode_motion as PM, stance_atlas as SFG, episode_stance as SPE, wrist_comfort as WC
from fulldexart.body_motion.part_motion import RX
from fulldexart.priors.models.decoder import wrist_axes
from fulldexart.priors.models.scene import Scene
from fulldexart.scene import (episode_frame as FL, episode_object as EO, hand_comfort_gate as HC, native_smplx_hand as NH,
                              scene_environment_collision as SEC)
from fulldexart.scene.body_model import mano_smplx_vertex_ids

from . import bottle_plan as BP, cap_drop_clearance as CDC, cap_rest_search as CRS, use_pose as UP

IK_COMFORT = dict(steps=500, w_dev=0.5, lr=1.5e-2, w_wrist=0.05, w_rom=1.)   # two-arm IK with the wrist comfort and range terms
# the smooth arm IK of body motion generation (its settings for the final motion)
ARM_IK = dict(steps=500, w_prior=0.5, w_vel=1500., w_keep=1., w_hand=25., w_jerk=10000.)
GRASP_ARRIVE = 8              # frames over which the palm eases onto the grasp
SCENE_TERM = dict(w_scene=1000., scene_mode='mean')     # the arm IK's scene term (object columns + room field)
HOLD_APPROACH_M = 0.08        # the holding hand comes in along the outward radial at the grip over this distance
CAP_APPROACH_M = 0.06         # the closing hand comes in along the closure grasp's escape direction over this distance
RIDE_TRANS_M = 0.020          # the holding hand's own movement around the planned hold: soft limits
RIDE_ROT_DEG = 8.
LIFT_UPS = (0.015, 0.03, 0.05)    # the closure's lift past its seat before the arm drops (first that is clear)

_DROP = {}                    # the closing arm's drop (closing_arm_drop) for plan_cap_aside: the family's inputs, the body surface
_TESTED = {}                  # what plan_cap_aside tested (written into the run's spec)


def hold_pose(spec, pelvis_world, heading_world, spin, tilt_close_deg, tilt_body_deg, anchor):
    """The bottle's pose held in front of the body: its rest orientation turned with the stance heading (the front toward the
    person), turned about its own axis by spin, its top inclined tilt_close_deg toward the closing hand and tilt_body_deg toward
    the body; the grip's hand centre (anchor palm_b, bottle frame) forward_m in front of the pelvis, lateral_m toward the holding
    hand, at height anchor palm_z (world, z up). heading_world: the facing direction's yaw (rad, from +x toward +y)."""
    Tr = np.asarray(spec['body_rest_world'], np.float64)
    f = np.array([np.cos(heading_world), np.sin(heading_world), 0.])
    left = np.array([-f[1], f[0], 0.])                                        # the person's left
    side = left if spec['hold_side'] == 'left' else -left
    h = spec['hold']
    p = np.array([pelvis_world[0], pelvis_world[1], 0.]) + h['forward_m'] * f + h['lateral_m'] * side
    T = Tr.copy()
    yaw = np.arctan2(-f[1], -f[0]) - np.arctan2(Tr[1, 2], Tr[0, 2])
    yaw = yaw + float(spin)
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    T[:3, :3] = Rz @ Tr[:3, :3]
    # about the facing axis a positive angle takes the top toward the person's right; about the person's left axis a positive
    # angle takes it forward, so toward the body is negative
    sgn = 1. if spec['close_side'] == 'right' else -1.
    Rt = (R.from_rotvec(left * np.radians(-float(tilt_body_deg))) * R.from_rotvec(f * np.radians(sgn * float(tilt_close_deg)))).as_matrix()
    T[:3, :3] = Rt @ T[:3, :3]
    T[:3, 3] = np.array([p[0], p[1], float(anchor['palm_z'])]) - T[:3, :3] @ np.asarray(anchor['palm_b'], np.float64)
    return T


def _round_about_axis(e, spec, T_rest, tol=0.9):
    """Is the closure part round about its joint's axis (the smallest of its largest radii per 30 deg sector over the largest
    >= tol)? Then the grip's angle about the axis is free."""
    cv = np.concatenate([np.asarray(v, np.float64) for p_, (v, f_) in EO.load_object(e.E / 'stage3')['part_world'].items() if int(p_) == int(spec['close_pid'])])
    Ti = np.linalg.inv(T_rest); b = cv @ Ti[:3, :3].T + Ti[:3, 3] - np.asarray(spec['axis_point_body'], np.float64)
    ax = np.asarray(spec['axis_body'], np.float64); ax = ax / np.linalg.norm(ax)
    d = b - np.outer(b @ ax, ax)
    e1 = np.linalg.svd(d - d.mean(0))[2][0]; e2 = np.cross(ax, e1)
    th = np.arctan2(d @ e2, d @ e1); r = np.linalg.norm(d, axis=1)
    k = ((th + np.pi) / (np.pi / 6.)).astype(int) % 12
    rm = np.array([r[k == i].max() if (k == i).any() else 0. for i in range(12)])
    return bool(rm.max() > 0. and rm.min() / rm.max() >= tol)


def _wrist_score(e, body_pose, side):
    """How far a pose's wrist is from comfortable: degrees outside the wrist comfort band (per axis and in total) plus a mild pull
    to the band's middle (a quarter point per axis at its edge). -> (score, [twist, deviation, flexion])."""
    if not hasattr(e, '_w_axes'):
        e._w_axes = wrist_axes(e.nfk, torch.device('cpu'))
    rv = torch.tensor(np.asarray(body_pose, np.float32).reshape(-1, 21, 3)[:, 19 if side == 'left' else 20])
    tw, dv, fx, _ = WC.components(rv, side, e._w_axes)
    comp = np.degrees(np.array([float(tw[0]), float(dv[0]), float(fx[0])]))
    band = WC.COMFORT[side]
    mid = np.array([(lo + hi) / 2. for lo, hi in band]); half = np.array([(hi - lo) / 2. for lo, hi in band])
    exc = float(np.degrees(float(WC.comfort_excess(rv, side, e._w_axes)[0])))
    return exc + 0.25 * float((((comp - mid) / half) ** 2).sum()), comp


def _palm_target(V, G):
    return np.asarray(V, np.float64) @ G[:3, :3].T + G[:3, 3]


def choose_hold(e, spec, pel_w, yaw, base, hands_k, Vk1, W4, anchor, prior, w_prior, turn_max_deg, n_spin=12):
    """The held bottle's turn about its own axis, chosen for the holding arm: for each of n_spin turns the holding arm of the
    standing stance is solved onto the grip carried there (two-arm IK with the wrist comfort and range terms, one batch) and scored
    by the wrist's distance from its comfort band, the palm error beyond 5 mm, and a tenth of a point per degree of the bottle's
    turn between the support and the hold beyond turn_max_deg. -> (T_hold world, info)."""
    h = spec['hold']
    T_rest = np.asarray(spec['body_rest_world'], np.float64)
    Ginv = np.linalg.inv(T_rest); Wi = np.linalg.inv(W4)
    hs = spec['hold_side']
    spins = [2. * np.pi * k / n_spin for k in range(int(n_spin))]
    Ts = [hold_pose(spec, pel_w, yaw, sp, h['tilt_close_deg'], h['tilt_body_deg'], anchor) for sp in spins]
    tgs = np.stack([_palm_target(Vk1, W4 @ (T_c @ Ginv) @ Wi) for T_c in Ts])
    Ks, errs = two_arm_ik(e, base, {hs: tgs}, hands_k, **IK_COMFORT, prior=prior, w_prior=w_prior)
    rows = []
    for k, sp in enumerate(spins):
        sc, comp = _wrist_score(e, Ks[k]['body_pose'], hs)
        sc += max(0., float(errs[hs][k]) - 5.)
        turn = float(np.degrees(R.from_matrix(Ts[k][:3, :3] @ T_rest[:3, :3].T).magnitude()))
        sc += 0.1 * max(0., turn - float(turn_max_deg))
        rows.append(dict(spin_deg=round(float(np.degrees(sp)), 1), turn_deg=round(turn, 1), score=round(sc, 2), wrist=[round(float(x), 1) for x in comp],
                         ik_mm=errs[hs][k], **({'arm_nll': errs['arm_nll'][hs][k], 'girdle_nll': errs['girdle_nll'][hs][k]} if 'arm_nll' in errs else {})))
    kb = int(np.argmin([r['score'] for r in rows]))
    return Ts[kb], dict(chosen_spin_deg=rows[kb]['spin_deg'], turn_deg=rows[kb]['turn_deg'], wrist=rows[kb]['wrist'], ik_mm=rows[kb]['ik_mm'], candidates=rows)


def choose_cap_phase(e, spec, T_hold, base, hands_k, Vk1, Vk2, W4, n_strokes, prior, w_prior, hand_share, n_phase=12):
    """The angle of the closing hand's grip about the closure's axis (the closure is round, so every angle is the same grip),
    chosen for the closing arm: every twist runs half its swing either side of it, so each of n_phase angles is solved (both arms
    on the stance, the holding hand on T_hold; one batch) at the twist's middle and both ends and scored like choose_hold.
    hand_share: the closing hand's share of each twist. -> (phase rad, info)."""
    T_rest = np.asarray(spec['body_rest_world'], np.float64)
    Ginv = np.linalg.inv(T_rest); Wi = np.linalg.inv(W4)
    hs, cs = spec['hold_side'], spec['close_side']
    tg_h = _palm_target(Vk1, W4 @ (T_hold @ Ginv) @ Wi)
    half = float(hand_share) * (float(spec['angle']) / max(int(n_strokes), 1)) / 2. if spec['kind'] == 'screw' else 0.
    phases = [2. * np.pi * k / n_phase for k in range(int(n_phase))]
    offs = ((0., 1.), (-half, .5), (half, .5))
    tg_c = np.stack([_palm_target(Vk2, W4 @ (T_hold @ BP.turn_about_line(np.eye(4), spec['axis_body'], spec['axis_point_body'], ph + o)
                                                 @ Ginv) @ Wi) for ph in phases for o, _ in offs])
    Ks, errs = two_arm_ik(e, base, {hs: np.repeat(tg_h[None], len(tg_c), 0), cs: tg_c}, hands_k, **IK_COMFORT, prior=prior, w_prior=w_prior)
    rows = []
    for k, ph in enumerate(phases):
        sc_, comps, ik_, nll_ = 0., [], [], []
        for j, (o, wgt) in enumerate(offs):
            i = 3 * k + j
            s_, comp = _wrist_score(e, Ks[i]['body_pose'], cs)
            sc_ += wgt * (s_ + max(0., float(errs[cs][i]) - 5.))
            comps.append([round(float(x), 1) for x in comp]); ik_.append(errs[cs][i])
            if 'arm_nll' in errs:
                nll_.append([errs['arm_nll'][hs][i], errs['arm_nll'][cs][i]])
        rows.append(dict(phase_deg=round(float(np.degrees(ph)), 1), score=round(sc_, 2), wrist_mid_start_end=comps, ik_mm=ik_,
                         **({'arm_nll_hold_close': nll_} if nll_ else {})))
    kb = int(np.argmin([r['score'] for r in rows]))
    return phases[kb], dict(chosen_phase_deg=rows[kb]['phase_deg'], wrist_mid_start_end=rows[kb]['wrist_mid_start_end'],
                            ik_mm=rows[kb]['ik_mm'], candidates=rows)


def _G_solver(W4, Gw):
    """A world (z up) rigid motion in the solver frame (y up)."""
    return W4 @ Gw @ np.linalg.inv(W4)


def two_arm_ik(e, base, targets, hands, steps=300, w_dev=20., lr=4e-3, w_wrist=0., w_rom=0., prior=None, w_prior=0., extra_loss=None, extra_slots=()):
    """Both arms of a standing pose onto their palms' targets. base: a body state (global_orient, body_pose, transl); targets:
    {side: (k, 3) palm vertex targets in the solver frame (the side's hand vertices in the hand model's order)}, or a batch
    {side: (N, k, 3)} of N independent solves; hands: the two hand poses. Only the collars, shoulders, elbows and wrists move
    (plus extra_slots), the trunk, pelvis and legs stay the stance's. w_wrist / w_rom: squared degrees of the wrists beyond the
    comfort band / range of motion; prior / w_prior: the static pose prior's NLL (then the errors also carry 'arm_nll' and
    'girdle_nll' {side: nats}); extra_loss: a term on the vertices per batch item.
    -> state (with smplx_vertices / smplx_joints) and {side: palm error mm}, or the lists of both for a batch."""
    dev = e.dev
    T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)  # noqa: E731
    sides = [s for s in ('left', 'right') if s in targets]
    batched = np.asarray(targets[sides[0]]).ndim == 3
    N = len(targets[sides[0]]) if batched else 1
    bp0 = T(np.asarray(base['body_pose']).reshape(1, 21, 3)).expand(N, 21, 3)
    go, tl = T(np.asarray(base['global_orient']).reshape(1, 3)).expand(N, 3), T(np.asarray(base['transl']).reshape(1, 3)).expand(N, 3)
    prep = dict(model=e.model, betas=e.betas, left_hand_pose=T(hands['left_hand_pose']).reshape(1, 45).expand(N, 45),
                right_hand_pose=T(hands['right_hand_pose']).reshape(1, 45).expand(N, 45))
    slots = sorted(sum([PM.ARM_SLOTS[s] for s in sides], []) + list(extra_slots))
    slot_t = torch.tensor(slots, device=dev)
    W = e.model.lbs_weights.detach()
    ids, tg = {}, {}
    for s in sides:
        rid = torch.as_tensor(np.asarray(mano_smplx_vertex_ids(s)), device=dev).long()
        palm = torch.nonzero(W[rid][:, PM.WRIST_JOINT[s]] > 0.9).flatten()
        ids[s] = rid[palm]
        t_ = T(np.asarray(targets[s])).reshape(N, -1, 3)
        tg[s] = t_[:, palm] if t_.shape[1] == len(rid) else t_
    wc = None
    if w_wrist > 0 or w_rom > 0:
        if not hasattr(e, '_w_axes'):
            e._w_axes = wrist_axes(e.nfk, torch.device('cpu'))
        wc = WC
    use_p = prior is not None
    if use_p:
        prior.to(dev)
        _, Jb0 = e.fk([dict(base, body_pose=np.asarray(base['body_pose']).reshape(63))])
        ps0 = e.prior_state(dict(base, smplx_joints=np.asarray(Jb0[0])), e.d_closed)   # the trunk is the stance's: one root for all
        goz = T(np.asarray(ps0['global_orient'])).reshape(1, 3).expand(N, 3)
        hh = T([float(np.asarray(ps0['pelvis']).reshape(3)[2])]).reshape(1, 1).expand(N, 1)
        ctx_ = T(np.asarray(e.ctx)).reshape(1, -1).expand(N, -1)
    delta = torch.zeros(N, len(slots), 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(int(steps)):
        pose = bp0.index_add(1, slot_t, delta)
        o = e.body_geometry(pose.reshape(N, 63), go, tl, prep, return_verts=True)
        loss = sum(((o.vertices[:, ids[s]] - tg[s]) * 100).pow(2).sum(-1).mean(-1) for s in sides) + w_dev * delta.pow(2).sum((1, 2))
        if use_p and w_prior > 0:
            loss = loss + w_prior * prior.energy(goz, pose.reshape(N, 63), hh, ctx_)
        if extra_loss is not None:
            loss = loss + extra_loss(o.vertices)
        if wc is not None:
            for s in sides:
                rv = pose[:, 19 if s == 'left' else 20]
                if w_wrist > 0:
                    loss = loss + w_wrist * torch.rad2deg(wc.comfort_excess(rv, s, e._w_axes)).pow(2)
                if w_rom > 0:
                    loss = loss + w_rom * torch.rad2deg(wc.rom_excess(rv, s, e._w_axes)).pow(2)
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        pose = bp0.index_add(1, slot_t, delta)
        o = e.body_geometry(pose.reshape(N, 63), go, tl, prep, return_verts=True)
        errs = {s: [round(float(x) * 1000, 1) for x in (o.vertices[:, ids[s]] - tg[s]).norm(dim=-1).mean(-1)] for s in sides}
        if use_p:
            bs_ = prior.block_scores(goz, pose.reshape(N, 63), hh, ctx_)
            nm_ = list(prior.block_names)
            errs['arm_nll'] = {s_: [round(float(x), 2) for x in bs_[:, [nm_.index(f'{b_}_{s_[0]}') for b_ in ('girdle', 'elbow', 'wrist')]].sum(-1)]
                               for s_ in ('left', 'right')}
            errs['girdle_nll'] = {s_: [round(float(x), 2) for x in bs_[:, nm_.index(f'girdle_{s_[0]}')]] for s_ in ('left', 'right')}
    poses = pose.reshape(N, 21, 3).cpu().numpy().astype(np.float32)
    outs = []
    for i in range(N):
        out = {k: np.array(v, copy=True) for k, v in base.items()}
        out['body_pose'] = poses[i]
        out['left_hand_pose'] = np.asarray(hands['left_hand_pose'], np.float32); out['right_hand_pose'] = np.asarray(hands['right_hand_pose'], np.float32)
        outs.append(out)
    V, J = e.fk([dict(o_, body_pose=o_['body_pose'].reshape(63)) for o_ in outs])
    for i, o_ in enumerate(outs):
        o_['smplx_vertices'], o_['smplx_joints'] = V[i], J[i]
    if batched:
        return outs, errs
    one = {s: errs[s][0] for s in sides}
    for k_ in ('arm_nll', 'girdle_nll'):
        if k_ in errs:
            one[k_] = {s_: v_[0] for s_, v_ in errs[k_].items()}
    return outs[0], one


def extend_window(e, a, bw, prior, dev):
    """The bimanual window of the pick episode (e.side = the holding hand; a.bimanual_spec = the bottle spec). Keeps the walk, the
    reach and the key pose at f_c (the bottle grasped on its support) and replaces the rest by bottle_plan's timeline; sets on e
    the bottle's motion over the manipulation [f_c, F - 1] (M, n_art, ik_targets) and e.bimanual (the plan, the closure episode,
    the closing hand's targets) for the later passes. -> bw (changed in place too).

    The hold pose is a use pose on the person's standing trunk: the closure's top at the drawn share of the person's stature, the
    bottle's turn about its axis chosen for the holding wrist, the closure grip's angle for the closing wrist (screw caps and round
    corks). Both wrists are prompted sparsely (the motion prior moves the hands between the prompts, every frame at the anchors);
    the holding hand comes in from above the support along the outward radial at the grip, the closing hand along its grasp's
    escape direction riding the moving cap. The key poses at the closure grasp and at the end are two-arm IK solutions with the
    wrist comfort terms and the pose prior; the pick's key pose is moved to the least lean that reaches the bottle."""
    spec = json.loads(Path(a.bimanual_spec).read_text(encoding='utf-8'))
    mo = dict(spec['motion'])
    win = bw['win']
    f_s, f_c = int(bw['f_s']), int(bw['f_c'])
    hold_side, close_side = spec['hold_side'], spec['close_side']
    if e.side != hold_side:
        raise ValueError(f'the episode\'s active side {e.side} is not the holding side {hold_side} (run the pick episode)')
    W4 = np.asarray(FL.world_to_solver(e.E), np.float64)
    Wi = np.linalg.inv(W4)
    K1 = e.K[0]
    T_rest = np.asarray(spec['body_rest_world'], np.float64)
    fwd_w = Wi[:3, :3] @ R.from_rotvec(np.asarray(K1['global_orient'], np.float64).reshape(3)).apply([0., 0., 1.])
    yaw = float(np.arctan2(fwd_w[1], fwd_w[0]))
    # the closure's way aside without a planned drop: up off the neck, then toward the closing hand's side (world)
    f_w = np.array([np.cos(yaw), np.sin(yaw), 0.]); left_w = np.array([-f_w[1], f_w[0], 0.])
    away_world = dict(up=[0., 0., 0.05], lat=(0.10 * (left_w if close_side == 'left' else -left_w)).tolist())
    # the closure episode: its closed key pose is the closure grasp (the closing hand, the bottle at rest)
    e2 = PM.Episode(Path(spec['close_stance_dir']), dev, prior)
    if e2.side != close_side:
        raise ValueError(f'the closure episode\'s side {e2.side} is not {close_side}')
    # both hands from their grasp paths (the hand of the grasp optimization carried by the path; index 0 = the bottle at rest)
    close_path = spec['close_hand_path']
    SPE.apply(e2, Path(close_path), None, None, no_step=True)
    P1_, R1_ = e.wrist_targets()
    p1, R1 = np.asarray(P1_[0], np.float64), np.asarray(R1_[0], np.float64)
    Vk1 = np.asarray(e.ik_targets[0], np.float64)                     # the holding hand on the bottle at rest (solver frame)
    P2_, R2_ = e2.wrist_targets()
    p2, R2 = np.asarray(P2_[0], np.float64), np.asarray(R2_[0], np.float64)
    Vk2 = np.asarray(e2.ik_targets[0], np.float64)                    # the closing hand on the closure at rest (solver frame)
    base = getattr(e, 'stand_open', None) or e.arrival
    # the hold is a use pose: nothing supports the bottle any more, the body stands as it stands
    base, use_info = UP.standing_trunk(e, base)
    print(f'[bimanual] use pose: {json.dumps(use_info)}', flush=True)
    pel_w = (Wi @ np.r_[np.asarray(base['smplx_joints'][0], np.float64), 1.])[:3]
    fwd_b = Wi[:3, :3] @ R.from_rotvec(np.asarray(base['global_orient'], np.float64).reshape(3)).apply([0., 0., 1.])
    yaw = float(np.arctan2(fwd_b[1], fwd_b[0]))
    hands_k = {f'{hold_side}_hand_pose': e.K[0][f'{hold_side}_hand_pose'], f'{close_side}_hand_pose': e2.K[0][f'{close_side}_hand_pose']}
    seed_p = int(spec['seed'])
    n_strokes = int(spec['n_strokes'])
    if spec['kind'] == 'screw':
        # as many twists as keep every one within stroke_max_deg
        while float(np.degrees(np.max(BP.stroke_sizes(float(spec['angle']), n_strokes, first=float(mo['stroke_first']), vary=float(mo['stroke_vary']), seed=seed_p)))) > float(mo['stroke_max_deg']):
            n_strokes += 1
    # the work point at the person's height: the closure's top at work_frac of the stature, centred over its own travel (a cork comes
    # up by the holding hand's share of the pull less, a cap by its thread)
    h_ = spec['hold']
    z0_, z1_ = UP.stature_z(e, base, Wi)
    travel_ = float(_thread_rise(spec, mo) or 0.) if spec['kind'] == 'screw' else float(spec['lift']) * (1. - float(mo['counter_share']))
    z_work = z0_ + float(h_['work_frac']) * (z1_ - z0_) - 0.5 * travel_
    cv_ = np.concatenate([np.asarray(v, np.float64) for p_, (v, f_) in EO.load_object(e.E / 'stage3')['part_world'].items() if int(p_) == int(spec['close_pid'])])
    ax_r = T_rest[:3, :3] @ (np.asarray(spec['axis_body'], np.float64) / np.linalg.norm(spec['axis_body']))
    top_w = cv_[int(np.argmax(cv_ @ ax_r))]                        # the closure's top at rest (world)
    hc_w = (Wi @ np.r_[Vk1.mean(0), 1.])[:3]
    palm_b = (np.linalg.inv(T_rest) @ np.r_[hc_w, 1.])[:3]
    top_b = (np.linalg.inv(T_rest) @ np.r_[top_w, 1.])[:3]
    T0_ = hold_pose(spec, pel_w, yaw, 0., h_['tilt_close_deg'], h_['tilt_body_deg'], dict(palm_b=palm_b, palm_z=0.))
    anchor = dict(palm_b=palm_b, palm_z=z_work - float((T0_ @ np.r_[top_b, 1.])[2]))
    print(f'[bimanual] hold height: work point {z_work:.3f} m ({float(h_["work_frac"]):.3f} of stature {z1_ - z0_:.3f}), hand at {anchor["palm_z"]:.3f} m', flush=True)
    w_pr = float(mo['ik_prior'])
    c_share = float(mo['counter_share']) if spec['kind'] == 'screw' else 0.
    p_share = float(mo['counter_share']) if spec['kind'] != 'screw' else 0.
    Ginv_ = np.linalg.inv(T_rest)
    T_hold, hold_info = choose_hold(e, spec, pel_w, yaw, base, hands_k, Vk1, W4, anchor, prior, w_pr, mo['hold_turn_max_deg'])
    print(f'[bimanual] hold: spin {hold_info["chosen_spin_deg"]} deg, turn {hold_info.get("turn_deg")} deg, wrist (twist, dev, flex) {hold_info["wrist"]}, '
          f'IK {hold_info["ik_mm"]} mm', flush=True)
    grip_phase = cap_info = None
    if spec['kind'] == 'screw' or _round_about_axis(e, spec, T_rest):
        grip_phase, cap_info = choose_cap_phase(e, spec, T_hold, base, hands_k, Vk1, Vk2, W4, n_strokes, prior, w_pr, 1. - c_share)
        print(f'[bimanual] closure grip phase {cap_info["chosen_phase_deg"]} deg, wrist mid / start / end {cap_info["wrist_mid_start_end"]}', flush=True)
    plan_kw = dict(bottle_rest=T_rest, hold_T=T_hold, axis=spec['axis_body'], axis_point=spec['axis_point_body'], kind=spec['kind'],
                   angle=float(spec['angle']), lift=float(spec['lift']), hold_side=hold_side, close_side=close_side, walk_end=f_s,
                   reach=f_c - f_s, n_strokes=n_strokes, twist=int(mo['twist']), twist_first=mo['twist_first'], regrasp=int(mo['regrasp']),
                   grip_settle=int(mo['grip_settle']), cap_lag=mo['cap_lag'], carry_peak_mps=mo['carry_peak_mps'],
                   carry_peak_dps=mo['carry_peak_dps'], away_world=away_world, vary=float(mo['vary']), seed=seed_p, grip_phase=grip_phase)
    if p_share > 0.:
        plan_kw['counter_share'] = p_share
    if spec['kind'] == 'screw':
        plan_kw['thread_pitch'] = mo['thread_pitch_m']
        plan_kw['counter_share'] = c_share
        plan_kw['stroke_amps'] = BP.stroke_sizes(float(spec['angle']), n_strokes, first=float(mo['stroke_first']),
                                                 vary=float(mo['stroke_vary']), seed=seed_p)
        plan_kw['counter_pivot'] = (Ginv_ @ np.r_[(Wi @ np.r_[Vk1.mean(0), 1.])[:3], 1.])[:3]      # the holding hand's centre
    P = BP.plan(**plan_kw)
    # the closure taken aside by the closing arm's own drop to its rest
    try:
        drop_ = (lambda G0_: closing_arm_drop(e, base, hands_k, close_side, Vk2, W4, G0_, prior=prior, w_prior=w_pr))  # noqa: E731
        away_rel_, ca_info = plan_cap_aside(e, spec, P, close_path, e2.E, mo, T_rest, close_side, _thread_rise(spec, mo), drop_)
    except Exception as exc:  # noqa: BLE001
        away_rel_, ca_info = None, dict(error=f'{type(exc).__name__}: {str(exc)[:200]}')
    print(f'[bimanual] closure aside: {json.dumps(ca_info)[:600]}', flush=True)
    if away_rel_ is None:
        # a closure grip qualifies only when its closing arm has a collision-free drop to its rest: body motion generation stops
        # here, and the plan takes the next closure grip (or stops when the drop could not be planned)
        from fulldexart.body_motion.motion_generation import BodyMotionStop
        raise BodyMotionStop('cap_aside_error' if ca_info.get('error') else 'cap_aside_infeasible',
                             dict(result=ca_info.get('result'), rule=ca_info.get('rule'), error=ca_info.get('error')))
    plan_kw['away_rel'] = away_rel_
    plan_kw['hold'] = int(mo['cap_aside_hold'])
    plan_kw['counter_hold'] = int(ca_info.get('axial_frames', 0) or 0)      # the bottle is still until the cap has cleared the neck
    P = BP.plan(**plan_kw)
    spec = dict(spec, cap_aside=ca_info, cap_aside_tested=dict(_TESTED))
    F = int(P['F']); seg = P['segments']
    Th = lambda s, t: BP.rt(P['wrist_R'][s][t], P['wrist_p'][s][t])  # noqa: E731
    Ginv = np.linalg.inv(T_rest)
    G_hold = np.array([_G_solver(W4, Th(hold_side, t) @ Ginv) if t >= f_c else np.eye(4) for t in range(F)])
    G_close = np.array([_G_solver(W4, Th(close_side, t) @ Ginv) if np.isfinite(P['wrist_p'][close_side][t]).all() else np.full((4, 4), np.nan)
                        for t in range(F)])
    carry_ = lambda G, p, d: e.carry(G, p, d, d)  # noqa: E731
    rot_ = lambda G, R0: (RX * R.from_matrix(G[:3, :3]) * RX.inv()).as_matrix() @ R0  # noqa: E731
    # wrists: the window's own prompts up to f_c, then the holding wrist on the carried bottle; the closing wrist over the last
    # n_ap frames of its reach along the closure grasp's escape direction, then on the closure
    old = win.get('wrists') or {'frames': []}
    fr_old = [int(f) for f in old['frames']]
    keep_old = [i for i, f in enumerate(fr_old) if f <= f_c]
    rows = {}
    for i in keep_old:
        rows[fr_old[i]] = {hold_side: (np.asarray(old[hold_side])[i], np.asarray(old[f'{hold_side}_rot'])[i])}
    f_cap = int(seg['reach_cap'][1])
    f_lift1 = int(seg['lift'][1])
    he = int(mo['hold_every'])
    anchors_h = {int(seg['lift_carry'][1]), f_cap, F - 1}
    for t in range(f_c + 1, F):
        if he > 1 and t > f_lift1 and (t - f_lift1) % he and t not in anchors_h:
            continue                                                # free between the sparse prompts
        rows.setdefault(t, {})[hold_side] = (carry_(G_hold[t], p1, e.d_closed), rot_(G_hold[t], R1))
    n_ap = int(bw.get('n_ap') or 8)
    # the holding hand's last reach frames come in along the outward radial at the grip (horizontal, from the bottle's axis through
    # the palm) already turned to the grip, starting above the support: the wrist clear of the bottle's resting surface by
    # hold_approach_clear_m over the first part of the approach, coming down and in to the grip over the rest
    pc_w = (Wi @ np.r_[Vk1.mean(0), 1.])[:3]
    ax_w = T_rest[:3, :3] @ (np.asarray(spec['axis_body'], np.float64) / np.linalg.norm(spec['axis_body']))
    r_w = pc_w - T_rest[:3, 3]; r_w = r_w - (r_w @ ax_w) * ax_w; r_w = r_w / np.linalg.norm(r_w)
    r_s = W4[:3, :3] @ r_w; rz = np.array([r_s[0], -r_s[2], r_s[1]])
    n_h = int(mo['hold_approach_frames'])
    q_ = (W4 @ np.r_[T_rest[0, 3], T_rest[1, 3], float(spec['support_top_z']), 1.])[:3]
    z_top = float(np.asarray(e.to_z(q_[None]), np.float64).reshape(-1, 3)[0, 2])
    up_ = np.array([0., 0., max(0., z_top + float(mo['hold_approach_clear_m']) - float(p1[2]))])
    print(f'[bimanual] pick approach: support top {z_top:.3f} m, grip wrist {float(p1[2]):.3f} m, starts {up_[2]:.3f} m higher', flush=True)
    for j in range(1, n_h + 1):
        s_ = 1. - j / n_h                                           # 0 at the start of the approach, 1 at the grip
        off = HOLD_APPROACH_M * (1. - s_) * rz + up_ * (1. - BP.minjerk(s_ / 0.7))
        rows.setdefault(f_c - j, {})[hold_side] = (carry_(np.eye(4), p1 + off, e.d_closed), rot_(np.eye(4), R1))
    u = np.asarray(e2.escape[0], np.float64); uz = np.array([u[0], -u[2], u[1]])
    cap_iT = np.linalg.inv(np.asarray(P['cap_T'][f_cap], np.float64))
    for j in range(1, n_ap + 1):                                    # the approach line, riding the closure on each frame
        t = f_cap - j
        p_ap = p2 + CAP_APPROACH_M * (j / n_ap) * uz
        G_ap = (W4 @ (np.asarray(P['cap_T'][t], np.float64) @ cap_iT) @ Wi) @ G_close[f_cap]
        rows.setdefault(t, {})[close_side] = (carry_(G_ap, p_ap, e2.d_closed), rot_(G_ap, R2))
    ce = int(mo['close_every'])
    anchors_c = {f_cap, F - 1, int(seg['carry_away'][0]), int(seg['carry_away'][1])} | {int(x) for s_ in seg['strokes'] for x in s_}
    for t in range(f_cap, F):
        if ce > 1 and (t - f_cap) % ce and t not in anchors_c:
            continue
        if np.isfinite(G_close[t]).all():
            rows.setdefault(t, {})[close_side] = (carry_(G_close[t], p2, e2.d_closed), rot_(G_close[t], R2))
    frs = sorted(rows)
    wr = {'frames': frs}
    for s in (hold_side, close_side):
        pa = np.full((len(frs), 3), np.nan); ra = np.full((len(frs), 3, 3), np.nan)
        for k, t in enumerate(frs):
            if s in rows[t]:
                pa[k], ra[k] = rows[t][s]
        wr[s], wr[f'{s}_rot'] = pa, ra
    win['wrists'] = wr
    # key poses: the window's closed key pose at f_c, K2 at the closure grasp and B at the end, both on the stance with the two
    # arms solved onto the carried hands
    tg_at = lambda t: {hold_side: Vk1 @ G_hold[t][:3, :3].T + G_hold[t][:3, 3], close_side: Vk2 @ G_close[t][:3, :3].T + G_close[t][:3, 3]}  # noqa: E731
    K2, err2 = two_arm_ik(e, base, tg_at(f_cap), hands_k, **IK_COMFORT, prior=prior, w_prior=w_pr)
    KB, errB = two_arm_ik(e, base, tg_at(F - 1), hands_k, **IK_COMFORT, prior=prior, w_prior=w_pr)
    print(f'[bimanual] key poses: K2 f{f_cap} {json.dumps(err2)} | B f{F - 1} {json.dumps(errB)}', flush=True)
    kf_old = win.get('keyframes')
    kst = []
    if kf_old is not None and f_c in list(kf_old['frames']):
        i_ = list(kf_old['frames']).index(f_c)
        k1_state = dict(global_orient=np.asarray(kf_old['global_orient'])[i_], body_pose=np.asarray(kf_old['body_pose'])[i_],
                        pelvis=np.asarray(kf_old['pelvis'])[i_])
        # the pick's key pose on the least lean that reaches the bottle
        K1n, k1_info = UP.least_lean(e, e.K[0], lambda st_: two_arm_ik(e, st_, {hold_side: Vk1}, hands_k, **IK_COMFORT, prior=prior, w_prior=w_pr))
        print(f'[bimanual] pick key pose: {json.dumps(k1_info)}', flush=True)
        if k1_info['share'] > 0:
            k1_state = e.prior_state(K1n, e.d_closed)
        kst.append((f_c, k1_state))
    kst.append((f_cap, e.prior_state(K2, e.d_closed)))
    win['keyframes'] = dict(frames=[f for f, _ in kst], global_orient=np.stack([np.asarray(s['global_orient'], np.float64) for _, s in kst]),
                            body_pose=np.stack([np.asarray(s['body_pose'], np.float64).reshape(21, 3) for _, s in kst]),
                            pelvis=np.stack([np.asarray(s['pelvis'], np.float64) for _, s in kst]))
    win['B'] = e.prior_state(KB, getattr(e, 'd_stand_open', e.d_closed))
    for k_ in ('still', 'budget'):
        win.pop(k_, None)
    if win.get('weak'):
        win['weak'] = [c for c in win['weak'] if max(c.get('frames', [0])) <= f_c]
    for k_ in ('head', 'feet', 'pelvis'):
        c_ = win.get(k_)
        if c_ is not None and 'frames' in c_:
            keep = [i for i, f in enumerate(c_['frames']) if int(f) <= f_c]
            win[k_] = {kk: ([c_['frames'][i] for i in keep] if kk == 'frames' else
                            (np.asarray(vv)[keep] if hasattr(vv, '__len__') and not isinstance(vv, str) and len(vv) == len(c_['frames']) else vv))
                       for kk, vv in c_.items()}
    # the episode's manipulation: the carried bottle from f_c to the end (no release)
    n = F - f_c
    e.M = np.array([G_hold[f_c + t] for t in range(n)])
    e.n_art = n
    e.ik_targets = np.array([Vk1 @ G_hold[f_c + t][:3, :3].T + G_hold[f_c + t][:3, 3] for t in range(n)], np.float32)
    e.K[1] = dict(e.K[1], **{f'{hold_side}_hand_pose': e.K[0][f'{hold_side}_hand_pose']})    # the grip is kept
    # the generator's look runs to the last frame, on the closure part
    look = dict(mo, look_to_end=True, look_part=True)
    e.bimanual = dict(spec=spec, plan=P, e2=e2, G_close=G_close, Vk1=Vk1, Vk2=Vk2, f_cap=f_cap, T_hold=T_hold,
                      ik_err_mm=dict(K2=err2, B=errB), plan_kw=plan_kw, motion=look, W4=W4, f_c=f_c,
                      choice=dict(hold=hold_info, cap=cap_info), bw=bw)
    bw.update(F=F, f_o=F - 1, n=n, Fr=1, keyframes=win['keyframes'], wrists=wr)
    bw['conditions'] = dict(bw.get('conditions') or {}, bimanual=dict(spec=a.bimanual_spec, F=F, segments=seg, f_cap=f_cap,
                                                                        hold_T=T_hold.tolist(), two_arm_ik_mm=dict(K2=err2, B=errB),
                                                                        motion=mo, hold_choice=hold_info, cap_choice=cap_info, use_pose=use_info,
                                                                        stroke_amps_deg=[round(float(np.degrees(x)), 1) for x in P.get('stroke_amps', [])],
                                                                        prompt_frames={s: int(np.isfinite(wr[s][:, 0]).sum()) for s in (hold_side, close_side)}))
    return bw


def close_hand_fingers(e, hands, hblend, n_close=8):
    """The closing hand's fingers: their walk / pick schedule until n_close frames before the closure grasp, then closing toward the
    closure episode's grip; the grip over each twist or the pull and while the closure is carried aside; over a re-grasp the grip
    loosens (35 % toward the relaxed hand) and closes again."""
    B = e.bimanual; P = B['plan']; cs = B['spec']['close_side']
    key = f'{cs}_hand_pose'
    grip = np.asarray(B['e2'].K[0][key], np.float32)
    s0 = np.asarray(hands[key][0], np.float32)
    loose = hblend(grip, s0, .35)
    F, f_cap = int(P['F']), int(B['f_cap'])
    st = [list(map(int, x)) for x in P['segments']['strokes']]
    f_a = max(f_cap - n_close, 0)
    h_a = np.asarray(hands[key][f_a], np.float32).copy()
    for t in range(f_a, F):
        if t < f_cap:
            hands[key][t] = hblend(h_a, grip, float(BP.smoothstep((t - f_a) / max(n_close, 1))))
            continue
        hands[key][t] = grip
        for k in range(len(st) - 1):
            a1, b1 = st[k][1], st[k + 1][0]
            if a1 < t < b1:
                hands[key][t] = hblend(grip, loose, float(np.sin(np.pi * (t - a1) / max(b1 - a1, 1))))
    return dict(close_frames=[f_a, f_cap], strokes=st)


def second_arm_ik(e, a, go, bp, tl, lh, rh, prior, seq, ik_fn):
    """The closing arm onto its hand path (the closure grasp carried by the closure's motion and the twists), from the closure grasp
    to the end, by the active arm's smooth IK (ik_fn) on a copy of the episode switched to the other side; the palm only (the
    fingers open over the re-grasps). First the holding hand keeps the motion prior's own movement around the planned hold and the
    bottle rides it (_ride_hold); the closing hand's path is the one re-planned on the riding bottle. -> body_pose, info."""
    B = e.bimanual; cs = B['spec']['close_side']
    ikw_sc = _ik_scene_kwargs(e, a, go, bp, tl, lh, rh, ik_fn)
    bp, B['ride'] = _ride_hold(e, a, go, bp, tl, lh, rh, prior, seq, ik_fn, ikw_sc=ikw_sc)
    print(f"[bimanual] ride {B['ride']}", flush=True)
    P = B['plan']
    ec = copy.copy(e)
    ec.side, ec.slots, ec.wrist_joint = cs, PM.ARM_SLOTS[cs], PM.WRIST_JOINT[cs]
    ec.rid = np.asarray(mano_smplx_vertex_ids(cs))
    f0, f1 = int(B['f_cap']), int(P['F']) - 1
    G = B['G_close']
    tg = np.array([B['Vk2'] @ G[t][:3, :3].T + G[t][:3, 3] for t in range(f0, f1 + 1)], np.float32)
    W = e.model.lbs_weights.detach()
    rid_t = torch.as_tensor(ec.rid, device=e.dev).long()
    palm = torch.nonzero(W[rid_t][:, PM.WRIST_JOINT[cs]] > 0.9).flatten()
    # the holding arm stays as solved (it carries the bottle, whose motion is fixed to that hand); the closing palm eases onto the
    # closure grasp like the holding palm
    bp_new, info = ik_fn(ec, go, bp, tl, lh, rh, tg, palm, f0, f1, prior=prior, go_z=seq['global_orient'], h=seq['pelvis'][:, 2],
                         keep_palm=True, grasp_arrive=GRASP_ARRIVE, free_arm=False, **ARM_IK, **ikw_sc)
    return bp_new, info


def _look_carrier(B, F, ease=15):
    """(F, 4, 4) world motions the look's point rides: the closure part's motion until the closure is free; then the look stays with
    the bottle and slides to its mouth over `ease` frames while the hand takes the closure away."""
    P = B['plan']; capT = np.asarray(P['cap_T'], np.float64); C0i = np.linalg.inv(capT[0])
    M = np.array([capT[min(t, len(capT) - 1)] @ C0i for t in range(F)])
    bot = np.asarray(P['bottle_T'], np.float64); B0i = np.linalg.inv(bot[0])
    f_free = int(P['segments']['carry_away'][0]); Bfi = np.linalg.inv(bot[min(f_free, len(bot) - 1)]); Mf = M[f_free].copy()
    c_ax = bot[0][:3, :3] @ np.asarray(B['spec']['axis_point_body'], np.float64) + bot[0][:3, 3]   # the closure's axis point at rest
    for t in range(f_free + 1, F):
        bt = bot[min(t, len(bot) - 1)]
        M[t] = BP.interp_T_about((bt @ Bfi) @ Mf, bt @ B0i, float(BP.minjerk(min(1., (t - f_free) / max(ease, 1)))), c_ax)
    return M


def gaze_targets(e, tg0, F, f_c, ease=8):
    """The look's targets of the two-handed episode (prior frame, z up, floor 0): the window's fixed target tg0 (the bottle at rest)
    over the walk and the reach, then the closure (the closure part's box centre carried by _look_carrier), eased in over `ease`
    frames from the grasp and kept to the end. -> (targets (F, 3), the look's last frame)."""
    B = e.bimanual; cp = int(B['spec']['close_pid'])
    if not hasattr(e, '_case'):
        _, e._case, _ = FS._episode_case_bundle(e.E)
    parts = EO.load_object(e.E / 'stage3')['part_world']
    V = [np.asarray(v, np.float64) for pid, (v, f) in parts.items() if int(pid) == cp]
    tg0 = np.asarray(tg0, np.float64).reshape(3)
    out = np.repeat(tg0[None], F, 0)
    if not V:
        return out, F - 2
    c0 = 0.5 * (V[0].min(0) + V[0].max(0))                            # world, the closure at rest
    Ml = _look_carrier(B, F)
    for t in range(f_c, F):
        M = Ml[t]
        c_t = np.asarray(e.to_z(SFG._to_solver(e._case, (M[:3, :3] @ c0 + M[:3, 3])[None])), np.float64).reshape(3)
        w = float(BP.smoothstep(min(1., (t - f_c) / max(ease, 1))))
        out[t] = (1. - w) * tg0 + w * c_t
    return out, F - 1


def look_inputs(e, bw, F, f_s, f_c, part_T, seg_l, pl):
    """The look model's inputs for the two-handed episode: the part = the closure part (_look_carrier, solver frame), the hand = the
    closing hand from its grasp of the closure, the earlier look = gaze_targets' per-frame target.
    -> (part_T, old_target (F, 3) y up, side, segments, params)."""
    B = e.bimanual; spec = B['spec']; W4 = np.asarray(B['W4'], np.float64); Wi = np.linalg.inv(W4)
    T_ = np.array([W4 @ M_ @ Wi for M_ in _look_carrier(B, F)])
    tg_z, _ = gaze_targets(e, bw['gaze_target'], F, f_c)
    old = np.stack([np.asarray(e.to_y(x), np.float64).reshape(3) for x in tg_z])
    f_cap = int(B['f_cap'])
    seg2 = dict(seg_l, manipulation=[f_cap, F - 1], release=[F - 1, F])
    return T_, old, spec['close_side'], seg2, dict(pl, span='all', release='hold')


def _thread_rise(spec, mo):
    """How far a cap has risen on its thread when its turn ends (m); None for a cork."""
    return None if spec['kind'] != 'screw' else float(mo['thread_pitch_m']) * float(spec['angle']) / (2. * np.pi)


def closing_arm_drop(e, base, hands, close_side, Vk2, W4, G0_world, prior=None, w_prior=0., n=48):
    """The arm settling on its own: the closing arm solved onto the hand at G0_world, then its joints (collar, shoulder, elbow,
    wrist) slerped to their rest in `base` (the standing body), the hand rigid on the wrist; the hand drops on an arc as the elbow
    opens. Keeps the drop family's inputs and the standing body's surface (without the arms) for plan_cap_aside.
    -> (n, 4, 4) world rigid motions from the grip on the closure at rest to the hand at u = 0 .. 1."""
    dev = e.dev; Wi = np.linalg.inv(W4)
    T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)  # noqa: E731
    G0s = _G_solver(W4, G0_world)
    K0, _err = two_arm_ik(e, base, {close_side: _palm_target(Vk2, G0s)}, hands, **IK_COMFORT, prior=prior, w_prior=w_prior)
    a = np.asarray(K0['body_pose'], np.float64).reshape(21, 3); b = np.asarray(base['body_pose'], np.float64).reshape(21, 3)
    us = np.linspace(0., 1., int(n))
    pose = np.repeat(b[None], len(us), 0)
    for sl in PM.ARM_SLOTS[close_side]:
        pose[:, sl] = Slerp([0., 1.], R.from_rotvec(np.stack([a[sl], b[sl]])))(us).as_rotvec()
    rid = np.asarray(mano_smplx_vertex_ids(close_side))
    palm = np.flatnonzero(e.model.lbs_weights.detach()[torch.as_tensor(rid, device=dev).long()][:, PM.WRIST_JOINT[close_side]].cpu().numpy() > 0.9)
    A = np.asarray(Vk2, np.float64)[palm]; ca = A.mean(0)
    keep = {}

    def hand_of(poses, chunk=192):
        """(m, 21, 3) body poses of the stance -> (m, 4, 4) world rigid motions from the grip on the closure at rest to the hand
        (Kabsch on the palm)."""
        poses = np.asarray(poses, np.float64).reshape(-1, 21, 3); outs = []
        for i0 in range(0, len(poses), chunk):
            pp = poses[i0:i0 + chunk]; m = len(pp)
            prep = dict(model=e.model, betas=e.betas, left_hand_pose=T(hands['left_hand_pose']).reshape(1, 45).expand(m, 45), right_hand_pose=T(hands['right_hand_pose']).reshape(1, 45).expand(m, 45))
            with torch.no_grad():
                o = e.body_geometry(T(pp).reshape(m, 63), T(np.asarray(base['global_orient']).reshape(1, 3)).expand(m, 3), T(np.asarray(base['transl']).reshape(1, 3)).expand(m, 3), prep, return_verts=True)
            keep['last_vertices'] = o.vertices[-1].detach().cpu().numpy().astype(np.float64)
            Bs = o.vertices[:, torch.as_tensor(rid[palm], device=dev).long()].detach().cpu().numpy().astype(np.float64)
            out = np.tile(np.eye(4), (m, 1, 1))
            for k, Bv in enumerate(Bs):
                cb = Bv.mean(0)
                U, _, Vt = np.linalg.svd((A - ca).T @ (Bv - cb))
                Rm = Vt.T @ np.diag([1., 1., float(np.sign(np.linalg.det(Vt.T @ U.T)))]) @ U.T
                G = np.eye(4); G[:3, :3] = Rm; G[:3, 3] = cb - Rm @ ca
                out[k] = Wi @ G @ W4
            outs.append(out)
        return np.concatenate(outs)
    out = hand_of(pose)
    # the standing body's surface (the stance's rest pose, solver frame) without the two arms
    Vb = keep['last_vertices']; Fb = np.asarray(e.model.faces, np.int64)
    tri = Vb[Fb]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); vn = np.zeros_like(Vb)
    for i_ in range(3):
        np.add.at(vn, Fb[:, i_], fn)
    vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    dom = e.model.lbs_weights.detach().argmax(1).cpu().numpy()
    arms = [13, 14, 16, 17, 18, 19, 20, 21] + list(range(25, 55))        # both collars, shoulders, elbows, wrists and hands
    bid = np.flatnonzero(~np.isin(dom, arms))
    _DROP.clear()
    _DROP.update(a=a, b=b, slots=list(PM.ARM_SLOTS[close_side]), us=us, hand_of=hand_of, body_v=Vb[bid], body_n=vn[bid], W4=np.asarray(W4, np.float64))
    _DROP.update(body_all=Vb, body_f=Fb[np.isin(Fb, bid).all(1)])
    return out


def lifted_drop(Dd, c, ax, h_seat, h_top, peak_mps, lift_frames=12):
    """The closure's way out of the hand's last grip as two overlapping movements, each on its own minimum-jerk clock: the lift along
    the axis (h_top in lift_frames) and the arm's drop Dd ((m, 4, 4) world motions, Dd[0] = I; its arc length at peak_mps), which
    starts once the closure is off its seat (h_seat). Their velocities add, so the hand arcs up and away; the lift fades out by the
    rest. -> (D (N + 1, 4, 4), unseat (N + 1,) True while the closure is on the seat, path length m, N)."""
    mj = BP.minjerk
    pc = Dd[:, :3, :3] @ c + Dd[:, :3, 3]
    sl = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pc, axis=0), axis=1))]; Ld = float(sl[-1])
    xs = np.linspace(0., 1., 401)
    t0 = float(lift_frames) * float(np.interp(float(h_seat) / float(h_top), mj(xs), xs))
    ax = np.asarray(ax, np.float64)
    Td = max(12., 1.875 * Ld / float(peak_mps) * 30.)
    for _ in range(4):                                                  # the fading lift adds to the drop's speed: stretched until the sum keeps the peak
        N = int(np.ceil(t0 + Td)); t = np.arange(N + 1.)
        s_k = Ld * mj((t - t0) / (N - t0))
        a_ = float(h_top) * mj(t / float(lift_frames)) * (1. - mj((t - float(lift_frames)) / max(N - float(lift_frames), 1.)))
        D = np.zeros((N + 1, 4, 4))
        for k in range(N + 1):
            i_ = int(np.clip(np.searchsorted(sl, s_k[k]) - 1, 0, len(sl) - 2))
            D[k] = BP.interp_T_about(Dd[i_], Dd[i_ + 1], float(np.clip((s_k[k] - sl[i_]) / max(sl[i_ + 1] - sl[i_], 1e-9), 0., 1.)), c)
            D[k][:3, 3] += a_[k] * ax
        P_ = D[:, :3, :3] @ c + D[:, :3, 3]
        pk = float(np.linalg.norm(np.diff(P_, axis=0), axis=1).max()) * 30.
        if pk <= float(peak_mps) * 1.01:
            break
        Td *= pk / float(peak_mps)
    D[0] = np.eye(4)
    return D, t <= t0, float(np.linalg.norm(np.diff(P_, axis=0), axis=1).sum()), N


def plan_cap_aside(e, spec, P, close_path, close_dir, mo, T_rest, close_side, thread_rise, rest_drop):
    """The closure taken aside by the closing arm's own drop to its rest: the hand lifts the closure off the neck along the axis
    (past its seat by the first of LIFT_UPS that is clear) while the arm drops to the rest of the standing body on its own joints
    (closing_arm_drop, lifted_drop), at the peak speed cap_rest_peak_mps. A drop is accepted when the closure and every vertex of
    the hand, each a ball of radius cap_aside_clear_m, stay clear of the room, and the closure and the hand stay out of the held
    bottle once off the neck and out of the standing body (and cap_aside_clear_m from its surface); the grip itself must pass the
    same test. When the plain drop is not clear, a family of drops (cap_rest_search) is searched by the same test.
    close_path: the closing hand's grasp path; close_dir: the closure episode. -> (away_rel (n + 1, 4, 4) world motions relative to
    the freed closure, info), or (None, info) when no drop is clear."""
    seg = P['segments']; f_free = int(seg['carry_away'][0])
    cp = int(spec['close_pid'])
    pw = EO.load_object(e.E / 'stage3')['part_world']
    cap_v = np.concatenate([np.asarray(v, float) for p_, (v, f) in pw.items() if int(p_) == cp])
    bot = {int(p_): (np.asarray(v, float), np.asarray(f)) for p_, (v, f) in pw.items() if int(p_) != cp and int(p_) < 10000}
    C0i = np.linalg.inv(np.asarray(P['cap_T'][0], float))
    Cf = np.asarray(P['cap_T'][f_free], float) @ C0i                    # rest -> the freed closure (world)
    Bf = np.asarray(P['bottle_T'][f_free], float) @ np.linalg.inv(T_rest)  # rest -> the held bottle there (world)
    c_free = (Cf[:3, :3] @ cap_v.mean(0)) + Cf[:3, 3]
    ax_w = np.asarray(P['bottle_T'][f_free], float)[:3, :3] @ (np.asarray(spec['axis_body'], float) / np.linalg.norm(spec['axis_body']))
    # the closing hand: its grasp of the closure at rest (world), carried by the plan's closing-wrist track
    z = np.load(close_path, allow_pickle=True)
    Hv0 = np.asarray(z['deformed'][0], float)
    params = dict(native_smplx_hand=NH.episode_context(Path(close_dir)), is_rhand=bool(z['is_rhand']), scale=float(z['scale']) if 'scale' in z.files else 1.0,
                  hand_pose=np.asarray(z['hand_pose'][0], np.float32), global_orient=np.asarray(z['global_orient'][0], np.float32),
                  transl=np.asarray(z['transl'][0], np.float32))
    with torch.no_grad():
        _vh, J0 = NH.forward(params, 'cpu')
    J0 = J0.numpy().astype(np.float64)
    Th = BP.rt(np.asarray(P['wrist_R'][close_side][f_free], float), np.asarray(P['wrist_p'][close_side][f_free], float))
    Gf = Th @ np.linalg.inv(T_rest)                                   # rest -> the closing hand when the closure comes free (world)
    zp = np.load(e.hand_path_file, allow_pickle=True)
    st_xy, st_head = np.asarray(zp['stance_xy'][-1], float), float(zp['stance_heading'][-1])
    hc = HC.HandComfort(e.E)

    def comfort(D):
        G = D @ Gf
        return hc.score(J0 @ G[:3, :3].T + G[:3, 3], close_side, st_xy, st_head)
    # the stance frame: forward from the body's facing at the hold, the closing side
    K1 = e.K[0]
    W4 = np.asarray(e.W4 if hasattr(e, 'W4') else FL.world_to_solver(e.E), float); Wi = np.linalg.inv(W4)
    pel = (Wi @ np.r_[np.asarray(K1['smplx_joints'][0], float), 1.])[:3]
    fwd = Wi[:3, :3] @ R.from_rotvec(np.asarray(K1['global_orient'], float).reshape(3)).apply([0., 0., 1.]); fwd[2] = 0.; fwd /= np.linalg.norm(fwd)
    left = np.array([-fwd[1], fwd[0], 0.]); side_v = left if close_side == 'left' else -left
    # collisions: the room (scene columns) and the held bottle at the hold
    sc = LC.Scene(e.E, c_free, half=0.9, z_lo=pel[2] - 0.6, z_hi=pel[2] + 0.9, pitch=float(mo['cap_aside_room_pitch_m']))
    body_kd = [None]
    m_clr = float(mo['cap_aside_clear_m'])
    body_surf = [None]
    _TESTED.clear()
    _TESTED.update(clear_m=m_clr, hand_points=int(len(Hv0)), Gf=np.asarray(Gf, np.float64).tolist(), Cf=np.asarray(Cf, np.float64).tolist())
    sc.add_object_parts({p_: ((v @ Bf[:3, :3].T) + Bf[:3, 3], f) for p_, (v, f) in bot.items()})
    sub_c = cap_v[np.linspace(0, len(cap_v) - 1, min(len(cap_v), 200)).astype(int)]
    sub_h = Hv0[np.linspace(0, len(Hv0) - 1, 250).astype(int)]

    def clear(D, k_unseat):
        """(how deep the dilated closure and hand reach into the room or the held bottle (m, <= 0 when clear), in the body)"""
        G = D @ Gf; Dc = D @ Cf
        X = np.r_[sub_c @ Dc[:3, :3].T + Dc[:3, 3], sub_h @ G[:3, :3].T + G[:3, 3]]
        # the closure samples and every vertex of the hand, each a ball of radius m_clr, against the room
        Xm = np.r_[sub_c @ Dc[:3, :3].T + Dc[:3, 3], Hv0 @ G[:3, :3].T + G[:3, 3]]
        dr = CDC.dilated_depth(sc.room, sc.to_s(Xm), m_clr)
        do = 0. if k_unseat else float(sc.depth(X, 'obj').max())       # the closure leaves the neck along the axis
        # the standing body's own surface: a sample is in the body when it lies behind its nearest surface vertex's tangent plane
        # (within 5 cm), and the dilated samples must stay m_clr from that surface
        if body_kd[0] is None:
            body_kd[0] = cKDTree(_DROP['body_v'])
        Xs = X @ _DROP['W4'][:3, :3].T + _DROP['W4'][:3, 3]
        dist_, idx_ = body_kd[0].query(Xs)
        sg_ = ((Xs - _DROP['body_v'][idx_]) * _DROP['body_n'][idx_]).sum(1)
        torso = bool(((sg_ < 0.) & (dist_ < 0.05)).any())
        if not torso:
            if body_surf[0] is None:
                body_surf[0] = CDC.BodySurface(_DROP['body_all'], _DROP['body_f'])
            torso = body_surf[0].within(Xm @ _DROP['W4'][:3, :3].T + _DROP['W4'][:3, 3], m_clr)
        return max(dr, do), torso
    peak = float(mo['cap_rest_peak_mps'])
    # the lift goes past the seat: a cap's thread is free once turned, the rest of the joint's lift draws it off the neck
    h0 = (max(0., float(spec['lift']) - float(thread_rise)) + 0.0075) if thread_rise is not None else 0.0225
    Gfi = np.linalg.inv(Gf)
    Gs = rest_drop(Gf)
    # the arm's solve misses the hand: taken out at the start and gone by the rest, in the hand's own frame
    Cl = np.linalg.inv(Gs[0]) @ Gf
    c0 = Gfi[:3, :3] @ c_free + Gfi[:3, 3]                           # the closure's centre in the grip's rest frame
    miss_mm = float(np.linalg.norm(Cl[:3, :3] @ c0 + Cl[:3, 3] - c0)) * 1e3; miss_deg = float(np.degrees(np.linalg.norm(R.from_matrix(Cl[:3, :3]).as_rotvec())))
    Dd = np.array([G_ @ BP.interp_T_about(Cl, np.eye(4), float(BP.smoothstep(u_)), c0) @ Gfi for u_, G_ in zip(np.linspace(0., 1., len(Gs)), Gs)])
    # the grip itself (the hand on the closure, where it has been for the whole opening) by the same test, before any drop
    g_in0, g_tor0 = clear(np.eye(4), True)
    grip_ok = not (g_in0 > 0. or g_tor0)
    _TESTED.update(grip_clear=bool(grip_ok), grip_dilated_in_mm=round(g_in0 * 1e3, 1), grip_body=bool(g_tor0))
    if not grip_ok:
        print(f'[bimanual] arm drop: the grip itself is not clear by {m_clr * 1e3:.1f} mm (dilated hand {g_in0 * 1e3:.1f} mm in the room, body {g_tor0})', flush=True)
    for c_up in (LIFT_UPS if grip_ok else ()):
        h_ = h0 + c_up
        D, unseat, L, N = lifted_drop(Dd, c_free, ax_w, h0, h_, peak)
        worst, hit_torso, k_w = 0., False, 0
        for k in range(1, N + 1):
            dk, tk_ = clear(D[k], bool(unseat[k]))
            if dk > worst:
                worst, k_w = dk, k
            hit_torso |= tk_
        if worst <= 0. and not hit_torso:
            q_ = (D[-1][:3, :3] @ c_free + D[-1][:3, 3]) - pel
            return D, dict(result='ok', lift_mm=round(h_ * 1e3, 1), unseat_mm=round(h0 * 1e3, 1), path_m=round(L, 3), straight_m=round(float(np.linalg.norm(D[-1][:3, :3] @ c_free + D[-1][:3, 3] - c_free)), 3), solve_miss_mm=round(miss_mm, 1), solve_miss_deg=round(miss_deg, 1), frames=N, axial_frames=int(np.sum(unseat)),
                           fwd=round(float(q_ @ fwd), 3), lat=round(float(q_ @ side_v), 3), h=round(float(q_[2]), 3), comfort_end=comfort(D[-1]))
        pw_ = D[k_w][:3, :3] @ c_free + D[k_w][:3, 3] - c_free; Dw_ = D[k_w] @ Cf; Gw_ = D[k_w] @ Gf
        Xw_ = np.r_[sub_c @ Dw_[:3, :3].T + Dw_[:3, 3], sub_h @ Gw_[:3, :3].T + Gw_[:3, 3]]
        print(f'[bimanual] arm drop with {c_up * 1e3:.0f} mm of lift: {worst * 1e3:.1f} mm in (room {float(sc.depth(Xw_, "room").max()) * 1e3:.1f}, object {float(sc.depth(Xw_, "obj").max()) * 1e3:.1f}) at frame {k_w}/{N}, '
              f'closure moved {np.round(pw_, 3).tolist()}, path {L:.3f} m, solve miss {miss_mm:.1f} mm {miss_deg:.1f} deg, body {hit_torso}', flush=True)

    # the plain drop is not clear: the drop family, judged by the same test
    def judge_(Gs_):
        Cl_ = np.linalg.inv(Gs_[0]) @ Gf
        Dd_ = np.array([G_ @ BP.interp_T_about(Cl_, np.eye(4), float(BP.smoothstep(u_)), c0) @ Gfi for u_, G_ in zip(np.linspace(0., 1., len(Gs_)), Gs_)])
        best_ = None
        for c_up in LIFT_UPS:
            h_ = h0 + c_up
            D_, unseat_, L_, N_ = lifted_drop(Dd_, c_free, ax_w, h0, h_, peak)
            worst_, tor_, k_w = 0., False, 0
            for k in range(1, N_ + 1):
                dk, tk_ = clear(D_[k], bool(unseat_[k]))
                if dk > worst_:
                    worst_, k_w = dk, k
                tor_ |= tk_
                if worst_ > 0. or tor_:
                    k_w = k
                    break
            det_ = dict(lift_mm=round(h_ * 1e3, 1), unseat_mm=round(h0 * 1e3, 1), path_m=round(L_, 3), frames=int(N_), axial_frames=int(np.sum(unseat_)), in_mm=round(worst_ * 1e3, 1), body=bool(tor_),
                        frame=int(k_w), total=float(worst_ + (1. if tor_ else 0.) + (N_ - k_w) * 1e-3),
                        solve_miss_mm=round(float(np.linalg.norm(Cl_[:3, :3] @ c0 + Cl_[:3, 3] - c0)) * 1e3, 1))
            if worst_ <= 0. and not tor_:
                return True, det_, D_
            if best_ is None or det_['total'] < best_[0]['total']:
                best_ = (det_, D_)
        return False, best_[0], best_[1]

    def rest_free_(G_):
        dk, tk_ = clear(G_ @ Gfi, False)
        return max(dk, 1. if tk_ else 0.)
    g_in, g_tor = clear(np.eye(4), True)                          # the hand on the closure before anything moves
    if g_in > 0. or g_tor:
        # no drop can be clear when the grip itself is not
        print(f'[bimanual] arm drop family: skipped, the grip itself is not free ({g_in * 1e3:.1f} mm in the room, body {g_tor})', flush=True)
        D_s, s_info = None, dict(result='the grip itself is not free of the room', grip_in_mm=round(g_in * 1e3, 1), grip_body=bool(g_tor))
    else:
        D_s, s_info = CRS.search(_DROP['a'], _DROP['b'], _DROP['slots'], _DROP['us'], _DROP['hand_of'], judge_, rest_free_, ref=np.asarray(Hv0, float).mean(0))
    print(f'[bimanual] arm drop family: {json.dumps(s_info)[:900]}', flush=True)
    if D_s is not None:
        jd_ = s_info['judge']
        q_ = (D_s[-1][:3, :3] @ c_free + D_s[-1][:3, 3]) - pel
        return D_s, dict(result='ok', member=s_info.get('member'), family=dict(rest=s_info.get('rest'), path=s_info.get('path'), tried_rest=s_info.get('tried_rest'), tried_path=s_info.get('tried_path')),
                         lift_mm=jd_['lift_mm'], unseat_mm=jd_['unseat_mm'], path_m=jd_['path_m'], straight_m=round(float(np.linalg.norm(D_s[-1][:3, :3] @ c_free + D_s[-1][:3, 3] - c_free)), 3),
                         solve_miss_mm=jd_['solve_miss_mm'], frames=jd_['frames'], axial_frames=jd_['axial_frames'],
                         fwd=round(float(q_ @ fwd), 3), lat=round(float(q_ @ side_v), 3), h=round(float(q_[2]), 3), comfort_end=comfort(D_s[-1]))
    return None, dict(result='no drop of the closing arm to its rest is clear', family=s_info)


def _ik_scene_kwargs(e, a, go, bp, tl, lh, rh, ik_fn):
    """The scene term of the active arm's smooth IK (the object's parts as columns and the room as the environment field around the
    swept body) for the bimanual pass's own arm IKs; {} when the scene cannot be built (printed). The generator is the module of
    ik_fn."""
    try:
        WE = sys.modules[ik_fn.__module__]
        scene_g = Scene(WE.generator_scene(e, e.bimanual['bw'], device=e.dev, room=False)[0].parts[:2])
        fr = list(range(0, len(go), 5))
        V_, _ = e.fk([dict(global_orient=go[t], body_pose=np.asarray(bp[t], np.float32), transl=tl[t], left_hand_pose=lh[t],
                           right_hand_pose=rh[t]) for t in fr])
        room = SEC.build_environment_field(e.E, SEC.swept_bounds(np.asarray(V_).reshape(-1, 3), horizontal_pad_m=0.6, vertical_pad_m=0.3),
                                           device=e.dev, use_cache=True)
        return dict(scene_g=scene_g, d_g=float(np.median([e.d_seed, e.d_closed, e.d_open])), scene_room=room, **SCENE_TERM)
    except Exception as exc:  # noqa: BLE001
        print(f'[bimanual] arm IK scene term off ({type(exc).__name__}: {str(exc)[:200]})', flush=True)
        return {}


def _kabsch_T(A, B):
    """The rigid 4x4 taking the points A (n, 3) onto B (n, 3), least squares."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    Rm = U @ np.diag([1., 1., np.sign(np.linalg.det(U @ Vt))]) @ Vt
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = cb - Rm @ ca
    return T


def _soft(x, lim):
    """lim * tanh(x / lim): unchanged when small, never past lim."""
    return float(lim) * np.tanh(float(x) / float(lim)) if lim > 0 else float(x)


def _ride_hold(e, a, go, bp, tl, lh, rh, prior, seq, ik_fn, n_blend=10, ikw_sc=None):
    """After the lift the holding hand keeps the motion prior's own movement around the planned hold: the generator's holding arm
    is blended in over n_blend frames (and out over the last n_blend), its palm's rigid deviation from the planned palm is taken
    per frame and softly limited (RIDE_TRANS_M, RIDE_ROT_DEG), the holding arm is solved onto that (ik_fn, hand targets from the
    lift's end) and the bottle rides the hand the IK reached; the closure and the closing hand's path are re-planned on the riding
    bottle (the closure's turn relative to the bottle is unchanged). -> (body_pose (F, 63), info)."""
    B = e.bimanual; P = B['plan']; spec = B['spec']
    hs, cs = spec['hold_side'], spec['close_side']
    W4 = np.asarray(B['W4'], np.float64); Wi = np.linalg.inv(W4)
    T_rest = np.asarray(spec['body_rest_world'], np.float64); Ginv = np.linalg.inv(T_rest)
    F = int(P['F']); seg = P['segments']; f_r = int(seg['lift'][1]); f_c = int(B['f_c'])
    L_t = RIDE_TRANS_M; L_r = np.radians(RIDE_ROT_DEG)
    bp0 = np.asarray(bp, np.float64).reshape(F, 21, 3)
    bg = np.asarray(seq['body_pose'], np.float64).reshape(F, 21, 3)
    rid = np.asarray(mano_smplx_vertex_ids(hs))
    Wl = e.model.lbs_weights.detach()
    hand_only = torch.nonzero(Wl[torch.as_tensor(rid, device=Wl.device).long()][:, PM.WRIST_JOINT[hs]] > 0.9).flatten()
    palm = hand_only.cpu().numpy()
    Vk1 = np.asarray(B['Vk1'], np.float64)
    G_plan = [W4 @ (np.asarray(P['bottle_T'][t], np.float64) @ Ginv) @ Wi for t in range(F)]

    def blended(wt):
        o_ = bp0.copy()
        for t in range(f_r + 1, F):
            for j in PM.ARM_SLOTS[hs]:
                o_[t, j] = bg[t, j] if wt[t] >= 1. else Slerp([0., 1.], R.from_rotvec(np.stack([bp0[t, j], bg[t, j]])))([wt[t]]).as_rotvec()[0]
        o63 = o_.reshape(F, 63).astype(np.float32)
        V_, _ = e.fk([dict(global_orient=go[t], body_pose=o63[t], transl=tl[t], left_hand_pose=lh[t], right_hand_pose=rh[t]) for t in range(F)])
        return o63, np.asarray(V_, np.float64)[:, rid[palm]]

    def deviation(Hg_, t):
        Hp = Vk1[palm] @ G_plan[t][:3, :3].T + G_plan[t][:3, 3]
        c = Hp.mean(0); A = _kabsch_T(Hp, Hg_[t])
        return c, R.from_matrix(A[:3, :3]).as_rotvec(), A[:3, :3] @ c + A[:3, 3] - c
    # in after the lift and back out over the last n_blend frames (the generator lands on the end key pose there)
    ramp = np.array([float(BP.minjerk((t - f_r) / max(n_blend, 1)) * BP.minjerk((F - 1 - t) / max(n_blend, 1))) if t > f_r else 0.
                     for t in range(F)])
    # the generated arm itself is softened first: per frame the share of its deviation that the soft limit keeps (smoothed), so the
    # IK only corrects the remainder
    _, Hraw = blended(ramp)
    share = np.ones(F)
    for t in range(f_r + 1, F):
        _, rv, d = deviation(Hraw, t); th = float(np.linalg.norm(rv)); dn = float(np.linalg.norm(d))
        share[t] = min(_soft(dn, L_t) / dn if dn > 1e-6 else 1., _soft(th, L_r) / th if th > 1e-6 else 1.)
    share = np.clip(gaussian_filter1d(share, 3., mode='nearest'), 0., 1.)
    out63, Hg = blended(ramp * share)
    D = np.tile(np.eye(4), (F, 1, 1)); raw, kept = [], []
    fr_ = list(range(f_r + 1, F)); C_, RV_, DD_ = [], [], []
    for t in fr_:
        c, rv, d = deviation(Hg, t)                                   # the planned palm -> the (softened) generated palm
        C_.append(c); RV_.append(rv); DD_.append(d)
    # the prior's movement is slow: a one-frame snap of the generator is not passed to the bottle
    RV_ = gaussian_filter1d(np.asarray(RV_), 3., axis=0, mode='nearest'); DD_ = gaussian_filter1d(np.asarray(DD_), 3., axis=0, mode='nearest')
    for t, c, rv, d in zip(fr_, C_, RV_, DD_):
        th = float(np.linalg.norm(rv)); dn = float(np.linalg.norm(d))
        rv_s = rv * (_soft(th, L_r) / th) if th > 1e-9 else rv
        d_s = d * (_soft(dn, L_t) / dn) if dn > 1e-9 else d
        Rs = R.from_rotvec(rv_s).as_matrix()
        D[t][:3, :3] = Rs; D[t][:3, 3] = c + d_s - Rs @ c                # about the palm centre, then moved
        raw.append((t, dn, th)); kept.append((t, float(np.linalg.norm(d_s)), float(np.linalg.norm(rv_s))))
    G_new = np.array([D[t] @ G_plan[t] for t in range(F)])
    Bw = np.array([Wi @ G_new[t] @ W4 @ T_rest for t in range(F)])
    tg = np.array([Vk1 @ G_new[t][:3, :3].T + G_new[t][:3, 3] for t in range(f_r, F)], np.float32)
    bp_new, ik_info = ik_fn(e, go, out63, tl, lh, rh, tg, hand_only, f_r, F - 1, prior=prior, go_z=seq['global_orient'],
                            h=seq['pelvis'][:, 2], keep_palm=True, free_arm=False, **ARM_IK, **(ikw_sc or {}))
    # up to the ride's start the arm is the main IK's (on the planned bottle), eased into the ride's over n_b frames, so the riding
    # bottle starts from a hand that holds it
    bpn = np.asarray(bp_new, np.float32).reshape(F, 21, 3).copy()
    b0_ = np.asarray(bp0, np.float32).reshape(F, 21, 3)
    n_b = 6
    for t in range(0, min(f_r + n_b + 1, F)):
        w = 0. if t <= f_r else float(BP.minjerk((t - f_r) / n_b))
        for j in PM.ARM_SLOTS[hs]:
            bpn[t, j] = b0_[t, j] if w <= 0. else Slerp([0., 1.], R.from_rotvec(np.stack([b0_[t, j], bpn[t, j]]).astype(np.float64)))([w]).as_rotvec()[0]
    bpn = bpn.reshape(F, 63)
    bp_new = bpn
    # the bottle rides the hand the IK reached, from the lift's end where it is on the planned bottle
    V2, _ = e.fk([dict(global_orient=go[t], body_pose=bpn[t], transl=tl[t], left_hand_pose=lh[t], right_hand_pose=rh[t])
                  for t in range(F)])
    Hk = np.asarray(V2, np.float64)[:, rid[palm]]
    B_r = np.asarray(P['bottle_T'][f_r], np.float64)
    for t in range(f_r + 1, F):
        Bw[t] = Wi @ _kabsch_T(Hk[f_r], Hk[t]) @ W4 @ B_r
    G_new = np.array([W4 @ (Bw[t] @ Ginv) @ Wi for t in range(F)])
    P2 = BP.plan(**dict(B['plan_kw'], bottle_T=Bw))
    G_close = np.array([W4 @ (BP.rt(P2['wrist_R'][cs][t], P2['wrist_p'][cs][t]) @ Ginv) @ Wi
                        if np.isfinite(P2['wrist_p'][cs][t]).all() else np.full((4, 4), np.nan) for t in range(F)])
    e.M = G_new[f_c:]
    # in place: body motion generation keeps this array as the arm IK's target, so its later passes read the riding targets
    tgt_new = np.array([Vk1 @ G_new[t][:3, :3].T + G_new[t][:3, 3] for t in range(f_c, F)], np.float32)
    if isinstance(getattr(e, 'ik_targets', None), np.ndarray) and e.ik_targets.shape == tgt_new.shape:
        e.ik_targets[...] = tgt_new
    else:
        e.ik_targets = tgt_new
    B['plan'] = P2; B['G_close'] = G_close
    st = [list(map(int, x)) for x in seg['strokes']]
    T_h = np.asarray(B['T_hold'], np.float64)
    up = np.asarray(spec['axis_body'], np.float64) / np.linalg.norm(spec['axis_body'])

    def stats(a0, a1):
        X = Bw[a0:a1 + 1, :3, 3]
        ang = [float(np.degrees(R.from_matrix(Bw[t][:3, :3] @ T_h[:3, :3].T).magnitude())) for t in range(a0, a1 + 1)]
        tilt = [float(np.degrees(np.arccos(np.clip((Bw[t][:3, :3] @ up)[2], -1., 1.)))) for t in range(a0, a1 + 1)]
        rw = [r for r in raw if a0 <= r[0] <= a1]; kp = [k for k in kept if a0 <= k[0] <= a1]
        return dict(move_mm=round(1000. * float(np.linalg.norm(X.max(0) - X.min(0))), 1),
                    off_hold_mm=round(1000. * float(np.linalg.norm(X - T_h[:3, 3], axis=1).max()), 1),
                    turn_deg=[round(min(ang), 1), round(max(ang), 1)], tilt_deg=[round(min(tilt), 1), round(max(tilt), 1)],
                    generator_off_plan=[round(1000. * max(r[1] for r in rw), 1), round(float(np.degrees(max(r[2] for r in rw))), 1)] if rw else None,
                    kept=[round(1000. * max(k[1] for k in kp), 1), round(float(np.degrees(max(k[2] for k in kp))), 1)] if kp else None)
    info = dict(from_frame=f_r, blend=n_blend, limits=[round(L_t * 1000., 1), round(float(np.degrees(L_r)), 1)],
                generator_share=[round(float(share[f_r + 1:].min()), 2), round(float(np.median(share[f_r + 1:])), 2)],
                strokes=stats(st[0][0], st[-1][1]), hold=stats(int(seg['lift_carry'][1]), F - 1),
                ik={k: v for k, v in (ik_info or {}).items() if k in ('hand_error_mm', 'joint_change_max_deg')})
    return bp_new, info


def write_objects(e, o_dir):
    """The bottle and the closure per frame: bottle_motion.npz (world z up 4x4: bottle_T, cap_T; the segments, the contact phases)
    and the run's articulation timeline rewritten: every affected part carried by the bottle's motion (transform_local_yup = the
    bottle's pose in its rest frame) and, per frame, part_transforms_local_yup {closure pid: the closure part's own pose in the rest
    frame} for a renderer that moves parts separately."""
    B = e.bimanual; P = B['plan']; spec = B['spec']
    T_rest = np.asarray(spec['body_rest_world'], np.float64)
    Ti = np.linalg.inv(T_rest)
    np.savez_compressed(Path(o_dir) / 'bottle_motion.npz', bottle_T=P['bottle_T'], cap_T=P['cap_T'], closure=P['closure'],
                        cap_rel=np.linalg.inv(np.asarray(P['bottle_T'])) @ np.asarray(P['cap_T']),
                        contact_hold=P['contact'][spec['hold_side']], contact_close=P['contact'][spec['close_side']],
                        segments=np.array(json.dumps(P['segments'])), spec=np.array(json.dumps(spec)),
                        ride=np.array(json.dumps(B.get('ride'))), choice=np.array(json.dumps(B.get('choice'))),
                        grip_angles=np.array(json.dumps(P.get('grip_angles'))), stroke_amps=np.array(json.dumps(P.get('stroke_amps'))))
    tl_p = Path(o_dir) / 'articulation_state.timeline.json'
    art = json.loads(tl_p.read_text(encoding='utf-8')) if tl_p.exists() else {}
    cid = str(spec['close_pid'])
    frames = []
    for t in range(int(P['F'])):
        frames.append(dict(frame=t, value=float(P['closure'][t]), transform_local_yup=(Ti @ P['bottle_T'][t]).tolist(),
                           part_transforms_local_yup={cid: (Ti @ P['cap_T'][t]).tolist()}))
    art['frames'] = frames
    art['affected_pids'] = sorted(set(int(p) for p in spec.get('body_pids', [1])) | {int(spec['close_pid'])})
    art['bimanual'] = dict(spec=spec, segments=P['segments'], ride=B.get('ride'), choice=B.get('choice'))
    tl_p.write_text(json.dumps(art), encoding='utf-8')
    return dict(frames=len(frames))
