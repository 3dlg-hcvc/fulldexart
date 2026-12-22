"""The grasp placement stage: seed grasps placed on the grasp chords of the articulation-aware grasp affordance field.

    python -m fulldexart.grasp_synthesis.placement_stage SEATS_JSON EPISODE --episodes=DIR --pairs=G:SIDE[,G:SIDE]
        [--device=D] [--trace=TRACE_JSON] [--placement={stance_coupled,plain}] [--gate={hand_first,field}]

The episode's part chords: the part's fine surface and the affordance field of a hand (affordance_field.proposal_field:
task support, grip margin, priced patch contact, pad coverage, task load, reach with a forearm, exact room), its usable
chords ranked by the chord energy. Seed selection, per (grasp, side) pair: every candidate chord's template hand, closed
onto the chord's span, is placed rigidly (both senses, 12 rolls) and its wrist scored at the stance a grasp there would
get (stance planning, stance_coupling.RingStances); the bound chord energy + the best wrist surprisal keeps the pool within
SEED_WRIST of the best, thinned to SEED_FPS seeds by farthest-point sampling over position (part diagonal) and squeeze
direction. Placement, per seed: the seed hand and the hand re-gripped at the chord's cross-section, each closed onto the
chord; 2 senses x 12 rolls placed and ranked by the quick pass on the gripped hand (close_grip within CURL_BOUND_DEG,
the other oppositions closed onto chords of their own, close_others), the QUICK best measured in full (penetration,
hand-first collisions, palm projection, wrench, wrist), and the best of each kind refined greedily on the surface.

The seed selection above is placement 'stance_coupled'. Placement 'plain' keeps the episode's seeds for every pair: the
chord energy carries the body term about the torso of the episode's first-ranked stance (affordance_field.stance_torso), the
candidates within SEED_POOL_PLAIN of the best are thinned to SEED_FPS by farthest-point sampling over the chord midpoints,
and the wrist is scored at that stance (placement_comfort.comfort_scorer). The gate says how the other parts are judged
(placement_energy.GATES): in the quick pass's slide-out and key, the placement energy and its gates.

Writes SEATS_JSON (per pair: the best row and every row), TRACE_JSON with <trace stem>.<episode>.chords.npz (the part's
chord field, for the round's outer chords), and (stance_coupled) seedwrist_<name>.json next to SEATS_JSON (the seed
selection per pair).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

from fulldexart.scene import joint_grasp_optimizer as J
from fulldexart.scene.native_smplx_hand import placement_forward
from fulldexart.grasp_synthesis import validation_collision as BC
from fulldexart.grasp_synthesis import affordance_field as COR
from fulldexart.grasp_synthesis import close_grip as CG
from fulldexart.grasp_synthesis import close_others as CO
from fulldexart.grasp_synthesis import close_others_fit as COF
from fulldexart.grasp_synthesis import opposition_spaces as OS
from fulldexart.grasp_synthesis import palm_projection as PP
from fulldexart.grasp_synthesis import placement as SC
from fulldexart.grasp_synthesis import placement_comfort as SF
from fulldexart.grasp_synthesis import stance_coupling as ST
from fulldexart.grasp_synthesis.hand_contact import FINGERS, HandContact
from fulldexart.grasp_synthesis.placement_energy import AREA_MIN, GATES, seat_energy, seat_energy_terms, wrist_surprisal

N_CHORDS = 24             # seeds of the chord stage before the seed selection
QUICK = 48                # placements measured in full after the quick pass (at most 4 per seed and kind)
SEED_FPS = 5              # seeds kept per pair
SEED_WRIST = 1.0          # the pool: bound within this of the best (chord energy + best wrist surprisal)
SEED_POOL = 0.2           # without a wrist scorer: chord energy within this of the best
SEED_POOL_PLAIN = 0.1     # placement 'plain': the episode's seeds, chord energy within this of the best
BODY_L = 0.1              # placement 'plain': the body term's length scale (m, affordance_field.body_bias)
PLACEMENTS = ('stance_coupled', 'plain')         # the seed selection (the module docstring)
GRIP_MARGIN = 1.5         # the affordance field's grip margin
SLIDE_CAP_MM = 3.         # the placement's slide-out along its free direction
CURL_BOUND_DEG = 20.      # close_grip's bound per finger joint (close_grip.OPEN_DEG / CURL_MAX_DEG)
ADHERE_W = 0.03           # the hand where its chord is (seat energy)
PART_IN_HAND_W = 0.25     # the grasped part inside the hand (seat energy)
PROJECT_W = 1.            # the palm projection term: W x -log(coverage)
CP_W, CP_ALLOW_MM, CP_FINGERS_W = 10., 1., 10.   # the other oppositions' closing: collision weight, allowance, finger on finger
CP_STEPS, CP_LR = 100, 0.04
SAMPLER, REFINE_MODE = 'global', 'greedy'        # recorded in the rows and the trace


def _params_key(p):
    return tuple(np.asarray(p[k], np.float32).tobytes() for k in ('global_orient', 'transl', 'hand_pose'))


def _jsonable(x):
    return SC._jsonable(x)


def fps_seeds(P, Q, picked, k, by_part=True):
    """k of the seeds (`picked`: chord indices, best first) by farthest-point sampling from the best seed, the distance
    sqrt((midpoint distance / the part's bounding-box diagonal)^2 + (squeeze-axis angle / 90 deg)^2) (by_part False: the
    midpoint distance alone); the kept seeds in their original (best-first) order."""
    P_, Q_ = np.asarray(P, float)[picked], np.asarray(Q, float)[picked]
    M = 0.5 * (P_ + Q_)
    U = Q_ - P_
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    Pa = np.asarray(P, float)
    span = float(np.linalg.norm(np.nanmax(Pa, 0) - np.nanmin(Pa, 0)))

    def dist(i):
        d = np.linalg.norm(M - M[i], axis=1)
        if not by_part:
            return d
        pos = d / span if span > 1e-6 else np.zeros_like(d)
        ang = np.arccos(np.clip(np.abs(U @ U[i]), 0., 1.)) / (np.pi / 2)
        return np.sqrt(pos ** 2 + ang ** 2)
    keep = [0]
    d = dist(0)
    while len(keep) < min(k, len(picked)):
        i = int(np.argmax(d))
        keep.append(i)
        d = np.minimum(d, dist(i))
    return [picked[i] for i in sorted(keep)]


class PlacementStage:
    """The placement stage's state across one episode's pairs: the fine surface, the stance planner, the pair's painted
    pads, palm and other oppositions, and the closings already computed; its placement (PLACEMENTS) and gate (GATES)."""

    def __init__(self, episodes, device, placement='stance_coupled', gate='hand_first'):
        assert placement in PLACEMENTS and gate in GATES, (placement, gate)
        self.episodes, self.device = Path(episodes), device
        self.placement, self.gate = placement, gate
        self.g = {}                                         # the episode's fine surface (fine_surface)
        self.stances = {}                                   # episode folder -> RingStances
        self.pins = None                                    # the pair's painted pads (close_grip)
        self.palm_key, self.palm = None, None               # the pair's palm (palm_projection.template_palm)
        self.proj, self.hf_tree = {}, {}
        self.closed = {}                                    # params -> (hand_pose, curl, why) of their gripping
        self.cp = dict(key=None, opp=None, fref=None, bounds=None, field=None, cache={}, fsc=None)

    # -- sources -----------------------------------------------------------------------------------------------------
    def fitting_source(self, episode_dir, grasp, side):
        """The pair's placement source (the grasp optimization's source with the seed grasp placed), and the pair's painted
        pads, palm and other oppositions."""
        with tempfile.TemporaryDirectory() as scratch:      # the source's working folder (guide assets)
            s = J.fitting_source(Path(episode_dir), grasp, Path(scratch), self.device, hand_side=side)
        self.pins = np.asarray(s['pins'], int)
        g = s['grasp']
        key = (str(g.get('folder')), bool(s['hand'].get('is_rhand', True)))
        if self.palm_key != key:
            try:
                palm = PP.template_palm(g, J, self.device)
            except Exception as exc:  # noqa: BLE001  (no primitive: the pair runs without the projection)
                print(f'   palm projection: none for {key[0]} ({type(exc).__name__}: {str(exc)[:100]})', flush=True)
                palm = None
            self.palm_key, self.palm = key, palm
        self.open_pairs(s)
        return s

    def open_pairs(self, s_):
        """The pair's other oppositions on its seed hand, their annotated facings and the hand's joint bounds."""
        from fulldexart.scene.finger_surface_collision import FingerSurfaceCollision
        from fulldexart.scene.hand_joint_bounds import HandJointBounds
        g_ = s_.get('grasp') or {}
        key = (str(g_.get('folder')), bool(s_['hand'].get('is_rhand')))
        if self.cp['key'] == key:
            return
        self.cp.update(key=key, replays={}, opp=None, fref=None, bounds=None, cache={}, fsc=None)
        dev = self.device
        try:
            opp_, _V = COF._opposition_term(J, s_['hand'], g_, dev)
            if opp_ is not None and len(opp_.groups) > 1:
                authored = np.asarray(g_['params']['hand_pose'], np.float32).reshape(-1)
                if bool(g_['params'].get('is_rhand', True)) != bool(s_['hand']['is_rhand']):
                    authored = (authored.reshape(-1, 3) * np.array([1, -1, -1], np.float32)).reshape(-1)
                oT, VT = COF._opposition_term(J, dict(s_['hand'], hand_pose=authored), g_, dev)
                fref = {}
                for gi, grp in enumerate(oT.groups):
                    na, nb, ca, cb = CO.group_geometry(oT, VT, grp)
                    u_ = (cb - ca) / (cb - ca).norm()
                    fref[gi] = (float(na @ u_), float(nb @ u_))
                self.cp.update(opp=opp_, fref=fref, bounds=HandJointBounds(SimpleNamespace(params=s_['hand'], K=J.K), frame='bone'))
                self.cp['fsc'] = FingerSurfaceCollision(J.K.mano_faces(s_['hand'], dev), J.K._finger_of_vertex(), dev)
        except Exception as exc:  # noqa: BLE001  (the pair runs without closing its other oppositions)
            print(f'   other oppositions unavailable ({type(exc).__name__}: {str(exc)[:120]})', flush=True)

    # -- the part's chords ---------------------------------------------------------------------------------------------
    def fine_surface(self, PV, PF, field):
        """The part's fine surface (affordance_field.fine_surface) with the object's collision mesh as its context."""
        PV, PF = np.asarray(PV, float), np.asarray(PF, np.int64)
        Vf, Ff, Nf, _ = COR.fine_surface(PV, PF, field=field, device=self.device)
        self.g = dict(PV=PV, PF=PF, Vf=Vf, Ff=Ff, Nf=Nf, ctxV=np.asarray(field.vertices, float),
                      ctxF=np.asarray(field.faces, np.int64), com=None, ctx=None, source='computed')
        return Vf, Ff, Nf

    def chord_energy(self, cf, ctx, com, n_keep, episode_dir):
        """The affordance field of a hand on the fine surface: its chords, chord energies and candidate seeds (every
        candidate kept: each pair selects its own, seed_pick; placement 'plain': the episode's seeds, with the body
        term); the usable chords kept for the other oppositions."""
        g = dict(self.g, ctx=ctx)
        if g.get('com') is None:
            g['com'] = np.asarray(com, float)
        load = COR.part_load(episode_dir)
        print('   chord stage: task load', load and {k: load.get(k) for k in ('mass_kg', 'e_open', 'e_hold', 'unit')}, flush=True)
        ego = self.body_point(episode_dir, g['Vf']) if self.placement == 'plain' else None
        from fulldexart.grasp_synthesis.chord_cache import shared_field
        inputs = dict(g, episode=str(Path(episode_dir).resolve()), mode=self.placement, load=load,
                      ego=ego, n_keep=n_keep, device_type=torch.device(self.device).type)
        out, cf['chords']['ok'] = shared_field(inputs, lambda: self._compute_chords(g, n_keep, load, ego))
        P_, Q_ = np.asarray(out['P'], float), np.asarray(out['Q'], float)
        L_ = np.linalg.norm(Q_ - P_, axis=1)
        use = (np.asarray(out['ok_v'], float) > 0) & np.isfinite(P_).all(1) & np.isfinite(Q_).all(1) & (L_ > 1e-6)
        i_ = np.flatnonzero(use)
        self.cp['field'] = dict(idx=i_, M=0.5 * (P_[i_] + Q_[i_]), U=(Q_[i_] - P_[i_]) / L_[i_, None],
                                E=np.asarray(out['total'], float)[i_], L=L_[i_])
        self.cp['cache'] = {}
        return out

    def _compute_chords(self, g, n_keep, load, ego):
        pf = COR.proposal_field(g, lifted=False, hand=True, device=self.device, n_keep=n_keep, task_support=True,
                                grip_margin=GRIP_MARGIN, patch=COR.CR.PATCH, coverage=True, patch_priced=True, load=load, arm=True,
                                ego=ego)
        c_, s_ = pf['cf'], pf['surf']
        t = s_['terms']
        usable = s_['ok_v'] > 0
        encl = COR.WRAP_FLOOR + (1. - COR.WRAP_FLOOR) * (1. - t['wrap'])
        q_ = (1. - t['gate']) * (1. - t['physics']) * encl
        if 'body' in t:                                     # the body term (placement 'plain')
            q_ = q_ * (1. - t['body'])
        total = np.where(usable, 0.7 * (1. - q_), 1.)
        out = dict(P=c_['P'], Q=c_['Q'], total=total, rank=s_['rank'], terms=t, picked=list(s_['picked']), ok_v=s_['ok_v'],
                   n_p=c_['n_p'], n_q=c_['n_q'], physics='wrench_c' if g["ctx"] is not None else 'none', pick_why=s_['pick_why'],
                   n_usable=s_['n_usable'], seeding='families (proposal 3)', e_max=None, n_families=s_['n_families'],
                   contact_area=pf['support'], contact_mode='mult')
        if self.placement == 'plain' and out['picked']:     # the episode's seeds: the pool, then farthest points
            r_ = np.asarray(out['rank'], float)
            best_ = min(float(r_[k]) for k in out['picked'])
            pool = [k for k in out['picked'] if float(r_[k]) <= best_ + SEED_POOL_PLAIN]
            n_all = len(out['picked'])
            out['picked'] = fps_seeds(out['P'], out['Q'], pool, SEED_FPS, by_part=False) if len(pool) > SEED_FPS else pool
            out['pick_why'] = {k: v for k, v in (out.get('pick_why') or {}).items() if k in set(out['picked'])}
            print(f'   seeds: {n_all} -> pool {len(pool)} (chord energy within {SEED_POOL_PLAIN} of the best, {best_:.3f}) -> '
                  f'{len(out["picked"])} by farthest-point sampling over the chord midpoints: {out["picked"]}, energies '
                  f'{[round(float(r_[k]), 3) for k in out["picked"]]}', flush=True)
        elif out['picked']:
            out['picked_all'] = list(out['picked'])
        print(f'   chord stage: {int(c_["ok"].sum())} chords with a partner, {s_["n_usable"]} usable, {len(out["picked"])} seeds '
              f'({s_["n_families"]} families), physics {out["physics"]}', flush=True)
        return out, c_['ok']

    def body_point(self, episode_dir, Vf):
        """The body term of placement 'plain' (proposal_field's ego): the torso centre of the episode's first-ranked stance
        (a closed twin's carried into its frame), None (no body term) when the episode has none."""
        ep_dir = Path(episode_dir)
        try:
            h = np.asarray(COR.stance_torso(ep_dir), float)
            cpf = ep_dir / 'stage3' / 'closed_plan.json'
            if cpf.exists():
                Ti = np.linalg.inv(np.asarray(json.loads(cpf.read_text(encoding='utf-8'))['T_world_end_to_start'], float))
                h = Ti[:3, :3] @ h + Ti[:3, 3]
        except Exception as exc:  # noqa: BLE001  (the chord energy without the body term)
            print(f'   chord stage: no body term, no stance torso ({type(exc).__name__}: {str(exc)[:160]})', flush=True)
            return None
        print(f'   chord stage: body term about the torso centre {np.round(h, 3).tolist()} of the first-ranked stance (L {BODY_L:g} m; '
              f'the part\'s nearest point {float(np.linalg.norm(np.asarray(Vf, float) - h, axis=1).min()):.2f} m from it)', flush=True)
        return dict(h=np.round(h, 5).tolist(), L=BODY_L)

    # -- the wrist -----------------------------------------------------------------------------------------------------
    def comfort_scorer(self, episode_dir):
        """The wrist percentile for this episode ((joints_zup, side) -> percentile), None when unavailable: stance planning's
        (placement 'plain': the first-ranked stance's, placement_comfort.comfort_scorer). A closed twin's hand is carried back
        to the start state of its original episode, whose stance and body it uses."""
        ep_dir = Path(episode_dir)
        if self.placement == 'plain':
            score = SF.comfort_scorer(ep_dir)
            if score is None:
                return None
        else:
            try:
                if ep_dir not in self.stances:
                    t0 = time.time()
                    self.stances[ep_dir] = ST.RingStances(ep_dir, self.device)
                    self.stances[ep_dir].stats['init_s'] = round(time.time() - t0, 1)
                score = self.stances[ep_dir].score
            except Exception as exc:  # noqa: BLE001  (the stage then takes its no-scorer path)
                print('   stance planning unavailable:', type(exc).__name__, str(exc)[:200], flush=True)
                return None
        cpf = ep_dir / 'stage3' / 'closed_plan.json'
        if not cpf.exists():
            return score
        Tw = np.asarray(json.loads(cpf.read_text(encoding='utf-8'))['T_world_end_to_start'], float)
        return lambda joints_zup, side: score(np.asarray(joints_zup, float).reshape(-1, 3) @ Tw[:3, :3].T + Tw[:3, 3], side)

    def seed_pick(self, s, comfort, src, opp, key, record_path):
        """Seed selection of one pair on the episode's chord candidates s['picked_all']: per candidate the template hand
        closed onto the chord and placed rigidly (2 senses x 12 rolls), the bound chord energy + its best wrist surprisal;
        the pool within SEED_WRIST of the best bound, SEED_FPS seeds by farthest-point sampling. Sets s['picked'] and adds
        the record to record_path under `key` (placement 'plain' has no candidates to pick from: its seeds are the
        episode's)."""
        self.seed_closings = {}
        self.closed.clear()
        if s is None or s.get('picked_all') is None:
            return
        device = self.device

        def energy_pool():
            r_ = np.asarray(s['rank'], float)
            cands = s['picked_all']
            best_ = min(float(r_[k]) for k in cands)
            pool = [k for k in cands if float(r_[k]) <= best_ + SEED_POOL]
            return fps_seeds(s['P'], s['Q'], pool, SEED_FPS) if len(pool) > SEED_FPS else pool
        try:
            V0, _F0, cA, cB, wrist = opp
            side = key.split('::')[2]
            cands = list(s['picked_all'])
            P_, Q_, tot = np.asarray(s['P'], float), np.asarray(s['Q'], float), np.asarray(s['total'], float)
            rec = dict(D=SEED_WRIST, k=SEED_FPS, candidates=[int(v) for v in cands])
            if comfort is None:
                s['picked'] = energy_pool()
                rec.update(picked=[int(v) for v in s['picked']], fallback='no comfort scorer: the chord-energy pool')
            else:
                t0 = time.time()
                bound, pct_of, roll_of = [], [], []
                for v in cands:
                    a_, b_ = P_[v], Q_[v]
                    u_ = (b_ - a_) / np.linalg.norm(b_ - a_)
                    d_free, _clear = SF.free_direction(src['whole_collision'], 0.5 * (a_ + b_), u_)
                    s2, V2, ca2, cb2, w2 = src, V0, cA, cB, wrist
                    length = float(np.linalg.norm(b_ - a_))
                    cl = SC.close_on_chord(src, length, device)
                    self.seed_closings[length] = cl
                    if cl is not None:
                        s2 = dict(cl[0], closing=cl[1])
                        V2, _F2, ca2, cb2, w2 = SF.hand_opposition(s2, device)
                    best = (None, None, None)
                    for sense in (1., -1.):
                        for roll in SC.ROLLS:
                            params = SC.place_on_vector(s2, V2, ca2, cb2, w2, a_, b_, sense, d_free, roll, device)
                            with torch.no_grad():
                                _V, Jt = placement_forward(params, device)
                            pct = comfort(Jt.detach().cpu().numpy().reshape(-1, 3), side)
                            w = wrist_surprisal(pct)
                            if best[0] is None or w < best[0]:
                                best = (w, pct, (sense, roll))
                    bound.append(float(tot[v]) + best[0]); pct_of.append(best[1]); roll_of.append(best[2])
                bound = np.asarray(bound)
                order = np.argsort(bound, kind='stable')
                pool = [cands[i] for i in order if bound[i] <= bound[order[0]] + SEED_WRIST]
                picked = fps_seeds(P_, Q_, pool, SEED_FPS) if len(pool) > SEED_FPS else pool
                s['picked'] = picked
                rec.update(picked=[int(v) for v in picked], pool=[int(v) for v in pool], seconds=round(time.time() - t0, 1),
                           bound=[round(float(b), 4) for b in bound], chord_energy=[round(float(tot[v]), 4) for v in cands],
                           wrist_pct=pct_of, best_sense_roll=roll_of, energy_pool=[int(v) for v in energy_pool()])
                print(f'   seed selection {key}: {len(cands)} candidates, pool {len(pool)} -> {picked} ({rec["seconds"]} s)', flush=True)
        except Exception as exc:  # noqa: BLE001  (the chord-energy pool)
            s['picked'] = energy_pool()
            rec = dict(D=SEED_WRIST, k=SEED_FPS, picked=[int(v) for v in s['picked']],
                       fallback=f'pick failed ({type(exc).__name__}: {str(exc)[:160]}): the chord-energy pool')
            print(f'   seed selection failed ({type(exc).__name__}: {str(exc)[:160]}), the chord-energy pool: {s["picked"]}', flush=True)
        allp = json.loads(record_path.read_text(encoding='utf-8')) if record_path.exists() else {}
        allp[key] = rec
        record_path.write_text(json.dumps(allp, default=float), encoding='utf-8')

    # -- the gripped hand ----------------------------------------------------------------------------------------------
    def close_open_first(self, hc, params):
        """The placed hand gripped (close_grip.close on the pair's painted pads, each joint within CURL_BOUND_DEG); the
        gripping kept for the row's record."""
        # The full pass often starts at exactly the quick pass pose.
        # Keep full precision for the sweep, which uses float64 rotations.
        pose = tuple(np.asarray(params[k], float).tobytes() for k in ('global_orient', 'transl', 'hand_pose'))
        context = params.get('native_smplx_hand')
        if context is None:
            pose += (float(params['scale']), np.asarray(params['betas'], float).tobytes())
        else:
            pose += (bool(params.get('is_rhand', True)), context['gender'], context.get('deformation'),
                     tuple(context['body_betas']))
        if pose in hc.grips:
            hp, curl, why = hc.grips[pose]
        else:
            hp, curl, why = CG.close(hc, params, pins=self.pins)
            hc.grips[pose] = hp, curl, why
        self.closed[_params_key(params)] = (hp, curl, why)
        while len(self.closed) > 256:
            self.closed.pop(next(iter(self.closed)))
        return hp, curl

    def close_pairs(self, params, whole):
        """(params with the other oppositions closed onto chords of their own, the closing's record or None); cached."""
        f_, device = self.cp['field'], self.device
        if self.cp['opp'] is None or f_ is None or not len(f_['idx']) or whole is None:
            return params, None
        key = _params_key(params)
        if key not in self.cp['cache']:
            hp, rec = None, None
            try:
                with torch.no_grad():
                    V_ = placement_forward(params, device)[0]
                which, chords = [], {}
                for gi in range(1, len(self.cp['opp'].groups)):
                    _na, _nb, ca, cb = CO.group_geometry(self.cp['opp'], V_, self.cp['opp'].groups[gi])
                    _a, _b, ci = CO.best_chord(f_, ca.cpu().numpy().astype(float), cb.cpu().numpy().astype(float))
                    chords[gi] = ci
                    if ci['ok']:
                        which.append(gi)
                if which:
                    hp_, info, _tg = CO.close_others(params, self.cp['opp'], f_, J.K.mano_forward, device, select='best',
                                                     bounds=self.cp['bounds'], facing_ref=self.cp['fref'], steps=CP_STEPS, lr=CP_LR,
                                                     which=which, replays=self.cp['replays'], collide=dict(field=whole, w=CP_W, allow=CP_ALLOW_MM * 1e-3),
                                                     fingers=None if self.cp.get('fsc') is None else
                                                     dict(model=self.cp['fsc'], w=CP_FINGERS_W, allow=CP_ALLOW_MM * 1e-3))
                    hp = np.asarray(hp_, np.float32).reshape(np.shape(params['hand_pose']))
                    rec = dict(closed=which, w=CP_W, allow_mm=CP_ALLOW_MM, deepest_mm=info.get('deepest_mm'),
                               **({} if 'finger_mm' not in info else dict(w_fingers=CP_FINGERS_W, finger_mm=info['finger_mm'])),
                               steps=info.get('steps'), pose_change_rad=info.get('pose_change_rad'),
                               held_mm=(info.get('held') or {}).get(0),
                               groups={str(g): dict(chord_mm=(info[g].get('chord') or {}).get('chord_mm'),
                                                    start_off_mm=info[g].get('start_off_mm'), end_off_mm=info[g].get('end_off_mm'))
                                       for g in which if g in info})
                else:
                    rec = dict(closed=[], none={str(g): dict(dist_mm=c['dist_mm'], angle_deg=c['angle_deg']) for g, c in chords.items()})
            except Exception as exc:  # noqa: BLE001  (the placement as placed)
                hp, rec = None, dict(failed=f'{type(exc).__name__}: {str(exc)[:120]}')
            self.cp['cache'][key] = (hp, rec)
            while len(self.cp['cache']) > 4096:
                self.cp['cache'].pop(next(iter(self.cp['cache'])))
        hp, rec = self.cp['cache'][key]
        return (params if hp is None else dict(params, hand_pose=hp)), rec

    def projector(self, part):
        if self.proj.get('part') is not part:
            self.proj.clear(); self.proj.update(part=part, p=PP.Projector(part))
        return self.proj['p']

    # -- the quick pass and the full row ------------------------------------------------------------------------------
    def quick_metrics(self, params, d_free, part, field, exclusion, comfort, side, pins, device, close_fn):
        """The quick pass on the placement with its other oppositions closed, gripped once: placement.quick_metrics,
        the hand-first collisions of the same hand and its palm projection."""
        params, _rec = self.close_pairs(params, field)
        q, V = SC.quick_metrics(params, d_free, part, field, exclusion, comfort, side, pins, device,
                                close_fn=close_fn, gate=self.gate, return_vertices=True)
        F = np.asarray(J.K.mano_faces(params, device))
        if self.hf_tree.get('part') is not part:
            self.hf_tree.clear()
            self.hf_tree.update(part=part, v=(ST.surface_tree(part, device), np.asarray(field.vertices, float),
                                              np.asarray(field.faces, np.int64)))
        tree, OV, OF = self.hf_tree['v']
        m = ST.measure(V, F, OV, OF, part=part, part_tree=tree, device=device)
        q.update(hf_other_mm=m['in_other_mm'], hf_part_mm=m['in_part_mm'])
        if self.palm is not None:
            q['proj_cov'] = round(PP.coverage(self.palm, V, F, self.projector(part))['coverage'], 4)
        return q

    def quick_key(self, q, chord_e):
        """The quick pass's key: placement.quick_key with the hand-first gate and terms and the palm projection."""
        k = SC.quick_key(q, chord_e, self.gate)
        hfo, hfp = float(q.get('hf_other_mm') or 0.), float(q.get('hf_part_mm') or 0.)
        k = (bool(k[0]) or hfo > 2.,) + tuple(k[1:-1]) + (k[-1] + 0.1 * max(0., hfo - 0.75) + PART_IN_HAND_W * max(0., hfp - 1.5),)
        if q.get('proj_cov') is not None:
            k = tuple(k[:-1]) + (k[-1] + PP.energy(q['proj_cov'], PROJECT_W),)
        return k

    def finish_row(self, src, params, d_free, part, exclusion, comfort, side, kind, extra, roll, close_fn):
        """A placement measured in full on its gripped hand with the other oppositions closed (placement_comfort.evaluate,
        slid out up to SLIDE_CAP_MM), with the wrist, the palm projection and the gripping's record."""
        device = self.device
        p0 = params
        params, rec = self.close_pairs(p0, src.get('whole_collision'))
        others_closed, hp_others = params is not p0, params['hand_pose']
        ev, V, F = SF.evaluate(src, close_fn(params), part, exclusion, device)

        def violation(e):
            return (max(0., e['penetration_max_mm'] - 2.) + max(0., -SF.NON_TARGET_TOL_MM - e.get('non_target_clearance_min_mm', 99.))
                    + 0.1 * e['pads_gap_mean_mm'])

        def clear_enough(e):
            return e['penetration_max_mm'] <= 2. and e.get('non_target_clearance_min_mm', 99.) >= -SF.NON_TARGET_TOL_MM
        if not clear_enough(ev):
            best = (violation(ev), None)
            for mm in (1.5, 3.):
                p2 = SF.PG.transform_params(params, 1., np.eye(3), mm * 1e-3 * d_free, device)
                ev2, V2, F2 = SF.evaluate(src, close_fn(p2), part, exclusion, device)
                if violation(ev2) < best[0]:
                    best = (violation(ev2), (p2, dict(ev2, slide_mm=mm), V2, F2))
                if clear_enough(ev2):
                    break
            if best[1] is not None:
                params, ev, V, F = best[1]
        ev['effort'] = round(SF.effort({}, 1.), 3)
        ev['checks_on'] = 'closed hand'
        if comfort is not None:
            with torch.no_grad():
                _vv, jj = placement_forward(params, device)
            ev['comfort_pct'] = comfort(jj.detach().cpu().numpy().reshape(-1, 3), side)
        hand = dict(global_orient=np.asarray(params['global_orient'], float).tolist(), transl=np.asarray(params['transl'], float).tolist())
        if kind == 'regrip':
            hand['hand_pose'] = np.asarray(params['hand_pose'], float).tolist()
        row = dict(roll=roll, kind=kind, **ev, hand=hand, **extra)
        if self.palm is not None:
            c = PP.coverage(self.palm, np.asarray(V, float), np.asarray(F), self.projector(part))
            row['projection'] = dict(coverage=round(c['coverage'], 4), w=PROJECT_W, mode='area',
                                     per_vf={self.palm['vf_names'][k_]: round(v_, 4) for k_, v_ in c['per_vf'].items()})
        row['adapt'] = dict(slide_cap_mm=SLIDE_CAP_MM, bound_deg=CURL_BOUND_DEG, slide_mm=float(ev.get('slide_mm') or 0.))
        cl = self.closed.get(_params_key(params))
        if cl is not None:
            hp_, curl_, why_ = cl
            row['adapt'].update(curl_deg=dict(zip(FINGERS, curl_)), why=dict(zip(FINGERS, why_)),
                                max_turn_deg=float(max(abs(x) for x in curl_)),
                                hand_pose=np.asarray(hp_, float).reshape(-1).round(6).tolist())
        if rec is not None:
            row['close_pairs'] = rec
            if others_closed:
                row['hand_pose_closed'] = np.asarray(hp_others, float).reshape(-1).round(6).tolist()
                row['hand']['hand_pose'] = row['hand_pose_closed']
        return row


def place(stage, out_json, ep_dir, pairs, trace_path, flags):
    """Places each (grasp, side) of `pairs` on the episode's chords; updates out_json (and the trace, the chord field, the
    seed-selection record next to out_json)."""
    out_json, ep_dir = Path(out_json), Path(ep_dir)
    from fulldexart.scene import non_target_contact as NTC
    from fulldexart.grasp_synthesis.other_contact import OtherContact
    device, ep = stage.device, ep_dir.name
    seed_record = out_json.with_name(out_json.name.replace('seats_', 'seedwrist_', 1))
    TR = (json.loads(trace_path.read_text(encoding='utf-8')) if trace_path.exists() else {}) if trace_path else None
    results = json.loads(out_json.read_text(encoding='utf-8')) if out_json.exists() else {}
    surface = None
    for grasp, side in pairs:
        key = f'{ep}::{grasp}::{side}'
        if key in results:
            continue
        try:
            src = stage.fitting_source(ep_dir, grasp, side)
        except Exception as exc:  # noqa: BLE001
            print(ep, grasp, 'fitting_source failed:', type(exc).__name__, str(exc)[:160], flush=True); continue
        part = trimesh.Trimesh(np.asarray(src['collision_vertices']), np.asarray(src['collision_faces']), process=False)
        # the feature part's rigid group (a handle with its door and mounts) is the grasped part: left out of the
        # other-parts field, counted as the part by the hand-first measures (validation_collision.register_group)
        fpid = src['row'].get('feature_pid')
        group = NTC.grasp_group_mesh(ep_dir, fpid, rigid_group=True) if fpid is not None else None
        BC.register_group(part, group)
        exclusion = OtherContact(ep_dir, BC.grasped_mesh(part), src['whole_collision'], device)   # part (+ its group)
        obj_V = np.asarray(src['whole_collision'].vertices, float)          # the hand-first collisions
        obj_F = np.asarray(src['whole_collision'].faces, np.int64)
        part_tree = ST.surface_tree(part, device)
        stage.hf_tree.update(part=part, v=(part_tree, obj_V, obj_F))
        if surface is None:                                       # the part's chords: once per episode
            field = src['whole_collision']
            Vf, Ff, Nf = stage.fine_surface(src['collision_vertices'], src['collision_faces'], field)
            ctx = src.get('articulation_context')
            if ctx is not None:  # the joint supports' reaction to an off-centre pull
                sup = SC.moving_part_support(ep_dir, ctx)
                if sup is not None:
                    ctx = dict(ctx, support=sup)
                    print(f'   joint supports: centre {np.round(sup[0], 3).tolist()}, half span {sup[1] * 1000:.0f} mm', flush=True)
            com, _ = OS.moving_part_com(ep_dir, src)
            cf = dict(chords=dict(), com=com)
            spacing = max(0.006, 0.08 * float(np.linalg.norm(part.extents)))
            surface = stage.chord_energy(cf, ctx, com, N_CHORDS, ep_dir)
            from scipy.spatial import cKDTree
            surface['tree'] = cKDTree(Vf)
            surface['N'] = Nf
            if TR is not None:                           # the trace: the part's chord field, once per episode
                np.savez_compressed(trace_path.with_name(f'{trace_path.stem}.{ep}.chords.npz'), Vf=Vf, Ff=Ff, Nf=Nf,
                                    P=surface['P'], Q=surface['Q'], total=surface['total'], rank=surface['rank'], ok_v=surface['ok_v'],
                                    term_names=np.array(list(surface['terms'])),
                                    terms=np.stack([np.asarray(surface['terms'][t_], float) for t_ in surface['terms']]),
                                    contact_area=surface['contact_area'] if surface.get('contact_area') is not None else np.zeros(0),
                                    picked=np.asarray(surface['picked'], int), n_usable=surface['n_usable'], spacing=spacing,
                                    pick_why=json.dumps({int(k_): v_ for k_, v_ in surface['pick_why'].items()}),
                                    graph=json.dumps({}))
            print(f'== {ep[:44]}: {len(Vf)} surface points, {int(cf["chords"]["ok"].sum())} chords through the part, '
                  f'{len(surface["picked"])} seeds, best chord energy {surface["total"][surface["picked"][0]] if surface["picked"] else 1:.3f}', flush=True)
        try:
            V0, F0, cA, cB, wrist = SF.hand_opposition(src, device)
        except Exception as exc:  # noqa: BLE001
            print(ep, grasp, 'opposition unavailable:', type(exc).__name__, str(exc)[:160], flush=True); continue
        comfort = stage.comfort_scorer(ep_dir)
        stage.seed_pick(surface, comfort, src, (V0, F0, cA, cB, wrist), key, seed_record)
        quick_pins = np.asarray(src['pins'], int)
        feature_axis = np.asarray(src['feature']['axis'], float); feature_axis /= (np.linalg.norm(feature_axis) + 1e-9)
        rows, cache, hands, pending = [], {}, {}, []
        tr, qstash = None, {}
        if TR is not None:
            tr = TR[key] = dict(key=key, flags=flags, hands=dict(seated=_jsonable(src['hand'])), placements=[], chosen=[], search=[])
        hcc = HandContact(part, src['whole_collision'], device, bool(src['hand'].get('is_rhand', side == 'right')), part_tree)
        closer = lambda p_, h=hcc: dict(p_, hand_pose=np.asarray(stage.close_open_first(h, p_)[0], np.float32))  # noqa: E731

        def seat_row(v, kind, sense, roll, s_, Vh, ca, cb, wr, family=None):
            """The seat on vertex v's chord (anchor v -> its opposed point), evaluated and scored."""
            a_, b_ = surface['P'][v], surface['Q'][v]
            ce_ = float(surface['total'][v])
            u_ = (b_ - a_) / np.linalg.norm(b_ - a_)
            d_free_, clear_ = SF.free_direction(src['whole_collision'], 0.5 * (a_ + b_), u_)
            chord_ = dict(p=np.round(a_, 5).tolist(), q=np.round(b_, 5).tolist(), length_mm=round(float(np.linalg.norm(b_ - a_) * 1000), 1),
                          energy=round(ce_, 4), terms={t: round(float(x[v]), 3) for t, x in surface['terms'].items()})
            params, R_s, t_s = SC.place_on_vector(s_, Vh, ca, cb, wr, a_, b_, sense, d_free_, roll, device, return_rt=True)
            row = stage.finish_row(s_, params, d_free_, part, exclusion, comfort, side, kind,
                                dict(family=int(v if family is None else family), hand_key=int(v if family is None else family),
                                     anchor=int(v), chord=chord_, axis_sign=sense,
                                     free_clearance_mm=round(clear_ * 1000, 1), sampler=SAMPLER), float(roll), close_fn=closer)
            row['chord_energy'] = ce_
            row['adhere_mm'] = round(SC.adherence_mm(R_s, t_s, float(row.get('slide_mm') or 0.) * 1e-3 * np.asarray(d_free_, float),
                                                  ca, cb, a_, b_, sense), 2)
            row['adhere_w'] = ADHERE_W
            keep = row.pop('hand_pose_closed', None)    # the other oppositions closed too
            row['hand']['hand_pose'] = np.asarray(s_['hand']['hand_pose'] if keep is None else keep, float).reshape(-1).tolist()
            # the closing's record and the re-grip's clamp of this chord's width (the seat energy's size term)
            if s_.get('closing') is not None:
                row['closing'] = s_['closing']
            if s_.get('size_clamp'):
                row['regrip'] = dict(clamped=s_['size_clamp'])
            row['part_in_hand_w'] = PART_IN_HAND_W
            if surface.get('contact_area') is not None:
                row['contact_area'] = round(float(surface['contact_area'][v]), 4); row['contact_mode'] = surface['contact_mode']
            if surface.get('physics', 'terms').startswith('wrench') and surface.get('n_p') is not None and ctx is not None:
                from fulldexart.grasp_synthesis.wrench_physics import wrench_scores
                sc1, g1, f1, fp1, fq1 = wrench_scores(a_[None], b_[None], surface['n_p'][v][None], surface['n_q'][v][None], ctx,
                                                     mode=surface['physics'][-1], device=device, return_forces=True)
                row['wrench'] = dict(mode=surface['physics'], score=round(float(sc1[0]), 5), G=round(float(g1[0]), 5),
                                     F_net=round(float(f1[0]), 3), f_p=np.round(fp1[0], 4).tolist(), f_q=np.round(fq1[0], 4).tolist())
            h_ = dict(s_['hand'], global_orient=np.asarray(row['hand']['global_orient'], np.float32),
                      transl=np.asarray(row['hand']['transl'], np.float32))
            if row['hand'].get('hand_pose') is not None:
                h_['hand_pose'] = np.asarray(row['hand']['hand_pose'], np.float32)
            with torch.no_grad():
                Vh_ = placement_forward(closer(h_), device)[0].detach().cpu().numpy().astype(float)
            Fh_ = np.asarray(J.K.mano_faces(h_, device))
            # Facing and collision use exactly the same closed hand.
            row['pins_facing_closest'] = row.get('pins_facing')
            row['pins_facing'] = SC.oriented_facing(part, Vh_, Fh_, np.asarray(s_['pins'], int))
            row['facing_mode'] = 'oriented'
            m_ = ST.measure(Vh_, Fh_, obj_V, obj_F, part=part, part_tree=part_tree, device=device)
            row.update(hf=True, hf_other_mm=m_['in_other_mm'], hf_part_mm=m_['in_part_mm'], hf_cuts_other=m_['cuts_other'])
            SC.wrist_fields(row)                    # every term kept apart
            row['seat_terms'], row['seat_gates'] = seat_energy_terms(row, ce_, stage.gate)
            row['seat_energy'] = seat_energy(row, ce_, stage.gate)[-1]
            return row

        def hand_for(cur, v):
            """The hand placed on chord v: the seed's hand of this kind (the refinement moves the chord, not the hand)."""
            return hands[cur['hand_key']][cur['kind']], cur['hand_key']

        def full_fn(cur, v, roll, sense=None):
            try:
                (s_, Vh, ca, cb, wr), hk = hand_for(cur, v)
                return seat_row(v, cur['kind'], cur['axis_sign'] if sense is None else sense, float(roll) % 360., s_, Vh, ca, cb, wr,
                                family=hk)
            except Exception:  # noqa: BLE001
                return None

        def quick_fn(cur, v, roll, sense=None):
            try:
                (s_, Vh, ca, cb, wr), _hk = hand_for(cur, v)
                a_, b_ = surface['P'][v], surface['Q'][v]
                u_ = (b_ - a_) / np.linalg.norm(b_ - a_)
                d_, _c = SF.free_direction(src['whole_collision'], 0.5 * (a_ + b_), u_)
                params, R_q, t_q = SC.place_on_vector(s_, Vh, ca, cb, wr, a_, b_, cur['axis_sign'] if sense is None else sense, d_,
                                                   float(roll), device, return_rt=True)
                qm = stage.quick_metrics(params, d_, part, src['whole_collision'], exclusion, comfort, side, quick_pins, device, closer)
                k_ = stage.quick_key(qm, float(surface['total'][v]))
                if True:
                    adh_ = SC.adherence_mm(R_q, t_q, qm['slide_mm'] * 1e-3 * np.asarray(d_, float), ca, cb, a_, b_,
                                        cur['axis_sign'] if sense is None else sense)
                    k_ = k_[:-1] + (k_[-1] + ADHERE_W * max(0., adh_ - SC.ADHERE_FREE_MM),)
                if surface.get('contact_mode') == 'mult':
                    k_ = k_[:-1] + (k_[-1] - float(np.log(max(float(surface['contact_area'][v]), AREA_MIN))),)
                if tr is not None:                       # the trace: this placed hand, for the explorer
                    se_ = float(cur['axis_sign'] if sense is None else sense)
                    qstash[(int(v), cur['kind'], se_, round(float(roll) % 360., 2), _hk)] = dict(
                        base=(f"{cur['kind']}:{_hk}" if f"{cur['kind']}:{_hk}" in tr['hands']
                              else 'seated' if cur['kind'] == 'seated' else f'regrip:{_hk}'), R=Rot.from_matrix(R_q).as_rotvec().round(6).tolist(),
                        t=np.round(t_q, 6).tolist(), slide_mm=qm['slide_mm'], d=np.round(np.asarray(d_, float), 5).tolist(),
                        pen=qm['penetration_max_mm'], clear=qm['non_target_clearance_min_mm'], pads=qm['pads_gap_mean_mm'],
                        comfort=qm['comfort_pct'], contact_rel=None)
                return k_
            except Exception:  # noqa: BLE001
                return None
        for k in surface['picked']:
            a, b = surface['P'][k], surface['Q'][k]
            ce = float(surface['total'][k])
            u = (b - a) / np.linalg.norm(b - a)
            mid = 0.5 * (a + b)
            d_free, clear = SF.free_direction(src['whole_collision'], mid, u)
            long = feature_axis - (feature_axis @ u) * u
            long = long / np.linalg.norm(long) if np.linalg.norm(long) > 1e-6 else np.cross(u, [0., 0., 1.])
            variants = [('seated', src, V0, cA, cB, wrist)]
            info = None
            try:
                src_rg, info, _cs = SF.regrip_source(ep_dir, grasp, side, src, mid, long, device, cache, thickness=float(np.linalg.norm(b - a)))
                V0r, _F0r, cAr, cBr, wr = SF.hand_opposition(src_rg, device)
                variants.append(('regrip', src_rg, V0r, cAr, cBr, wr))
                if tr is not None:
                    tr['hands'][f'regrip:{k}'] = _jsonable(src_rg['hand'])
            except Exception as exc:  # noqa: BLE001
                print(f'   regrip failed (chord {k}):', type(exc).__name__, str(exc)[:120], flush=True)
            if True:                                     # each hand closed onto this chord's span first
                closed = []
                for kind, s_, Vh, ca, cb, wr in variants:
                    try:
                        length = float(np.linalg.norm(b - a))
                        if s_ is src and length in stage.seed_closings:
                            cl = stage.seed_closings[length]
                        else:
                            cl = SC.close_on_chord(s_, length, device)
                    except Exception as exc:  # noqa: BLE001
                        print(f'   closing failed ({kind}, chord {k}):', type(exc).__name__, str(exc)[:120], flush=True); cl = None
                    if cl is None:
                        closed.append((kind, s_, Vh, ca, cb, wr)); continue
                    s2, info_c = cl
                    # the closing spans any chord; the grasp's annotated size range keeps its say through the seat
                    # energy's size term: the re-grip's clamp of this chord's width (16_lateral, annotated up to
                    # ~21 mm, opened to a 35 mm cross-knob chord the fit could not close: worst pad 7.4 mm)
                    s2 = dict(s2, closing=info_c, size_clamp=SC.squeeze_clamps(info))
                    V2, _F2, ca2, cb2, w2 = SF.hand_opposition(s2, device)
                    closed.append((kind, s2, V2, ca2, cb2, w2))
                    if tr is not None:
                        tr['hands'][f'{kind}:{k}'] = _jsonable(s2['hand'])
                        tr.setdefault('closing', {})[f'{kind}:{k}'] = info_c
                variants = closed
            hands[k] = {kind: (s_, Vh, ca, cb, wr) for kind, s_, Vh, ca, cb, wr in variants}
            for kind, s_, Vh, ca, cb, wr in variants:
                for sense in (1., -1.):
                    for roll in SC.ROLLS:
                        if True:
                            params, R_q, t_q = SC.place_on_vector(s_, Vh, ca, cb, wr, a, b, sense, d_free, float(roll), device, return_rt=True)
                            qm = stage.quick_metrics(params, d_free, part, src['whole_collision'], exclusion, comfort, side,
                                                     quick_pins, device, closer)
                            adh = SC.adherence_mm(R_q, t_q, qm['slide_mm'] * 1e-3 * np.asarray(d_free, float), ca, cb, a, b, sense)
                            if tr is not None:           # the trace: every placement of the quick pass
                                tr['placements'].append(dict(
                                    k=int(k), kind=kind, base=(f'{kind}:{k}' if f'{kind}:{k}' in tr['hands']
                                                               else 'seated' if kind == 'seated' else f'regrip:{k}'), sense=float(sense), adhere_mm=round(adh, 1),
                                    roll=float(roll), R=Rot.from_matrix(R_q).as_rotvec().round(6).tolist(), t=np.round(t_q, 6).tolist(),
                                    slide_mm=qm['slide_mm'], d=np.round(np.asarray(d_free, float), 5).tolist(), pen=qm['penetration_max_mm'],
                                    clear=qm['non_target_clearance_min_mm'], pads=qm['pads_gap_mean_mm'], comfort=qm['comfort_pct'],
                                    **{k_: v_ for k_, v_ in SC.wrist_fields(dict(comfort_pct=qm['comfort_pct'])).items() if k_ != 'comfort_pct'},
                                    chord_energy=round(ce, 4),
                                    contact_proxy=round(float(surface['contact_area'][k]), 4) if surface.get('contact_area') is not None else None))
                            kq = stage.quick_key(qm, ce)
                            kq = kq[:-1] + (kq[-1] + ADHERE_W * max(0., adh - SC.ADHERE_FREE_MM),)   # credited where the hand is
                            if surface.get('contact_mode') == 'mult':     # same scaling as seat_energy
                                kq = kq[:-1] + (kq[-1] - float(np.log(max(float(surface['contact_area'][k]), AREA_MIN))),)
                            pending.append((kq, k, kind, sense, float(roll)))
        if tr is not None:                               # the final quick keys (measured contact scaled above)
            for i_, (p_, (kq_, *_r)) in enumerate(zip(tr['placements'], pending)):
                p_['key'] = [bool(x) for x in kq_[:-1]] + [round(float(kq_[-1]), 4)]
        if pending:
            pending.sort(key=lambda t: t[0])
            per, chosen = {}, []
            for key_, k, kind, sense, roll in pending:
                if len(chosen) >= QUICK:
                    break
                if per.get((k, kind), 0) >= 4:
                    continue
                per[(k, kind)] = per.get((k, kind), 0) + 1
                chosen.append((k, kind, sense, roll))
            if tr is not None:
                pidx = {(p_['k'], p_['kind'], p_['sense'], p_['roll']): i_ for i_, p_ in enumerate(tr['placements'])}
                tr['chosen'] = [pidx.get((int(k), kind, float(sense), float(roll))) for k, kind, sense, roll in chosen]
            for k, kind, sense, roll in chosen:
                s_, Vh, ca, cb, wr = hands[k][kind]
                rows.append(seat_row(k, kind, sense, roll, s_, Vh, ca, cb, wr))
            n_quick = len(pending)
        else:
            n_quick = 0
        rows.sort(key=lambda r: seat_energy(r, r['chord_energy'], stage.gate))
        if rows:
            qf, ff, kw = quick_fn, full_fn, dict(gate=stage.gate)
            have = set()
            for kd in ('seated', 'regrip'):
                top = [r for r in rows if r['kind'] == kd and not r.get('refined_steps')][:1]
                for r in top:
                    if tr is not None:                   # the trace: this search, step by step
                        def qinfo(cur, v, roll, sense, _hf=hand_for):
                            se_ = float(cur['axis_sign'] if sense is None else sense)
                            try:
                                hk_ = _hf(cur, v)[1]
                            except Exception:  # noqa: BLE001
                                return None
                            return qstash.get((int(v), cur['kind'], se_, round(float(roll) % 360., 2), hk_))
                        kw_t = dict(log=tr['search'], qinfo=qinfo)
                    else:
                        kw_t = {}
                    rr = SC.refine_seat(r, qf, ff, surface, Vf, surface['tree'], **kw, **kw_t)
                    key_ = (int(rr['anchor']), round(float(rr['roll']), 1), rr['kind'], float(rr.get('axis_sign') or 1.))
                    if rr.get('refined_steps') and key_ not in have:
                        have.add(key_)
                        rows.append(dict(rr, family=int(rr['anchor']), refined_from=dict(family=r['family'], roll=r['roll'],
                                                                                     seat_energy=r['seat_energy'])))
            rows.sort(key=lambda r: seat_energy(r, r['chord_energy'], stage.gate))
        best = rows[0] if rows else None
        results[key] = dict(current=None, best=best, all=rows, method='opposition-sampled chords (ablation)', sampler=SAMPLER,
                            quick_placements=n_quick, full_placements=len(rows))
        if tr is not None:
            tr.update(n_quick=n_quick, n_rows=len(rows), contact_best_m2=None, refine_mode=REFINE_MODE, refine=True)
            trace_path.write_text(json.dumps(TR, default=float), encoding='utf-8')
        n_ok = sum(1 for r in rows if not any(seat_energy(r, r['chord_energy'], stage.gate)[:4]))
        if best:
            print(f"   {grasp} ({side}): {n_ok}/{len(rows)} pass gates; best {best['kind']} chord {best['family']} sense {best['axis_sign']:+.0f} "
                  f"roll {best['roll']:.0f}: chord {best['chord']['length_mm']} mm E {best['chord_energy']:.3f}, pen {best['penetration_max_mm']} "
                  f"pads {best['pads_gap_mean_mm']} across {(best['opposition'] or {}).get('between')}/{(best['opposition'] or {}).get('n')} "
                  f"comfort {best.get('comfort_pct')} seat E {best['seat_energy']}", flush=True)
        out_json.write_text(json.dumps(results, indent=1, default=float), encoding='utf-8')
    out_json.write_text(json.dumps(results, indent=1, default=float), encoding='utf-8')
    print('wrote', out_json)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description='Grasp placement: seed grasps placed on the grasp chords of the affordance field.')
    p.add_argument('seats', help='SEATS_JSON: the placements per episode::grasp::side (updated in place)')
    p.add_argument('episode', help='the episode folder name under --episodes')
    p.add_argument('--episodes', required=True, help='the episodes folder')
    p.add_argument('--pairs', required=True, help='G:SIDE[,G:SIDE]: the grasps and hand sides to place')
    p.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    p.add_argument('--trace', default=None, help='TRACE_JSON: every placement considered (the chord field next to it)')
    p.add_argument('--placement', choices=('stance_coupled', 'plain'), default='stance_coupled',
                   help="seed selection: per pair at its own stance (stance_coupled) or the episode's seeds at its first-ranked stance (plain)")
    p.add_argument('--gate', choices=('hand_first', 'field'), default='hand_first',
                   help='the other parts: by the hand-first collisions (hand_first) or also by the distance-field clearance (field)')
    p.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = p.parse_args(argv)
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    cfg = config.load(a.config)
    determinism.apply(cfg)
    pairs = [tuple(x.split(':', 1)) for x in a.pairs.split(',') if ':' in x]
    stage = PlacementStage(a.episodes, a.device or cfg.runtime.device, placement=a.placement, gate=a.gate)
    flags = ([f'--pairs={a.pairs}'] + ([f'--trace={a.trace}'] if a.trace else [])
             + ([f'--placement={a.placement}'] if a.placement != 'stance_coupled' else []) + ([f'--gate={a.gate}'] if a.gate != 'hand_first' else []))
    place(stage, Path(a.seats), Path(a.episodes) / a.episode, pairs, Path(a.trace) if a.trace else None, flags)


if __name__ == '__main__':
    main()
