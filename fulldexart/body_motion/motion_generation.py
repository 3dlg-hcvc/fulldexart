"""Body motion generation: one motion for a whole episode (walk in, reach, manipulate, release).

The motion prior draws the motion from sparse conditions: the key body poses, the wrist along the hand path, the feet
and the look. Several motions are drawn and the best one is kept. Inverse kinematics then puts the hand on its path,
keeps the arm clear of the scene, the object and the body, and the head turns to what the hand does.

run(role='plan') draws motions without key body poses; their samples seed the key body poses of run(role='body').
run_client(server, bundle) follows the motion of a body pass with the deformable hand simulation in the loop: the hand
steps frame by frame and the arm follows it.
"""

from __future__ import annotations
from fulldexart import config
from fulldexart.body_motion.options import namespace
from fulldexart.body_motion.part_motion import FOOT_JOINTS, RX, smoothstep, to_subject
from fulldexart.body_motion import posture_data as PD
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R, Slerp
import fulldexart.body_motion.episode_motion as PM
import fulldexart.body_motion.prior_output as RM


class BodyMotionStop(Exception):
    """The body motion of this grasp candidate stops: `status` names the reason, `info` holds its numbers."""

    def __init__(self, status, info=None):
        super().__init__(status)
        self.status = status
        self.info = dict(info or {})


class _Simulation:
    """The running deformable hand simulation, stepped one frame at a time. A request it cannot answer raises RuntimeError."""

    def __init__(self, server):
        self.server = server
        self.ready = self._checked(server.ready)

    @staticmethod
    def _checked(answer):
        if isinstance(answer, dict) and "error" in answer:
            raise RuntimeError(f"the hand simulation stopped: {str(answer['error'])[:300]}")
        return answer

    def step(self, f, palm_T, forearm_T, palm_ref=None, palm_ahead=None, palm_path=None):
        """Frame f at the body's palm and forearm (world, 4x4). palm_ref: the palm on the first contact frame; palm_ahead: the
        next palms; palm_path: the palms of the remaining approach.
        """
        request = dict(
            frame=int(f),
            palm_T_world=np.asarray(palm_T, float).tolist(),
            forearm_T_world=np.asarray(forearm_T, float).tolist(),
        )
        if palm_ref is not None:
            request["palm_ref_T_world"] = np.asarray(palm_ref, float).tolist()
        if palm_ahead is not None:
            request["palm_ahead_T_world"] = [np.asarray(x, float).tolist() for x in palm_ahead]
        if palm_path is not None:
            request["palm_path_T_world"] = [np.asarray(x, float).tolist() for x in palm_path]
        return self._checked(self.server.request(request))

    def plan_approach(self, palms, palm_ref, budget_s):
        """The approach path the hand plans from the body's palms over the approach frames and the first contact palm."""
        return self._checked(
            self.server.request(
                dict(
                    cmd="plan_approach",
                    palms_T_world=[np.asarray(x, float).tolist() for x in palms],
                    palm_ref_T_world=np.asarray(palm_ref, float).tolist(),
                    budget_s=float(budget_s),
                )
            )
        )

    def save(self, out):
        """Writes the record of the simulated frames (report.json, follow.npz) to `out`."""
        return self.server.save(out)


def body_heading(go_z):
    from fulldexart.priors.models.motion_api import heading_tilt_torch

    (head, _) = heading_tilt_torch(torch.tensor(np.asarray(go_z, np.float32).reshape(1, 3)))
    return float(head.reshape(-1)[0])


def heading_of_direction(u_xy):
    from fulldexart.priors.models.fk import orient

    go0 = orient(torch.zeros(1), torch.zeros(1, 2)).numpy()[0]
    f0 = R.from_rotvec(go0).apply([0.0, 0.0, 1.0])
    h = math.atan2(float(u_xy[1]), float(u_xy[0])) - math.atan2(f0[1], f0[0])
    h = wrap_angle(h)
    go = orient(torch.tensor([h], dtype=torch.float32), torch.zeros(1, 2)).numpy()[0]
    fwd = R.from_rotvec(go).apply([0.0, 0.0, 1.0])
    assert fwd[:2] @ np.asarray(u_xy) > 0.99 * np.linalg.norm(u_xy) * np.linalg.norm(fwd[:2]), "heading convention"
    return h


def continuous_headings(heads, h_a):
    (out, prev) = ([], float(h_a))
    for h in heads:
        h = prev + wrap_angle(float(h) - prev)
        out.append(h)
        prev = h
    return out


def start_clearance_predicate(e):
    try:
        import fulldexart.scene.scene_environment_collision as SEC

        if not hasattr(e, "_walk_field"):
            c = np.asarray(e.K[0]["smplx_joints"][0], float)
            lo = np.array([c[0] - 2.2, e.floor, c[2] - 2.2])
            hi = np.array([c[0] + 2.2, e.floor + 2.0, c[2] + 2.2])
            e._walk_field = SEC.build_environment_field(e.E, (lo, hi), device=e.dev, use_cache=True)
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        hs = np.linspace(0.1, 1.6, 8)
        ring = np.stack([np.cos(ang) * 0.3, np.zeros_like(ang), np.sin(ang) * 0.3], 1)
        offs = np.concatenate([ring + np.array([0.0, h, 0.0]) for h in hs] + [np.array([[0.0, h, 0.0]]) for h in hs])

        def ok(p_y):
            pts = np.asarray(p_y, float)[None] + offs
            with torch.no_grad():
                pen = float(
                    e._walk_field.penetration(torch.tensor(pts, dtype=torch.float32, device=e.dev), margin=0.0).max()
                )
            return pen <= 0.003

        return ok
    except Exception as exc:
        print(f"not computed: the clearance at the start of the walk ({type(exc).__name__}: {exc})", flush=True)
        return None


def plan_walk(e, min_walk_m=1.5, end_pelvis_z=None, approach="front", walk_m=None, end_tangent_m=0.0, start_min_m=1.0):
    from fulldexart.body_motion.free_floor import _floor_start_xy, _free_floor_predicate, _plan_room_path_xy
    from fulldexart.scene.room_geometry import room_metadata

    ident = json.loads((e.E / "episode_identity.json").read_text(encoding="utf-8"))
    try:
        scene_metadata = room_metadata(e.E)
    except FileNotFoundError as exc:
        if approach != "floorplan":
            raise
        (scene_metadata, meta_missing) = (None, f"{type(exc).__name__}: {exc}")
    frame = json.loads((e.E / "stage2/manipulation_frame.json").read_text(encoding="utf-8"))
    (cx, cy) = (float(v) for v in frame["room_centroid_bl"])
    to_bl = lambda p_y: (float(p_y[0]) + cx, float(p_y[2]) + cy)
    from_bl = lambda xy: np.array([xy[0] - cx, e.floor, xy[1] - cy])
    stance_y = e.seed["smplx_joints"][0]
    end_xy = (float(end_pelvis_z[0]) + cx, cy - float(end_pelvis_z[1])) if end_pelvis_z is not None else to_bl(stance_y)
    if approach == "floorplan":
        import fulldexart.body_motion.floor_walk_planner as FWP

        go_ = e.K[0]["global_orient"] if getattr(e, "stance_plan_info", None) is not None else e.seed["global_orient"]
        fwd = R.from_rotvec(go_).apply([0.0, 0.0, 1.0])
        for relax in (
            {},
            dict(body_r=0.2, near_m=0.6, start_clear=0.3),
            dict(body_r=0.16, near_m=0.8, start_clear=0.25),
        ):
            (sc, finfo) = FWP.plan(
                e,
                np.array([end_xy[0] - cx, end_xy[1] - cy]),
                -np.array([fwd[0], fwd[2]]),
                walk_m=float(walk_m or min_walk_m),
                end_tangent_m=float(end_tangent_m),
                end_curve="bezier",
                r_min=float(start_min_m),
                **relax,
            )
            if sc is not None:
                finfo = dict(finfo, relaxed=relax or None)
                break
        if sc is not None:
            path_bl = [(float(q[0] + cx), float(q[1] + cy)) for q in sc]
            path_z = np.array([e.to_z(from_bl(q))[:2] for q in path_bl])
            return (
                path_z,
                dict(
                    start_bl=list(path_bl[0]),
                    end_bl=list(end_xy),
                    path_bl=[list(q) for q in path_bl],
                    approach="floorplan",
                    floorplan=finfo,
                ),
            )
        if scene_metadata is None:
            raise FileNotFoundError(
                f"the floor plan found no walk and the front approach needs the room metadata ({meta_missing})"
            )
        approach = "front"
    if approach == "front":
        planned = getattr(e, "stance_plan_info", None) is not None
        backs = []
        for go_ in [e.seed["global_orient"], e.K[0]["global_orient"]] if planned else [e.seed["global_orient"]]:
            fwd = R.from_rotvec(go_).apply([0.0, 0.0, 1.0])
            backs.append(-np.array([fwd[0], fwd[2]]) / (np.hypot(fwd[0], fwd[2]) + 1e-09))
        free = _free_floor_predicate(scene_metadata, ())
        clear = start_clearance_predicate(e) if planned else None
        d0 = float(walk_m or min_walk_m)
        (start_xy, chosen) = (None, None)
        radii = list(np.arange(d0, d0 + 1.01, 0.25))
        turns = [0.0, 15.0, -15.0, 30.0, -30.0]
        sweeps = [(b_, radii, turns) for b_ in backs]
        if planned:
            sweeps.append(
                (backs[-1], list(np.arange(d0 - 0.25, 0.79, -0.25)), turns + [45.0, -45.0, 60.0, -60.0, 90.0, -90.0])
            )
        for back, radii_, turns_ in sweeps:
            if start_xy is not None:
                break
            for r in radii_:
                for turn in turns_:
                    a = math.radians(turn)
                    dirn = np.array(
                        [back[0] * math.cos(a) - back[1] * math.sin(a), back[0] * math.sin(a) + back[1] * math.cos(a)]
                    )
                    cand = (end_xy[0] + r * dirn[0], end_xy[1] + r * dirn[1])
                    if not free(*cand):
                        continue
                    trial = _plan_room_path_xy(
                        cand,
                        end_xy,
                        scene_metadata,
                        scene_metadata.get("room_layout"),
                        skip_object_names=("artiverse_target", ident.get("category") or ""),
                    )
                    length = float(np.sum(np.linalg.norm(np.diff(np.asarray(trial, float), axis=0), axis=1)))
                    if length <= 1.1 * r + 0.05:
                        (start_xy, chosen) = (
                            cand,
                            dict(radius_m=float(r), lateral_deg=float(turn), path_m=round(length, 3)),
                        )
                        break
                if start_xy is not None:
                    break
        if start_xy is None:
            start_xy = _floor_start_xy(scene_metadata, (cx, cy))
            chosen = dict(fallback="planner start")

            def walk_clear(c_):
                L_ = math.hypot(end_xy[0] - c_[0], end_xy[1] - c_[1])
                for u in np.arange(0.0, max(L_ - 0.35, 0.0) + 1e-09, 0.1):
                    q = (
                        c_[0] + (end_xy[0] - c_[0]) * u / max(L_, 1e-09),
                        c_[1] + (end_xy[1] - c_[1]) * u / max(L_, 1e-09),
                    )
                    if not clear(from_bl(q)):
                        return False
                return True

            if clear is not None and (not walk_clear(start_xy)):
                for rr in np.arange(0.1, 2.01, 0.1):
                    found = None
                    for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                        c_ = (start_xy[0] + rr * math.cos(ang), start_xy[1] + rr * math.sin(ang))
                        if math.hypot(c_[0] - end_xy[0], c_[1] - end_xy[1]) >= 0.6 and free(*c_) and walk_clear(c_):
                            found = c_
                            break
                    if found is not None:
                        (start_xy, chosen) = (
                            found,
                            dict(fallback="planner start moved clear of the room", moved_m=round(float(rr), 2)),
                        )
                        break
    else:
        start_xy = _floor_start_xy(scene_metadata, (cx, cy))
        d = math.hypot(start_xy[0] - end_xy[0], start_xy[1] - end_xy[1])
        if d < min_walk_m:
            fwd = R.from_rotvec(e.seed["global_orient"]).apply([0.0, 0.0, 1.0])
            back = -np.array([fwd[0], fwd[2]]) / (np.hypot(fwd[0], fwd[2]) + 1e-09)
            free = _free_floor_predicate(scene_metadata, ())
            for r in np.arange(min_walk_m, min_walk_m + 2.0, 0.25):
                for turn in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0):
                    a = math.radians(turn)
                    dirn = np.array(
                        [back[0] * math.cos(a) - back[1] * math.sin(a), back[0] * math.sin(a) + back[1] * math.cos(a)]
                    )
                    cand = (end_xy[0] + r * dirn[0], end_xy[1] + r * dirn[1])
                    if free(*cand):
                        start_xy = cand
                        break
                else:
                    continue
                break
    path_bl = _plan_room_path_xy(
        start_xy,
        end_xy,
        scene_metadata,
        scene_metadata.get("room_layout"),
        skip_object_names=("artiverse_target", ident.get("category") or ""),
    )
    path_z = np.array([e.to_z(from_bl(p))[:2] for p in path_bl])
    info = dict(start_bl=list(start_xy), end_bl=list(end_xy), path_bl=[list(p) for p in path_bl], approach=approach)
    if approach == "front":
        info["front_approach"] = chosen
    return (path_z, info)


def prefill_detail(e, out, wrists, side, feet, keyframes=None, head=None, gaze_target=None):
    go = torch.tensor(np.asarray(out["global_orient"], np.float32))
    bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
    with torch.no_grad():
        (J, G) = e.nfk(go, bp, rotations=True)
    J = J.numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
    G = G.numpy()
    fr = list(wrists["frames"])
    wj = PM.WRIST_JOINT[side]
    pos = np.linalg.norm(J[fr, wj] - np.asarray(wrists[side]), axis=-1) * 1000
    Rt = np.asarray(wrists[f"{side}_rot"], np.float64)
    ok_r = ~np.isnan(Rt.reshape(len(Rt), -1)).any(1)
    fr_r = [f for (f, k) in zip(fr, ok_r) if k]
    rot = (
        np.degrees(np.linalg.norm(R.from_matrix(np.einsum("fij,fkj->fik", G[fr_r, wj], Rt[ok_r])).as_rotvec(), axis=-1))
        if fr_r
        else np.zeros(1)
    )
    out_ = dict(
        wrist_pos_miss_mm=dict(mean=float(pos.mean()), max=float(pos.max()), worst_frame=int(fr[int(pos.argmax())])),
        wrist_rot_miss_deg=dict(
            mean=float(rot.mean()),
            max=float(rot.max()),
            worst_frame=int(fr_r[int(rot.argmax())]) if fr_r else None,
            frames=len(fr_r),
        ),
    )
    if feet is not None:
        for k_, s_ in ((7, "left"), (8, "right")):
            if feet.get(s_) is not None:
                d = np.linalg.norm(J[feet["frames"], k_] - np.asarray(feet[s_]), axis=-1) * 1000
                out_[f"{s_}_ankle_miss_mm"] = dict(mean=float(d.mean()), max=float(d.max()))
    if head is not None and gaze_target is not None and (len(head["frames"]) > 0):
        fr = list(head["frames"])
        fwd = G[fr, 15] @ np.array([0.0, 0.0, 1.0])
        look = np.asarray(gaze_target, np.float64)[None] - J[fr, 15]
        look = look / (np.linalg.norm(look, axis=1, keepdims=True) + 1e-12)
        ang = np.degrees(np.arccos(np.clip((fwd * look).sum(1), -1, 1)))
        out_["gaze_miss_deg"] = dict(mean=float(ang.mean()), max=float(ang.max()), frames=len(fr))
    if keyframes is not None:
        for i, f in enumerate(keyframes["frames"]):
            with torch.no_grad():
                Jk = e.nfk(
                    torch.tensor(np.asarray(keyframes["global_orient"][i], np.float32)[None]),
                    torch.tensor(np.asarray(keyframes["body_pose"][i], np.float32).reshape(1, 21, 3)),
                ).numpy()[0]
            Jk = Jk + np.asarray(keyframes["pelvis"][i], np.float32)[None]
            d = np.linalg.norm(J[f] - Jk, axis=-1) * 1000
            d[[10, 11]] = 0.0
            out_[f"keyframe_{f}_miss"] = dict(
                joints_max_mm=float(d.max()),
                joints_mean_mm=float(d.mean()),
                pelvis_mm=float(np.linalg.norm(np.asarray(out["pelvis"][f]) - keyframes["pelvis"][i]) * 1000),
                root_deg=float(
                    np.degrees(
                        (
                            R.from_rotvec(np.asarray(out["global_orient"][f]))
                            * R.from_rotvec(keyframes["global_orient"][i]).inv()
                        ).magnitude()
                    )
                ),
            )
    return out_


def relaxed_arms(body_pose, shoulder_deg=86.0):
    bp = np.asarray(body_pose, np.float64).reshape(21, 3).copy()
    (sh, el) = (math.radians(shoulder_deg), math.radians(14.0))
    bp[12] = bp[13] = 0.0
    bp[19] = bp[20] = 0.0
    bp[15] = [0.0, 0.0, -sh]
    bp[16] = [0.0, 0.0, sh]
    bp[17] = [0.0, -el, 0.0]
    bp[18] = [0.0, el, 0.0]
    return bp


def free_arm_select(e, st, d, part_T, prior, swings=(-30, -20, -10, 0, 10, 20, 30)):
    import fulldexart.scene.scene_occupancy as SO
    from fulldexart.body_motion.body_self_collision import BodySelfCollision

    side_free = "left" if e.side == "right" else "right"
    rows = [12, 15, 17, 19] if side_free == "left" else [13, 16, 18, 20]
    bp0 = np.asarray(st["body_pose"], np.float64).reshape(21, 3)
    cands = [("program", bp0[rows].copy())]
    swings = tuple(sorted(set(swings) | set(range(-90, 31, 15))))
    for sh in (76.0, 70.0):
        rel = relaxed_arms(bp0, shoulder_deg=sh)
        for th in swings:
            r_ = rel[rows].copy()
            r_[1] = (R.from_euler("x", th, degrees=True) * R.from_rotvec(rel[rows[1]])).as_rotvec()
            cands.append((f"relaxed{sh:.0f}_swing{th:+d}", r_))
    states = []
    for _, r_ in cands:
        bp = bp0.copy()
        bp[rows] = r_
        states.append(dict(st, body_pose=bp.reshape(63).astype(np.float32)))
    (V, J) = e.fk(states)
    V = np.asarray(V, np.float64)
    dom = e.model.lbs_weights.detach().argmax(1).cpu().numpy()
    (sh_j, el_j, wr_j) = (16, 18, 20) if side_free == "left" else (17, 19, 21)
    fg = list(range(25, 40)) if side_free == "left" else list(range(40, 55))
    ids = np.nonzero(np.isin(dom, [sh_j, el_j, wr_j] + fg))[0]
    P = V[:, ids].reshape(-1, 3)
    (lo, hi) = (P.min(0) - 0.3, P.max(0) + 0.3)
    sdf = SO.SceneSDF(SO.episode_solids(e.E, lo, hi, part_T=part_T, leg_fill=e.leg_fill), e.floor, lo, hi, pitch=0.01, build_device=e.dev)
    with torch.no_grad():
        dsc = sdf(torch.tensor(P, dtype=torch.float32)).cpu().numpy().reshape(len(cands), -1)
    pen = (np.clip(-dsc, 0.0, None) * 100) ** 2
    (pen_s, pen_max) = (pen.sum(1) / max(1, len(ids)) * 100.0, np.clip(-dsc, 0.0, None).max(1) * 1000)
    sc = BodySelfCollision(e.model, e.betas, device="cpu", deterministic=e.deterministic)
    arms_ = {"left": ("l_arm_upper", "l_arm_lower", "l_hand"), "right": ("r_arm_upper", "r_arm_lower", "r_hand")}[
        side_free
    ]
    keep = [
        i
        for (i, (a_, b_)) in enumerate(sc.pairs)
        if a_ in arms_
        and b_ in ("torso", "l_leg_upper", "r_leg_upper")
        or (b_ in arms_ and a_ in ("torso", "l_leg_upper", "r_leg_upper"))
    ]
    with torch.no_grad():
        dp = sc.penetration_depths(torch.tensor(V, dtype=torch.float32), keep) * 100
        self_s = dp.topk(min(8, dp.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1).cpu().numpy()
        pst = [e.prior_state(dict(s_, smplx_joints=J[k]), d) for (k, s_) in enumerate(states)]
        goz = torch.tensor(np.stack([p_["global_orient"] for p_ in pst]), dtype=torch.float32)
        bpz = torch.tensor(np.stack([np.asarray(p_["body_pose"], np.float32).reshape(63) for p_ in pst]))
        hh = torch.tensor(np.array([[p_["pelvis"][2]] for p_ in pst], np.float32))
        ctx = torch.tensor(np.repeat(np.asarray(e.ctx, np.float32)[None], len(pst), 0))
        nll = prior.energy(goz, bpz, hh, ctx).cpu().numpy()
    Jn = np.asarray(J, np.float64)
    (ua_, fa_) = (Jn[:, el_j] - Jn[:, sh_j], Jn[:, wr_j] - Jn[:, el_j])
    hang = 1 - -ua_[:, 1] / np.linalg.norm(ua_, axis=1) + (1 - -fa_[:, 1] / np.linalg.norm(fa_, axis=1))
    score = nll + 10.0 * pen_s + 10.0 * self_s + 10.0 * hang
    k = int(np.argmin(score))
    out = dict(states[k], smplx_vertices=V[k].astype(np.float32), smplx_joints=np.asarray(J[k], np.float32))
    info = dict(
        chosen=cands[k][0],
        program=dict(
            nll=round(float(nll[0]), 2), scene_mm=round(float(pen_max[0]), 1), self_cm2=round(float(self_s[0]), 2)
        ),
        best=dict(
            nll=round(float(nll[k]), 2),
            scene_mm=round(float(pen_max[k]), 1),
            self_cm2=round(float(self_s[k]), 2),
            hang=round(float(hang[k]), 3),
        ),
        program_hang=round(float(hang[0]), 3),
    )
    return (out, info)


def free_arm_world(e, keys, ref=None, keep_own=False):
    import fulldexart.body_motion.recorded_idle_arms as FAC
    import fulldexart.scene.scene_occupancy as SO
    from fulldexart.body_motion.body_self_collision import BodySelfCollision

    side_free = "left" if e.side == "right" else "right"
    rows = [12, 15, 17, 19] if side_free == "left" else [13, 16, 18, 20]
    Rm = lambda v: R.from_rotvec(np.asarray(v, np.float64)).as_matrix()
    sts = [k_[0] for k_ in keys]
    nk = len(sts)
    (_, J0) = e.fk([dict(s_, body_pose=np.asarray(s_["body_pose"], np.float32).reshape(63)) for s_ in sts])
    J0 = np.asarray(J0, np.float64)
    q_ref_ = None
    if ref is not None:
        (_, Jr_) = e.fk([dict(ref, body_pose=np.asarray(ref["body_pose"], np.float32).reshape(63))])
        Jr_ = np.asarray(Jr_, np.float64)[0]
        (wj_r, sj_r, o_r) = (20, 16, 1.0) if side_free == "left" else (21, 17, -1.0)
        l_r = Jr_[16] - Jr_[17]
        l_r[1] = 0.0
        l_r /= max(float(np.linalg.norm(l_r)), 1e-09)
        f_r = np.cross(l_r, np.array([0.0, 1.0, 0.0]))
        d_r = Jr_[wj_r] - Jr_[sj_r]
        q_ref_ = np.array([d_r @ l_r * o_r, d_r[1], d_r @ f_r])
    (tr, tgt) = ([], [])
    for k_, s_ in enumerate(sts):
        bp = np.asarray(s_["body_pose"], np.float64).reshape(21, 3)
        G3 = Rm(s_["global_orient"]) @ Rm(bp[2]) @ Rm(bp[5]) @ Rm(bp[8])
        l_ = G3[:, 0].copy()
        l_[1] = 0.0
        l_ /= max(float(np.linalg.norm(l_)), 1e-09)
        tr.append((G3, bp, R.from_euler("y", float(np.arctan2(l_[0], l_[2])) - np.pi / 2).as_matrix()))
        (p_, q_) = FAC.features(J0[k_])
        tgt.append(dict(FAC.target(p_, q_, q_ref=q_ref_), pitch=p_, knee=q_))

    def own_hangs():
        (wj_, sj_) = (20, 16) if side_free == "left" else (21, 17)
        for k_, t_ in enumerate(tgt):
            d_ = J0[k_, wj_] - J0[k_, sj_]
            if 1.0 + d_[1] / max(float(np.linalg.norm(d_)), 1e-09) > FAC.hang_median(t_["pitch"], t_["knee"]):
                return False
        return True

    def arm(k_, c):
        (G3, _, Y) = tr[k_]
        t = tgt[k_]
        Sw = R.from_euler("x", -c[2], degrees=True) * R.from_euler("z", c[0], degrees=True)
        (col, sh, el, wr) = (
            t["collar"],
            Sw * t["shoulder"],
            t["elbow"] * R.from_euler("y", -c[1], degrees=True),
            t["wrist"],
        )
        if side_free == "right":
            (col, sh, el, wr) = (FAC.mirrored(col), FAC.mirrored(sh), FAC.mirrored(el), FAC.mirrored(wr))
        return np.stack(
            [
                col.as_rotvec(),
                R.from_matrix((G3 @ col.as_matrix()).T @ Y @ sh.as_matrix()).as_rotvec(),
                el.as_rotvec(),
                wr.as_rotvec(),
            ]
        )

    cands = sorted(
        (
            (int(o_), int(b_), int(s_))
            for o_ in (0, 10, 20, 30)
            for b_ in (0, 15, 30, 45)
            for s_ in (0, 10, -10, 20, -20)
        ),
        key=lambda c: (abs(c[0]) + abs(c[1]) + abs(c[2]), abs(c[2]), c),
    )
    (sh_j, el_j, wr_j) = (16, 18, 20) if side_free == "left" else (17, 19, 21)
    fg = list(range(25, 40)) if side_free == "left" else list(range(40, 55))
    dom = e.model.lbs_weights.detach().argmax(1).cpu().numpy()
    ids = np.nonzero(np.isin(dom, [sh_j, el_j, wr_j] + fg))[0]
    sdfs = []
    for k_, (_, pT) in enumerate(keys):
        (lo, hi) = (J0[k_, sh_j] - 1.0, J0[k_, sh_j] + 1.0)
        sdfs.append(
            SO.SceneSDF(SO.episode_solids(e.E, lo, hi, part_T=pT, leg_fill=e.leg_fill), e.floor, lo, hi, pitch=0.01, build_device=e.dev)
        )
    sc = BodySelfCollision(e.model, e.betas, device="cpu", deterministic=e.deterministic)
    arms_ = {"left": ("l_arm_upper", "l_arm_lower", "l_hand"), "right": ("r_arm_upper", "r_arm_lower", "r_hand")}[
        side_free
    ]
    keep = [
        i
        for (i, (a_, b_)) in enumerate(sc.pairs)
        if a_ in arms_
        and b_ in ("torso", "l_leg_upper", "r_leg_upper")
        or (b_ in arms_ and a_ in ("torso", "l_leg_upper", "r_leg_upper"))
    ]
    (best, seen) = (None, 0)
    if keep_own and own_hangs():
        (V, J) = e.fk([dict(s_, body_pose=np.asarray(s_["body_pose"], np.float32).reshape(63)) for s_ in sts])
        V = np.asarray(V, np.float64)
        scn = np.zeros(nk)
        for k_ in range(nk):
            with torch.no_grad():
                scn[k_] = float(
                    np.clip(-sdfs[k_](torch.tensor(V[k_, ids], dtype=torch.float32)).cpu().numpy(), 0.0, None).max()
                    * 1000
                )
                scn[k_] = max(scn[k_], (float(e.floor) - float(V[k_, ids, 1].min())) * 1000)
        with torch.no_grad():
            slf = (
                (sc.penetration_depths(torch.tensor(V, dtype=torch.float32), keep).amax((1, 2)) * 1000).cpu().numpy()
            )
        if (scn <= 5.0).all() and (slf <= 10.0).all():
            return (
                [tr[k_][1][rows].copy() for k_ in range(nk)],
                dict(
                    kept_own=True,
                    clear=True,
                    scene_mm=[round(float(x_), 1) for x_ in scn],
                    self_mm=[round(float(x_), 1) for x_ in slf],
                    trunk_pitch=[round(t_["pitch"], 1) for t_ in tgt],
                    knee=[round(t_["knee"], 1) for t_ in tgt],
                ),
            )
    for i0 in range(0, len(cands), 12):
        cs = cands[i0 : i0 + 12]
        poses = []
        for c in cs:
            for k_, s_ in enumerate(sts):
                b2 = tr[k_][1].copy()
                b2[rows] = arm(k_, c)
                poses.append(dict(s_, body_pose=b2.reshape(63).astype(np.float32)))
        (V, J) = e.fk(poses)
        V = np.asarray(V, np.float64)
        J = np.asarray(J, np.float64)
        scn = np.zeros((len(cs), nk))
        for k_ in range(nk):
            P = V[k_::nk][:, ids].reshape(-1, 3)
            with torch.no_grad():
                dsc = sdfs[k_](torch.tensor(P, dtype=torch.float32)).cpu().numpy().reshape(len(cs), -1)
            scn[:, k_] = (
                np.maximum(np.clip(-dsc, 0.0, None).max(1), float(e.floor) - P.reshape(len(cs), -1, 3)[:, :, 1].min(1))
                * 1000
            )
        with torch.no_grad():
            slf = (
                (sc.penetration_depths(torch.tensor(V, dtype=torch.float32), keep).amax((1, 2)) * 1000)
                .cpu()
                .numpy()
                .reshape(len(cs), nk)
            )
        seen += len(cs)
        ok = (scn <= 5.0).all(1) & (slf <= 10.0).all(1)
        cost = (scn**2 + slf**2).sum(1)
        i_ = int(np.argmax(ok)) if ok.any() else int(np.argmin(cost))
        if best is None or ok[i_] or cost[i_] < best["cost"]:
            best = dict(
                c=cs[i_],
                clear=bool(ok[i_]),
                cost=float(cost[i_]),
                scene=scn[i_],
                self_=slf[i_],
                J=J[i_ * nk : (i_ + 1) * nk],
            )
        if best["clear"]:
            break
    c = best["c"]
    Jb = best["J"]
    (ua_, fa_) = (Jb[:, el_j] - Jb[:, sh_j], Jb[:, wr_j] - Jb[:, el_j])
    hang = 1 + ua_[:, 1] / np.linalg.norm(ua_, axis=1) + (1 + fa_[:, 1] / np.linalg.norm(fa_, axis=1))
    return (
        [arm(k_, c) for k_ in range(nk)],
        dict(
            out_deg=c[0],
            bend_deg=c[1],
            swing_deg=c[2],
            clear=best["clear"],
            tried=seen,
            scene_mm=[round(float(x_), 1) for x_ in best["scene"]],
            self_mm=[round(float(x_), 1) for x_ in best["self_"]],
            hang=[round(float(x_), 3) for x_ in hang],
            trunk_pitch=[round(t_["pitch"], 1) for t_ in tgt],
            knee=[round(t_["knee"], 1) for t_ in tgt],
            n_eff=[round(t_["n_eff"]) for t_ in tgt],
        ),
    )


def clear_relaxed_shoulder(e):
    import torch
    from fulldexart.body_motion.body_self_collision import BodySelfCollision

    sc = BodySelfCollision(e.model, e.betas, device="cpu", deterministic=e.deterministic)
    keep = [
        i
        for (i, (a_, b_)) in enumerate(sc.pairs)
        if a_ in ("l_arm_upper", "l_arm_lower", "l_hand", "r_arm_upper", "r_arm_lower", "r_hand")
        and b_ in ("torso", "l_leg_upper", "r_leg_upper")
        or (
            b_ in ("l_arm_upper", "l_arm_lower", "l_hand", "r_arm_upper", "r_arm_lower", "r_hand")
            and a_ in ("torso", "l_leg_upper", "r_leg_upper")
        )
    ]
    angles = list(np.arange(86.0, 50.0 - 1e-09, -2.0))
    states = [
        dict(e.seed, body_pose=relaxed_arms(e.seed["body_pose"], shoulder_deg=float(d)).reshape(63).astype(np.float32))
        for d in angles
    ]
    (V, _) = e.fk(states)
    with torch.no_grad():
        pen = sc.penetration_depths(torch.tensor(np.asarray(V, np.float32)), keep).amax(-1).amax(-1).numpy() * 1000
    ok = [d for (d, p_) in zip(angles, pen) if p_ < 1.0]
    chosen = float(ok[0]) if ok else float(angles[int(np.argmin(pen))])
    return (
        chosen,
        dict(
            chosen_deg=chosen,
            penetration_mm={f"{d:.0f}": round(float(p_), 1) for (d, p_) in zip(angles, pen)},
            tol_mm=1.0,
            cleared=bool(ok),
        ),
    )


def head_with_pitch(Rm, pitch):
    f = Rm[:, 2]
    yaw = math.atan2(float(f[1]), float(f[0]))

    def no_roll(fwd):
        z_ = fwd / np.linalg.norm(fwd)
        y_ = np.array([0.0, 0.0, 1.0]) - z_[2] * z_
        y_ /= max(np.linalg.norm(y_), 1e-09)
        return np.stack([np.cross(y_, z_), y_, z_], 1)

    delta = no_roll(f).T @ Rm
    f2 = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    return no_roll(f2) @ delta


def head_pitch(Rm):
    return math.asin(float(np.clip(Rm[2, 2], -1.0, 1.0)))


def settle_release(seq, f_o, F, n_add, hold=0):
    T_src = F - 1 - f_o
    T_new = T_src + n_add
    T_w = max(T_new - int(hold), T_src)
    r = min(T_w / T_src, 3.0)
    t = np.clip(np.arange(T_new + 1, dtype=np.float64) / T_w, 0.0, 1.0)
    q = np.clip(r * t + (3 - 2 * r) * t**2 + (r - 2) * t**3, 0.0, 1.0)
    src = f_o + T_src * q
    i0 = np.clip(np.floor(src).astype(int), f_o, F - 1)
    i1 = np.minimum(i0 + 1, F - 1)
    w = (src - i0)[:, None]

    def slerp_rv(rv, lo, hi, w_):
        (R0, R1) = (R.from_rotvec(rv[lo]), R.from_rotvec(rv[hi]))
        return (R0 * R.from_rotvec((R0.inv() * R1).as_rotvec() * w_)).as_rotvec()

    go = np.asarray(seq["global_orient"], np.float64).reshape(F, 3)
    bp = np.asarray(seq["body_pose"], np.float64).reshape(F, 21, 3)
    pel = np.asarray(seq["pelvis"], np.float64).reshape(F, 3)
    go_t = slerp_rv(go, i0, i1, w)
    bp_t = np.stack([slerp_rv(bp[:, j], i0, i1, w) for j in range(21)], 1)
    pel_t = pel[i0] * (1.0 - w) + pel[i1] * w
    Fn = F + n_add
    return {
        "global_orient": np.concatenate([go[:f_o], go_t])
        .astype(np.float32)
        .reshape((Fn,) + np.asarray(seq["global_orient"]).shape[1:]),
        "body_pose": np.concatenate([bp[:f_o], bp_t])
        .astype(np.float32)
        .reshape((Fn,) + np.asarray(seq["body_pose"]).shape[1:]),
        "pelvis": np.concatenate([pel[:f_o], pel_t])
        .astype(np.float32)
        .reshape((Fn,) + np.asarray(seq["pelvis"]).shape[1:]),
    }


def look_above(p, t, fw, deg):
    v = np.asarray(t, np.float64) - np.asarray(p, np.float64)
    L = float(np.linalg.norm(v))
    h = float(np.hypot(v[0], v[1]))
    pitch = math.atan2(-v[2], h)
    if pitch <= 0.0 or L < 1e-06:
        return np.asarray(t, np.float64)
    n = (
        v[:2] / h
        if h > 0.001
        else np.asarray(fw, np.float64)[:2] / max(float(np.linalg.norm(np.asarray(fw, np.float64)[:2])), 1e-09)
    )
    p2 = max(pitch - math.radians(float(deg)), 0.0)
    return np.asarray(p, np.float64) + L * np.array([math.cos(p2) * n[0], math.cos(p2) * n[1], -math.sin(p2)])


def gaze_post_pitch(
    e,
    a,
    prior,
    seq,
    target,
    f_end,
    dev,
    pct_gate=95.0,
    mode="pitch",
    eye_deg=0.0,
    ease_out=None,
    eye_share=0.0,
    neck_max=0.0,
    eye_phase=None,
    hold_end=False,
    above_deg=0.0,
):
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    go = np.asarray(seq["global_orient"], np.float64).reshape(-1, 3)
    pel = np.asarray(seq["pelvis"], np.float64).reshape(-1, 3)
    F = len(go)
    bp3 = np.asarray(seq["body_pose"], np.float64).reshape(F, 21, 3).copy()
    with torch.no_grad():
        J = (
            e.nfk(torch.tensor(go, dtype=torch.float32), torch.tensor(bp3, dtype=torch.float32))
            .numpy()
            .astype(np.float64)
            + pel[:, None]
        )
    G0 = R.from_rotvec(go)
    G9 = G0 * R.from_rotvec(bp3[:, 2]) * R.from_rotvec(bp3[:, 5]) * R.from_rotvec(bp3[:, 8])
    G12 = G9 * R.from_rotvec(bp3[:, 11])
    G15 = (G12 * R.from_rotvec(bp3[:, 14])).as_matrix()
    tgt_ = np.asarray(target, np.float64)
    tg_all = np.repeat(tgt_.reshape(1, 3), F, 0) if tgt_.size == 3 else tgt_.reshape(F, 3)
    fr = np.arange(1, min(int(f_end), F - 1 if hold_end else F - 2) + 1)
    k_in = 0 if a.role == "plan" else 45
    dp = np.zeros(F)
    ease = np.ones(F)
    Rt_all = np.repeat(np.eye(3)[None], F, 0)
    from scipy.spatial.transform import Slerp as _SlerpE

    for f in fr:
        fw = G0[f].apply([0.0, 0.0, 1.0])
        fw[2] = 0.0
        tg_f = tg_all[f]
        if above_deg > 0:
            eye_f = J[f, 15] + G15[f] @ np.array([0.0, 0.06, 0.09])
            tg_f = J[f, 15] + (look_above(eye_f, tg_all[f], fw, above_deg) - eye_f)
        R_t = look_rotation(
            J[f, 15],
            tg_f,
            fw / max(np.linalg.norm(fw), 1e-09),
            cone_deg=70.0,
            bound_deg=gaze_bound_of(a),
            steep=(0.2, 0.5) if a.role == "plan" else (0.1, 0.3),
        )
        if eye_deg > 0:
            R_full_ = R_t
            G9m_ = G9[f].as_matrix()
            cth_ = float(np.clip(np.dot(G9m_[:, 2], R_t[:, 2]), -1.0, 1.0))
            th_ = math.acos(cth_)
            e_ = math.radians(eye_deg)
            if eye_share > 0:
                e_ = min(e_, eye_share * th_)
            if th_ <= e_ + 1e-09:
                R_t = G9m_
            else:
                fr_ = (th_ - e_) / th_
                if neck_max > 0:
                    fr_ = min(fr_, math.radians(neck_max) / th_)
                R_t = _SlerpE([0.0, 1.0], R.from_matrix(np.stack([G9m_, R_t])))([fr_]).as_matrix()[0]
            if eye_phase is not None:
                w_e = 1.0 - smoothstep(
                    float(np.clip((f - eye_phase[0]) / max(eye_phase[1] - eye_phase[0], 1), 0.0, 1.0))
                )
                if w_e < 1.0:
                    R_t = _SlerpE([0.0, 1.0], R.from_matrix(np.stack([R_full_, R_t])))([w_e]).as_matrix()[0]
        Rt_all[f] = R_t
        dp[f] = head_pitch(R_t) - head_pitch(G15[f])
        if k_in > 0:
            ease[f] = smoothstep(float(np.clip(f / k_in, 0.0, 1.0)))
            dp[f] *= ease[f]
    from scipy.spatial.transform import Slerp as _Slerp

    cap_ = math.radians(0.0 if a.role == "plan" else 90.0)

    def posed(f, al):
        if mode == "look":
            w_ = float(al * ease[f])
            if cap_ > 0:
                th_ = float(np.linalg.norm(R.from_matrix(Rt_all[f] @ G15[f].T).as_rotvec()))
                if th_ * w_ > cap_:
                    w_ = cap_ / max(th_, 1e-09)
                w_ *= float(np.clip((math.radians(175.0) - th_) / math.radians(25.0), 0.0, 1.0))
            Rn = _Slerp([0.0, 1.0], R.from_matrix(np.stack([G15[f], Rt_all[f]])))([w_]).as_matrix()[0]
        else:
            Rn = head_with_pitch(G15[f], head_pitch(G15[f]) + al * dp[f])
        Q = R.from_matrix(Rn @ G15[f].T)
        Qn = R.from_rotvec(0.5 * Q.as_rotvec())
        G12n = Qn * G12[f]
        return ((G9[f].inv() * G12n).as_rotvec(), (G12n.inv() * R.from_matrix(Rn)).as_rotvec())

    names = list(prior.block_names)
    jb = names.index("neck_head")
    prior.to(dev)
    ctx_ = torch.tensor(np.asarray(e.ctx, np.float32)[None], device=dev)
    pct = np.zeros((F, 6))
    for k, al in enumerate((0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
        bpk = bp3.copy()
        for f in fr:
            (bpk[f, 11], bpk[f, 14]) = posed(f, al)
        with torch.no_grad():
            S = prior.block_scores(
                torch.tensor(go, dtype=torch.float32, device=dev),
                torch.tensor(bpk.reshape(F, 63), dtype=torch.float32, device=dev),
                torch.tensor(pel[:, 2], dtype=torch.float32, device=dev),
                ctx_.expand(F, -1),
            )
            pct[:, k] = prior.percentiles(S, kind="fixed")[:, jb].cpu().numpy()
    prior.to("cpu")
    ok = pct <= np.maximum(pct_gate, pct[:, :1])
    a_star = np.array(
        [max([al for (al, o_) in zip((0.0, 0.2, 0.4, 0.6, 0.8, 1.0), ok[f]) if o_], default=0.0) for f in range(F)]
    )
    a_star[[i for i in range(F) if i not in set(fr.tolist())]] = 0.0
    a_s = np.clip(gaussian_filter1d(minimum_filter1d(a_star, 7), 3.0), 0.0, 1.0)
    if ease_out is not None:
        (e0_, e1_) = (int(ease_out[0]), int(ease_out[1]))
        for f in range(max(e0_, 0), F):
            a_s[f] *= 1.0 - smoothstep(float(np.clip((f - e0_) / max(e1_ - e0_, 1), 0.0, 1.0)))
    out_bp = bp3.copy()
    for f in fr:
        (out_bp[f, 11], out_bp[f, 14]) = posed(f, a_s[f])
    miss = lambda Gm: np.degrees(
        np.abs(np.array([head_pitch(Gm[f]) for f in fr]) - np.array([head_pitch(G15[f]) + dp[f] for f in fr]))
    )
    G15n = (G9 * R.from_rotvec(out_bp[:, 11]) * R.from_rotvec(out_bp[:, 14])).as_matrix()
    look_miss = lambda Gm: np.degrees(
        np.arccos(np.clip(np.einsum("fi,fi->f", Gm[fr][:, :, 2], Rt_all[fr][:, :, 2]), -1.0, 1.0))
    )
    info = dict(
        frames=[int(fr[0]), int(fr[-1])] if len(fr) else None,
        pct_gate=pct_gate,
        neck_share=0.5,
        mode=mode,
        look_miss_deg=dict(
            before_mean=round(float(look_miss(G15).mean()), 1),
            after_mean=round(float(look_miss(G15n).mean()), 1),
            after_max=round(float(look_miss(G15n).max()), 1),
        ),
        missing_pitch_deg=dict(
            mean=round(float(np.degrees(np.abs(dp[fr])).mean()), 1),
            max=round(float(np.degrees(np.abs(dp[fr])).max()), 1),
        ),
        applied_fraction=dict(mean=round(float(a_s[fr].mean()), 2), min=round(float(a_s[fr].min()), 2)),
        pitch_miss_after_deg=dict(mean=round(float(miss(G15n).mean()), 1), max=round(float(miss(G15n).max()), 1)),
        neck_head_pct=dict(
            before_mean=round(float(pct[fr, 0].mean()), 1),
            before_max=round(float(pct[fr, 0].max()), 1),
            full_mean=round(float(pct[fr, -1].mean()), 1),
            full_max=round(float(pct[fr, -1].max()), 1),
        ),
        gated_frames=int((a_star[fr] < 1.0).sum()),
    )
    return (out_bp.reshape(F, 63).astype(np.float32), info)


def head_share_pitch(Rm):
    pit = head_pitch(Rm)
    return head_with_pitch(Rm, math.copysign(max(abs(pit) - math.radians(30.0), 0.0), pit))


def gaze_bound_of(a):
    v = "40,70" if a.role != "plan" else ""
    if not v:
        return None
    return tuple((float(x) for x in str(v).split(",")))


def look_rotation(position, target, forward=None, shape=True, cone_deg=None, bound_deg=None, steep=(0.2, 0.5)):
    f = np.asarray(target, np.float64) - np.asarray(position, np.float64)
    if forward is not None and shape and (cone_deg is not None):
        hf = np.array([forward[0], forward[1]], np.float64)
        if np.linalg.norm(hf) > 1e-09:
            hf /= np.linalg.norm(hf)
            (hl, vz) = (f[:2].copy(), float(f[2]))
            h = float(np.linalg.norm(hl))
            ratio = h / max(abs(vz), 1e-09)
            (r0, r1) = steep
            w = float(np.clip((ratio - r0) / (r1 - r0), 0.0, 1.0))
            w = w * w * (3 - 2 * w)
            th = math.atan2(hf[0] * hl[1] - hf[1] * hl[0], float(hf @ hl)) if h > 1e-09 else 0.0
            lim = math.radians(cone_deg)
            g = float(np.clip((math.pi - abs(th)) / max(math.pi - lim, 1e-06), 0.0, 1.0))
            g = g * g * (3 - 2 * g)
            if bound_deg is not None:
                (b0_, b1_) = (math.radians(float(bound_deg[0])), math.radians(float(bound_deg[1])))
                fb_ = float(np.clip((b1_ - abs(th)) / max(b1_ - b0_, 1e-06), 0.0, 1.0))
                fb_ = fb_ * fb_ * (3 - 2 * fb_)
                (far_, near_) = (float(bound_deg[2]), float(bound_deg[3])) if len(bound_deg) >= 4 else (1.0, 0.5)
                nf_ = float(np.clip((far_ - h) / max(far_ - near_, 1e-06), 0.0, 1.0))
                nf_ = nf_ * nf_ * (3 - 2 * nf_)
                th_ = th * (fb_ + (1.0 - fb_) * nf_)
                th = math.copysign(min(abs(th_), lim), th_) * g * w
            else:
                th = math.copysign(min(abs(th), lim), th) * g * w
            hd = np.array([math.cos(th) * hf[0] - math.sin(th) * hf[1], math.sin(th) * hf[0] + math.cos(th) * hf[1]])
            h_eff = max(h, 0.36 * abs(vz))
            f = np.array([hd[0] * h_eff, hd[1] * h_eff, vz])
        shape = False
    if forward is not None and shape:
        hf = np.array([forward[0], forward[1]], np.float64)
        if np.linalg.norm(hf) > 1e-09:
            hf /= np.linalg.norm(hf)
            (hl, vz) = (f[:2].copy(), float(f[2]))
            h = float(np.linalg.norm(hl))
            ratio = h / max(abs(vz), 1e-09)
            w = float(np.clip((ratio - 0.2) / 0.3, 0.0, 1.0))
            w = w * w * (3 - 2 * w)
            hd = w * (hl / max(h, 1e-09)) + (1 - w) * hf
            hd /= max(np.linalg.norm(hd), 1e-09)
            h_eff = max(h, 0.36 * abs(vz))
            f = np.array([hd[0] * h_eff, hd[1] * h_eff, vz])
    f = f / (np.linalg.norm(f) + 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    if forward is not None:
        h = np.array([forward[0], forward[1], 0.0], np.float64)
        if np.linalg.norm(h) > 1e-09:
            up = up + h / np.linalg.norm(h)
    u = up - up @ f * f
    u = u / (np.linalg.norm(u) + 1e-12)
    return np.stack([np.cross(u, f), u, f], 1)


def facing_of(go_z):
    v = R.from_rotvec(np.asarray(go_z, np.float64).reshape(3)).apply([0.0, 0.0, 1.0])
    return np.array([v[0], v[1], 0.0])


def wrap_angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def go_y_of(go_z):
    return (RX.inv() * R.from_rotvec(np.asarray(go_z, np.float64).reshape(3))).as_rotvec()


def bake_gaze(e, go_z, body_pose, pelvis_z, target, rot=None):
    bp = np.asarray(body_pose, np.float64).reshape(21, 3).copy()
    for _ in range(6):
        (Jn, Gn) = e.neutral_joints(go_y_of(go_z), bp, pelvis_z, rotations=True)
        R_look = np.asarray(rot) if rot is not None else look_rotation(Jn[15], target, facing_of(go_z))
        q = R.from_matrix(np.asarray(Gn[9]).T @ R_look).as_rotvec()
        bp[11] = q / 2.0
        bp[14] = q / 2.0
    return bp


def floor_keepout_map(e, bw, device="cpu"):
    import fulldexart.scene.scene_occupancy as SO
    from fulldexart.priors.models.scene import FloorMap

    pts = [
        np.asarray(e.K[0]["smplx_vertices"]).reshape(-1, 3),
        np.asarray(e.stand_open["smplx_vertices"]).reshape(-1, 3),
        e.to_y(np.asarray(bw["win"]["A"]["pelvis"], np.float64)[None]),
    ]
    P = np.concatenate(pts)
    (lo_y, hi_y) = (P.min(0) - 1.5, P.max(0) + 1.5)
    (lo_y[1], hi_y[1]) = (e.floor - 0.1, e.floor + 2.3)
    lo2 = np.array([lo_y[0], -hi_y[2]])
    hi2 = np.array([hi_y[0], -lo_y[2]])
    shape = tuple((int(np.ceil((hi2[k] - lo2[k]) / 0.02)) for k in range(2)))
    occ = np.zeros(shape, bool)
    cols = [c for (c, _) in SO.room_solids(e.E, lo_y, hi_y, 0.02)] + list(
        SO.episode_solids(e.E, lo_y, hi_y, 0.02, parts_only=True, leg_fill=e.leg_fill)
    )
    for c in cols:
        hit = c.occ & (c.ymax - e.floor >= 0.05) & (c.ymin - e.floor <= 1.4)
        (i, k) = np.nonzero(hit)
        xs = c.lo[0] + 0.02 * (i + 0.5)
        zs = c.lo[2] + 0.02 * (k + 0.5)
        ij = np.floor((np.stack([xs, -zs], 1) - lo2) / 0.02).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        occ[ij[ok, 0], ij[ok, 1]] = True
    fm = FloorMap(occ, lo2 + 0.01, 0.02, device=device)
    return (fm, dict(shape=list(shape), pitch=0.02, prohibited_cells=int(occ.sum()), z_band=(0.05, 1.4)))


ARM_IDS = {"left": (18, 20, list(range(25, 40))), "right": (19, 21, list(range(40, 55)))}


def arm_vertex_ids(e, side_):
    (el, wr, fg) = ARM_IDS[side_]
    dom = e.model.lbs_weights.detach().argmax(1)
    return torch.nonzero(torch.isin(dom, torch.tensor([el, wr] + fg, device=dom.device))).flatten()


def arm_scene_sd(e, scene_g, d_g, V, frames, side_, hold=None, room=None, whole=False):
    if getattr(scene_g, "room_only", False) and room is not None and (not whole):
        return room._grid_lookup(V.reshape(-1, 3)).reshape(V.shape[:-1])
    gd = next(iter(scene_g.parts)).g.device
    Pg = torch.stack([V[..., 0], -V[..., 2], V[..., 1] - e.floor - d_g], -1).to(gd)
    fr = frames.to(gd)[:, None].expand(Pg.shape[0], Pg.shape[1])
    d = scene_g.parts[0](Pg, fr)
    if len(scene_g.parts) > 1:
        dm = scene_g.parts[1](Pg, fr)
        if hold is not None:
            (h0, h1) = hold
            inh = (frames.to(gd) >= h0) & (frames.to(gd) <= h1)
            dm = torch.where(inh[:, None], torch.ones_like(dm), dm)
        d = torch.minimum(d, dm)
    if room is not None:
        dr = room._grid_lookup(V.reshape(-1, 3)).reshape(V.shape[:-1])
        d = torch.minimum(d, dr.to(d.device, d.dtype))
    return d


def arm_route_apply(e, bp, f_in, f_out):
    import fulldexart.body_motion.arm_twist as AT

    g_ = e._gauge_arm[e.side]
    b_ = np.asarray(bp)
    (sh_, dt_) = (b_.shape, b_.dtype)
    (o_, info_) = AT.route(
        np.array(b_, np.float64).reshape(len(b_), 21, 3),
        g_["ei"],
        g_["wi"],
        g_["a"],
        int(f_in),
        int(f_out),
        g_["wrist"][0] + g_["elbow"][0],
        g_["wrist"][1] + g_["elbow"][1],
    )
    return (o_.reshape(sh_).astype(dt_), info_)


def arm_gauge_apply(e, bp, f_a):
    import fulldexart.body_motion.arm_twist as AT
    import fulldexart.body_motion.arm_anatomy as SP
    from fulldexart.body_motion.anatomical_ranges import side_signed
    from fulldexart.priors.models.decoder import wrist_axes, WRIST_ROM

    if not hasattr(e, "_gauge_arm"):
        dev_ = e.betas.device if hasattr(e.betas, "device") else "cpu"
        wax_ = wrist_axes(e.nfk, torch.device("cpu"))
        e._gauge_arm = {}
        for sd_ in ("left", "right"):
            (fo_, hi_) = SP.elbow_anatomy_axes(e.model, e.betas, dev_, sd_)
            (fo_, hi_) = (fo_.detach().cpu(), hi_.detach().cpu())
            ax_ = fo_.numpy().astype(np.float64)
            ax_ = ax_ / np.linalg.norm(ax_)
            with torch.no_grad():
                se_ = float(
                    side_signed(SP.elbow_anatomy(torch.tensor(0.3 * ax_[None], dtype=torch.float32), fo_, hi_)[2], sd_)[
                        0
                    ]
                )
            (lo_, hi_w) = [math.radians(x) for x in WRIST_ROM[sd_][0]]
            wr_ = (lo_, hi_w) if float(ax_ @ wax_[sd_][0].numpy().astype(np.float64)) > 0 else (-hi_w, -lo_)
            er_ = [math.radians(x) for x in AT.ELBOW_TWIST_DEG]
            e._gauge_arm[sd_] = dict(
                a=ax_,
                wrist=wr_,
                elbow=tuple(er_) if se_ > 0 else (-er_[1], -er_[0]),
                ei=SP.ARM[sd_]["elbow"] - 1,
                wi=SP.ARM[sd_]["wrist"] - 1,
            )
    b_ = np.asarray(bp)
    (sh_, dt_) = (b_.shape, b_.dtype)
    b_ = np.array(b_, np.float64).reshape(len(b_), 21, 3)
    info_ = {}
    for sd_, g_ in e._gauge_arm.items():
        (b_, info_[sd_]) = AT.gauge(b_, g_["ei"], g_["wi"], g_["a"], g_["wrist"], g_["elbow"], int(f_a))
    return (b_.reshape(sh_).astype(dt_), info_)


def reach_wrist_joint(win, side, f_s, f_c, stroke_rot):
    from fulldexart.priors.models.canon import canonicalize as canon_

    W_ = win["wrists"]
    fr_ = np.asarray(W_["frames"], np.int64)
    rots_ = W_.get(f"{side}_rot")
    kf_ = win.get("keyframes") or {}
    ik_ = [i_ for (i_, f_) in enumerate(list(kf_.get("frames", []))) if int(f_) == int(f_c)]
    if rots_ is None or stroke_rot is None or (not ik_) or (win.get("joints") is not None):
        return None
    rots_ = np.array(rots_, np.float64, copy=True)
    ok_ = np.isfinite(rots_).reshape(len(fr_), -1).all(1)
    pre_ = fr_[ok_ & (fr_ >= int(f_s) - 8) & (fr_ < int(f_c))]
    if not len(pre_):
        return None
    wj_ = PM.WRIST_JOINT[side]
    (c1_, _) = canon_(np.asarray(kf_["body_pose"], np.float64)[ik_[0]][None])
    (c0_, _) = canon_(np.asarray(win["A"]["body_pose"], np.float64).reshape(1, 21, 3))
    (Q0_, Q1_) = (
        R.from_rotvec(np.asarray(c0_, np.float64)[0, wj_ - 1]),
        R.from_rotvec(np.asarray(c1_, np.float64)[0, wj_ - 1]),
    )
    k0_ = int(np.ceil(float(stroke_rot.get("hold_from", pre_[0]))))
    fs_ = np.arange(max(min(k0_, int(pre_[0])), 1), int(f_c))
    (f0_, f1_) = (float(stroke_rot["f0"]), float(f_c))
    u_ = np.clip((fs_ - f0_) / max(f1_ - f0_, 1.0), 0.0, 1.0)
    s_ = u_**3 * (10.0 - 15.0 * u_ + 6.0 * u_ * u_)
    Q_ = Slerp([0.0, 1.0], R.from_quat(np.stack([Q0_.as_quat(), Q1_.as_quat()])))(s_)
    rots_[fr_ < int(f_c)] = np.nan
    win["wrists"] = dict(W_, **{f"{side}_rot": rots_})
    win["joints"] = dict(frames=[int(f_) for f_ in fs_], rot={int(wj_): Q_.as_rotvec().astype(np.float64)})
    return dict(
        frames=[int(fs_[0]), int(fs_[-1])],
        turn_start=round(f0_, 1),
        stroke_deg=round(float(np.degrees((Q0_.inv() * Q1_).magnitude())), 1),
    )


def chain_pose(e, c):
    sh_ = np.asarray(c["bp0"]).shape
    B0 = R.from_rotvec(np.asarray(c["bp0"], np.float64).reshape(-1, 3))
    B1 = R.from_rotvec(np.asarray(c["bp1"], np.float64).reshape(-1, 3))
    rb_ = (B0.inv() * B1).as_rotvec()
    g0 = R.from_rotvec(np.asarray(c["go0"], np.float64).reshape(3))
    g1 = R.from_rotvec(np.asarray(c["go1"], np.float64).reshape(3))
    rg_ = (g0.inv() * g1).as_rotvec()
    (p0, p1) = (np.asarray(c["pel0"], np.float64), np.asarray(c["pel1"], np.float64))

    def at_(v):
        v = float(v)
        return np.asarray(
            e.neutral_joints(
                (g0 * R.from_rotvec(v * rg_)).as_rotvec(),
                (B0 * R.from_rotvec(v * rb_)).as_rotvec().reshape(sh_),
                p0 + v * (p1 - p0),
                rotations=True,
            )[1],
            np.float64,
        )

    return at_


def arm_route(e, sr, side, wj):
    import fulldexart.body_motion.wrist_comfort as WC
    from fulldexart.priors.models.decoder import wrist_axes

    if not hasattr(e, "_w_axes"):
        e._w_axes = wrist_axes(e.nfk, torch.device("cpu"))
    at_ = chain_pose(e, sr["route"])
    R0 = R.from_matrix(sr["R0"])
    psi = (R0.inv() * R.from_matrix(sr["R1"])).as_rotvec()
    th_ = float(np.linalg.norm(psi))
    cand = dict(short=psi) if th_ < 1e-06 else dict(short=psi, long=psi * (th_ - 2.0 * math.pi) / th_)
    mj_ = lambda u: u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
    (f0_, f1_, s0_, T_) = (
        float(sr["f0"]),
        float(sr["f1"]),
        float(sr["route"]["s0"]),
        max(float(sr["route"]["T"]), 1.0),
    )
    cost = {}
    for nm_, rv_ in cand.items():
        w_ = 0.0
        for f_ in np.linspace(f0_, f1_, 13):
            u_ = float(np.clip((f_ - f0_) / max(f1_ - f0_, 1.0), 0.0, 1.0))
            v_ = float(np.clip((f_ - s0_) / T_, 0.0, 1.0))
            Wv_ = (R.from_matrix(at_(mj_(v_))[wj - 2]).inv() * R0 * R.from_rotvec(mj_(u_) * rv_)).as_rotvec()
            w_ = max(w_, float(WC.rom_excess(torch.tensor(Wv_[None], dtype=torch.float32), side, e._w_axes)[0]))
        cost[nm_] = round(math.degrees(w_), 1)
    use_ = "long" if cost.get("long", 1e9) < cost["short"] else "short"
    rv_ = cand[use_]
    return (
        lambda x: R.from_matrix((R0 * R.from_rotvec(float(x[0]) * rv_)).as_matrix()[None]),
        dict(turn_deg=round(math.degrees(th_), 1), wrist_excess_deg=cost, way=use_),
    )


def arm_unflip(e, out, f_s, f_c, f_o, F, hold=3):
    from scipy.spatial.transform import Slerp as S_

    rows = [12, 15, 17, 19] if e.side == "left" else [13, 16, 18, 20]
    bp = np.asarray(out["body_pose"], np.float64).reshape(F, 21, 3).copy()
    info = {}
    for ph, a0, a1, toward in (("release", f_o + hold, F - 1, 1), ("reach", f_s, f_c - hold, -1)):
        if a1 - a0 < 4:
            continue
        mag = np.degrees(np.linalg.norm(bp[a0 : a1 + 1, rows], axis=-1))
        stp = np.zeros_like(mag)
        for k_, r_ in enumerate(rows):
            Rr = R.from_rotvec(bp[a0 : a1 + 1, r_])
            stp[1:, k_] = np.degrees((Rr[1:] * Rr[:-1].inv()).magnitude())
        bad = (mag > 150.0).any(1) | (stp > 35.0).any(1)
        if not bad.any():
            continue
        if toward > 0:
            k0 = max(0, int(np.argmax(bad)) - 1)
            (f0, f1) = (a0 + k0, F - 1)
        else:
            k1 = min(len(bad) - 1, int(len(bad) - 1 - np.argmax(bad[::-1])) + 1)
            (f0, f1) = (f_s, a0 + k1)
        for r_ in rows:
            sl = S_([0.0, 1.0], R.from_rotvec(np.stack([bp[f0, r_], bp[f1, r_]])))
            for f in range(f0 + 1, f1):
                bp[f, r_] = sl([smoothstep((f - f0) / max(f1 - f0, 1))]).as_rotvec()[0]
        info[ph] = dict(
            frames=[int(f0), int(f1)], max_deg=round(float(mag.max()), 1), max_step_deg=round(float(stp.max()), 1)
        )
    if info:
        out = dict(out, body_pose=bp.reshape(np.asarray(out["body_pose"]).shape).astype(np.float32))
    return (out, info)


def pose_dvec(e, out):
    from fulldexart.body_motion.part_motion import FOOT_JOINTS
    from scipy.ndimage import gaussian_filter1d

    go = np.asarray(out["global_orient"], np.float32).reshape(-1, 3)
    bp = np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3)
    F_ = len(go)
    with torch.no_grad():
        Jn = e.nfk(torch.tensor(go), torch.tensor(bp)).numpy()
    nrel = Jn[:, FOOT_JOINTS, 2].min(1) - Jn[:, 0, 2]
    (go_y, bp_y, tl_y) = to_subject(
        e, dict(global_orient=go, body_pose=bp.reshape(F_, 63), pelvis=np.zeros((F_, 3), np.float32)), np.zeros(F_)
    )
    z45 = np.zeros(45, np.float32)
    srel = np.zeros(F_)
    for lo in range(0, F_, 128):
        hi = min(F_, lo + 128)
        (_, Js) = e.fk(
            [
                dict(global_orient=go_y[f], body_pose=bp_y[f], transl=tl_y[f], left_hand_pose=z45, right_hand_pose=z45)
                for f in range(lo, hi)
            ]
        )
        srel[lo:hi] = Js[:, FOOT_JOINTS, 1].min(1) - Js[:, 0, 1]
    d = nrel - srel
    return gaussian_filter1d(d, 1.5)


def part_centre_rest(e):
    import fulldexart.scene.episode_object as EO
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG

    try:
        art = json.loads((e.E / "stage3/articulation_state.json").read_text(encoding="utf-8"))
        moving = set((int(p) for p in art.get("affected_pids") or [art.get("actuated_pid")]))
        if not hasattr(e, "_case"):
            (_, e._case, _) = FS._episode_case_bundle(e.E)
        parts = EO.load_object(e.E / "stage3")["part_world"]
        P = [SFG._to_solver(e._case, np.asarray(v, float)) for (pid, (v, f)) in parts.items() if int(pid) in moving]
        if not P:
            return None
        P = np.concatenate(P)
        return e.to_z(0.5 * (P.min(0) + P.max(0)))
    except Exception as exc:
        print(f"not computed: the part's centre ({type(exc).__name__}: {exc})", flush=True)
        return None


def part_centres(e, idxs=None):
    import fulldexart.scene.episode_object as EO
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG

    try:
        if not hasattr(e, "_moving_part_pts"):
            (_, case, _) = FS._episode_case_bundle(e.E)
            art = getattr(e, "art", None) or {}
            moving = set((int(p_) for p_ in art.get("affected_pids") or [art.get("actuated_pid")] if p_ is not None))
            parts = EO.load_object(e.E / "stage3")["part_world"]
            P = [SFG._to_solver(case, np.asarray(v, float)) for (pid, (v, f)) in parts.items() if int(pid) in moving]
            e._moving_part_pts = np.concatenate(P) if P else None
        P = e._moving_part_pts
        if P is None:
            return None
        Ms = np.asarray(e.M, np.float64)
        ks = range(len(Ms)) if idxs is None else [int(np.clip(i_, 0, len(Ms) - 1)) for i_ in idxs]
        out = []
        for k_ in ks:
            Q = P @ Ms[k_, :3, :3].T + Ms[k_, :3, 3]
            out.append(0.5 * (Q.min(0) + Q.max(0)))
        return np.asarray(out)
    except Exception as exc:
        print(f"not computed: the part's centres ({type(exc).__name__}: {exc})", flush=True)
        return None


def hip_heading(J):
    lr = np.asarray(J, np.float64)[1] - np.asarray(J, np.float64)[2]
    return float(np.arctan2(-lr[2], lr[0]))


def yaw_state_about(e, s, phi, c):
    Ry = R.from_euler("y", float(phi))
    out = {k: np.array(v, copy=True) if hasattr(v, "shape") else v for (k, v) in s.items()}
    st = dict(s, body_pose=np.asarray(s["body_pose"], np.float32).reshape(63))
    (V_, J_) = e.fk([st])
    pel = np.asarray(J_[0][0], np.float64)
    c = np.asarray(c, np.float64)
    new_pel = Ry.apply(pel - c) + c
    out["global_orient"] = (
        (Ry * R.from_rotvec(np.asarray(s["global_orient"], np.float64).reshape(3))).as_rotvec().astype(np.float32)
    )
    out["transl"] = (np.asarray(s["transl"], np.float64) + new_pel - pel).astype(np.float32)
    (V2, J2) = e.fk([dict(out, body_pose=np.asarray(out["body_pose"], np.float32).reshape(63))])
    (out["smplx_vertices"], out["smplx_joints"]) = (V2[0], J2[0])
    return out


def object_centre_band(e, K0, grasp_wrist=None):
    import fulldexart.scene.episode_object as EO
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG

    try:
        (_, case, _) = FS._episode_case_bundle(e.E)
        parts = EO.load_object(e.E / "stage3")["part_world"]
        P = np.concatenate(
            [SFG._to_solver(case, np.asarray(v, float)) for (pid, (v, f)) in parts.items() if int(pid) < 10000]
        )
        centre = 0.5 * (P.min(0) + P.max(0))
        fr = EO.object_front(e.E)["front_zup"]
        (a_, b_) = (SFG._to_solver(case, np.zeros((1, 3))), SFG._to_solver(case, np.asarray(fr, float)[None]))
        front = (b_ - a_)[0]
        front[1] = 0.0
        front /= np.linalg.norm(front)
        lat = np.cross([0.0, 1.0, 0.0], front)
        lat /= np.linalg.norm(lat)
        wj = 20 if e.side.startswith("l") else 21
        gw = np.asarray(grasp_wrist, float) if grasp_wrist is not None else np.asarray(K0["smplx_joints"])[wj]
        h = float((gw - centre) @ lat)
        return dict(
            point=centre,
            lat=lat,
            front=front,
            band=(min(0.0, h) - 0.05, max(0.0, h) + 0.05),
            grasp_lateral_m=round(h, 3),
        )
    except Exception as exc:
        print(f"not computed: the height band of the object ({type(exc).__name__}: {exc})", flush=True)
        return None


def head_scene_depth(e, go_z, body_pose, pelvis_z, d, part_i=None):
    import fulldexart.scene.scene_occupancy as SO

    (go, bp, tl) = to_subject(
        e,
        dict(
            global_orient=np.asarray(go_z, np.float64)[None],
            body_pose=np.asarray(body_pose).reshape(1, 63),
            pelvis=np.asarray(pelvis_z, np.float64)[None],
        ),
        np.array([d]),
    )
    (V, _) = e.fk(
        [
            dict(
                global_orient=go[0],
                body_pose=bp[0],
                transl=tl[0],
                left_hand_pose=e.seed["left_hand_pose"],
                right_hand_pose=e.seed["right_hand_pose"],
            )
        ]
    )
    if not hasattr(e, "_head_ids"):
        dom = e.model.lbs_weights.detach().argmax(1).cpu().numpy()
        e._head_ids = np.flatnonzero(np.isin(dom, [12, 15, 22, 23, 24]))
    X = np.asarray(V[0]).reshape(-1, 3)[e._head_ids]
    (lo, hi) = (X.min(0) - 0.4, X.max(0) + 0.4)
    key = None if part_i is None else int(part_i)
    sols = (
        SO.episode_solids(e.E, lo, hi, leg_fill=e.leg_fill)
        if key is None
        else SO.episode_solids(e.E, lo, hi, part_T=e.M[key], leg_fill=e.leg_fill)
    )
    return float(SO.SceneSDF(sols, e.floor, lo, hi, build_device=e.dev).depth(X).max()) if sols else 0.0


def bake_gaze_clear(e, go_z, body_pose, pelvis_z, target, rot, d, part_i=None):
    bp0 = np.asarray(body_pose, np.float64).reshape(21, 3)
    bp1 = bake_gaze(e, go_z, bp0, pelvis_z, target, rot=rot)
    d0 = head_scene_depth(e, go_z, bp0, pelvis_z, d, part_i)
    for frac in (1.0, 0.75, 0.5, 0.25):
        bp_ = bp0.copy()
        bp_[[11, 14]] = (1 - frac) * bp0[[11, 14]] + frac * bp1[[11, 14]]
        d_ = head_scene_depth(e, go_z, bp_, pelvis_z, d, part_i)
        if d_ <= d0 + 0.002:
            return (bp_, frac, d0, d_)
    return (bp0, 0.0, d0, d0)


def walk_progress(t, profile="smoothstep", t0=0.0):
    t = float(np.clip(t, 0.0, 1.0))
    if t0 > 0:
        t = 0.0 if t <= t0 else (t - t0) / max(1.0 - t0, 1e-09)
    if callable(profile):
        return float(profile(t))
    ramp = (0.25, 0.25)
    if isinstance(profile, tuple):
        (profile, ramp) = profile
    if profile == "minjerk":
        return t**3 * (10.0 - 15.0 * t + 6.0 * t * t)
    if profile == "cruise":
        (ra, rd) = (float(ramp), float(ramp)) if np.isscalar(ramp) else (float(ramp[0]), float(ramp[1]))
        (ra, rd) = (float(np.clip(ra, 0.001, 0.6)), float(np.clip(rd, 0.001, 0.6)))
        if ra + rd > 0.95:
            (ra, rd) = (0.95 * ra / (ra + rd), 0.95 * rd / (ra + rd))
        I_ = lambda u: u**3 - 0.5 * u**4
        if t < ra:
            S_ = ra * I_(t / ra)
        elif t <= 1.0 - rd:
            S_ = 0.5 * ra + (t - ra)
        else:
            S_ = 1.0 - 0.5 * ra - 0.5 * rd - rd * I_((1.0 - t) / rd)
        return S_ / (1.0 - 0.5 * (ra + rd))
    return 3.0 * t * t - 2.0 * t**3


def walk_profile_spec(a, f_s, t0):
    p_ = "smoothstep" if a.role == "plan" else "cruise"
    if p_ == "cruise":
        rf_ = [float(x) for x in (["18"] if a.role == "plan" else ["10", "14"])]
        n_ = max(float(f_s) * (1.0 - t0), 1.0)
        return ("cruise", (rf_[0] / n_, (rf_[1] if len(rf_) > 1 else rf_[0]) / n_))
    return p_


def grasp_approach_axis(e, tg0, side, M0=None, M1=None):
    hp = getattr(e, "hand_path_file", None)
    if not hp:
        return None
    from fulldexart.scene.episode_frame import world_to_solver

    pz_ = np.load(hp, allow_pickle=True)
    Wl = e.model.lbs_weights.detach().cpu().numpy()
    pal_ = Wl[np.asarray(e.rid, int)][:, PM.WRIST_JOINT[side]] > 0.9
    h0_ = np.asarray(tg0, np.float64)
    pc_ = h0_[pal_].mean(0)
    (u_, con_) = (None, None)
    if "roll_axis_point" in pz_.files and "roll_axis_dir" in pz_.files:
        W4_ = np.asarray(world_to_solver(e.E), np.float64)
        ca_ = W4_[:3, :3] @ np.asarray(pz_["roll_axis_point"], np.float64).reshape(3) + W4_[:3, 3]
        da_ = W4_[:3, :3] @ np.asarray(pz_["roll_axis_dir"], np.float64).reshape(3)
        da_ = da_ / np.linalg.norm(da_)
        v_ = pc_ - ca_
        v_ = v_ - v_ @ da_ * da_
        if np.linalg.norm(v_) > 0.001:
            u_ = v_ / np.linalg.norm(v_)
            con_ = "handle axis"
    if u_ is None and "pressure" in pz_.files:
        pr_ = np.asarray(pz_["pressure"], np.float64)[0]
        if (pr_ > 0).sum() >= 3:
            u_ = pc_ - h0_[pr_ > 0].mean(0)
            u_ = u_ / max(np.linalg.norm(u_), 1e-09)
            con_ = f"pressure ({int((pr_ > 0).sum())} vertices)"
    if u_ is None:
        return None
    M0 = np.asarray(e.M[0] if M0 is None else M0, np.float64)
    M1 = np.asarray(e.M[-1] if M1 is None else M1, np.float64)
    Rm_ = (M1 @ np.linalg.inv(M0))[:3, :3]
    return dict(u=u_, u_end=Rm_ @ u_, from_=con_)


def first_target_hand(e):
    if getattr(e, "ik_targets", None) is not None:
        return np.asarray(e.ik_targets, np.float64)[0]
    Vc = np.asarray(e.K[0]["smplx_vertices"], np.float64)[np.asarray(e.rid, int)]
    M0 = np.asarray(e.M[0], np.float64)
    return Vc @ M0[:3, :3].T + M0[:3, 3]


def approach_axis_for(e, a, tg0, side, nat_point=None):
    if a.role != "plan":
        import fulldexart.body_motion.approach_plan as APL

        return APL.plan_approach_axis(e, tg0, side, nat_point=nat_point)
    return grasp_approach_axis(e, tg0, side)


PLAN_MIN_FRAMES = 61


def layout_fixed_setup(e, a):
    if str(a.layout_fixed) != "free" or a.start_mode != "nostart":
        raise ValueError("layout_fixed='free' and start_mode='nostart' are given together")
    if getattr(a, "bimanual_spec", ""):
        raise ValueError("a two-handed episode walks in: no layout_fixed")
    e.layout_fixed = dict(f_c=None, T=None, mode="nostart", n=None, restored=None)
    a._layout_base = dict(end_settle=int(a.end_settle), end_still=int(a.end_still))


def layout_sanitize_window(win, F):
    drop_ = {}
    per_frame_ = dict(
        wrists=("left", "right", "left_rot", "right_rot"),
        feet=("left", "right", "left_rot", "right_rot"),
        pelvis=("xy", "heading", "height"),
        head=("rot", "pos"),
        joints=("rot",),
        keyframes=("global_orient", "body_pose", "pelvis"),
    )
    for key_, arrs_ in per_frame_.items():
        g_ = win.get(key_)
        if not g_ or g_.get("frames") is None:
            continue
        fr_ = [int(f_) for f_ in np.asarray(g_["frames"]).reshape(-1)]
        keep_ = [i_ for (i_, f_) in enumerate(fr_) if 1 <= f_ <= F - 2]
        if len(keep_) == len(fr_):
            continue
        drop_[key_] = len(fr_) - len(keep_)
        if not keep_ and key_ != "wrists":
            win.pop(key_)
            continue
        new_ = dict(g_, frames=[fr_[i_] for i_ in keep_])
        for k_ in arrs_:
            v_ = g_.get(k_)
            if v_ is None:
                continue
            new_[k_] = (
                {j_: np.asarray(r_)[keep_] for (j_, r_) in v_.items()}
                if isinstance(v_, dict)
                else np.asarray(v_)[keep_]
            )
        win[key_] = new_
    if win.get("weak"):
        wk_ = []
        for c_ in win["weak"]:
            (a_, b_) = (int(x_) for x_ in c_["frames"])
            (a2_, b2_) = (max(a_, 1), min(b_, F - 2))
            if a2_ > b2_:
                drop_["weak"] = drop_.get("weak", 0) + 1
                continue
            wk_.append(dict(c_, frames=[a2_, b2_]) if (a2_, b2_) != (a_, b_) else c_)
        win["weak"] = wk_
    return drop_


def write_layout_clip(o_dir, e, lay, F, segments, art, arrs, z, side):
    T_ = int(lay["T"])
    if int(F) < T_:
        raise ValueError(f"the motion has {F} frames, its clip {T_}")
    c_dir = Path(o_dir) / "layout_clip"
    c_dir.mkdir(parents=True, exist_ok=True)
    seg_ = {k_: [int(v_[0]), int(min(int(v_[1]), T_ - 1))] for (k_, v_) in segments.items() if int(v_[0]) <= T_ - 1}
    rec_ = dict(
        lay,
        frames=T_,
        F_delivered=int(F),
        cut_frames=int(F) - T_,
        segments=seg_,
        release_frames_in_clip=int(T_ - 1 - int(lay["f_o"])),
    )
    per_ = {k_: np.asarray(v_)[:T_] for (k_, v_) in arrs.items()}
    np.savez_compressed(
        c_dir / "manipulation_motion_full.npz",
        body_pose=per_["body_pose"].astype(np.float32),
        global_orient=per_["global_orient"].astype(np.float32),
        transl=per_["transl"].astype(np.float32),
        left_hand_pose=per_["left_hand_pose"],
        right_hand_pose=per_["right_hand_pose"],
        smplx_vertices=per_["smplx_vertices"].astype(np.float32),
        smplx_joints=per_["smplx_joints"].astype(np.float32),
        smplx_faces=e.faces,
        smplx_frame_ids=np.arange(T_, dtype=np.int32),
        fps=np.float32(30.0),
        coord_system=np.array("right_handed_yup_v1"),
        backend=np.array("motion_prior"),
        production_betas=e.betas_np,
        native_smplx_hand_json=z["native_smplx_hand_json"],
        active_side=np.array(side),
        segment_boundaries_json=np.array(json.dumps(seg_)),
        keyframe_run=np.array(e.run),
        layout_json=np.array(json.dumps(rec_, default=str)),
    )
    art_c = dict(art, frames=list(art["frames"])[:T_], layout_clip=dict(frames=T_, cut_from=int(F)))
    (c_dir / "articulation_state.timeline.json").write_text(json.dumps(art_c), encoding="utf-8")
    (c_dir / "layout.json").write_text(json.dumps(rec_, indent=1, default=str), encoding="utf-8")
    return rec_


def build_window(e, a):
    (Fa, n_ap) = (a.reach_frames, 6 if a.role == "plan" else 10)
    Fr = a.release_frames or Fa
    lf_ = getattr(e, "layout_fixed", None) if getattr(a, "layout_fixed", "") else None
    (S, C, O) = (e.prior_state(e.seed, e.d_seed), e.prior_state(e.K[0], e.d_closed), e.prior_state(e.K[1], e.d_open))
    Arr = e.prior_state(e.arrival, e.d_seed) if getattr(e, "arrival", None) is not None else C
    back_we = 0.0
    pin_back_we = np.zeros(2)
    if a.role != "plan" and Arr is not C:
        fw_we = R.from_rotvec(np.asarray(Arr["global_orient"], np.float64)).apply([0.0, 0.0, 1.0])[:2]
        fw_we = fw_we / max(float(np.linalg.norm(fw_we)), 1e-09)
        back_we = max(
            0.0, float((np.asarray(Arr["pelvis"], np.float64)[:2] - np.asarray(C["pelvis"], np.float64)[:2]) @ fw_we)
        )
        pin_back_we = back_we * fw_we
        back_we = 0.0
        if back_we > 0.0:
            Arr = dict(Arr)
            Arr["pelvis"] = np.asarray(Arr["pelvis"], np.float64).copy()
            Arr["pelvis"][:2] = Arr["pelvis"][:2] - back_we * fw_we
    speed = 0.6 if a.role != "plan" else 0.8
    wprof = "smoothstep" if a.role == "plan" else "cruise"
    wt0 = 0.0
    if lf_ is not None:
        p1_lf = np.asarray(Arr["pelvis"], np.float64)[:2]
        p0_lf = p1_lf
        path = np.stack([p0_lf, p1_lf])
        walk_info = dict(
            approach="layout_fixed",
            start_mode=lf_["mode"],
            start_xy=[round(float(x_), 4) for x_ in p0_lf],
            end_xy=[round(float(x_), 4) for x_ in p1_lf],
        )
    else:
        (path, walk_info) = plan_walk(
            e,
            min_walk_m=1.5 if a.role == "plan" else 1.2,
            end_pelvis_z=np.asarray(Arr["pelvis"])[:2],
            approach="floorplan",
            walk_m=(1.5 if a.role == "plan" else 1.2) - back_we,
            end_tangent_m=0.0 if a.role == "plan" else 0.6,
            start_min_m=1.0 if a.role == "plan" else 0.5,
        )
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    at = lambda s_: np.array([np.interp(s_, cum, path[:, k]) for k in range(2)])
    if lf_ is None and L > (1.5 if a.role == "plan" else 1.2) - back_we:
        s0 = L - ((1.5 if a.role == "plan" else 1.2) - back_we)
        path = np.concatenate([at(s0)[None], path[cum > s0]])
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        at = lambda s_: np.array([np.interp(s_, cum, path[:, k]) for k in range(2)])
        walk_info = dict(walk_info, capped_to_m=1.5 if a.role == "plan" else 1.2, start_bl=None)
    tangent = lambda s_: at(min(L, s_ + 0.05)) - at(max(0.0, s_ - 0.05))
    if lf_ is not None:
        f_s = 16 if a.role != "plan" else 0
        wprof = walk_profile_spec(a, max(f_s, 1), 0.0)
        k_lf = 16 if a.role != "plan" else 6
        wf = [f for f in range(k_lf, f_s, k_lf) if f_s - f >= k_lf / 2.0] + [f_s] if f_s >= 2 else []
        ws = [L] * len(wf)
        wxy = [at(s_) for s_ in ws]
    else:
        f_s = int(max(12, round(30.0 * L / speed)))
        if a.role != "plan":
            f_walk_ = int(max(12, round(50.0 * (L + back_we))))
            f_walk_ = max(f_walk_, 0)
            law_ = "0.37:34,0.52:43,0.68:55,0.83:59,0.96:60"
            nd_ = sorted((tuple((float(x_) for x_ in q_.split(":"))) for q_ in law_.split(",")))
            t_law_ = float(np.interp(L + back_we, [n_[0] for n_ in nd_], [n_[1] for n_ in nd_]))
            walk_info = dict(
                walk_info,
                time_law=dict(fpm_frames=int(f_walk_), law_frames=round(t_law_, 1), L=round(float(L + back_we), 3)),
            )
            f_walk_ = max(f_walk_, int(round(t_law_)))
            init_ = 4
            n_w_ = 61
            step_ = n_w_ - 1 - 16
            R_ = 1
            f_a_ = init_ + f_walk_
            k_ = 0
            while f_a_ > k_ * step_ + n_w_ - 1:
                k_ += 1
            end_ = k_ * step_ + n_w_ - 1
            moved_ = None
            if f_a_ > end_ - R_ and f_a_ + int(a.reach_frames) > end_:
                (back_, on_) = (end_ - R_, end_ + 1)
                if init_ - (f_a_ - back_) >= 4 and f_a_ - back_ <= on_ - f_a_:
                    moved_ = back_ - f_a_
                else:
                    moved_ = on_ - f_a_
                init_ += moved_
            a.walk_init_frames = init_
            walk_info = dict(
                walk_info,
                seam_timing=dict(
                    walk_frames=f_walk_, stand=init_, arrival=f_walk_ + init_, moved=moved_, window_end=end_
                ),
            )
            f_s = f_walk_ + int(getattr(a, "walk_init_frames", 0) or 0)
        if a.walk_frames > 0:
            f_s = int(a.walk_frames)
        if int(getattr(a, "walk_init_frames", 0) or 0) > 0:
            wt0 = min(float(a.walk_init_frames) / max(f_s, 1), 0.5)
        wprof = walk_profile_spec(a, f_s, wt0)
        if a.role == "plan":
            (wf, ws) = ([f_s], [L])
        else:
            k_ = 16
            wf = [f for f in range(k_, f_s, k_) if f_s - f >= k_ / 2.0] + [f_s]
            ws = [L * walk_progress(t, wprof, wt0) for t in np.asarray(wf, float) / f_s]
        wxy = [at(s_) for s_ in ws]
        if wf and wf[-1] == f_s:
            wxy[-1] = wxy[-1] - pin_back_we
    f_c = f_s + Fa - 1
    n = e.n_art
    f_o = f_c + n - 1
    F = f_o + Fr
    if lf_ is not None and F < PLAN_MIN_FRAMES:
        Fr += PLAN_MIN_FRAMES - F
        F = PLAN_MIN_FRAMES
    if lf_ is not None:
        (lf_["f_c"], lf_["n"]) = (int(f_c), int(n))
        lf_["T"] = int(F) + int((getattr(a, "_layout_base", None) or {}).get("end_settle", 0))
    stance_head = body_heading(Arr["global_orient"])
    lead = at(min(L, 0.2)) - path[0]
    frontal = lf_ is not None
    h_walk0 = stance_head if frontal else heading_of_direction(lead)
    rot = R.from_euler("z", h_walk0 - body_heading(S["global_orient"]))
    bp_a = relaxed_arms(S["body_pose"], shoulder_deg=getattr(e, "relaxed_shoulder_deg", 86.0))
    A_ = dict(
        global_orient=(rot * R.from_rotvec(S["global_orient"])).as_rotvec(),
        body_pose=bp_a,
        pelvis=np.array([path[0][0], path[0][1], S["pelvis"][2]]),
    )
    (d_start_lf, arm_lf) = (e.d_seed, None)
    if lf_ is not None:
        toes_lf = np.asarray(S["body_pose"], np.float64).reshape(21, 3)[[9, 10]]
        if int(f_c) == 0:
            bp_k_lf = np.asarray(C["body_pose"], np.float64).reshape(21, 3).copy()
            bp_k_lf[[9, 10]] = toes_lf
            A_ = dict(
                global_orient=np.asarray(C["global_orient"], np.float64),
                body_pose=bp_k_lf,
                pelvis=np.asarray(C["pelvis"], np.float64),
            )
            d_start_lf = e.d_closed
        else:
            bp_a = relaxed_arms(Arr["body_pose"], shoulder_deg=getattr(e, "relaxed_shoulder_deg", 86.0))
            bp_a[[9, 10]] = toes_lf
            A_ = dict(
                global_orient=np.asarray(Arr["global_orient"], np.float64),
                body_pose=np.asarray(bp_a, np.float64).reshape(21, 3),
                pelvis=np.asarray(Arr["pelvis"], np.float64),
            )
        h_walk0 = body_heading(A_["global_orient"])
    st0_go_y = e.arrival["global_orient"] if Arr is not C else e.K[0]["global_orient"]
    (st0_bp, st0_pel) = (bp_a, Arr["pelvis"])
    feet_k = []
    for s_, st in ((e.K[0], C), (e.K[1], O)):
        (Jn, Gn) = e.neutral_joints(s_["global_orient"], s_["body_pose"], st["pelvis"], rotations=True)
        feet_k.append((Jn[[7, 8]], Gn[[7, 8]]))
    moved = np.linalg.norm(feet_k[0][0] - feet_k[1][0], axis=1)
    plant = {"auto": moved < 0.03, "on": np.ones(2, bool), "off": np.zeros(2, bool)}[
        "on" if a.role == "plan" else "off"
    ]
    planted = [s_ for (s_, k) in zip(("left", "right"), plant) if k]
    toes = [9, 10]
    S_bp = np.asarray(S["body_pose"], np.float64).reshape(21, 3)

    def clean_toes(bp):
        bp = np.asarray(bp, np.float64).reshape(21, 3).copy()
        bp[toes] = S_bp[toes]
        return bp

    end = e.prior_state(e.stand_open, e.d_stand_open)
    end = dict(end, body_pose=relaxed_arms(end["body_pose"], shoulder_deg=getattr(e, "relaxed_shoulder_deg", 86.0)))
    (frames, xy) = (list(wf), [np.asarray(p_, np.float64) for p_ in wxy])
    heads = []
    for s_ in ws:
        if frontal:
            heads.append(stance_head)
            continue
        h_path = heading_of_direction(tangent(s_))
        w = float(np.clip((s_ - (L - 0.5)) / 0.5, 0.0, 1.0))
        w = 3 * w * w - 2 * w**3
        heads.append(h_path + w * wrap_angle(stance_head - h_path))
    keyframes = None
    use_keyframes = a.role != "plan"
    mp = getattr(a, "manip_pelvis", "keyframes")
    if use_keyframes and mp != "keyframes":
        keyframes = dict(
            frames=[f_c],
            global_orient=np.asarray(C["global_orient"], np.float64)[None],
            body_pose=clean_toes(C["body_pose"])[None],
            pelvis=np.asarray(C["pelvis"], np.float64)[None],
        )
        if getattr(e, "open_keyframe", False):
            kst = [(f_c, C), (f_o, O)]
            for i_, Km, d_m in getattr(e, "mid_keyframes", None) or []:
                kst.append((f_c + int(i_), e.prior_state(Km, d_m)))
            kst.sort(key=lambda x: x[0])
            keyframes = dict(
                frames=[f for (f, _) in kst],
                global_orient=np.stack([np.asarray(st["global_orient"], np.float64) for (_, st) in kst]),
                body_pose=np.stack([clean_toes(st["body_pose"]) for (_, st) in kst]),
                pelvis=np.stack([np.asarray(st["pelvis"], np.float64) for (_, st) in kst]),
            )
        if mp in ("static", "static8"):
            h_c = body_heading(C["global_orient"])
            for f in range(f_c + 1, f_o + 1) if mp == "static" else range(f_c + 8, f_o + 1, 8):
                frames.append(f)
                xy.append(np.asarray(C["pelvis"], np.float64)[:2])
                if heads is not None:
                    heads.append(h_c)
    elif use_keyframes:
        keyframes = dict(
            frames=[f_c, f_o],
            global_orient=np.stack(
                [np.asarray(C["global_orient"], np.float64), np.asarray(O["global_orient"], np.float64)]
            ),
            body_pose=np.stack([clean_toes(C["body_pose"]), clean_toes(O["body_pose"])]),
            pelvis=np.stack([np.asarray(C["pelvis"], np.float64), np.asarray(O["pelvis"], np.float64)]),
        )
    elif not planted:
        for f, st in ((f_c, C), (f_o, O)):
            frames.append(f)
            xy.append(np.asarray(st["pelvis"])[:2])
            if heads is not None:
                heads.append(body_heading(st["global_orient"]))
    if lf_ is not None and keyframes is not None and (int(f_c) <= 0):
        keep_lf = [i_ for (i_, f_) in enumerate(keyframes["frames"]) if int(f_) > 0]
        keyframes = (
            dict(
                keyframes,
                frames=[keyframes["frames"][i_] for i_ in keep_lf],
                **{k_: np.asarray(keyframes[k_])[keep_lf] for k_ in ("global_orient", "body_pose", "pelvis")},
            )
            if keep_lf
            else None
        )
    step = getattr(e, "step_plan", None)
    if step is not None and planted:
        (p0, p1) = (np.asarray(C["pelvis"], np.float64)[:2], np.asarray(O["pelvis"], np.float64)[:2])
        (h0, h1) = (body_heading(C["global_orient"]), body_heading(O["global_orient"]))
        ks = []
        for k in ks + [step[1]]:
            u = (k - step[0]) / max(step[1] - step[0], 1)
            u = 3 * u * u - 2 * u**3
            frames.append(f_c + k)
            xy.append(p0 + u * (p1 - p0))
            if heads is not None:
                heads.append(h0 + u * wrap_angle(h1 - h0))
    if frames:
        order_ = np.argsort(frames, kind="stable")
        (_, first_) = np.unique(np.asarray(frames)[order_], return_index=True)
        sel_ = [int(order_[i]) for i in first_]
        (frames, xy) = ([frames[i] for i in sel_], [xy[i] for i in sel_])
        if heads is not None:
            heads = [heads[i] for i in sel_]
    (walk_weak, walk_weak_info) = ([], None)
    pelvis = dict(frames=frames, xy=np.asarray(xy).reshape(-1, 2)) if frames else None
    if pelvis is not None and heads is not None:
        pelvis["heading"] = np.asarray(continuous_headings(heads, h_walk0), np.float64)
    feet = None
    if planted and mp == "budget":
        planted = []
    if planted:
        f_plant = f_s
        fr = [f_plant]
        stance_of = np.zeros(len(fr), int)
        if step is not None:
            fr = [f for f in fr if f < f_c + step[0]] + list(range(f_c + step[1], F - 1))
            stance_of = np.array([0 if f < f_c + step[0] else 1 for f in fr], int)
        feet = {"frames": fr}
        for k_, side_ in enumerate(("left", "right")):
            on = side_ in planted
            feet[side_] = np.stack([feet_k[s_][0][k_] for s_ in stance_of]) if on else None
            feet[f"{side_}_rot"] = np.stack([feet_k[s_][1][k_] for s_ in stance_of]) if on else None
    reach_ap_m_ = 0.12 if a.role != "plan" else 0.06
    reach = e.approach_targets(0, Fa, n=n_ap, dist=reach_ap_m_, reach=True)
    release = e.approach_targets(1, Fr, n=n_ap, dist=0.06 if a.role == "plan" else 0.12, reach=False)
    approach_dir_info = None
    if a.role != "plan":
        try:
            nat_pt_ = None
            J_st_ = e.neutral_joints(st0_go_y, st0_bp, st0_pel)
            nat_pt_ = e.to_y(np.asarray(J_st_, np.float64)[20 if e.side == "left" else 21])
            ax_ = approach_axis_for(e, a, first_target_hand(e), e.side, nat_point=nat_pt_)
        except Exception as exc:
            (ax_, approach_dir_info) = (None, dict(error=f"{type(exc).__name__}: {str(exc)[:160]}"))
        if ax_ is not None:
            (P_k, _) = e.wrist_targets()
            turn_ = []
            for g_, pk_, u_s in ((reach, P_k[0], ax_["u"]), (release, P_k[-1], ax_["u_end"])):
                X_ = np.asarray(g_[e.side], np.float64)
                if not len(X_):
                    continue
                pk_ = np.asarray(pk_, np.float64)
                d_ = X_ - pk_[None]
                r_ = np.linalg.norm(d_, axis=1)
                u_new = np.array([u_s[0], -u_s[2], u_s[1]], np.float64)
                u_new /= max(np.linalg.norm(u_new), 1e-09)
                if g_ is reach:
                    e._approach_u_reach_prior = u_new.copy()
                    e._approach_u_solver = np.asarray(u_s, np.float64).copy()
                if r_.max() > 1e-06:
                    u_old = d_[int(np.argmax(r_))] / r_.max()
                    turn_.append(round(float(np.degrees(np.arccos(np.clip(u_old @ u_new, -1.0, 1.0)))), 1))
                g_[e.side] = pk_[None] + r_[:, None] * u_new[None]
            approach_dir_info = dict(
                from_=ax_["from_"],
                turned_deg=turn_,
                u_reach_z=[round(float(x), 3) for x in (ax_["u"][0], -ax_["u"][2], ax_["u"][1])],
                **{"plan": ax_["plan"]} if "plan" in ax_ else {},
            )
        elif approach_dir_info is None:
            approach_dir_info = dict(skipped="the hand path gives no approach direction")
    (P_, Rm) = e.wrist_targets()
    manip = e.wrist_prompt(range(n), P_, Rm)
    (side, other) = (e.side, "left" if e.side == "right" else "right")
    (approach_weak, approach_weak_info) = ([], None)
    (wf_, wp, wr) = ([], [], [])
    for g, off in ((reach, f_s), (manip, f_c), (release, f_o)):
        if g is reach and approach_weak:
            continue
        for i, f in enumerate(g["frames"]):
            wf_.append(int(f) + off)
            wp.append(np.asarray(g[side])[i])
            wr.append(np.asarray(g[f"{side}_rot"])[i])
    order = np.argsort(wf_, kind="stable")
    wf_ = list(np.asarray(wf_)[order])
    wp = np.asarray(wp)[order]
    wr = np.asarray(wr)[order]
    (_, keep) = np.unique(wf_, return_index=True)
    wrists = {
        "frames": [int(wf_[i]) for i in keep],
        side: wp[keep],
        f"{side}_rot": wr[keep],
        other: None,
        f"{other}_rot": None,
    }
    gaze_target = np.asarray(P_, np.float64).mean(0)
    pc_ = part_centre_rest(e)
    if pc_ is not None:
        gaze_target = pc_
    head = None
    J_s = e.neutral_joints(e.seed["global_orient"], e.seed["body_pose"], S["pelvis"])
    dz = float(J_s[15, 2] - J_s[0, 2])
    J_c = e.neutral_joints(e.K[0]["global_orient"], e.K[0]["body_pose"], C["pelvis"])[15]
    J_o = e.neutral_joints(e.K[1]["global_orient"], e.K[1]["body_pose"], O["pelvis"])[15]
    J_b = e.neutral_joints(e.stand_open["global_orient"], end["body_pose"], end["pelvis"])[15]
    cone = math.cos(math.radians(70.0))
    (fr, rots) = ([], [])
    rot_at = {}
    unit2 = lambda v: np.array([*np.asarray(v, float)[:2] / max(np.linalg.norm(np.asarray(v, float)[:2]), 1e-09), 0.0])
    body_c = unit2(R.from_rotvec(np.asarray(C["global_orient"])).apply([0, 0, 1.0]))
    body_o = unit2(R.from_rotvec(np.asarray(O["global_orient"])).apply([0, 0, 1.0]))
    s_full = max(L - (1.0 if a.role == "plan" else 0.6), 0.0)
    s_on = max(s_full - 1.0, 0.0)
    R_bh = None
    if a.role != "plan":
        with torch.no_grad():
            (_, Gb_) = e.nfk(
                torch.tensor(np.asarray(end["global_orient"], np.float32).reshape(1, 3)),
                torch.tensor(np.asarray(end["body_pose"], np.float32).reshape(1, 21, 3)),
                rotations=True,
            )
        R_bh = Gb_[0, 15].numpy().astype(np.float64)
    for f in range(0, F):
        if f <= f_s:
            s_ = L * walk_progress(f / max(f_s, 1), wprof, wt0)
            pos = np.array([*at(s_), S["pelvis"][2] + dz])
            body = body_c if frontal else unit2(tangent(s_))
            if not frontal and a.role != "plan":
                wt_ = float(np.clip((s_ - (L - 0.5)) / 0.5, 0.0, 1.0))
                wt_ = wt_ * wt_ * (3 - 2 * wt_)
                body = unit2((1 - wt_) * unit2(tangent(s_)) + wt_ * body_c)
            u = 1.0 if s_full <= s_on else float(np.clip((s_ - s_on) / (s_full - s_on), 0.0, 1.0))
            w_t = u * u * (3 - 2 * u)
            k_in = 0 if a.role == "plan" else 45
            if k_in > 0 and lf_ is None:
                w_t *= smoothstep(float(np.clip(f / k_in, 0.0, 1.0)))
        elif f <= f_c:
            w = (f - f_s) / max(f_c - f_s, 1)
            u = w * w * (3 - 2 * w)
            turned_ = a.role != "plan"
            b_ = (1 - u) * (body_c if frontal or turned_ else unit2(tangent(L))) + u * body_c
            body = unit2(b_)
            pos = (1 - w) * np.array([*at(L), S["pelvis"][2] + dz]) + w * J_c
            w_t = 1.0
        elif f <= f_o:
            w = (f - f_c) / max(f_o - f_c, 1)
            pos = (1 - w) * J_c + w * J_o
            body = unit2((1 - w) * body_c + w * body_o)
            w_t = 1.0
        else:
            w = (f - f_o) / max(F - 1 - f_o, 1)
            pos = (1 - w) * J_o + w * J_b
            body = body_o
            gr_ = "target" if a.role == "plan" else "ease_all"
            w_t = (
                1.0 - smoothstep(float(np.clip(w, 0.0, 1.0)))
                if gr_ == "ease_all"
                else 1.0 - smoothstep(float(np.clip((w - 1 / 3) * 1.5, 0.0, 1.0)))
                if gr_ == "ease"
                else 1.0
            )
        tgt = gaze_target
        R_t = look_rotation(
            pos,
            tgt,
            body,
            cone_deg=70.0,
            bound_deg=gaze_bound_of(a),
            steep=(0.2, 0.5) if a.role == "plan" else (0.1, 0.3),
        )
        ahead = pos + 2.5 * body + np.array([0.0, 0.0, -0.65])
        R_f = look_rotation(pos, ahead, body) if f <= f_o or R_bh is None else R_bh
        from scipy.spatial.transform import Slerp

        rot_at[f] = Slerp([0.0, 1.0], R.from_matrix(np.stack([R_f, R_t])))([w_t]).as_matrix()[0]
        if a.role != "plan" and f <= f_c:
            lead_ = 24
            f_e0 = max(f_s - lead_, 1)
            if f <= f_s:
                p_walk = head_pitch(R_f)
            if f <= f_e0:
                rot_at[f] = head_with_pitch(rot_at[f], p_walk)
            else:
                u_ = smoothstep((f - f_e0) / max(f_c - f_e0, 1))
                rot_at[f] = head_with_pitch(rot_at[f], (1 - u_) * p_walk + u_ * head_pitch(rot_at[f]))
        if a.role == "cosimulation":
            rot_at[f] = head_share_pitch(rot_at[f])
        if 1 <= f <= F - 2 and (not (keyframes is not None and f in keyframes["frames"])):
            fr.append(f)
            rots.append(rot_at[f])
    for f in range(1, F - 1) if not rot_at else ():
        if keyframes is not None and f in keyframes["frames"]:
            continue
        if f <= f_s:
            s_ = L * walk_progress(f / f_s, wprof, wt0)
            if L - s_ > (1.0 if a.role == "plan" else 0.6):
                continue
            pos = np.array([*at(s_), S["pelvis"][2] + dz])
            body = R.from_rotvec(np.asarray(C["global_orient"])).apply([0, 0, 1.0]) if frontal else tangent(s_)
        elif f <= f_c:
            w = (f - f_s) / max(f_c - f_s, 1)
            arrive = np.array([*np.asarray(Arr["pelvis"])[:2], S["pelvis"][2] + dz])
            body_c = R.from_rotvec(np.asarray(C["global_orient"])).apply([0, 0, 1.0])
            arrive = np.array([*at(L), S["pelvis"][2] + dz])
            unit = lambda v: np.array(
                [*np.asarray(v, float)[:2] / max(np.linalg.norm(np.asarray(v, float)[:2]), 1e-09), 0.0]
            )
            body_w = unit(body_c if frontal else tangent(L))
            u = w * w * (3 - 2 * w)
            body = (1 - u) * body_w + u * unit(body_c)
            pos = (1 - w) * arrive + w * J_c
        elif f <= f_o:
            w = (f - f_c) / max(f_o - f_c, 1)
            pos = (1 - w) * J_c + w * J_o
            body = R.from_rotvec(np.asarray(C["global_orient"])).apply([0, 0, 1.0])
        else:
            w = (f - f_o) / max(F - 1 - f_o, 1)
            pos = (1 - w) * J_o + w * J_b
            body = R.from_rotvec(np.asarray(O["global_orient"])).apply([0, 0, 1.0])
        look = gaze_target - pos
        (hb, hl) = (np.asarray(body, float)[:2], look[:2])
        steep = np.linalg.norm(hl) < 0.5 * np.linalg.norm(look)
        if not steep and hb @ hl / (np.linalg.norm(hb) * np.linalg.norm(hl) + 1e-12) < cone:
            continue
        if steep and hb @ hl < -0.2 * np.linalg.norm(hb) * np.linalg.norm(look):
            continue
        fr.append(f)
        rots.append(look_rotation(pos, gaze_target, body))
    if fr:
        head = dict(frames=fr, rot=np.stack(rots))
    gaze_baked = []
    head_frac_ = {}
    if head is not None:
        on = set(head["frames"])
        if 1 in on and (not (lf_ is not None and int(f_c) == 0)):
            A_ = dict(
                A_,
                body_pose=bake_gaze(
                    e, A_["global_orient"], A_["body_pose"], A_["pelvis"], gaze_target, rot=rot_at.get(0)
                ),
            )
            gaze_baked.append("A")
        if F - 2 in on:
            end = dict(
                end,
                body_pose=bake_gaze(
                    e, end["global_orient"], end["body_pose"], end["pelvis"], gaze_target, rot=rot_at.get(F - 1)
                ),
            )
            gaze_baked.append("B")
        if keyframes is not None:
            for i, f in enumerate(keyframes["frames"]):
                if f - 1 in on or f + 1 in on:
                    i_m = int(np.clip(f - f_c, 0, n - 1))
                    d_k = e.d_closed + (e.d_open - e.d_closed) * i_m / max(n - 1, 1)
                    (bp_k, frac, d0_, d1_) = bake_gaze_clear(
                        e,
                        keyframes["global_orient"][i],
                        keyframes["body_pose"][i],
                        keyframes["pelvis"][i],
                        gaze_target,
                        rot_at.get(f),
                        d_k,
                        part_i=i_m,
                    )
                    keyframes["body_pose"][i] = bp_k
                    gaze_baked.append(
                        f"keyframe {f}"
                        + (f" ({100 * frac:.0f}%: head {100 * d0_:.1f} cm deep as solved)" if frac < 1 else "")
                    )
                    head_frac_[int(f)] = float(frac)
                    if frac < 1 and head is not None:
                        (_, Gk) = e.neutral_joints(
                            go_y_of(keyframes["global_orient"][i]), bp_k, keyframes["pelvis"][i], rotations=True
                        )
                        from scipy.spatial.transform import Slerp

                        Wg = 10
                        for j_, fj in enumerate(head["frames"]):
                            if abs(fj - f) < Wg:
                                w_ = 1.0 - abs(fj - f) / Wg
                                w_ = w_ * w_ * (3 - 2 * w_)
                                head["rot"][j_] = Slerp(
                                    [0.0, 1.0], R.from_matrix(np.stack([head["rot"][j_], np.asarray(Gk[15])]))
                                )([w_]).as_matrix()[0]
    if (
        a.role != "plan"
        and head is not None
        and (keyframes is not None)
        and any((v_ < 1.0 for v_ in head_frac_.values()))
    ):
        kf_h_ = sorted((int(x_) for x_ in keyframes["frames"]))
        drop_h_ = set()
        for i_, f_ in enumerate(kf_h_):
            if head_frac_.get(f_, 1.0) < 1.0:
                drop_h_ |= set(
                    range(kf_h_[i_ - 1] if i_ > 0 else int(f_s), (kf_h_[i_ + 1] if i_ + 1 < len(kf_h_) else int(F)) + 1)
                )
        keep_h_ = [j_ for (j_, f_) in enumerate(head["frames"]) if int(f_) not in drop_h_]
        gaze_baked.append(f"head prompts dropped on {len(head['frames']) - len(keep_h_)} frames")
        head = dict(head, frames=[head["frames"][j_] for j_ in keep_h_], rot=np.asarray(head["rot"])[keep_h_])
    plan_info = None
    reach_timing_info = None
    stroke_rot = None
    import fulldexart.body_motion.wrist_path_plan as WP

    if not hasattr(e, "_barriers"):
        e._barriers = PM.build_barriers(e)
    (_mv, fo) = e._barriers
    barrier = getattr(fo, "barrier", None)
    if barrier is not None:
        wj = PM.WRIST_JOINT[side]
        d_c = e.d_closed

        def sdf(P):
            Py = e.to_y(np.asarray(P.cpu().numpy(), np.float64) + np.array([0.0, 0.0, d_c]))
            return barrier.signed_distance(
                torch.tensor(
                    Py,
                    dtype=torch.float32,
                    device=barrier._grid_tensor.device if getattr(barrier, "_grid_tensor", None) is not None else "cpu",
                )
            ).cpu()

        (J_stand, G_stand) = e.neutral_joints(st0_go_y, st0_bp, st0_pel, rotations=True)
        start = J_stand[wj]
        goal = np.asarray(reach[side])[0]
        sdf_r = sdf_l = sdf
        if a.role != "plan":
            import fulldexart.scene.scene_occupancy as SO

            cy = e.to_y(np.asarray(start, np.float64)[None] + np.array([0.0, 0.0, d_c]))[0]
            (lo_r, hi_r) = (cy - np.array([1.2, 1.4, 1.2]), cy + np.array([1.2, 1.2, 1.2]))
            room_r = SO.SceneSDF(
                SO.episode_solids(e.E, lo_r, hi_r, part_T=e.M[0], leg_fill=e.leg_fill), e.floor, lo_r, hi_r, pitch=0.02, build_device=e.dev
            )
            room_l = SO.SceneSDF(
                SO.episode_solids(e.E, lo_r, hi_r, part_T=e.M[-1], leg_fill=e.leg_fill), e.floor, lo_r, hi_r, pitch=0.02, build_device=e.dev
            )

            def _with_room(room):

                def f_(P):
                    Py = torch.tensor(
                        e.to_y(np.asarray(P.cpu().numpy(), np.float64) + np.array([0.0, 0.0, d_c])), dtype=torch.float32
                    )
                    return torch.minimum(sdf(P).float().cpu(), room(Py).float().cpu())

                return f_

            (sdf_r, sdf_l) = (_with_room(room_r), _with_room(room_l))
        back = np.asarray(release[side])[-1]
        (J_end, G_end) = e.neutral_joints(
            e.stand_open["global_orient"], end["body_pose"], end["pelvis"], rotations=True
        )
        cap_r = cap_l = dict()
        h_len = 0.0 if a.role == "plan" else 0.14
        if h_len > 0:
            with torch.no_grad():
                J0_ = e.nfk(torch.zeros(1, 3), torch.zeros(1, 21, 3))
            J0_ = (J0_[0] if isinstance(J0_, tuple) else J0_)[0].numpy()
            ax_ = J0_[wj] - J0_[wj - 2]
            ax_ = ax_ / np.linalg.norm(ax_)
            g_r = np.asarray(reach[f"{side}_rot"])[0] @ ax_
            g_l = np.asarray(release[f"{side}_rot"])[-1] @ ax_
            cap_r = dict(hand_dirs=np.stack([G_stand[wj] @ ax_, g_r]), hand_len=h_len)
            cap_l = dict(hand_dirs=np.stack([G_end[wj] @ ax_, g_l]), hand_len=h_len)
        sol_ = "band" if a.role == "plan" else "fine_band"
        init_r = None
        k_tan = 0.0 if a.role == "plan" else 0.4
        u_ap = getattr(e, "_approach_u_reach_prior", None)
        if k_tan > 0 and u_ap is not None:
            (tg_s0, tg_a) = (np.asarray(start, np.float64), np.asarray(goal, np.float64))
            tg_len = float(np.linalg.norm(tg_a - tg_s0))
            if tg_len > 0.001:
                tg_d0 = (tg_a - tg_s0) / tg_len
                u_ap = np.asarray(u_ap, np.float64) / max(float(np.linalg.norm(u_ap)), 1e-09)
                (tg_p1, tg_p2) = (tg_s0 + k_tan * tg_len * tg_d0, tg_a + k_tan * tg_len * u_ap)
                tg_t = np.linspace(0.0, 1.0, 25)[:, None]
                init_r = (
                    (1 - tg_t) ** 3 * tg_s0
                    + 3 * (1 - tg_t) ** 2 * tg_t * tg_p1
                    + 3 * (1 - tg_t) * tg_t**2 * tg_p2
                    + tg_t**3 * tg_a
                )
        (band_r, info_r) = WP.plan(
            sdf_r, start, goal, clearance_m=0.05, approach_m=reach_ap_m_ + 0.02, solver=sol_, init_band=init_r, **cap_r
        )
        if init_r is not None:
            info_r = dict(info_r, tangent_init=k_tan)
        (band_l, info_l) = WP.plan(
            sdf_l,
            J_end[wj],
            back,
            clearance_m=0.05,
            approach_m=0.08 if a.role == "plan" else 0.12 + 0.02,
            solver=sol_,
            **cap_l,
        )
        (extra_f, extra_p) = ([], [])
        n_reach_free = Fa - 1 - n_ap
        free_r = 0 if a.role == "plan" else 10
        need_r = a.role != "plan" or float(info_r.get("worst_violation_before_mm", 2.0)) > 1.0
        need_l = a.role != "plan" or float(info_l.get("worst_violation_before_mm", 2.0)) > 1.0
        if need_r and free_r == 0 and (a.role == "plan"):
            extra_f.append(f_s)
            extra_p.append(np.asarray(start, np.float64))
        reach_wps = WP.eased_waypoints(band_r, n_reach_free) if need_r else []
        lead_b = 0
        if a.role != "plan":
            pa_ = (
                np.asarray(band_r, np.float64)
                if need_r
                else np.stack([np.asarray(start, np.float64), np.asarray(goal, np.float64)])
            )
            path_b = np.concatenate([pa_, np.asarray(P_[0], np.float64)[None]], 0)
            (path_b, round_info_) = round_reach_polyline(
                path_b,
                sdf=sdf_r,
                hand_dirs=cap_r.get("hand_dirs"),
                hand_len=float(cap_r.get("hand_len", 0.0) or 0.0),
                frames=max(f_c - f_s, 1),
            )
            cum_b = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_b, axis=0), axis=1))])
            lead_b = max(0, min(15, max(f_s - 1, 0)))
            T_b = float(max(f_c - f_s + lead_b, 1))
            mj_b = lambda x: x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
            at_b = lambda f_: np.array(
                [
                    np.interp(
                        float(cum_b[-1]) * mj_b(float(np.clip((f_ - (f_s - lead_b)) / T_b, 0.0, 1.0))),
                        cum_b,
                        path_b[:, k_],
                    )
                    for k_ in range(3)
                ]
            )
            ap_fr_b = sorted((int(f_) + f_s for f_ in reach["frames"]))
            wr_pos = np.asarray(wrists[side], np.float64).copy()
            for i_, f_ in enumerate(wrists["frames"]):
                if int(f_) in ap_fr_b:
                    wr_pos[i_] = at_b(int(f_))
            wrists = dict(wrists, **{side: wr_pos})
            reach_wps = [(f, at_b(f_s + f)) for f in range(6 - lead_b, n_reach_free, 6)]
            reach_timing_info = dict(
                path_m=round(float(cum_b[-1]), 3),
                frames=int(T_b),
                waypoints=len(reach_wps),
                lead=lead_b,
                approach_start_speed_m_s=round(float(np.linalg.norm(at_b(ap_fr_b[1]) - at_b(ap_fr_b[0])) * 30.0), 3)
                if len(ap_fr_b) > 1
                else None,
                **{"round": round_info_} if round_info_ is not None else {},
            )
            if len(ap_fr_b) and reach.get(f"{side}_rot") is not None:
                R0_s = np.asarray(G_stand[wj], np.float64)
                R1_s = np.asarray(reach[f"{side}_rot"], np.float64)[0]
                (f0_s, f1_s) = (float(f_s - lead_b), float(ap_fr_b[0]))
                if float(f_c) > f1_s:
                    f1_s = float(f_c)
                f0_stroke_rs = f0_s
                fa_rs = None
                ch_rs = dict(
                    go0=st0_go_y,
                    bp0=st0_bp,
                    pel0=st0_pel,
                    go1=e.K[0]["global_orient"],
                    bp1=C["body_pose"],
                    pel1=C["pelvis"],
                    s0=float(f_s - lead_b),
                    T=float(T_b),
                )
                try:
                    (_, G_kc_rs) = e.neutral_joints(
                        e.K[0]["global_orient"], C["body_pose"], C["pelvis"], rotations=True
                    )
                    F0_rs = np.asarray(G_stand[wj - 2], np.float64)
                    F1_rs = np.asarray(G_kc_rs[wj - 2], np.float64)
                    fa_rs = dict(
                        F0=F0_rs, F1=F1_rs, Q0=F0_rs.T @ R0_s, Q1=F1_rs.T @ R1_s, s0=float(f_s - lead_b), T=float(T_b)
                    )
                    fa_rs["chain"] = ch_rs
                except Exception as exc_:
                    print(f"not computed: the turn in the forearm's frame ({type(exc_).__name__}: {exc_})", flush=True)
                if f1_s > f0_s + 1:
                    rdeg_rs = float(np.degrees(R.from_matrix(R1_s @ R0_s.T).magnitude()))
                    if fa_rs is not None:
                        rdeg_rs = float(np.degrees(R.from_matrix(fa_rs["Q1"] @ fa_rs["Q0"].T).magnitude()))
                    hdeg_rs = float(np.degrees(R.from_matrix(R1_s @ R0_s.T).magnitude()))
                    if getattr(a, "reach_rot_bound", "wrist") == "hand":
                        rdeg_rs = max(rdeg_rs, hdeg_rs)
                    nmin_rs = float(np.ceil(rdeg_rs / 150.0 * 30.0))
                    f0_new = max(f0_s, min(f0_s + 0.5 * float(T_b), f1_s - nmin_rs))
                    clear_rs = None
                    clr_m_ = float(getattr(a, "reach_rot_clear", 0.0) or 0.0)
                    h_len_rs = 0.14
                    if clr_m_ > 0 and fa_rs is not None and len(ap_fr_b):
                        from scipy.spatial.transform import Slerp as _Slerp_c

                        with torch.no_grad():
                            J0_c = e.nfk(torch.zeros(1, 3), torch.zeros(1, 21, 3))
                        J0_c = (J0_c[0] if isinstance(J0_c, tuple) else J0_c)[0].numpy()
                        ax_c = J0_c[wj] - J0_c[wj - 2]
                        ax_c = ax_c / np.linalg.norm(ax_c)
                        sl_Qc = _Slerp_c([0.0, 1.0], R.from_matrix(np.stack([fa_rs["Q0"], fa_rs["Q1"]])))
                        if fa_rs.get("chain") is not None:
                            at_chc = chain_pose(e, fa_rs["chain"])
                            F_at = lambda v_: np.asarray(at_chc(v_)[wj - 2], np.float64)
                        else:
                            sl_Fc = _Slerp_c([0.0, 1.0], R.from_matrix(np.stack([fa_rs["F0"], fa_rs["F1"]])))
                            F_at = lambda v_: sl_Fc([v_]).as_matrix()[0]
                        mjc = lambda x: x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
                        fr_c = list(range(int(np.ceil(f0_s)), int(ap_fr_b[0])))
                        pos_c = np.stack([at_b(f_) for f_ in fr_c]) if fr_c else np.zeros((0, 3))
                        Fm_c = [
                            F_at(mjc(float(np.clip((f_ - fa_rs["s0"]) / max(fa_rs["T"], 1.0), 0.0, 1.0))))
                            for f_ in fr_c
                        ]
                        ss_c = np.linspace(0.0, 1.0, 8)
                        if getattr(a, "reach_rot_clear_shape", "line") == "box":
                            up_c = np.array([0.0, 0.0, 1.0])
                            lat_c = np.cross(ax_c, up_c)
                            lat_c = lat_c / max(np.linalg.norm(lat_c), 1e-09)
                            nrm_c = np.cross(lat_c, ax_c)
                            nrm_c = nrm_c / max(np.linalg.norm(nrm_c), 1e-09)
                            (hw_c, ht_c) = (
                                0.5 * float(getattr(a, "reach_rot_clear_box", [0.09, 0.03])[0]),
                                0.5 * float(getattr(a, "reach_rot_clear_box", [0.09, 0.03])[1]),
                            )
                            off_c = np.stack(
                                [
                                    s_ * h_len_rs * ax_c + l_ * lat_c + n_ * nrm_c
                                    for s_ in ss_c
                                    for l_ in (-hw_c, 0.0, hw_c)
                                    for n_ in (-ht_c, ht_c)
                                ]
                            )
                        else:
                            off_c = np.stack([s_ * h_len_rs * ax_c for s_ in ss_c])

                        def worst_c(f0c):
                            if not fr_c:
                                return (np.inf, None)
                            rots = []
                            for k_, f_ in enumerate(fr_c):
                                u_ = float(np.clip((f_ - f0c) / max(f1_s - f0c, 1e-06), 0.0, 1.0))
                                rots.append(Fm_c[k_] @ sl_Qc([mjc(u_)]).as_matrix()[0])
                            pts = pos_c[:, None, :] + np.einsum("fij,pj->fpi", np.stack(rots), off_c)
                            d_ = (
                                sdf_r(torch.tensor(pts.reshape(-1, 3), dtype=torch.float32))
                                .detach()
                                .cpu()
                                .numpy()
                                .reshape(len(fr_c), -1)
                                .min(1)
                            )
                            k_ = int(np.argmin(d_))
                            return (float(d_[k_]), int(fr_c[k_]))

                        (w_hi, fw_hi) = worst_c(f0_new)
                        best_ = (w_hi, f0_new, fw_hi)
                        f0_pick = f0_new if w_hi >= clr_m_ else None
                        if f0_pick is None:
                            for f0c in np.arange(
                                np.floor(f0_new) - (1.0 if np.floor(f0_new) == f0_new else 0.0), f0_s - 1e-06, -1.0
                            ):
                                (w_c, fw_c) = worst_c(float(f0c))
                                if w_c > best_[0]:
                                    best_ = (w_c, float(f0c), fw_c)
                                if w_c >= clr_m_:
                                    f0_pick = float(f0c)
                                    break
                        clear_rs = dict(
                            margin_m=clr_m_,
                            shape=getattr(a, "reach_rot_clear_shape", "line"),
                            peak_rule_f0=round(f0_new, 1),
                            worst_at_peak_rule_mm=round(1000 * w_hi, 1),
                            frame_at_peak_rule=fw_hi,
                            conflict=f0_pick is None,
                        )
                        if f0_pick is None:
                            f0_pick = best_[1]
                        clear_rs.update(f0=round(f0_pick, 1), worst_mm=round(1000 * worst_c(f0_pick)[0], 1))
                        f0_new = f0_pick
                    reach_timing_info["rot_start"] = dict(
                        stroke_f0=f0_s,
                        f0=round(f0_new, 1),
                        min_frames=nmin_rs,
                        **{"hand_turn_deg": round(hdeg_rs, 1)}
                        if getattr(a, "reach_rot_bound", "wrist") == "hand"
                        else {},
                        **{"clear": clear_rs} if clear_rs is not None else {},
                    )
                    f0_s = f0_new
                if f1_s > f0_s + 1:
                    stroke_rot = dict(f0=f0_s, f1=f1_s, R0=R0_s, R1=R1_s)
                    if fa_rs is not None:
                        stroke_rot["forearm"] = fa_rs
                        reach_timing_info["rot_frame"] = dict(
                            frame="forearm",
                            wrist_turn_deg=round(
                                float(np.degrees(R.from_matrix(fa_rs["Q1"] @ fa_rs["Q0"].T).magnitude())), 1
                            ),
                            forearm_turn_deg=round(
                                float(np.degrees(R.from_matrix(fa_rs["F1"] @ fa_rs["F0"].T).magnitude())), 1
                            ),
                        )
                    if f0_s > f0_stroke_rs:
                        stroke_rot["hold_from"] = f0_stroke_rs
                        reach_timing_info["rot_hold"] = dict(frames=[round(f0_stroke_rs, 1), round(f0_s, 1)])
                    reach_timing_info["rot_deg"] = round(float(np.degrees(R.from_matrix(R1_s @ R0_s.T).magnitude())), 1)
                    reach_timing_info["rot_frames"] = int(f1_s - f0_s)
                    reach_timing_info["ap_frames"] = int(len(ap_fr_b))
        lead_free_ = lead_b if a.role != "plan" else 0
        for f, p_ in reach_wps:
            if -lead_free_ <= f < free_r - lead_free_ if lead_free_ > 0 else 0 <= f < free_r:
                continue
            extra_f.append(f_s + f)
            extra_p.append(p_)
        n_rp = n_ap
        n_rel_free = Fr - 1 - n_rp
        for f, p_ in WP.eased_waypoints(band_l[::-1], n_rel_free) if need_l else []:
            if f > n_rel_free - free_r:
                continue
            extra_f.append(f_o + n_rp + f)
            extra_p.append(p_)
        if extra_f:
            wf_all = list(wrists["frames"]) + extra_f
            wp_all = np.concatenate([np.asarray(wrists[side]), np.asarray(extra_p)])
            rot_all = np.concatenate([np.asarray(wrists[f"{side}_rot"]), np.full((len(extra_f), 3, 3), np.nan)])
            order = np.argsort(wf_all, kind="stable")
            wrists = {
                "frames": [int(wf_all[i]) for i in order],
                side: wp_all[order],
                f"{side}_rot": rot_all[order],
                other: None,
                f"{other}_rot": None,
            }
        rots = wrists[f"{side}_rot"]
        known = [i for i in range(len(rots)) if not np.isnan(rots[i]).any()]
        if known:
            from scipy.spatial.transform import Slerp

            kf = [float(wrists["frames"][i]) for i in known]
            kR = [np.asarray(rots[i]) for i in known]
            if extra_f:
                if f_s < kf[0]:
                    (kf, kR) = ([float(f_s)] + kf, [G_stand[wj]] + kR)
                if F - 1 > kf[-1]:
                    (kf, kR) = (kf + [float(F - 1)], kR + [G_end[wj]])
            kf = np.asarray(kf)
            sl = Slerp(kf, R.from_matrix(np.asarray(kR)))
            for i in range(len(rots)):
                if np.isnan(rots[i]).any():
                    f = float(np.clip(wrists["frames"][i], kf[0], kf[-1]))
                    rots[i] = sl([f]).as_matrix()[0]
            wrists[f"{side}_rot"] = rots
        plan_info = dict(
            reach=info_r,
            release=info_l,
            waypoints=len(extra_f),
            clearance_m=0.05,
            mode="auto" if a.role == "plan" else "on",
            prescribed=dict(reach=bool(need_r), release=bool(need_l)),
        )
    k_rot = 0 if a.role == "plan" else 2
    if k_rot > 0 and wrists.get(f"{side}_rot") is not None:
        rots = np.array(wrists[f"{side}_rot"], np.float64, copy=True)
        if stroke_rot is not None:
            from scipy.spatial.transform import Slerp as _Slerp_s

            _sl_s = _Slerp_s([0.0, 1.0], R.from_matrix(np.stack([stroke_rot["R0"], stroke_rot["R1"]])))
            if stroke_rot.get("forearm") is not None:
                _sl_F = _Slerp_s(
                    [0.0, 1.0], R.from_matrix(np.stack([stroke_rot["forearm"]["F0"], stroke_rot["forearm"]["F1"]]))
                )
                _sl_Q = _Slerp_s(
                    [0.0, 1.0], R.from_matrix(np.stack([stroke_rot["forearm"]["Q0"], stroke_rot["forearm"]["Q1"]]))
                )
                if stroke_rot["forearm"].get("chain") is not None:
                    at_ch_ = chain_pose(e, stroke_rot["forearm"]["chain"])
                    _sl_F = lambda vv: R.from_matrix(at_ch_(vv[0])[PM.WRIST_JOINT[side] - 2][None])
            if stroke_rot.get("route") is not None:
                (_sl_s, rr_info_) = arm_route(e, stroke_rot, side, PM.WRIST_JOINT[side])
        for i, f in enumerate(wrists["frames"]):
            if stroke_rot is not None and f < f_c:
                if f < stroke_rot["f1"]:
                    u_s = float(np.clip((f - stroke_rot["f0"]) / (stroke_rot["f1"] - stroke_rot["f0"]), 0.0, 1.0))
                    fa_p = stroke_rot.get("forearm")
                    if u_s <= 0.0:
                        hf_ = stroke_rot.get("hold_from")
                        if hf_ is not None and f >= hf_ and (fa_p is not None):
                            v_p = float(np.clip((f - fa_p["s0"]) / max(fa_p["T"], 1.0), 0.0, 1.0))
                            v_p = v_p**3 * (10.0 - 15.0 * v_p + 6.0 * v_p * v_p)
                            rots[i] = _sl_F([v_p]).as_matrix()[0] @ fa_p["Q0"]
                        else:
                            rots[i] = (
                                np.asarray(stroke_rot["R0"], np.float64) if hf_ is not None and f >= hf_ else np.nan
                            )
                    elif fa_p is not None:
                        v_p = float(np.clip((f - fa_p["s0"]) / max(fa_p["T"], 1.0), 0.0, 1.0))
                        v_p = v_p**3 * (10.0 - 15.0 * v_p + 6.0 * v_p * v_p)
                        rots[i] = (
                            _sl_F([v_p]).as_matrix()[0]
                            @ _sl_Q([u_s**3 * (10.0 - 15.0 * u_s + 6.0 * u_s * u_s)]).as_matrix()[0]
                        )
                    else:
                        rots[i] = _sl_s([u_s**3 * (10.0 - 15.0 * u_s + 6.0 * u_s * u_s)]).as_matrix()[0]
                continue
            if not (f == f_c or f == f_o or (f_c < f < f_o and (f - f_c) % k_rot == 0)):
                rots[i] = np.nan
        wrists = dict(wrists, **{f"{side}_rot": rots})
    win = dict(A=A_, B=end, ctx=e.ctx, wrists=wrists)
    if walk_weak:
        win["weak"] = list(win.get("weak") or []) + walk_weak
    if approach_weak:
        win["weak"] = list(win.get("weak") or []) + approach_weak
    arrival_feet_info = None
    if a.role != "plan" and f_s > 4:
        (fa_w, fb_w) = (int(max(f_s - 10, 1)), int(f_s + 4))
        af_ = []
        for k_, jn_a in enumerate(("left_ankle", "right_ankle")):
            p_ = np.asarray(feet_k[0][0][k_], np.float64)
            af_.append(dict(type="reach", joint=jn_a, frames=[fa_w, fb_w], pos=[float(p_[0]), float(p_[1])], tol=0.03))
        win["weak"] = list(win.get("weak") or []) + af_
        arrival_feet_info = dict(frames=[fa_w, fb_w], tol_m=0.03)
    text = None
    if lf_ is None:
        cls = str(json.loads((e.E / "scenario.json").read_text(encoding="utf-8")).get("object_class") or e.key.split("__")[0]).lower()
        place = {"faucet": "sink", "sink": "sink", "oven": "oven", "microwave": "microwave"}.get(cls)
        if place is not None:
            text = f"a person walks forward a few steps and stops in front of the {place}"
        if text is not None:
            win["text"] = text
    if pelvis is not None:
        win["pelvis"] = pelvis
    if mp == "budget":
        turn_walk = (
            float(np.sum(np.abs(np.diff(pelvis["heading"])))) if pelvis is not None and "heading" in pelvis else 0.0
        )
        win["budget"] = dict(travel_cm=100.0 * L + 25.0, turn_deg=float(np.degrees(turn_walk)) + 25.0)
    if feet is not None:
        win["feet"] = feet
    if keyframes is not None:
        win["keyframes"] = keyframes
    if head is not None:
        win["head"] = head
    free_still_info = None
    if a.role != "plan":
        sf_ = "left" if e.side == "right" else "right"
        lam_s = 0.0
        a_s = int(f_c)
        b_s = int(f_o)
        fw_info_ = None
        if win.get("keyframes") is not None and (not getattr(a, "reuse_output", None)):
            kfr_w_ = [int(x_) for x_ in np.asarray(win["keyframes"]["frames"]).reshape(-1)]
            st_w_ = {int(f_c): (e.K[0], e.M[0]), int(f_o): (e.K[1], e.M[-1])}
            for i_w_, Km_w_, _d_w_ in getattr(e, "mid_keyframes", None) or []:
                st_w_[int(f_c) + int(i_w_)] = (Km_w_, e.M[int(np.clip(int(i_w_), 0, len(e.M) - 1))])
            on_w_ = [f_ for f_ in kfr_w_ if a_s <= f_ <= b_s and f_ in st_w_]
            if on_w_:
                (arms_w_, fw_info_) = free_arm_world(
                    e, [st_w_[f_] for f_ in on_w_], ref=getattr(e, "arrival", None), keep_own=True
                )
                rows_w_ = [12, 15, 17, 19] if sf_ == "left" else [13, 16, 18, 20]
                bp_w_ = np.array(win["keyframes"]["body_pose"], np.float64, copy=True).reshape(len(kfr_w_), 21, 3)
                for f_, r_ in zip(on_w_, arms_w_):
                    bp_w_[kfr_w_.index(f_), rows_w_] = r_
                win["keyframes"] = dict(win["keyframes"], body_pose=bp_w_)
                fw_info_ = dict(fw_info_, frames=on_w_)
        win["still"] = [
            dict(
                joint=f"{sf_}_wrist",
                frames=[a_s, b_s],
                lam=lam_s,
                K=1,
                T=None,
                mode="gauss",
                anchor_lam=0.0,
                hold_kf=fw_info_ is None,
            )
        ]
        free_still_info = dict(
            free_side=sf_,
            keyframe_free_joints=(win.get("keyframes") or {}).get("free_joints"),
            still=win.get("still"),
            world=fw_info_,
        )
    wrist_joint_info = None
    if a.role != "plan":
        wrist_joint_info = reach_wrist_joint(win, side, f_s, f_c, stroke_rot)
        wrists = win["wrists"]
    layout_lf = None
    if lf_ is not None:
        drop_lf = layout_sanitize_window(win, F)
        wrists = win["wrists"]
        feet = win.get("feet")
        head = win.get("head")
        if keyframes is not None:
            kf_lf = [int(f_) for f_ in keyframes["frames"]]
            if any((not 1 <= f_ <= F - 2 for f_ in kf_lf)):
                keyframes = win.get("keyframes")
        layout_lf = dict(
            T=int(lf_["T"]),
            f_c=int(f_c),
            f_o=int(f_o),
            f_s=int(f_s),
            n=int(n),
            reach_frames=int(Fa),
            release_frames=int(Fr),
            F_generated=int(F),
            start_mode=lf_["mode"],
            d_start=float(d_start_lf),
            dropped_conditions=drop_lf or None,
            authored_articulation=lf_.get("restored"),
            start_arm=arm_lf,
            start_pose=None,
        )
    conditions = dict(
        version="v4",
        wrist_plan=plan_info,
        walk_frames=int(f_s),
        walk_m=round(L, 3),
        walk_avg_speed_m_s=round(L / (f_s / 30.0), 2) if f_s > 0 else None,
        walk_timing="smoothstep by arc length, ending at the closed keyframe pelvis",
        pelvis_xy_frames=len(frames),
        pelvis_heading=heads is not None,
        planted_feet=planted,
        plant_from="arrival" if planted else None,
        stance="auto",
        stance_feet_moved_cm=(100 * moved).round(2).tolist(),
        wrist_frames=len(wrists["frames"]),
        keyframes=list(keyframes["frames"]) if keyframes is not None else None,
        gaze_frames=len(head["frames"]) if head is not None else 0,
        gaze_target=np.round(gaze_target, 3).tolist(),
        arms="relaxed",
        toes="standing seed toes on A / B / keyframes",
        plant=None,
        samples=int(a.samples),
        end="stand_open",
        manip_pelvis=mp,
        budget=win.get("budget"),
        reach_free_frames=0 if a.role == "plan" else 10,
        reach_near_m=0.0,
        walk_feet=None,
        manip_feet=None,
        gaze_baked=gaze_baked,
        walk_pelvis="onset" if a.role == "plan" else "sparse",
        walk_pelvis_frames=list(frames),
        text=text,
        feet_hold="arrival",
        feet_frames=len(feet["frames"]) if feet else 0,
        reach_frac=1.0,
        release_spread=getattr(e, "release_spread", None),
        opening_pelvis_every=0,
        weak_walk=walk_weak_info,
        approach_dir=approach_dir_info,
        free_hand_region=None,
        free_arm_joints=None,
        reach_wrist_joint=wrist_joint_info,
        approach_weak=approach_weak_info,
        reach_timing=reach_timing_info,
        arrival_feet=arrival_feet_info,
        arrival_hold=None,
        free_still=free_still_info,
        keyframe_free_legs=None,
        program_mid_trunk=None,
    )
    if layout_lf is not None:
        conditions["layout_fixed"] = layout_lf
    return dict(
        win=win,
        F=F,
        f_s=f_s,
        f_c=f_c,
        f_o=f_o,
        n=n,
        Fa=Fa,
        Fr=Fr,
        n_ap=n_ap,
        wrists=wrists,
        feet=feet,
        planted=planted,
        b_open=False,
        keyframes=keyframes,
        head=head,
        gaze_target=gaze_target,
        conditions=conditions,
        walk_info=walk_info,
        L=L,
        side=side,
        other=other,
        **{"layout": layout_lf} if layout_lf is not None else {},
    )


def save_call(path, e, a, bw, kwargs, out=None, stats=None):
    import pickle

    call = dict(
        windows=[bw["win"]],
        num_frames=int(bw["F"]),
        kwargs=dict(kwargs),
        torch_seed=int(a.seed),
        conditions=bw["conditions"],
        frames=dict(
            walk=[0, bw["f_s"]],
            reach=[bw["f_s"], bw["f_c"]],
            manipulation=[bw["f_c"], bw["f_o"]],
            release=[bw["f_o"], bw["F"] - 1],
        ),
        active_side=bw["side"],
        stance_dir=str(e.base / e.run),
        episode=e.E.name,
        note="z up, floor at z = 0, metres, the neutral SMPL-X skeleton; 30 fps",
    )
    if out is not None:
        call["output"] = {k: np.asarray(v) for (k, v) in out.items()}
        call["last_stats"] = dict(stats or {})
    with open(path, "wb") as f:
        pickle.dump(call, f)
    return call


def generator_scene(e, bw, device="cpu", lead=0, room=True):
    import fulldexart.scene.scene_occupancy as SO
    from fulldexart.priors.models.scene import GridSDF, Scene

    (F, f_c, n) = (bw["F"], bw["f_c"], bw["n"])
    pts = [
        np.asarray(e.K[0]["smplx_vertices"]).reshape(-1, 3),
        np.asarray(e.K[1]["smplx_vertices"]).reshape(-1, 3),
        np.asarray(e.stand_open["smplx_vertices"]).reshape(-1, 3),
    ]
    A0 = np.asarray(bw["win"]["A"]["pelvis"], np.float64)
    pts.append(e.to_y(A0[None]))
    P = np.concatenate(pts)
    (lo_y, hi_y) = (P.min(0) - 1.2, P.max(0) + 1.2)
    (lo_y[1], hi_y[1]) = (e.floor - 0.1, max(hi_y[1], e.floor + 2.3))
    to_z = lambda q: np.stack([q[..., 0], -q[..., 2], q[..., 1] - e.floor], -1)
    c = to_z(np.stack([lo_y, hi_y]))
    (lo_z, hi_z) = (c.min(0), c.max(0))
    shape = tuple((int(np.ceil((hi_z[k] - lo_z[k]) / 0.02)) for k in range(3)))
    allc = SO.episode_solids(e.E, lo_y, hi_y, 0.02, part_T=np.eye(4), parts_only=not room, leg_fill=e.leg_fill)
    fixed = [c_ for c_ in allc if not c_.name.endswith("@moved")]
    moving = [c_ for c_ in allc if c_.name.endswith("@moved")]
    d = float(np.median([e.d_seed, e.d_closed, e.d_open]))
    o = lo_z + 0.01 - np.array([0.0, 0.0, d])
    (g_fix, n_fix) = SO._grid(fixed, lo_z, shape, 0.02, e.floor, device)
    parts = [GridSDF(g_fix, o, 0.02, device=device)]
    info = dict(shape=list(shape), pitch=0.02, d=round(d, 4), voxels_fixed=n_fix, fixed=len(fixed), moving=len(moving))
    if moving:
        (g_mv, n_mv) = SO._grid(moving, lo_z, shape, 0.02, e.floor, device)
        Am = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, -e.floor], [0, 0, 0, 1]], np.float64)
        Sd = np.eye(4)
        Sd[2, 3] = -d
        W = Sd @ Am
        rel = np.stack([e.M[int(np.clip(f - f_c, 0, n - 1))] for f in range(F)])
        pose = np.einsum("ij,fjk,kl->fil", W, rel, np.linalg.inv(W))
        parts.append(GridSDF(g_mv, o, 0.02, pose=pose, device=device))
        info["voxels_moving"] = n_mv
        if lead > 0:
            lead = int(min(lead, n - 1))
            sw = [
                c_
                for c_ in SO.episode_solids(
                    e.E,
                    lo_y,
                    hi_y,
                    0.02,
                    part_Ts=[e.M[m] for m in range(lead + 1)],
                    parts_only=True,
                    leg_fill=e.leg_fill,
                )
                if c_.name.endswith("@moved")
            ]
            (g_ld, n_ld) = SO._grid(sw, lo_z, shape, 0.02, e.floor, device)
            away = np.eye(4)
            away[2, 3] = 100.0
            pose_l = np.stack([pose[f] if int(np.clip(f - f_c, 0, n - 1)) + lead <= n - 1 else away for f in range(F)])
            parts.append(GridSDF(g_ld, o, 0.02, pose=pose_l, device=device))
            info["voxels_lead"] = n_ld
            info["lead_frames"] = lead
    return (Scene(parts), info)


BODY_FLOOR_MM = 40.0


def _sample_geometry(e, o, dvec):
    (go_s, bp_s, tl_s) = to_subject(
        e, {k_: np.asarray(o[k_], np.float32) for k_ in ("global_orient", "body_pose", "pelvis")}, dvec
    )
    return e.fk(
        [
            dict(
                global_orient=go_s[f],
                body_pose=bp_s[f],
                transl=tl_s[f],
                left_hand_pose=e.seed["left_hand_pose"],
                right_hand_pose=e.seed["right_hand_pose"],
            )
            for f in range(len(go_s))
        ]
    )


def object_penetration(e, out, dvec, f_c, n, dev, bal_frames=None, grid=None, grid_room=False):
    V, Js = _sample_geometry(e, out, dvec)
    F = len(V)
    if not hasattr(e, "_barriers"):
        e._barriers = PM.build_barriers(e)
    (mv, fo) = e._barriers
    Vt = torch.tensor(np.asarray(V), dtype=torch.float32, device=dev)
    with torch.no_grad():
        dep_fixed = fo.depths(Vt).amax(-1).cpu().numpy() * 1000
        art_idx = np.clip(np.arange(F) - f_c, 0, n - 1)
        sampled = np.asarray(list(mv.samples["selected_frames"]))
        # Frames before and after manipulation share the endpoint transforms.
        # Keep the first nearest sample on ties, as in the per-frame argmin.
        indices = np.abs(art_idx[:, None] - sampled).argmin(axis=1)
        proxy = Vt[:, mv.proxy_ids]
        moving = Vt.new_empty(F)
        for b in np.unique(indices):
            rows = torch.as_tensor(np.flatnonzero(indices == b), device=Vt.device)
            points = proxy[rows].reshape(-1, 3)
            depths = mv.barriers[b].penetration(points, margin=0.0)
            moving[rows] = depths.reshape(len(rows), -1).amax(1)
        dep_moving = moving.cpu().numpy().astype(np.float64) * 1000
    d = np.maximum(dep_fixed, dep_moving)
    scene = None
    try:
        import fulldexart.scene.scene_environment_collision as SEC

        if not hasattr(e, "_scene_field"):
            (lo, hi) = SEC.swept_bounds(np.asarray(V).reshape(-1, 3), horizontal_pad_m=0.6, vertical_pad_m=0.3)
            e._scene_field = SEC.build_environment_field(e.E, (lo, hi), device=dev, use_cache=True)
        with torch.no_grad():
            dep = e._scene_field.penetration(Vt.reshape(-1, 3), margin=0.0).reshape(F, -1).cpu().numpy() * 1000
        Js_ = np.asarray(Js)
        Vn = np.asarray(V)
        arm = np.zeros(dep.shape, bool)
        for j, r_ in ((18, 0.12), (19, 0.12), (20, 0.2), (21, 0.2)):
            arm |= np.linalg.norm(Vn - Js_[:, [j]], axis=-1) < r_
        scene = np.where(arm, 0.0, dep).max(1)
        scene_arms = np.where(arm, dep, 0.0).max(1)
    except Exception as exc:
        print(f"not computed: a sample's scene penetration ({type(exc).__name__}: {exc})", flush=True)
    floor = np.clip(e.floor - np.asarray(Js)[:, FOOT_JOINTS, 1].min(1), 0.0, None) * 1000
    body_floor = np.clip(e.floor - np.asarray(V)[..., 1].min(1), 0.0, None) * 1000
    (bal_n, bal_max) = (None, None)
    if bal_frames is not None:
        Jb = np.asarray(Js, np.float64).copy()
        Jb[..., 1] -= e.floor
        bo = balance_outside_m(Jb, list(bal_frames))
        bal_n = int(np.nansum(bo > 0.05))
        bal_max = round(100.0 * float(np.nanmax(bo)), 1) if np.isfinite(bo).any() else None
    (grid_n, grid_max) = (0, None)
    if grid is not None:
        try:
            (scene_g, d_g) = grid
            Vn = np.asarray(V, np.float32)
            if scene is not None and Vn.dtype == np.asarray(V).dtype:
                arm_g = arm
            else:
                Js_g = np.asarray(Js)
                arm_g = np.zeros(Vn.shape[:2], bool)
                for j, r_ in ((18, 0.12), (19, 0.12), (20, 0.2), (21, 0.2)):
                    arm_g |= np.linalg.norm(Vn - Js_g[:, [j]], axis=-1) < r_
            Pg = np.stack([Vn[..., 0], -Vn[..., 2], Vn[..., 1] - e.floor - d_g], -1)
            gd = next(iter(scene_g.parts)).g.device
            with torch.no_grad():
                sd_g = (
                    scene_g(
                        torch.tensor(Pg, device=gd).reshape(-1, 3),
                        torch.arange(F, device=gd).repeat_interleave(Pg.shape[1]),
                    )
                    .reshape(F, -1)
                    .cpu()
                    .numpy()
                )
            dep_g = np.where(arm_g, 0.0, np.clip(-sd_g, 0.0, None)).max(1) * 1000
            if grid_room and scene is not None:
                dep_g = np.maximum(dep_g, scene)
            (grid_n, grid_max) = (int((dep_g > 3.0).sum()), round(float(dep_g.max()), 1))
        except Exception as exc:
            print(f"not computed: a sample's penetration on the scene grid ({type(exc).__name__}: {exc})", flush=True)
    return dict(
        balance_frames=bal_n,
        balance_max_cm=bal_max,
        grid_frames_3mm=grid_n,
        grid_max_mm=grid_max,
        max_mm=round(float(d.max()), 2),
        p95_mm=round(float(np.percentile(d, 95)), 2),
        mean_mm=round(float(d.mean()), 2),
        frames_over_5mm=int((d > 5).sum()),
        floor_max_mm=round(float(floor.max()), 2),
        floor_frames_over_10mm=int((floor > 10).sum()),
        body_floor_max_mm=round(float(body_floor.max()), 2),
        body_floor_frames=int((body_floor > BODY_FLOOR_MM).sum()),
        scene_max_mm=None if scene is None else round(float(scene.max()), 2),
        scene_frames_over_10mm=0 if scene is None else int((scene > 10).sum()),
        scene_arm_frames_over_10mm=0 if scene is None else int((scene_arms > 10).sum()),
        per_frame_mm=np.round(d, 1).tolist(),
    )


def raw_walk_slide_cm(e, out, f_s):
    go = torch.tensor(np.asarray(out["global_orient"], np.float32))
    bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
    with torch.no_grad():
        J = e.nfk(go, bp).numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
    total = 0.0
    for j in (7, 8, 10, 11):
        p_ = J[: max(f_s, 2) + 1, j]
        low = p_[:, 2] <= J[:, j, 2].min() + 0.03
        step = np.linalg.norm(np.diff(p_[:, :2], axis=0), axis=1)
        total += float(step[low[1:] & low[:-1]].sum() * 100)
    return total / 2.0


def sample_quality(e, out, bw, side, f_s):
    q = dict(gaze_miss_mean_deg=None, walk_slide_cm=None)
    try:
        det = prefill_detail(
            e, out, bw["wrists"], side, bw["feet"], bw.get("keyframes"), bw.get("head"), bw.get("gaze_target")
        )
        if "gaze_miss_deg" in det:
            q["gaze_miss_mean_deg"] = round(float(det["gaze_miss_deg"]["mean"]), 2)
    except Exception as exc:
        print(f"not computed: a sample's gaze measure ({type(exc).__name__}: {exc})", flush=True)
    try:
        q["walk_slide_cm"] = round(raw_walk_slide_cm(e, out, f_s), 1)
    except Exception as exc:
        print(f"not computed: a sample's foot slide ({type(exc).__name__}: {exc})", flush=True)
    try:
        go = torch.tensor(np.asarray(out["global_orient"], np.float32))
        bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
        with torch.no_grad():
            J = e.nfk(go, bp).numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
        end = min(len(J) - 1, f_s + 6)
        v_ank = np.linalg.norm(np.diff(J[: end + 1][:, [7, 8], :2], axis=0), axis=-1) * 30.0
        swing = v_ank > 0.4
        q["walk_flight_frames"] = int((swing[:, 0] & swing[:, 1]).sum())
        q["walk_pelvis_max_m_s"] = round(
            float((np.linalg.norm(np.diff(np.asarray(out["pelvis"])[: end + 1, :2], axis=0), axis=-1) * 30.0).max()), 2
        )
    except Exception as exc:
        print(f"not computed: a sample's gait measure ({type(exc).__name__}: {exc})", flush=True)
    try:
        ft_ = bw.get("feet") or {}
        fh_ = [int(f) for f in ft_.get("frames") or [] if int(f) > int(f_s)]
        if fh_:
            go = torch.tensor(np.asarray(out["global_orient"], np.float32))
            bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
            with torch.no_grad():
                Ja = e.nfk(go, bp).numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
            h0_ = min(fh_)
            q["arrival_snap_cm"] = round(
                float(max((np.linalg.norm(Ja[h0_, j] - Ja[h0_ - 1, j]) for j in (7, 8, 10, 11))) * 100), 2
            )
            tot = 0.0
            for j in (7, 8, 10, 11):
                p_ = Ja[int(f_s) : h0_ + 1, j]
                low = p_[:, 2] <= Ja[:, j, 2].min() + 0.03
                stp = np.linalg.norm(np.diff(p_[:, :2], axis=0), axis=1)
                tot += float(stp[low[1:] & low[:-1]].sum() * 100)
            q["arrival_slide_cm"] = round(tot / 2.0, 1)
            q["arrival_hold_frame"] = int(h0_)
    except Exception as exc:
        print(f"not computed: a sample's feet at the arrival ({type(exc).__name__}: {exc})", flush=True)
    try:
        from scipy.spatial.transform import Rotation as _Rp

        gr_ = _Rp.from_rotvec(np.asarray(out["global_orient"], np.float64).reshape(-1, 3))
        q["pelvis_pop_deg"] = round(
            float(np.degrees(np.linalg.norm((gr_[1:] * gr_[:-1].inv()).as_rotvec(), axis=1)).max()), 2
        )
    except Exception as exc:
        print(f"not computed: a sample's pelvis jump ({type(exc).__name__}: {exc})", flush=True)
    step = getattr(e, "step_plan", None)
    if step is not None:
        try:
            go = torch.tensor(np.asarray(out["global_orient"], np.float32))
            bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
            with torch.no_grad():
                J = e.nfk(go, bp).numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
            (a0, a1) = (bw["f_c"] + step[0], min(len(J) - 1, bw["f_c"] + step[1] + 4))
            tot = 0.0
            for j in (7, 8, 10, 11):
                p_ = J[a0 : a1 + 1, j]
                low = p_[:, 2] <= J[:, j, 2].min() + 0.03
                stp = np.linalg.norm(np.diff(p_[:, :2], axis=0), axis=1)
                tot += float(stp[low[1:] & low[:-1]].sum() * 100)
            q["step_slide_cm"] = round(tot / 2.0, 1)
            pv_ = np.linalg.norm(np.diff(np.asarray(out["pelvis"], np.float64)[a0 : a1 + 1, :2], axis=0), axis=1) * 30.0
            q["step_pelvis_max_m_s"] = round(float(pv_.max()), 2) if len(pv_) else 0.0
        except Exception as exc:
            print(f"not computed: a sample's step measure ({type(exc).__name__}: {exc})", flush=True)
    q["score"] = (
        (q["gaze_miss_mean_deg"] or 0.0)
        + (q["walk_slide_cm"] or 0.0) / 10.0
        + (q.get("step_slide_cm") or 0.0) / 2.0
        + 20.0 * max(0.0, (q.get("step_pelvis_max_m_s") or 0.0) - 1.5)
        + 2.0 * (q.get("walk_flight_frames") or 0)
        + 10.0 * max(0.0, (q.get("walk_pelvis_max_m_s") or 0.0) - 2.0)
    )
    return q


ELBOW_SLOT = {"left": 17, "right": 18}
FLEX_SIGN = {"left": -1.0, "right": 1.0}


def elbow_hyperextension_deg(body_pose):
    bp = np.asarray(body_pose, np.float64).reshape(-1, 21, 3)
    return np.degrees(
        np.stack([np.maximum(0.0, -FLEX_SIGN[s] * bp[:, ELBOW_SLOT[s], 1]) for s in ("left", "right")], 1)
    )


DE_LEVA = [
    (0.0694, 12, 15, 1.0),
    (0.4346, 0, 12, 0.5),
    (0.0271, 16, 18, 0.577),
    (0.0271, 17, 19, 0.577),
    (0.0162, 18, 20, 0.457),
    (0.0162, 19, 21, 0.457),
    (0.0061, 20, 20, 0.0),
    (0.0061, 21, 21, 0.0),
    (0.1416, 1, 4, 0.4095),
    (0.1416, 2, 5, 0.4095),
    (0.0433, 4, 7, 0.4459),
    (0.0433, 5, 8, 0.4459),
    (0.0137, 7, 10, 0.5),
    (0.0137, 8, 11, 0.5),
]


def balance_outside_m(J, frames):
    from scipy.spatial import ConvexHull

    hor = [k for k in range(3) if k != 1]
    com = sum((m * (J[:, a] + u * (J[:, b] - J[:, a])) for (m, a, b, u) in DE_LEVA)) / sum((x[0] for x in DE_LEVA))
    out = np.full(len(frames), np.nan)
    for i, t in enumerate(frames):
        pts = []
        for an, to in ((7, 10), (8, 11)):
            (heel, fore) = (J[t, an, 1] <= 0.1, J[t, to, 1] <= 0.06)
            if not (heel or fore):
                continue
            (a_, t_) = (J[t, an][hor], J[t, to][hor])
            d = t_ - a_
            d = d / max(np.linalg.norm(d), 1e-06)
            n_ = np.array([-d[1], d[0]])
            qs = ([a_ - 0.05 * d, a_] if heel else []) + ([t_, t_ + 0.03 * d] if fore else [])
            for q in qs:
                pts += [q + 0.045 * n_, q - 0.045 * n_]
        if len(pts) < 3:
            continue
        pts = np.asarray(pts)
        try:
            h = ConvexHull(pts)
        except Exception:
            continue
        p_ = com[t][hor]
        if (h.equations[:, :2] @ p_ + h.equations[:, 2] <= 0).all():
            out[i] = 0.0
            continue
        P = pts[h.vertices]
        dm = np.inf
        for k in range(len(P)):
            (q0, q1) = (P[k], P[(k + 1) % len(P)])
            u = np.clip(np.dot(p_ - q0, q1 - q0) / max(np.dot(q1 - q0, q1 - q0), 1e-12), 0, 1)
            dm = min(dm, float(np.linalg.norm(p_ - (q0 + u * (q1 - q0)))))
        out[i] = dm
    return out


def wrist_band_excess(rv, side, axes, band, total_max=None):
    import fulldexart.body_motion.wrist_comfort as WC

    return WC.band_excess(rv, side, axes, band, total_max)


def motion_backtrack(x):

    def alt_(p_):
        q_ = [p_[0]]
        for k_ in range(1, len(p_) - 1):
            if (p_[k_] - q_[-1]) * (p_[k_ + 1] - p_[k_]) < 0:
                q_.append(p_[k_])
        q_.append(p_[-1])
        return q_

    if len(x) < 3:
        return 0.0
    p = alt_([float(v) for v in x])
    while len(p) > 2:
        sw = np.abs(np.diff(p))
        j = int(np.argmin(sw))
        if sw[j] >= 0.5:
            break
        if j == 0:
            del p[1]
        elif j == len(p) - 2:
            del p[-2]
        else:
            del p[j : j + 2]
        p = alt_(p)
    return float(np.abs(np.diff(p)).sum()) - abs(float(x[-1]) - float(x[0]))


def first_step_windows(e, a, win, f_s, n_samples, conditions):
    spec = "" if a.role == "plan" else "12,18,0.5,0.06,50,0.08,4,12"
    pel_ = win.get("pelvis") or {}
    if not spec or spec == "off" or (not len(pel_.get("frames") or [])) or (getattr(a, "start_mode", "walk") != "walk"):
        return [win] * n_samples
    (lo_, hi_, step_, tol_, min_f_, lift_, mlo_, mhi_) = (float(x_) for x_ in spec.split(","))
    if int(f_s) < min_f_:
        conditions["first_step"] = dict(skipped=f"walk ends before f{min_f_:g}")
        return [win] * n_samples
    A_ = win["A"]
    with torch.no_grad():
        J_ = (
            e.nfk(
                torch.tensor(np.asarray(A_["global_orient"], np.float32)[None]),
                torch.tensor(np.asarray(A_["body_pose"], np.float32).reshape(1, 21, 3)),
            )
            .numpy()[0]
            .astype(np.float64)
        )
    J_ = J_ + np.asarray(A_["pelvis"], np.float64)
    xy_ = np.asarray(pel_["xy"], np.float64)
    d_ = xy_[min(1, len(xy_) - 1)] - J_[0, :2]
    d_ = d_ / max(float(np.linalg.norm(d_)), 1e-09)
    on_ = int(getattr(a, "walk_init_frames", 0) or 0)
    (fa_, fb_) = (int(on_ + lo_), int(min(on_ + hi_, f_s)))

    def one_(joint_, j_):
        p_ = J_[j_, :2] + d_ * step_
        w_ = dict(win)
        m_ = J_[j_, :2] + d_ * (0.5 * step_)
        w_["weak"] = list(win.get("weak") or []) + [
            dict(type="reach", joint=joint_, frames=[fa_, fb_], pos=[float(p_[0]), float(p_[1])], tol=tol_),
            dict(
                type="reach",
                joint=joint_,
                frames=[int(on_ + mlo_), int(on_ + mhi_)],
                pos=[float(m_[0]), float(m_[1]), float(J_[j_, 2] + lift_)],
                tol=tol_,
            ),
        ]
        return w_

    (wl_, wr_) = (one_("left_ankle", 7), one_("right_ankle", 8))
    conditions["first_step"] = dict(
        frames=[fa_, fb_],
        step_m=step_,
        tol_m=tol_,
        lift_m=lift_,
        mid_frames=[int(on_ + mlo_), int(on_ + mhi_)],
        dir=[round(float(x_), 4) for x_ in d_],
        feet="left on even samples, right on odd",
    )
    return [wl_ if i_ % 2 == 0 else wr_ for i_ in range(n_samples)]


def lowpass_motion(o, hz):
    from scipy.signal import butter, filtfilt
    from scipy.spatial.transform import Rotation as R_

    (b_, a_) = butter(4, float(hz) / 15.0)
    F_ = len(o["pelvis"])
    w_ = np.linspace(0.0, 1.0, F_)

    def filt(x):
        y = filtfilt(b_, a_, x, axis=0, padlen=min(3 * max(len(a_), len(b_)), F_ - 1), padtype="odd")
        (e0, e1) = (x[:1] - y[:1], x[-1:] - y[-1:])
        sh = (F_,) + (1,) * (x.ndim - 1)
        return y + (1.0 - w_).reshape(sh) * e0 + w_.reshape(sh) * e1

    def rot(rv):
        (F0, J0) = rv.shape[:2]
        q = R_.from_rotvec(rv.reshape(-1, 3)).as_quat().reshape(F0, J0, 4)
        for t in range(1, F0):
            flip = (q[t] * q[t - 1]).sum(-1) < 0
            q[t, flip] *= -1.0
        y = filt(q)
        y /= np.linalg.norm(y, axis=-1, keepdims=True)
        return R_.from_quat(y.reshape(-1, 4)).as_rotvec().reshape(F0, J0, 3)

    def hf(go_, bp_, pel_):
        x = np.concatenate([pel_, go_.reshape(F_, -1), bp_.reshape(F_, -1)], 1)
        v = np.diff(x, axis=0)
        P = np.abs(np.fft.rfft(v * np.hanning(len(v))[:, None], axis=0)) ** 2
        f = np.fft.rfftfreq(len(v), 1 / 30)
        return float(P[f > hz].sum() / max(P[f > 0.5].sum(), 1e-12))

    go0 = np.asarray(o["global_orient"], np.float64).reshape(F_, 3)
    bp0 = np.asarray(o["body_pose"], np.float64).reshape(F_, 21, 3)
    pel0 = np.asarray(o["pelvis"], np.float64)
    go1 = rot(go0[:, None])[:, 0]
    bp1 = rot(bp0)
    pel1 = filt(pel0)
    out = dict(o)
    out["global_orient"] = go1.astype(np.asarray(o["global_orient"]).dtype)
    out["body_pose"] = bp1.reshape(np.asarray(o["body_pose"]).shape).astype(np.asarray(o["body_pose"]).dtype)
    out["pelvis"] = pel1.astype(np.asarray(o["pelvis"]).dtype)
    info = dict(
        hz=float(hz),
        hf_share_before=round(hf(go0, bp0, pel0), 4),
        hf_share_after=round(hf(go1, bp1, pel1), 4),
        pelvis_moved_max_mm=round(float(np.linalg.norm(pel1 - pel0, axis=1).max()) * 1000, 2),
    )
    return (out, info)


def soften_keyframes(o, frames, hz):
    from scipy.spatial.transform import Rotation as R_

    (lp, _) = lowpass_motion(o, hz)
    F_ = len(o["pelvis"])
    w = np.zeros(F_)
    for k in frames:
        for t in range(max(1, int(k) - 10), min(F_ - 1, int(k) + 10 + 1)):
            w[t] = max(w[t], 0.5 * (1.0 + np.cos(np.pi * (t - int(k)) / 11.0)))
    out = dict(o)
    pel0 = np.asarray(o["pelvis"], np.float64)
    pel1 = np.asarray(lp["pelvis"], np.float64)
    pel = pel0 + w[:, None] * (pel1 - pel0)
    out["pelvis"] = pel.astype(np.asarray(o["pelvis"]).dtype)
    for key in ("global_orient", "body_pose"):
        x0 = np.asarray(o[key], np.float64).reshape(F_, -1, 3)
        x1 = np.asarray(lp[key], np.float64).reshape(F_, -1, 3)
        J_ = x0.shape[1]
        q0 = R_.from_rotvec(x0.reshape(-1, 3)).as_quat().reshape(F_, J_, 4)
        q1 = R_.from_rotvec(x1.reshape(-1, 3)).as_quat().reshape(F_, J_, 4)
        q1 = q1 * np.where((q0 * q1).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        q = q0 + w[:, None, None] * (q1 - q0)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        out[key] = (
            R_.from_quat(q.reshape(-1, 4))
            .as_rotvec()
            .reshape(np.asarray(o[key]).shape)
            .astype(np.asarray(o[key]).dtype)
        )
    info = dict(
        hz=float(hz),
        half=10,
        frames=[int(f_) for f_ in frames],
        pelvis_moved_max_mm=round(float(np.linalg.norm(pel - pel0, axis=1).max()) * 1000, 1),
    )
    return (out, info)


def _round_reach_path(C, f0, f1, sigma_m):
    from scipy.ndimage import gaussian_filter1d

    C = np.asarray(C, np.float64).copy()
    seg = C[f0 : f1 + 1]
    s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    L_ = float(s_[-1])
    if sigma_m <= 0 or L_ < 0.12:
        return C
    ss = np.linspace(0.0, L_, max(int(L_ / 0.002) + 1, 8))
    P_ = np.stack([np.interp(ss, s_, seg[:, k]) for k in range(3)], 1)
    Ps = gaussian_filter1d(P_, sigma=sigma_m / (ss[1] - ss[0]), axis=0, mode="nearest")
    x_ = np.clip(np.minimum(ss / 0.02, (L_ - ss) / 0.04), 0.0, 1.0)
    w_ = x_ * x_ * (3.0 - 2.0 * x_)
    Pb = P_ + w_[:, None] * (Ps - P_)
    C[f0 : f1 + 1] = np.stack([np.interp(s_, ss, Pb[:, k]) for k in range(3)], 1)
    return C


def round_reach_polyline(path, sdf=None, hand_dirs=None, hand_len=0.0, frames=0):
    res0 = _round_reach_plain(path, sdf=sdf, hand_dirs=hand_dirs, hand_len=hand_len)
    return res0


def _round_reach_plain(path, sdf=None, hand_dirs=None, hand_len=0.0):
    from scipy.ndimage import gaussian_filter1d

    P = np.asarray(path, np.float64)
    s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    L_ = float(s_[-1])
    info = dict(sigma_m=0.1, length_m=round(L_, 3))
    if L_ < 0.36 or len(P) < 3:
        return (P, dict(info, used=False, why="off or too short"))
    ss = np.linspace(0.0, L_, max(int(L_ / 0.002) + 1, 8))
    D = np.stack([np.interp(ss, s_, P[:, k]) for k in range(3)], 1)
    x_ = np.clip(np.minimum(ss / 0.02, (L_ - ss) / 0.12), 0.0, 1.0)
    w_ = (x_ * x_ * (3.0 - 2.0 * x_))[:, None]

    def clearance(Q):
        if sdf is None:
            return None
        import torch

        if hand_dirs is not None and hand_len > 0:
            hd = np.asarray(hand_dirs, np.float64)
            u = (ss / max(L_, 1e-09))[:, None]
            dirs = hd[0][None] * (1 - u) + hd[-1][None] * u
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True).clip(1e-09)
            pts = Q[:, None] + np.linspace(0.0, hand_len, 5)[None, :, None] * dirs[:, None]
            with torch.no_grad():
                d = sdf(torch.tensor(pts.reshape(-1, 3), dtype=torch.float32)).cpu().numpy().reshape(len(Q), -1)
            return d.min(1)
        with torch.no_grad():
            return sdf(torch.tensor(Q, dtype=torch.float32)).cpu().numpy()

    d0 = clearance(D)
    sig = 0.1
    while sig >= 0.009999999:
        Ds = gaussian_filter1d(D, sigma=sig / (ss[1] - ss[0]), axis=0, mode="nearest")
        Q = D + w_ * (Ds - D)
        if d0 is None:
            return (Q, dict(info, used=True, sigma_used_m=round(sig, 4), checked=False))
        d1 = clearance(Q)
        bad = d1 < np.minimum(d0, 0.02) - 0.002
        if not bad.any():
            dev = float(np.linalg.norm(Q - D, axis=1).max())
            return (
                Q,
                dict(
                    info,
                    used=True,
                    sigma_used_m=round(sig, 4),
                    checked=True,
                    max_shift_mm=round(1000.0 * dev, 1),
                    min_clearance_mm=round(1000.0 * float(d1[:-60].min()), 1),
                ),
            )
        sig *= 0.5
    return (P, dict(info, used=False, why="the rounded path came closer to the scene than the polyline at every sigma"))


def _arrive_slide_of(a):
    return None


def _self_pair_keep(pairs, every_part=True):
    if not every_part:
        arms_ = ("l_arm_upper", "l_arm_lower", "l_hand", "r_arm_upper", "r_arm_lower", "r_hand")
        tl_ = ("torso", "l_leg_upper", "r_leg_upper")
        return [i for (i, (a_, b_)) in enumerate(pairs) if a_ in arms_ and b_ in tl_ or (b_ in arms_ and a_ in tl_)]
    out = []
    for i, (a_, b_) in enumerate(pairs):
        for arm in (("l_arm_upper", "l_arm_lower", "l_hand"), ("r_arm_upper", "r_arm_lower", "r_hand")):
            if (a_ in arm) != (b_ in arm):
                out.append(i)
                break
    return out


_OB_BONES = [
    (0, 3, "pelvis"),
    (3, 6, "spine"),
    (6, 9, "chest"),
    (9, 12, "upper chest"),
    (12, 15, "neck"),
    (1, 4, "l thigh"),
    (4, 7, "l shin"),
    (7, 10, "l foot"),
    (2, 5, "r thigh"),
    (5, 8, "r shin"),
    (8, 11, "r foot"),
    (16, 18, "l upper arm"),
    (18, 20, "l forearm"),
    (20, 28, "l hand"),
    (17, 19, "r upper arm"),
    (19, 21, "r forearm"),
    (21, 43, "r hand"),
]
_OB_ARM = {"left": ("l upper arm", "l forearm", "l hand"), "right": ("r upper arm", "r forearm", "r hand")}


def _seg_dist_np(P, A, B):
    ab = B - A
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    u = np.clip(np.einsum("mnk,nk->mn", P[:, None] - A[None], ab) / L2[None], 0.0, 1.0)
    return np.linalg.norm(P[:, None] - (A[None] + u[..., None] * ab[None]), axis=2)


def obj_body_setup(e, f_c, n):
    import fulldexart.body_motion.approach_plan as APL_
    from fulldexart.scene.object_collision import _triangle_surface_samples

    (mv, st) = APL_._object_meshes(e.E)
    rng = np.random.default_rng(0)

    def samp(v, f):
        v = np.asarray(v, np.float64)
        P = np.concatenate([_triangle_surface_samples(v[np.asarray(f, np.int64)], 0.01), v])
        return P[rng.choice(len(P), 4000, replace=False)] if len(P) > 4000 else P

    Pm = np.concatenate([samp(v, f) for (v, f) in mv]) if mv else np.zeros((0, 3))
    Ps = np.concatenate([samp(v, f) for (v, f) in st]) if st else np.zeros((0, 3))
    M0i = np.linalg.inv(np.asarray(e.M[0], np.float64))
    nM = max(1, min(int(n), len(e.M)))

    def pts(f):
        if len(Pm) == 0:
            return Ps
        Mf = np.asarray(e.M[int(np.clip(int(f) - int(f_c), 0, nM - 1))], np.float64) @ M0i
        return np.concatenate([Pm @ Mf[:3, :3].T + Mf[:3, 3], Ps])

    V = np.asarray(e.seed["smplx_vertices"], np.float64)
    J = np.asarray(e.seed["smplx_joints"], np.float64)
    dom = e.model.lbs_weights.detach().cpu().numpy().argmax(1)
    radii = {}
    for j0, j1, nm in _OB_BONES:
        vs = V[dom == j0]
        radii[nm] = float(np.percentile(_seg_dist_np(vs, J[j0][None], J[j1][None])[:, 0], 40)) if len(vs) else 0.0
    vh = V[dom == 15]
    radii["head"] = float(np.percentile(np.linalg.norm(vh - vh.mean(0), axis=1), 40))
    radii["_head_len"] = float(np.linalg.norm(vh.mean(0) - J[15]))
    return (pts, radii)


IDLE_TOUCH_M = 0.002


def idle_part_setup(e, f_c, n, F, pad=0.03):
    import fulldexart.body_motion.approach_plan as APL_

    (mv, _) = APL_._object_meshes(e.E)
    if not mv:
        return None
    t0_ = time.time()
    (lo, sp, vals) = APL_._field(mv, 0.004, pad=float(pad))
    M0i = np.linalg.inv(np.asarray(e.M[0], np.float64))
    nM = max(1, min(int(n), len(e.M)))
    Minv = np.stack(
        [np.linalg.inv(np.asarray(e.M[int(np.clip(f - int(f_c), 0, nM - 1))], np.float64) @ M0i) for f in range(int(F))]
    )
    return dict(
        lo=np.asarray(lo, np.float64),
        sp=float(sp),
        vals=np.asarray(vals, np.float32),
        Minv=Minv,
        pad=float(pad),
        info=dict(
            cells=[int(x) for x in np.shape(vals)],
            spacing_m=round(float(sp), 4),
            pad_m=float(pad),
            parts=len(mv),
            f_c=int(f_c),
            n=int(nM),
            frames=int(F),
            build_s=round(time.time() - t0_, 1),
        ),
    )


def idle_part_sd(ip, V, frames):
    dev_ = V.device
    t_ = ip.get("_t")
    if t_ is None or t_["vals"].device != dev_:
        t_ = ip["_t"] = dict(
            vals=torch.tensor(ip["vals"], dtype=torch.float32, device=dev_)[None, None],
            Minv=torch.tensor(ip["Minv"], dtype=torch.float32, device=dev_),
            lo=torch.tensor(ip["lo"], dtype=torch.float32, device=dev_),
            n=torch.tensor(np.shape(ip["vals"]), dtype=torch.float32, device=dev_),
        )
    Mi = t_["Minv"][frames.to(dev_).long()]
    P = torch.einsum("fij,fkj->fki", Mi[:, :3, :3], V.to(torch.float32)) + Mi[:, None, :3, 3]
    g = 2.0 * (P - t_["lo"]) / float(ip["sp"]) / (t_["n"] - 1.0) - 1.0
    d = torch.nn.functional.grid_sample(
        t_["vals"], g.flip(-1).reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True
    ).reshape(V.shape[:-1])
    out = ((g < -1.0) | (g > 1.0)).any(-1)
    return torch.where(out, torch.clamp(d, min=float(ip["pad"])), d)


def head_clear_guard(e, states_of, bp, gen_rows, F, scene_g, d_g, room, ob_setup, dev):
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    bp3 = np.asarray(bp, np.float64).reshape(F, 21, 3)
    fin = bp3[:, [11, 14]]
    Rg = R.from_rotvec(np.asarray(gen_rows, np.float64).reshape(-1, 3))
    Dl = (Rg.inv() * R.from_rotvec(fin.reshape(-1, 3))).as_rotvec()
    dom = e.model.lbs_weights.detach().argmax(1).cpu().numpy()
    ids = np.flatnonzero(np.isin(dom, [12, 15, 22, 23, 24]))
    (pts, rad) = ob_setup if ob_setup is not None else (None, None)

    def rows_at(al):
        return (Rg * R.from_rotvec(Dl * np.repeat(np.asarray(al, np.float64), 2)[:, None])).as_rotvec().reshape(F, 2, 3)

    def depth(al):
        b2 = bp3.copy()
        b2[:, [11, 14]] = rows_at(al)
        st = states_of(b2.reshape(np.shape(bp)).astype(np.asarray(bp).dtype))
        d = np.zeros(F)
        for i0 in range(0, F, 64):
            (V_, J_) = e.fk(st[i0 : i0 + 64])
            V_ = np.asarray(V_, np.float32)
            J_ = np.asarray(J_, np.float64)
            k_ = np.arange(i0, i0 + len(V_))
            if scene_g is not None:
                with torch.no_grad():
                    s_ = arm_scene_sd(
                        e,
                        scene_g,
                        d_g,
                        torch.tensor(V_[:, ids], device=dev),
                        torch.tensor(k_, device=dev),
                        e.side,
                        hold=None,
                        room=room,
                    )
                d[k_] = torch.relu(-s_).amax(1).float().cpu().numpy()
            if pts is not None:
                for j_, t_ in enumerate(k_):
                    P = np.asarray(pts(int(t_)), np.float64)
                    nk = J_[j_, 15] - J_[j_, 12]
                    hc = J_[j_, 15] + nk / max(float(np.linalg.norm(nk)), 1e-09) * rad["_head_len"]
                    if len(P):
                        d[t_] = max(d[t_], float(rad["head"]) - float(np.linalg.norm(P - hc, axis=1).min()))
        return d

    dep = {a_: depth(np.full(F, a_)) for a_ in (1.0, 0.75, 0.5, 0.25, 0.0)}
    allow = np.maximum(dep[0.0], 0.005) + 0.001
    best = np.zeros(F)
    for a_ in sorted((1.0, 0.75, 0.5, 0.25, 0.0)):
        best = np.where(dep[a_] <= allow, a_, best)
    info = dict(
        depth_look_mm=round(float(dep[1.0].max()) * 1000, 1),
        depth_gen_mm=round(float(dep[0.0].max()) * 1000, 1),
        frames_over=int((dep[1.0] > allow).sum()),
    )
    if best.min() >= 1.0:
        return (bp, dict(info, changed=0))
    sm = np.clip(gaussian_filter1d(minimum_filter1d(best, size=9, mode="nearest"), 3.0, mode="nearest"), 0.0, 1.0)
    sm = np.where(minimum_filter1d(best, size=25, mode="nearest") >= 1.0, 1.0, sm)
    out = bp3.copy()
    out[:, [11, 14]] = rows_at(sm)
    d_end = depth(sm)
    return (
        out.reshape(np.shape(bp)).astype(np.asarray(bp).dtype),
        dict(
            info,
            changed=int((sm < 1.0).sum()),
            depth_after_mm=round(float(d_end.max()) * 1000, 1),
            share_min=round(float(sm.min()), 2),
        ),
    )


(GUARD_JUMP_MM, GUARD_RATE_DEG, GUARD_FLOOR_MM) = (200.0, 100.0, 300.0)
(SPIN_DEG, SPIN_FRAMES) = (30.0, 5)


def sample_guard(outs, scores):
    (rows, bad) = ([], [])
    for i, o_ in enumerate(outs):
        P_ = np.asarray(o_["pelvis"], np.float64)
        bp_ = np.asarray(o_["body_pose"], np.float64).reshape(len(P_), 21, 3)
        jm = float(np.linalg.norm(np.diff(P_, axis=0), axis=1).max()) * 1000
        rt = float(
            np.degrees(
                (R.from_rotvec(bp_[1:].reshape(-1, 3)) * R.from_rotvec(bp_[:-1].reshape(-1, 3)).inv()).magnitude()
            ).max()
        )
        fl = float(scores[i].get("body_floor_max_mm") or 0.0)
        why = [
            n_
            for (n_, v_) in (
                ("pelvis jump", jm > GUARD_JUMP_MM),
                ("joint rate", rt > GUARD_RATE_DEG),
                ("under the floor", fl > GUARD_FLOOR_MM),
            )
            if v_
        ]
        rows.append(dict(jump_mm=round(jm, 1), rate_deg=round(rt, 1), floor_mm=round(fl, 1), why=why))
        if why:
            bad.append(i)
    return (rows, bad)


def wrist_spin_frames(o_, side, a_, b_):
    w_ = 19 if side == "left" else 20
    bp_ = np.asarray(o_["body_pose"], np.float64).reshape(-1, 21, 3)
    r_ = np.degrees((R.from_rotvec(bp_[a_ + 1 : b_ + 1, w_]) * R.from_rotvec(bp_[a_:b_, w_]).inv()).magnitude())
    return int((r_ > SPIN_DEG).sum())


def obj_body_depths(J, setup, side, hold=None):
    (pts, rad) = setup
    names = [b[2] for b in _OB_BONES]
    act = names.index("l hand" if side == "left" else "r hand")
    r = np.array([rad[nm] for nm in names])
    out = np.zeros(len(J))
    for t in range(len(J)):
        P = np.asarray(pts(t), np.float64)
        if not len(P):
            continue
        A = J[t, [b[0] for b in _OB_BONES]]
        B = J[t, [b[1] for b in _OB_BONES]]
        lo = np.minimum(A, B).min(0) - 0.25
        hi = np.maximum(A, B).max(0) + 0.25
        P = P[np.all((P > lo) & (P < hi), axis=1)]
        if not len(P):
            continue
        dep = np.clip(r[None] - _seg_dist_np(P, A, B), 0.0, None).max(0)
        if hold is not None and hold[0] <= t <= hold[1]:
            dep[act] = 0.0
        nk = J[t, 15] - J[t, 12]
        hc = J[t, 15] + nk / max(np.linalg.norm(nk), 1e-09) * rad["_head_len"]
        out[t] = max(float(dep.max()), float(rad["head"] - np.linalg.norm(P - hc, axis=1).min()))
    return out


def _ik_replay(fn, sample, label):
    """Capture the fixed-shape forward and backward kernels of a single IK solve."""
    try:
        with torch.cuda.device(sample.device):
            replay = torch.cuda.make_graphed_callables(fn, (sample,), num_warmup_iters=2)
            # Captured kernels reference fixed buffers owned by the closure.
            replay.eager = fn
            return replay
    except RuntimeError as exc:
        print(f"IK {label} running eagerly ({str(exc).splitlines()[0]})", flush=True)
        return fn


def arm_ik_smooth(
    e,
    go,
    bp,
    tl,
    lh,
    rh,
    tg,
    hand_only,
    f_c,
    f_o,
    prior=None,
    go_z=None,
    h=None,
    steps=500,
    jerk_arms="active",
    trace=None,
    w_dev=20.0,
    w_vel=1500.0,
    w_acc=3000.0,
    w_prior=0.5,
    w_keep=1.0,
    keep_ramp=15,
    w_hyper=1000.0,
    hyper_ok_deg=5.0,
    w_hand=25.0,
    w_self=0.0,
    taper=0,
    w_jerk=0.0,
    release_hold=0,
    scene_g=None,
    d_g=0.0,
    w_scene=0.0,
    scene_margin=0.01,
    scene_hold=(6, 4),
    scene_mode="sum",
    w_speed=0.0,
    speed_ratio=1.3,
    speed_slack=0.2,
    fps=30.0,
    w_acc_cap=0.0,
    acc_slack=3.0,
    w_wrist_band=0.0,
    wrist_total=False,
    wrist_band=None,
    wrist_band_frames="off_manip",
    w_wrist_comfort=0.0,
    cap_ramp=0,
    w_hand_rot=0.0,
    approach=None,
    keep_spread=None,
    keep_palm=False,
    grasp_hold=0,
    wrist_dev_mult=1.0,
    scene_room=None,
    release_plateau=0,
    grasp_arrive=0,
    spine_mult=0.0,
    arrive_mode="fixed",
    reach_start=None,
    collar_mult=1.0,
    arrive_round=0.0,
    arrive_hold=0,
    arrive_slide=None,
    free_arm=True,
    head_mult=0.0,
    obj_body=None,
    w_obj=0.0,
    obj_margin=0.005,
    scene_hold_ramp=0,
    scene_hold_parts="all",
    lr_anneal=0,
    head_near=0.0,
    head_hz=2.0,
    hand_tube_deg=0.0,
    retime_world=False,
    obj_head_w=0.0,
    trunk_own=False,
    w_wrist_prior=0.0,
    wrist_prior_manip=0.25,
    wrist_prior_p0=0.6,
    wrist_prior_dps=150.0,
    wrist_prior_hold=0,
    w_shoulder_band=0.0,
    w_wrist_people=0.0,
    reach_rot=0.0,
    w_arm_people=0.0,
    w_release_room=0.0,
    release_room_margin=0.02,
    w_release_support=0.0,
    release_support=None,
    release_support_margin=0.02,
    fixed_frames=None,
    idle_part=None,
    w_idle=0.0,
    idle_margin=0.01,
    idle_ramp=8,
):
    dev = e.dev
    T = lambda a_: torch.tensor(np.asarray(a_), dtype=torch.float32, device=dev)
    F = len(go)
    rid = torch.as_tensor(e.rid, device=dev).long()
    free_slots = (
        ([12, 15, 17, 19] if e.side == "right" else [13, 16, 18, 20])
        if free_arm and (w_self > 0 or w_scene > 0 or w_obj > 0)
        else []
    )
    slots_all = list(e.slots) + free_slots
    spine_slots_ = [2, 5, 8] if spine_mult > 0 else []
    sp_idx_ = list(range(len(slots_all), len(slots_all) + len(spine_slots_)))
    slots_all = slots_all + spine_slots_
    head_slots_ = ([] if spine_slots_ else [2, 5, 8]) + [11, 14] if head_mult > 0 else []
    hd_idx_ = list(range(len(slots_all), len(slots_all) + len(head_slots_)))
    slots_all = slots_all + head_slots_
    slot = torch.tensor(slots_all, device=dev)
    base = T(bp).reshape(F, 21, 3)
    sc_self = None
    if w_self > 0:
        from fulldexart.body_motion.body_self_collision import BodySelfCollision

        sc_self = BodySelfCollision(e.model, e.betas, device=dev, deterministic=e.deterministic)
        self_keep = _self_pair_keep(sc_self.pairs)

        def self_pen(V_):
            dp_ = sc_self.penetration_depths(V_, self_keep) * 100
            return (dp_.topk(min(8, dp_.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1), dp_.amax((-1, -2)))

    (go_t, tl_t) = (T(go), T(tl))
    prep = dict(model=e.model, betas=e.betas, left_hand_pose=T(lh), right_hand_pose=T(rh))
    sc_scene = None
    if w_scene > 0 and scene_g is not None:
        other_ = "left" if e.side == "right" else "right"
        ids_sc = {e.side: arm_vertex_ids(e, e.side), other_: arm_vertex_ids(e, other_)}
        fr_sc = torch.arange(F)
        dom_sc = e.model.lbs_weights.detach().argmax(1)
        el_j = ARM_IDS[e.side][0]
        hand_mask_act = dom_sc[ids_sc[e.side]] != el_j
        in_hold = (fr_sc >= f_c - scene_hold[0]) & (fr_sc <= f_o + scene_hold[1])
        hold_w_sc = None
        if int(scene_hold_ramp or 0) > 0:
            d_hold = np.maximum(
                np.maximum(f_c - scene_hold[0] - np.arange(F), np.arange(F) - (f_o + scene_hold[1])), 0.0
            )
            hold_w_sc = torch.tensor(np.clip(d_hold / float(scene_hold_ramp), 0.0, 1.0) ** 2, dtype=torch.float32)
        ids_head_ = None
        if head_mult > 0:
            ids_head_ = torch.nonzero(
                torch.isin(dom_sc, torch.tensor([12, 15, 22, 23, 24], device=dom_sc.device))
            ).flatten()

        def sc_scene(V_, head_only=False):
            (tot, mx) = (0.0, torch.zeros((), device=V_.device))
            if ids_head_ is not None:
                d_h = arm_scene_sd(
                    e, scene_g, d_g, V_[:, ids_head_], fr_sc, e.side, hold=None, room=scene_room, whole=True
                ).to(V_.device)
                pen_h = (torch.relu(scene_margin - d_h) * 100).pow(2)
                tot = tot + (pen_h.mean(-1).sum() if scene_mode == "mean" else pen_h.sum())
                if head_only:
                    return (tot, torch.relu(-d_h).max() * 100, torch.relu(-d_h).amax(-1) * 100)
            for sd_, ids_ in ids_sc.items():
                if sd_ == e.side and hold_w_sc is not None:
                    d_all = arm_scene_sd(e, scene_g, d_g, V_[:, ids_], fr_sc, sd_, hold=None, room=scene_room).to(
                        V_.device
                    )
                    d_fix = arm_scene_sd(e, scene_g, d_g, V_[:, ids_], fr_sc, sd_, hold=(0, F), room=scene_room).to(
                        V_.device
                    )
                    w_ = hold_w_sc.to(V_.device)[:, None]
                    hm_ = hand_mask_act.to(V_.device)[None, :]
                    pa_ = (torch.relu(scene_margin - d_all) * 100).pow(2)
                    pf_ = (torch.relu(scene_margin - d_fix) * 100).pow(2)
                    if scene_hold_parts == "moving":
                        ih_h = in_hold.to(V_.device)[:, None]
                        pen_ = torch.where(
                            hm_,
                            torch.where(ih_h, torch.zeros_like(pa_), w_ * pa_ + (1.0 - w_) * pf_),
                            w_ * pa_ + (1.0 - w_) * pf_,
                        )
                    else:
                        pen_ = torch.where(hm_, w_ * pa_, w_ * pa_ + (1.0 - w_) * pf_)
                    tot = tot + (pen_.mean(-1).sum() if scene_mode == "mean" else pen_.sum())
                    ih_ = in_hold.to(V_.device)[:, None]
                    d_rep = torch.where(ih_ & hm_, torch.ones_like(d_all), torch.where(ih_, d_fix, d_all))
                    mx = torch.maximum(mx, torch.relu(-d_rep).max() * 100)
                    continue
                d_ = arm_scene_sd(
                    e,
                    scene_g,
                    d_g,
                    V_[:, ids_],
                    fr_sc,
                    sd_,
                    hold=(f_c - scene_hold[0], f_o + scene_hold[1]) if sd_ == e.side else None,
                    room=scene_room,
                ).to(V_.device)
                if sd_ == e.side:
                    skip = in_hold.to(V_.device)[:, None] & hand_mask_act.to(V_.device)[None, :]
                    d_ = torch.where(skip, torch.ones_like(d_), d_)
                pen_ = (torch.relu(scene_margin - d_) * 100).pow(2)
                tot = tot + (pen_.mean(-1).sum() if scene_mode == "mean" else pen_.sum())
                mx = torch.maximum(mx, torch.relu(-d_).max() * 100)
            return (tot, mx)

    rel_room = None
    if w_release_room > 0 and scene_room is not None:
        ids_rr_ = arm_vertex_ids(e, e.side)
        dom_rr_ = e.model.lbs_weights.detach().argmax(1)
        ids_rr_ = ids_rr_[dom_rr_[ids_rr_] != ARM_IDS[e.side][0]]
        d_rr_ = np.clip(np.arange(F) - (f_o + scene_hold[1]), 0, None).astype(np.float64)
        R_rr_ = float(scene_hold_ramp or 0)
        w_rr_ = np.clip(d_rr_ / R_rr_, 0.0, 1.0) ** 2 if R_rr_ > 0 else (d_rr_ > 0).astype(np.float64)
        w_rr_t_ = torch.tensor(w_rr_, dtype=torch.float32)
        m_rr_ = float(release_room_margin)

        def rel_room(V_):
            d_ = scene_room._grid_lookup(V_[:, ids_rr_].reshape(-1, 3)).reshape(V_.shape[0], -1).to(V_.device, V_.dtype)
            p_ = (torch.relu(m_rr_ - d_) * 100).pow(2)
            k_ = min(8, p_.shape[-1])
            return (
                (w_rr_t_.to(V_.device) * p_.topk(k_, dim=-1).values.mean(-1)).sum(),
                torch.relu(-d_).amax(-1) * 1000,
            )

    rel_sup = None
    if w_release_support > 0 and release_support is not None:
        import fulldexart.pipeline.plans.release_support as RSUP_

        ids_rs_ = arm_vertex_ids(e, e.side)
        dom_rs_ = e.model.lbs_weights.detach().argmax(1)
        ids_rs_ = ids_rs_[dom_rs_[ids_rs_] != ARM_IDS[e.side][0]]
        d_rs_ = np.clip(np.arange(F) - (f_o + scene_hold[1]), 0, None).astype(np.float64)
        R_rs_ = float(scene_hold_ramp or 0)
        w_rs_t_ = torch.tensor(
            np.clip(d_rs_ / R_rs_, 0.0, 1.0) ** 2 if R_rs_ > 0 else (d_rs_ > 0).astype(np.float64), dtype=torch.float32
        )
        sup_t_ = RSUP_.to_torch(release_support, dev)
        m_rs_ = float(release_support_margin)

        def rel_sup(V_):
            b_ = RSUP_.below_top(V_[:, ids_rs_], sup_t_, m_rs_)
            p_ = (b_ * 100).pow(2)
            k_ = min(8, p_.shape[-1])
            return ((w_rs_t_.to(V_.device) * p_.topk(k_, dim=-1).values.mean(-1)).sum(), b_.amax(-1) * 1000)

    tgt = T(tg)[:, hand_only]
    wj = PM.WRIST_JOINT[e.side]
    fr = np.arange(F)
    dist = np.maximum(f_c - fr, fr - f_o).clip(0)
    w_k = T(np.where(dist > 0, np.minimum(1.0, dist / max(keep_ramp, 1)) ** 2, 0.0))
    w_keep_f = w_k.clone()
    el = list(e.slots).index(ELBOW_SLOT[e.side])
    sgn = FLEX_SIGN[e.side]
    hyp0 = torch.relu(-sgn * base[:, ELBOW_SLOT[e.side], 1])
    hyp_ok = torch.clamp(hyp0, min=math.radians(hyper_ok_deg))
    use_prior = prior is not None and w_prior > 0 and (go_z is not None) and (h is not None)
    if use_prior:
        prior.to(dev)
        ctx = T(np.repeat(np.asarray(e.ctx, np.float32)[None], F, 0))
        (goz, hh) = (T(go_z), T(np.asarray(h, np.float32).reshape(-1, 1)))
        with torch.no_grad():
            E0 = prior.energy(goz, base.reshape(F, 63), hh, ctx)
    with torch.no_grad():
        o0 = e.body_geometry(base.reshape(F, 63), go_t, tl_t, prep, return_verts=True)
        wrist0 = o0.joints[:, wj].clone()
        wrist0_gen = wrist0.clone()
        if keep_spread is not None and f_c > 0:
            (f_a_, n_r_) = (int(keep_spread[0]), max(int(keep_spread[1]), 1))
            d_c_ = (tgt[0] - o0.vertices[f_c][rid][hand_only]).mean(0)
            d_o_ = (tgt[-1] - o0.vertices[f_o][rid][hand_only]).mean(0)
            s_ = np.zeros(F)
            r_ = np.zeros(F)
            for f_ in range(max(f_a_, 0), f_c):
                s_[f_] = smoothstep(float((f_ - f_a_) / max(f_c - f_a_, 1)))
            for f_ in range(f_o + 1, min(F, f_o + 1 + n_r_)):
                r_[f_] = 1.0 - smoothstep(float((f_ - f_o) / n_r_))
            wrist0 = wrist0 + T(s_)[:, None] * d_c_[None] + T(r_)[:, None] * d_o_[None]
        kj_ = [wj] + (([25, 28, 31] if e.side == "left" else [40, 43, 46]) if keep_palm else [])
        keep0 = o0.joints[:, kj_] + (wrist0 - wrist0_gen)[:, None]
        both_w = [20, 21]
        v_cap = (o0.joints[1:, both_w] - o0.joints[:-1, both_w]).norm(dim=-1) * fps * speed_ratio + speed_slack
        Jw0 = o0.joints[:, both_w]
        a_cap = (Jw0[2:] - 2 * Jw0[1:-1] + Jw0[:-2]).norm(dim=-1) * fps * fps * speed_ratio + acc_slack
        col_a = 1 if e.side == "right" else 0
        cap_on_v = torch.ones(F - 1, 2, device=dev)
        cap_on_a = torch.ones(F - 2, 2, device=dev)
        if cap_ramp > 0:
            fr_ = np.arange(F, dtype=np.float64)
            d_ = np.maximum(np.maximum(f_c - 6 - fr_, fr_ - (f_o + 6)), 0.0)
            w_ = torch.tensor(np.clip(d_ / cap_ramp, 0.0, 1.0) ** 2, dtype=torch.float32, device=dev)
            cap_on_v[:, col_a] = w_[:-1]
            cap_on_a[:, col_a] = w_[1:-1]
        else:
            cap_on_v[max(0, f_c - 6) : min(F - 1, f_o + 6), col_a] = 0.0
            cap_on_a[max(0, f_c - 7) : min(F - 2, f_o + 6), col_a] = 0.0
        err0 = ((o0.vertices[f_c : f_o + 1][:, rid][:, hand_only] - tgt) * 1000).norm(dim=-1)
        self0 = self_pen(o0.vertices)[1] if sc_self is not None else None
        scene0 = float(sc_scene(o0.vertices)[1]) if sc_scene is not None else None
        (ob_pen, ob0) = (None, None)
        if obj_body is not None and w_obj > 0:
            (pts_f_, rad_) = obj_body
            bones_ik_ = [b for b in _OB_BONES if b[2] in _OB_ARM["left"] + _OB_ARM["right"]]
            J0n_ = o0.joints.detach().cpu().numpy().astype(np.float64)
            cand_ = []
            for f_ in range(F):
                P_ = np.asarray(pts_f_(f_), np.float64)
                if len(P_):
                    dmin_ = _seg_dist_np(
                        P_, J0n_[f_, [b[0] for b in bones_ik_]], J0n_[f_, [b[1] for b in bones_ik_]]
                    ).min(1)
                    if head_mult > 0:
                        nk0_ = J0n_[f_, 15] - J0n_[f_, 12]
                        dmin_ = np.minimum(
                            dmin_,
                            np.linalg.norm(
                                P_
                                - (J0n_[f_, 15] + nk0_ / max(float(np.linalg.norm(nk0_)), 1e-09) * rad_["_head_len"])[
                                    None
                                ],
                                axis=1,
                            ),
                        )
                    keep_ = np.nonzero(dmin_ < 0.3)[0]
                    if len(keep_) > 2048:
                        keep_ = keep_[np.argsort(dmin_[keep_])[:2048]]
                    P_ = P_[keep_]
                cand_.append(P_)
            nmax_ = max([len(c_) for c_ in cand_] + [0])
            if nmax_ > 0:
                Pc_ = np.zeros((F, nmax_, 3), np.float32)
                Mk_ = np.zeros((F, nmax_), np.float32)
                for f_, c_ in enumerate(cand_):
                    Pc_[f_, : len(c_)] = c_
                    Mk_[f_, : len(c_)] = 1.0
                (Pc_t, Mk_t) = (T(Pc_), T(Mk_))
                j0_t = torch.tensor([b[0] for b in bones_ik_], device=dev)
                j1_t = torch.tensor([b[1] for b in bones_ik_], device=dev)
                r_t = T(np.array([rad_[b[2]] for b in bones_ik_], np.float32))
                act_ob_ = [b[2] for b in bones_ik_].index("l hand" if e.side == "left" else "r hand")
                bm_ = np.ones((F, len(bones_ik_)), np.float32)
                fr_ob_ = np.arange(F)
                bm_[(fr_ob_ >= f_c - scene_hold[0]) & (fr_ob_ <= f_o + scene_hold[1]), act_ob_] = 0.0
                bm_t = T(bm_)

                def ob_pen(J_):
                    A_ = J_[:, j0_t]
                    B_ = J_[:, j1_t]
                    ab_ = B_ - A_
                    L2_ = (ab_ * ab_).sum(-1).clamp_min(1e-12)
                    AP_ = Pc_t[:, :, None] - A_[:, None]
                    u_ = ((AP_ * ab_[:, None]).sum(-1) / L2_[:, None]).clamp(0.0, 1.0)
                    d_ = ((AP_ - u_[..., None] * ab_[:, None]).pow(2).sum(-1) + 1e-12).sqrt()
                    wm_ = Mk_t[..., None] * bm_t[:, None]
                    pen_ = torch.relu(r_t + obj_margin - d_) * wm_ * 100.0
                    tot_ = pen_.pow(2).topk(min(16, pen_.shape[1]), dim=1).values.mean(1).sum()
                    mx_ = (torch.relu(r_t - d_) * wm_).amax() * 100.0
                    if head_mult > 0 and obj_head_w > 0:
                        nk_ = J_[:, 15] - J_[:, 12]
                        hc_ = J_[:, 15] + nk_ / nk_.norm(dim=-1, keepdim=True).clamp_min(1e-09) * float(
                            rad_["_head_len"]
                        )
                        dh_ = ((Pc_t - hc_[:, None]).pow(2).sum(-1) + 1e-12).sqrt()
                        ph_ = torch.relu(float(rad_["head"]) + obj_margin - dh_) * Mk_t * 100.0
                        tot_ = (
                            tot_
                            + float(obj_head_w)
                            / max(float(w_obj), 1e-09)
                            * ph_.pow(2).topk(min(16, ph_.shape[1]), dim=1).values.mean(1).sum()
                        )
                        mx_ = torch.maximum(mx_, (torch.relu(float(rad_["head"]) - dh_) * Mk_t).amax() * 100.0)
                    return (tot_, mx_)

                ob0 = float(ob_pen(o0.joints)[1])
    (tap_f, tap_t, tap_w) = ([], [], [])
    palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
    tp_pc = T(tg)[:, palm_only]
    tp_pc = tp_pc - tp_pc.mean(1, keepdim=True)
    tp_r2 = tp_pc.pow(2).sum(-1).mean(-1).clamp_min(1e-08)
    pn_ = palm_only.cpu().numpy()

    def palm_rot_err_deg(Vb_):
        tgn_ = np.asarray(tg, np.float64)[:, pn_]
        return np.array(
            [
                np.degrees(np.linalg.norm(R.from_matrix(_kabsch(Vb_[t_], tgn_[t_])).as_rotvec()))
                for t_ in range(len(tgn_))
            ]
        )

    with torch.no_grad():
        rot_err0 = palm_rot_err_deg(o0.vertices[f_c : f_o + 1][:, rid][:, palm_only].cpu().numpy().astype(np.float64))
    if approach is not None:
        palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
        pn_a = palm_only.cpu().numpy()
        u_a = np.asarray(approach["u"], np.float64)
        u_e = np.asarray(approach.get("u_end", u_a), np.float64)
        (D_a, K_a, H_a) = (float(approach["dist"]), int(approach["frames"]), int(approach.get("hold", 3)))
        tg0_ = np.asarray(tg, np.float64)[0][pn_a]
        tgl_ = np.asarray(tg, np.float64)[-1][pn_a]
        Vg_a = o0.vertices[:, rid][:, palm_only].cpu().numpy().astype(np.float64).mean(1)
        approach_k = float(approach.get("rest_k", 1.0))
        (cE, cL) = (tg0_.mean(0), tgl_.mean(0))

        def herm(p0, m0, p1, m1, s_):
            return (
                (2 * s_**3 - 3 * s_**2 + 1) * p0
                + (s_**3 - 2 * s_**2 + s_) * m0
                + (-2 * s_**3 + 3 * s_**2) * p1
                + (s_**3 - s_**2) * m1
            )

        fa_ = max(f_c - K_a, 1)
        (cA, vA) = (Vg_a[fa_], (Vg_a[fa_] - Vg_a[fa_ - 1]) * (f_c - fa_))
        chord_a = max(float(np.linalg.norm(cE - cA)), 0.001)
        ap_path = bool(approach.get("path", True))
        for j in range(1, f_c - fa_ + 1) if ap_path else []:
            f = f_c - j
            s_ = 1.0 - j / float(f_c - fa_)
            pc_ = herm(cA, vA, cE, -u_a * max(chord_a, D_a) * approach_k, s_)
            tap_f.append(f)
            tap_t.append(tg0_ + (pc_ - cE))
            tap_w.append(0.3 + 0.7 * smoothstep(s_))
        for j in range(1, H_a + 1):
            if f_o + j < F:
                tap_f.append(f_o + j)
                tap_t.append(tgl_)
                tap_w.append(1.0)
        fb_ = min(f_o + H_a + K_a, F - 2)
        if fb_ > f_o + H_a and (ap_path or bool(approach.get("release_curve", False))):
            (cB, vB) = (Vg_a[fb_], (Vg_a[fb_ + 1] - Vg_a[fb_]) * (fb_ - f_o - H_a))
            chord_b = max(float(np.linalg.norm(cB - cL)), 0.001)
            for f in range(f_o + H_a + 1, fb_):
                s_ = (f - f_o - H_a) / float(fb_ - f_o - H_a)
                pc_ = herm(cL, u_e * max(chord_b, D_a) * approach_k, cB, vB, s_)
                tap_f.append(f)
                tap_t.append(tgl_ + (pc_ - cL))
                tap_w.append(0.3 + 0.7 * (1.0 - smoothstep(s_)))
        (taper, release_hold, grasp_hold, grasp_arrive) = (0, 0, 0, 0)
    if taper > 0:
        palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
        Vg = o0.vertices[:, rid][:, palm_only].cpu().numpy().astype(np.float64)
        tg_np = np.asarray(tg, np.float64)[:, palm_only.cpu().numpy()]
        for f_ref, t_ref, sgn in ((f_c, 0, -1), (f_o, len(tg_np) - 1, 1)):
            for j in range(1, taper + 1):
                f = f_ref + sgn * j
                if not 0 <= f < F:
                    continue
                Rr = _kabsch(Vg[f_ref], Vg[f])
                tap_f.append(f)
                tap_t.append((tg_np[t_ref] - Vg[f_ref].mean(0)) @ Rr.T + Vg[f].mean(0))
                tap_w.append(1.0 - smoothstep(j / (taper + 1)))
    if release_hold > 0:
        palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
        tg_last = np.asarray(tg, np.float64)[-1][palm_only.cpu().numpy()]
        P_ = int(min(max(release_plateau, 0), release_hold))
        for j in range(1, release_hold + 1):
            f = f_o + j
            if f < F:
                w_ = 1.0 if j <= P_ else 1.0 - smoothstep((j - P_) / (release_hold - P_ + 1))
                tap_f.append(f)
                tap_t.append(tg_last)
                tap_w.append(w_)
    if grasp_hold > 0:
        palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
        tg_first = np.asarray(tg, np.float64)[0][palm_only.cpu().numpy()]
        for j in range(1, grasp_hold + 1):
            f = f_c - j
            if f >= 0:
                tap_f.append(f)
                tap_t.append(tg_first)
                tap_w.append(1.0 - smoothstep(j / (grasp_hold + 1)))
    rt_t = {}
    if grasp_arrive > 1 and f_c > 2:
        palm_only = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
        po_ = palm_only.cpu().numpy()
        Vg_a_ = o0.vertices[:, rid][:, palm_only].cpu().numpy().astype(np.float64)
        tg_first = np.asarray(tg, np.float64)[0][po_]
        K_ = int(min(grasp_arrive, f_c - 1))
        f0_ = f_c - K_
        c_f = Vg_a_[f_c].mean(0)
        tau_of = None
        shift_rt = None
        hold_from = None
        if arrive_mode == "reach" and reach_start is not None and (f_c - int(reach_start) > 8):
            C_ = Vg_a_.mean(1)
            sp_ = np.r_[0.0, np.linalg.norm(np.diff(C_, axis=0), axis=1)]
            rs_ = int(reach_start)
            f_st = int(rs_ + np.argmin(sp_[rs_ : min(rs_ + 6, f_c - 8)]))
            if arrive_round > 0:
                Cr_ = _round_reach_path(C_, f_st, f_c, arrive_round)
                shift_rt = Cr_ - C_
                sp_ = np.r_[0.0, np.linalg.norm(np.diff(Cr_, axis=0), axis=1)]
            S_ = np.r_[0.0, np.cumsum(sp_[f_st + 1 : f_c + 1])]
            (L_w, K_st) = (float(S_[-1]), f_c - f_st)
            H_ = int(min(max(int(arrive_hold), 0), max(K_st - 6, 0)))
            K_mv = max(K_st - H_, 1)
            if L_w > 0.0001:
                u_ = np.linspace(0.0, 1.0, 401)
                v_st = float(sp_[f_st])
                best_ = None
                for r_ in np.linspace(0.0, 3.0, 301):
                    pr_ = (r_ + u_) * (1.0 - u_) ** 1.5
                    I_ = np.r_[0.0, np.cumsum((pr_[1:] + pr_[:-1]) * 0.5 * np.diff(u_))]
                    d_ = abs(L_w / K_mv * pr_[0] / I_[-1] - v_st)
                    if best_ is None or d_ < best_[0]:
                        best_ = (d_, I_ / I_[-1])
                I_ = best_[1]
                (K_, f0_) = (K_st, f_st)
                fr_ = np.arange(f_st, f_c + 1, dtype=np.float64)
                sc_mv = float(K_st) / float(K_mv)
                tau_of = lambda t_: float(
                    np.interp(L_w * float(np.interp(t_ if H_ == 0 else min(1.0, t_ * sc_mv), u_, I_)), S_, fr_)
                )
                hold_from = f_c - H_ if H_ > 0 else None
        if arrive_mode == "peak":
            C_ = Vg_a_.mean(1)
            lo_ = max(1, int(reach_start) if reach_start is not None else f_c - 30)
            sp_ = np.r_[0.0, np.linalg.norm(np.diff(C_, axis=0), axis=1)]
            if f_c - 4 > lo_:
                f_pk = int(lo_ + np.argmax(sp_[lo_ : f_c - 3]))
                if arrive_round > 0:
                    Cr_ = _round_reach_path(C_, f_pk, f_c, arrive_round)
                    shift_rt = Cr_ - C_
                    sp_ = np.r_[0.0, np.linalg.norm(np.diff(Cr_, axis=0), axis=1)]
                S_ = np.r_[0.0, np.cumsum(sp_[f_pk + 1 : f_c + 1])]
                (L_w, K_pk) = (float(S_[-1]), f_c - f_pk)
                if L_w > 0.0001 and K_pk >= 2:
                    v0_ = float(sp_[f_pk])
                    p_ = max(v0_ * K_pk / L_w - 1.0, 0.3)
                    (K_, f0_) = (K_pk, f_pk)
                    fr_ = np.arange(f_pk, f_c + 1, dtype=np.float64)
                    tau_of = lambda t_: float(np.interp(L_w * (1.0 - (1.0 - t_) ** (p_ + 1.0)), S_, fr_))
        if tau_of is not None and K_ >= 3:
            from scipy.spatial.transform import Rotation as R_rt, Slerp as Slerp_rt

            B_rt = base.detach().cpu().numpy().copy()
            Bn_rt = B_rt.copy()
            go_rt = go_t.detach().cpu().numpy().astype(np.float64)
            for j in range(1, K_):
                ta_ = float(tau_of(j / float(K_)))
                i0_ = int(np.floor(ta_))
                i1_ = min(i0_ + 1, f_c)
                al_ = ta_ - i0_
                for sl_ in list(e.slots):
                    Bn_rt[f0_ + j, sl_] = Slerp_rt(
                        [0.0, 1.0], R_rt.from_rotvec(np.stack([B_rt[i0_, sl_], B_rt[i1_, sl_]]))
                    )(al_).as_rotvec()
                if retime_world:
                    G3_ = lambda f_: (
                        R_rt.from_rotvec(go_rt[f_])
                        * R_rt.from_rotvec(B_rt[f_, 2])
                        * R_rt.from_rotvec(B_rt[f_, 5])
                        * R_rt.from_rotvec(B_rt[f_, 8])
                    )
                    Gt_ = Slerp_rt([0.0, 1.0], R_rt.from_quat(np.stack([G3_(i0_).as_quat(), G3_(i1_).as_quat()])))(al_)
                    D_ = G3_(f0_ + j).inv() * Gt_
                    col_ = R_rt.from_rotvec(Bn_rt[f0_ + j, list(e.slots)[0]])
                    Bn_rt[f0_ + j, list(e.slots)[1]] = (
                        col_.inv() * D_ * col_ * R_rt.from_rotvec(Bn_rt[f0_ + j, list(e.slots)[1]])
                    ).as_rotvec()
            base = T(Bn_rt)
            with torch.no_grad():
                o0 = e.body_geometry(base.reshape(F, 63), go_t, tl_t, prep, return_verts=True)
        b_of = lambda f_: 1.0
        if tau_of is not None and keep_spread is not None:
            f_a_b = int(keep_spread[0])
            f_b_end = hold_from if hold_from is not None else f_c
            b_of = lambda f_: float(smoothstep(float(np.clip((f_ - f_a_b) / max(f_b_end - f_a_b, 1), 0.0, 1.0))))
        rt_t = {}
        (u_sl, Ks_, Kt_) = (None, 0, 0)
        if arrive_slide:
            (Ks_, Kt_) = (int(arrive_slide[0]), int(arrive_slide[1]))
            u_sl = getattr(e, "_approach_u_solver", None)
            if u_sl is None:
                d_ = Vg_a_[max(f_c - 3, 0)].mean(0) - c_f
                u_sl = d_ / max(float(np.linalg.norm(d_)), 1e-09)
            u_sl = np.asarray(u_sl, np.float64)
            u_sl = u_sl / max(float(np.linalg.norm(u_sl)), 1e-09)
            from scipy.spatial.transform import Rotation as R_sl
        for j in range(0 if tau_of is not None else 1, K_ + (1 if tau_of is not None else 0)):
            t_ = j / float(K_)
            tau = tau_of(t_) if tau_of is not None else f0_ + K_ * (t_ + t_ * t_ - t_**3)
            i0_ = int(np.floor(tau))
            i1_ = min(i0_ + 1, f_c)
            al_ = tau - i0_
            Vt_ = (1.0 - al_) * Vg_a_[i0_] + al_ * Vg_a_[i1_]
            Rr_ = _kabsch(Vg_a_[f_c], Vt_)
            if shift_rt is not None:
                Vt_ = Vt_ + ((1.0 - al_) * shift_rt[i0_] + al_ * shift_rt[i1_])[None]
            cen_ = Vt_.mean(0)
            s_sl = 0.0
            if u_sl is not None and Ks_ > 0:
                s_sl = float(np.clip((f0_ + j - (f_c - Ks_ - Kt_)) / float(max(Kt_, 1)), 0.0, 1.0))
                if s_sl > 0.0:
                    if tau_of is not None and arrive_mode in ("reach", "peak"):
                        d_rem = max(L_w - float(np.interp(tau, fr_, S_)), 0.0)
                    else:
                        d_rem = float(np.linalg.norm(cen_ - c_f))
                    cen_ = (1.0 - s_sl) * cen_ + s_sl * (c_f + d_rem * u_sl)
                    Rr_ = R_sl.from_rotvec(R_sl.from_matrix(Rr_).as_rotvec() * (1.0 - s_sl)).as_matrix()
            tgt_j = (tg_first - c_f) @ Rr_.T + cen_
            if tau_of is not None:
                b_ = max(b_of(f0_ + j), s_sl)
                tgt_j = (1.0 - b_) * Vt_ + b_ * tgt_j
                rt_t[f0_ + j] = tgt_j
            if 1 <= j < K_:
                tap_f.append(f0_ + j)
                tap_t.append(tgt_j)
                tap_w.append(smoothstep(min(1.0, j / 3.0)))
        if tau_of is not None and len(rt_t) >= 3:
            fk_ = sorted(rt_t)
            Pk_ = np.stack([rt_t[f_] for f_ in fk_])
            vk_ = np.linalg.norm(np.diff(Pk_, axis=0), axis=-1).max(-1) * fps
            ak_ = np.linalg.norm(Pk_[2:] - 2 * Pk_[1:-1] + Pk_[:-2], axis=-1).max(-1) * fps * fps
            col_a_ = 1 if e.side == "right" else 0
            with torch.no_grad():
                for i_, f_ in enumerate(fk_[1:]):
                    if 1 <= f_ <= F - 1:
                        v_cap[f_ - 1, col_a_] = float(speed_ratio * vk_[i_] + speed_slack)
                for i_, f_ in enumerate(fk_[1:-1]):
                    if 1 <= f_ <= F - 2:
                        a_cap[f_ - 1, col_a_] = float(speed_ratio * ak_[i_] + acc_slack)
                for f_ in fk_:
                    if 0 <= f_ < F:
                        w_keep_f[f_] = w_keep_f[f_] * (1.0 - float(smoothstep(min(1.0, (f_ - f0_) / 3.0))))
    (wp_on, wp_info_, tap_shape_w) = (w_wrist_prior > 0, None, None)
    if wp_on:
        import fulldexart.body_motion.wrist_comfort as WC_wp
        from fulldexart.priors.models.decoder import wrist_axes as wrist_axes_wp

        if not hasattr(e, "_w_axes"):
            e._w_axes = wrist_axes_wp(e.nfk, torch.device("cpu"))
        _ax = e._w_axes[e.side].detach().cpu().numpy().astype(np.float64)
        _band = WC_wp.COMFORT[e.side]
        _mid = [math.radians(0.5 * (lo_ + hi_)) for (lo_, hi_) in _band]
        _half = [math.radians(0.5 * (hi_ - lo_)) for (lo_, hi_) in _band]
        _N = R.from_rotvec(_mid[1] * _ax[1] + _mid[2] * _ax[2]) * R.from_rotvec(_mid[0] * _ax[0])
        wp_qNc = T(np.r_[-_N.as_quat()[:3], _N.as_quat()[3]])
        wp_ax = T(_ax)
        wp_h = T(np.asarray(_half, np.float32))
        _m = np.ones(F, np.float64)
        _m[f_c : f_o + 1] = float(wrist_prior_manip)
        _rt_wp = rt_t
        _s = {}
        if tap_f and len(_rt_wp) >= 6:
            _fw = sorted((f_ for f_ in _rt_wp if f_ < f_c))
            _C = np.stack(
                [np.asarray(_rt_wp[f_], np.float64).mean(0) for f_ in _fw]
                + [np.asarray(tg, np.float64)[0][palm_only.cpu().numpy()].mean(0)]
            )
            _L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(_C, axis=0), axis=1))]
            _p = _L / max(float(_L[-1]), 1e-09)
            _Rb = R.from_rotvec(base[:, wj - 1].detach().cpu().numpy().astype(np.float64))
            _A = float(np.degrees((_Rb[f_c] * _Rb[_fw[0]].inv()).magnitude()))
            _fr = np.asarray(_fw + [f_c], np.float64)
            _f_p0 = float(np.interp(float(wrist_prior_p0), _p, _fr))
            _f_e = float(f_c) - float(max(int(wrist_prior_hold), 0))
            _f_t = max(float(_fw[0]), min(_f_p0, _f_e - np.ceil(_A / max(float(wrist_prior_dps), 1.0) * fps)))
            _s = {f_: float(smoothstep(float(np.clip((f_ - _f_t) / max(_f_e - _f_t, 1.0), 0.0, 1.0)))) for f_ in _fw}
            for f_, s_ in _s.items():
                _m[f_] = float(wrist_prior_manip) + (1.0 - float(wrist_prior_manip)) * (1.0 - s_)
            tap_shape_w = [_s[f_] if f_ in _s else 1.0 for f_ in tap_f]
            wp_info_ = dict(
                window=[int(_fw[0]), int(f_c)],
                turn_start=round(_f_t, 1),
                turn_end=round(_f_e, 1),
                p0_frame=round(_f_p0, 1),
                turn_deg=round(_A, 1),
            )
        for f_ in range(f_o + 1, F):
            _m[f_] = float(wrist_prior_manip) + (1.0 - float(wrist_prior_manip)) * float(
                smoothstep(min(1.0, (f_ - f_o) / 15.0))
            )
        for f_, w_ in zip(tap_f, tap_w):
            if f_ > f_o and 0 <= f_ < F:
                _m[f_] = min(_m[f_], float(wrist_prior_manip) + (1.0 - float(wrist_prior_manip)) * (1.0 - float(w_)))
        wp_m = T(_m.astype(np.float32))
        wp_info_ = dict(
            wp_info_ or {},
            w=float(w_wrist_prior),
            manip=float(wrist_prior_manip),
            p0=float(wrist_prior_p0),
            dps=float(wrist_prior_dps),
            neutral_deg=[round(math.degrees(x_), 1) for x_ in _mid],
            half_deg=[round(math.degrees(x_), 1) for x_ in _half],
        )

        def wp_energy(rv_):
            th_ = rv_.norm(dim=-1, keepdim=True)
            k_ = rv_ / th_.clamp_min(1e-08)
            (qv_, qw_) = (k_ * torch.sin(th_ / 2), torch.cos(th_ / 2))
            (nv_, nw_) = (wp_qNc[:3], wp_qNc[3])
            rw_ = nw_ * qw_[..., 0] - (nv_ * qv_).sum(-1)
            rv2_ = nw_ * qv_ + qw_ * nv_ + torch.linalg.cross(nv_.expand_as(qv_), qv_, dim=-1)
            rv2_ = rv2_ * torch.where(rw_ < 0, -1.0, 1.0)[..., None]
            c_ = 2.0 * (rv2_ @ wp_ax.T)
            return (c_ / wp_h).pow(2).sum(-1)

        with torch.no_grad():
            wp_e0 = wp_energy(base[:, wj - 1])
    if tap_f:
        tap_fi = torch.tensor(tap_f, device=dev).long()
        tap_tt = T(np.stack(tap_t))
        tap_ww = T(np.asarray(tap_w))
        tap_sw = T(np.asarray(tap_shape_w, np.float32)) if tap_shape_w is not None else None
        tube_cm_ = float(
            ((tap_tt - tap_tt.mean(1, keepdim=True)).pow(2).sum(-1).mean().sqrt() * 100).item()
        ) * math.radians(float(hand_tube_deg))
    slot_arm = torch.tensor(list(e.slots), device=dev)
    slot_jerk = (
        slot_arm
        if jerk_arms != "both"
        else torch.tensor(list(e.slots) + ([12, 15, 17, 19] if e.side == "right" else [13, 16, 18, 20]), device=dev)
    )
    wb_on = w_wrist_band > 0 or w_wrist_comfort > 0
    if wb_on:
        import fulldexart.body_motion.wrist_comfort as WC
        from fulldexart.priors.models.decoder import wrist_axes, WRIST_ROM

        if not hasattr(e, "_w_axes"):
            e._w_axes = wrist_axes(e.nfk, torch.device("cpu"))
        band_ = wrist_band or WRIST_ROM[e.side]
        tot_ = WC.ROM_TOTAL[e.side] if wrist_total else None
        wslot_ = wj - 1
        wb_mask = T(np.ones(F, np.float32) if wrist_band_frames == "all" else (dist > 0).astype(np.float32))
        with torch.no_grad():
            wb0 = wrist_band_excess(base[:, wslot_], e.side, e._w_axes, band_, tot_)
            wc0 = WC.comfort_excess(base[:, wslot_], e.side, e._w_axes)
    sb_on = w_shoulder_band > 0
    if sb_on:
        import fulldexart.body_motion.arm_anatomy as SP_sb
        from fulldexart.body_motion.anatomical_ranges import (
            SHOULDER_TWIST_MIN_DEG as SB_LO,
            SHOULDER_TWIST_MAX_DEG as SB_HI,
            side_signed as sb_signed,
        )

        sb_axis = SP_sb.shoulder_twist_axis(
            e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", e.side
        ).to(device=dev, dtype=torch.float32)
        sb_slot = SP_sb.ARM[e.side]["shoulder"] - 1
        assert sb_slot in list(e.slots), (sb_slot, list(e.slots))
        sb_mask = T(np.ones(F, np.float32) if wrist_band_frames == "all" else (dist > 0).astype(np.float32))

        def sb_excess(p_):
            tw_ = sb_signed(SP_sb.twist_about(p_[:, sb_slot], sb_axis), e.side)
            return torch.deg2rad(torch.relu(SB_LO - tw_) + torch.relu(tw_ - SB_HI))

        with torch.no_grad():
            sb0 = sb_excess(base)
    delta_p = torch.zeros(F, len(slots_all), 3, device=dev, requires_grad=True)
    tr_W = None
    if head_near > 0 and hd_idx_ and (sc_scene is not None):
        with torch.no_grad():
            d_h0 = (
                arm_scene_sd(
                    e, scene_g, d_g, o0.vertices[:, ids_head_], fr_sc, e.side, hold=None, room=scene_room, whole=True
                )
                .amin(-1)
                .cpu()
                .numpy()
            )
        near_ = np.nonzero(d_h0 < float(head_near))[0]
        if len(near_):
            dist_ = np.abs(np.arange(F)[:, None] - near_[None, :]).min(1).astype(np.float64)
            s_ = np.clip(1.0 - (dist_ - 12.0) / 12.0, 0.0, 1.0)
        else:
            s_ = np.zeros(F)
        sig_ = fps * math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi * float(head_hz))
        i_ = np.arange(F, dtype=np.float64)
        L_ = np.exp(-0.5 * ((i_[:, None] - i_[None, :]) / sig_) ** 2)
        tr_W = T(((3 * s_**2 - 2 * s_**3)[:, None] * (L_ / L_.sum(1, keepdims=True))).astype(np.float32))
    (idle_pen, idle0, idle_ramped_) = (None, None, [])
    if idle_part is not None and w_idle > 0 and free_slots:
        other_ip_ = "left" if e.side == "right" else "right"
        ids_ip_ = arm_vertex_ids(e, other_ip_).to(dev)
        fr_ip_ = torch.arange(F, device=dev)
        ip_w_ = torch.ones(F, device=dev)

        def idle_pen(V_):
            d_ = idle_part_sd(idle_part, V_[:, ids_ip_], fr_ip_)
            pen_ = (torch.relu(float(idle_margin) - d_) * 100).pow(2)
            return (
                (ip_w_ * (pen_.mean(-1) if scene_mode == "mean" else pen_.sum(-1))).sum(),
                torch.relu(-d_).max() * 100,
                d_.amin(-1),
            )

        with torch.no_grad():
            idle0 = idle_pen(o0.vertices)
        if fixed_frames and int(idle_ramp) > 0:
            touch_ = (idle0[2] < IDLE_TOUCH_M).detach().cpu().numpy()
            idle_ramped_ = [int(g_) for g_ in fixed_frames if 0 <= int(g_) < F and bool(touch_[int(g_)])]
            if idle_ramped_:
                dg_ = np.min(np.stack([np.abs(np.arange(F) - g_) for g_ in idle_ramped_]), axis=0).astype(np.float64)
                ip_w_ = T(np.clip(dg_ / float(idle_ramp), 0.0, 1.0) ** 2)
    fix_m_ = None
    if fixed_frames:
        fm_ = np.ones(F, np.float32)
        fm_[[int(f_) for f_ in fixed_frames if 0 <= int(f_) < F]] = 0.0
        fix_m_ = T(fm_)[:, None, None]

    def eff_(d_):
        if tr_W is None:
            return d_ if fix_m_ is None else d_ * fix_m_
        o_ = d_.clone()
        o_[:, hd_idx_] = torch.einsum("fg,gsc->fsc", tr_W, d_[:, hd_idx_])
        return o_ if fix_m_ is None else o_ * fix_m_

    # Shape, expression and both hands stay fixed throughout this solve.
    # The losses only read skeletal joints (0..54), never face landmarks.
    from fulldexart.body_motion.key_poses_gpu import _LeanSMPLX

    ik_geometry = _LeanSMPLX(
        e.model, e.betas, prep["left_hand_pose"].reshape(-1, 45).expand(F, -1),
        prep["right_hand_pose"].reshape(-1, 45).expand(F, -1), ordered=True,
    )

    def geometry(pose):
        result = ik_geometry(pose, go_t, tl_t)
        return result.vertices, result.joints

    def energy(pose):
        return prior.energy(goz, pose.reshape(F, 63), hh, ctx)

    def self_loss(vertices):
        return self_pen(vertices)[0].sum()

    if base.is_cuda and steps >= 50 and not torch.cuda.is_current_stream_capturing():
        from fulldexart.body_motion.key_poses_gpu import _PriorEnergy

        sample = base.detach().clone().requires_grad_()
        geometry = _ik_replay(geometry, sample, "body geometry")
        if sc_self is not None:
            sample_vertices = o0.vertices.detach().clone().requires_grad_()
            self_loss = _ik_replay(self_loss, sample_vertices, "self collision")
        if use_prior:
            # The standard prior reads CUDA indices on the host. Use the same
            # capture-safe implementation as key pose fitting after checking it.
            fast_prior = _PriorEnergy(prior, dev)

            def fast_energy(pose):
                return fast_prior.energy(goz, pose.reshape(F, 63), hh, ctx)

            if torch.equal(energy(sample), fast_energy(sample)):
                energy = _ik_replay(fast_energy, sample, "pose prior")

    opt = torch.optim.Adam([delta_p], lr=0.003)
    for it_ in range(steps):
        delta = eff_(delta_p)
        if lr_anneal > 0 and it_ >= steps - lr_anneal:
            opt.param_groups[0]["lr"] = 0.003 * (steps - it_) / float(lr_anneal)
        pose = base.index_add(1, slot, delta)
        vertices, joints = geometry(pose)
        loss = w_hand * ((vertices[f_c : f_o + 1][:, rid][:, hand_only] - tgt) * 100).pow(2).sum(-1).mean(-1).sum()
        l_hand_ = loss.detach() if trace is not None else None
        if w_hand_rot > 0:
            Vp_ = vertices[f_c : f_o + 1][:, rid][:, palm_only]
            Vp_ = Vp_ - Vp_.mean(1, keepdim=True)
            loss = loss + w_hand_rot * ((Vp_ - tp_pc).pow(2).sum(-1).mean(-1) / tp_r2).sum()
        if tap_f and tap_shape_w is not None:
            dV_ = (vertices[tap_fi][:, rid][:, palm_only] - tap_tt) * 100
            dC_ = dV_.mean(1, keepdim=True)
            se_ = (dV_ - dC_).pow(2).sum(-1).mean(-1)
            sh_ = tap_sw * se_
            if hand_tube_deg > 0:
                sh_ = sh_ + (1.0 - tap_sw) * torch.relu(se_.clamp_min(1e-10).sqrt() - tube_cm_).pow(2)
            loss = loss + w_hand * (tap_ww * (dC_.pow(2).sum(-1)[:, 0] + sh_)).sum()
            if reach_rot > 0 and w_hand_rot > 0:
                tc_ = (tap_tt - tap_tt.mean(1, keepdim=True)) * 100
                loss = (
                    loss
                    + reach_rot
                    * w_hand_rot
                    * (
                        (tap_fi < f_c).float() * tap_ww * tap_sw * se_ / tc_.pow(2).sum(-1).mean(-1).clamp_min(1e-06)
                    ).sum()
                )
        elif tap_f:
            loss = (
                loss
                + w_hand
                * (tap_ww * ((vertices[tap_fi][:, rid][:, palm_only] - tap_tt) * 100).pow(2).sum(-1).mean(-1)).sum()
            )
        if wp_on:
            loss = loss + w_wrist_prior * (wp_m * wp_energy(pose[:, wj - 1])).sum()
            if w_wrist_people > 0:
                import fulldexart.body_motion.wrist_posture as WP_ik

                loss = loss + 2.0 * w_wrist_people * ((1.0 - wp_m) * WP_ik.energy_t(pose[:, wj - 1], e.side)).sum()
            if w_arm_people > 0:
                import fulldexart.body_motion.wrist_posture as WP_ia

                (sh_ia, el_ia) = (17, 19) if e.side == "right" else (16, 18)
                loss = (
                    loss
                    + 2.0
                    * w_arm_people
                    * ((1.0 - wp_m) * WP_ia.arm_energy_t(joints[:, sh_ia], joints[:, el_ia], joints[:, wj])).sum()
                )
        loss = loss + w_keep * (w_keep_f * ((joints[:, kj_] - keep0) * 100).pow(2).sum(-1).mean(-1)).sum()
        loss = loss + w_dev * delta.pow(2).sum() + w_vel * (delta[1:] - delta[:-1]).pow(2).sum()
        if sp_idx_:
            loss = loss + w_dev * (spine_mult - 1.0) * delta[:, sp_idx_].pow(2).sum()
        if hd_idx_:
            loss = loss + w_dev * (head_mult - 1.0) * delta[:, hd_idx_].pow(2).sum()
        if collar_mult != 1.0:
            loss = loss + w_dev * (collar_mult - 1.0) * delta[:, 0].pow(2).sum()
        if wrist_dev_mult > 1.0:
            loss = loss + w_dev * (wrist_dev_mult - 1.0) * (w_k[:, None] * delta[:, 3].pow(2)).sum()
        loss = loss + w_acc * (delta[2:] - 2 * delta[1:-1] + delta[:-2]).pow(2).sum()
        hyp = torch.relu(-sgn * (base[:, ELBOW_SLOT[e.side], 1] + delta[:, el, 1]))
        loss = loss + w_hyper * torch.relu(hyp - hyp_ok).pow(2).sum()
        if use_prior:
            prior_loss = w_prior * (energy(pose) - E0).sum()
            loss = loss + prior_loss
        if sc_self is not None:
            loss = loss + w_self * self_loss(vertices)
        if sc_scene is not None:
            loss = loss + w_scene * sc_scene(vertices)[0]
        if rel_room is not None:
            loss = loss + w_release_room * rel_room(vertices)[0]
        if rel_sup is not None:
            loss = loss + w_release_support * rel_sup(vertices)[0]
        if ob_pen is not None:
            loss = loss + w_obj * ob_pen(joints)[0]
        if idle_pen is not None:
            loss = loss + w_idle * idle_pen(vertices)[0]
        if w_speed > 0:
            v_ = (joints[1:, both_w] - joints[:-1, both_w]).norm(dim=-1) * fps
            loss = loss + w_speed * (cap_on_v * torch.relu(v_ - v_cap).pow(2)).sum()
        if w_acc_cap > 0:
            Jw_ = joints[:, both_w]
            a_ = (Jw_[2:] - 2 * Jw_[1:-1] + Jw_[:-2]).norm(dim=-1) * fps * fps
            loss = loss + w_acc_cap * (cap_on_a * torch.relu(a_ - a_cap).pow(2)).sum()
        if w_jerk > 0:
            Ra = _aa_to_rotmat(pose[:, slot_jerk])
            loss = loss + w_jerk * (Ra[2:] - 2 * Ra[1:-1] + Ra[:-2]).pow(2).sum()
        if wb_on:
            wr_ = pose[:, wslot_]
            if w_wrist_band > 0:
                loss = (
                    loss
                    + w_wrist_band * (wb_mask * wrist_band_excess(wr_, e.side, e._w_axes, band_, tot_).pow(2)).sum()
                )
            if w_wrist_comfort > 0:
                loss = loss + w_wrist_comfort * (wb_mask * WC.comfort_excess(wr_, e.side, e._w_axes).pow(2)).sum()
        if sb_on:
            loss = loss + w_shoulder_band * (sb_mask * sb_excess(pose).pow(2)).sum()
        if trace is not None:
            trace(
                it_,
                float(loss.detach()),
                float(l_hand_),
                J=joints[:, :22].detach().cpu().numpy() if it_ % 50 == 0 or it_ == steps - 1 else None,
            )
        if trunk_own and hd_idx_ and (sc_scene is not None):
            dt_ = delta[:, hd_idx_]
            l_t_ = (
                w_scene * sc_scene(vertices, head_only=True)[0]
                + w_dev * head_mult * dt_.pow(2).sum()
                + w_vel * (dt_[1:] - dt_[:-1]).pow(2).sum()
                + w_acc * (dt_[2:] - 2 * dt_[1:-1] + dt_[:-2]).pow(2).sum()
            )
            if use_prior:
                l_t_ = l_t_ + prior_loss
            g_t_ = torch.autograd.grad(l_t_, delta_p, retain_graph=True)[0]
            opt.zero_grad()
            loss.backward()
            delta_p.grad[:, hd_idx_] = g_t_[:, hd_idx_]
            opt.step()
        else:
            opt.zero_grad()
            loss.backward()
            opt.step()
    delta = eff_(delta_p).detach()
    with torch.no_grad():
        pose = base.index_add(1, slot, delta)
        o = e.body_geometry(pose.reshape(F, 63), go_t, tl_t, prep, return_verts=True)
        err = ((o.vertices[f_c : f_o + 1][:, rid][:, hand_only] - tgt) * 1000).norm(dim=-1)
        rot_err1 = palm_rot_err_deg(o.vertices[f_c : f_o + 1][:, rid][:, palm_only].cpu().numpy().astype(np.float64))
        drift = ((o.joints[:, wj] - wrist0_gen) * 1000).norm(dim=-1).cpu().numpy()
        self1 = self_pen(o.vertices)[1] if sc_self is not None else None
        scene1 = float(sc_scene(o.vertices)[1]) if sc_scene is not None else None
        ob1 = float(ob_pen(o.joints)[1]) if ob_pen is not None else None
        idle1 = idle_pen(o.vertices) if idle_pen is not None else None
        head1 = sc_scene(o.vertices, head_only=True) if sc_scene is not None and head_mult > 0 else None
        head0 = sc_scene(o0.vertices, head_only=True) if sc_scene is not None and head_mult > 0 else None
        v_fin = ((o.joints[1:, both_w] - o.joints[:-1, both_w]).norm(dim=-1) * fps).cpu().numpy()
        v_raw = ((o0.joints[1:, both_w] - o0.joints[:-1, both_w]).norm(dim=-1) * fps).cpu().numpy()
        Jf_ = o.joints[:, both_w]
        a_fin = ((Jf_[2:] - 2 * Jf_[1:-1] + Jf_[:-2]).norm(dim=-1) * fps * fps).cpu().numpy()
        dE = (prior.energy(goz, pose.reshape(F, 63), hh, ctx) - E0).cpu().numpy() if use_prior else None
        wb1 = wrist_band_excess(pose[:, wslot_], e.side, e._w_axes, band_, tot_) if wb_on else None
        wc1 = WC.comfort_excess(pose[:, wslot_], e.side, e._w_axes) if wb_on else None
        sb1 = sb_excess(pose) if sb_on else None
        if wp_on:
            wp_e1 = wp_energy(pose[:, wj - 1])
            _segs = dict(walk_reach=(0, f_c), manipulation=(f_c, f_o + 1), release=(f_o + 1, F))
            wp_info_["energy_mean"] = {
                k_: [round(float(wp_e0[a_:b_].mean()), 3), round(float(wp_e1[a_:b_].mean()), 3)]
                for (k_, (a_, b_)) in _segs.items()
                if b_ > a_
            }
    if use_prior:
        prior.to("cpu")
    dd = np.degrees(delta.detach().norm(dim=-1).cpu().numpy())
    off = dist > 0
    info = dict(
        hand_error_mm=dict(
            before=round(float(err0.mean()), 1), after=round(float(err.mean()), 1), after_max=round(float(err.max()), 1)
        ),
        palm_rotation_error_deg=dict(
            before_mean=round(float(rot_err0.mean()), 2),
            before_max=round(float(rot_err0.max()), 2),
            after_mean=round(float(rot_err1.mean()), 2),
            after_max=round(float(rot_err1.max()), 2),
            after_end=round(float(rot_err1[-1]), 2),
            w_hand_rot=w_hand_rot,
            after_per_frame=[round(float(x), 2) for x in rot_err1],
        ),
        wrist_drift_off_manipulation_mm=dict(
            max=round(float(drift[off].max()), 1) if off.any() else 0.0,
            within_15_frames_max=round(float(drift[off & (dist <= 15)].max()), 1)
            if (off & (dist <= 15)).any()
            else 0.0,
            beyond_15_frames_max=round(float(drift[dist > 15].max()), 1) if (dist > 15).any() else 0.0,
        ),
        joint_change_max_deg={
            n_: round(float(dd[:, k].max()), 1) for (k, n_) in enumerate(("collar", "shoulder", "elbow", "wrist"))
        },
        free_arm_change_max_deg={
            n_: round(float(dd[:, 4 + k].max()), 1) for (k, n_) in enumerate(("collar", "shoulder", "elbow", "wrist"))
        }
        if free_slots
        else None,
        spine_change_max_deg={
            n_: round(float(dd[:, i_].max()), 1) for (n_, i_) in zip(("spine1", "spine2", "spine3"), sp_idx_)
        }
        if sp_idx_
        else None,
        arm_in_body=dict(
            before_max_cm=round(float(self0.max()), 2),
            after_max_cm=round(float(self1.max()), 2),
            before_frames_1cm=int((self0 > 1).sum()),
            after_frames_1cm=int((self1 > 1).sum()),
        )
        if sc_self is not None
        else None,
        arm_scene_max_cm=dict(before=round(scene0, 2), after=round(scene1, 2)) if sc_scene is not None else None,
        obj_in_arm_max_cm=dict(before=round(ob0, 2), after=round(ob1, 2), w_obj=w_obj) if ob_pen is not None else None,
        idle_part=dict(
            w=w_idle,
            margin_mm=round(float(idle_margin) * 1000, 1),
            depth_max_mm=dict(before=round(float(idle0[1]) * 10, 1), after=round(float(idle1[1]) * 10, 1)),
            frames_under_2mm=dict(before=int((idle0[2] < 0.002).sum()), after=int((idle1[2] < 0.002).sum())),
            frames_under_margin=dict(
                before=int((idle0[2] < float(idle_margin)).sum()), after=int((idle1[2] < float(idle_margin)).sum())
            ),
            least_mm=dict(before=round(float(idle0[2].min()) * 1000, 1), after=round(float(idle1[2].min()) * 1000, 1)),
            given_frames=[int(f_) for f_ in fixed_frames or []],
            given_frames_touching=idle_ramped_,
            ramp_frames=int(idle_ramp),
            setup=(idle_part or {}).get("info"),
        )
        if idle1 is not None
        else None,
        head_scene=dict(
            before_max_cm=round(float(head0[1]), 2),
            after_max_cm=round(float(head1[1]), 2),
            before_frames_1cm=int((head0[2] > 1).sum()),
            after_frames_1cm=int((head1[2] > 1).sum()),
            change_max_deg={
                n_: round(float(dd[:, i_].max()), 1)
                for (n_, i_) in zip(("spine1", "spine2", "spine3", "neck", "head")[-len(hd_idx_) :], hd_idx_)
            },
        )
        if head1 is not None
        else None,
        wrist_speed_max=dict(
            generated=[round(float(x), 2) for x in v_raw.max(0)],
            final=[round(float(x), 2) for x in v_fin.max(0)],
            over_cap_frames=int(
                ((v_fin > v_raw * speed_ratio + speed_slack) & (cap_on_v.cpu().numpy() > 0)).any(1).sum()
            ),
            acc_over_cap_frames=int(((a_fin > a_cap.cpu().numpy()) & (cap_on_a.cpu().numpy() > 0)).any(1).sum()),
            acc_max_final=[round(float(x), 1) for x in a_fin.max(0)],
        ),
        prior_nll_change=dict(
            manipulation_mean=round(float(dE[f_c : f_o + 1].mean()), 2), all_mean=round(float(dE.mean()), 2)
        )
        if dE is not None
        else None,
        wrist_band=dict(
            band_deg=[list(x) for x in band_],
            frames=wrist_band_frames,
            excess_deg_max=dict(
                before=round(float(torch.rad2deg(wb0 * wb_mask).max()), 1),
                after=round(float(torch.rad2deg(wb1 * wb_mask).max()), 1),
            ),
            frames_over_5deg=dict(
                before=int(((torch.rad2deg(wb0) > 5) & (wb_mask > 0)).sum()),
                after=int(((torch.rad2deg(wb1) > 5) & (wb_mask > 0)).sum()),
            ),
            w_rom=w_wrist_band,
            w_comfort=w_wrist_comfort,
            comfort_excess_deg=dict(
                before_max=round(float(torch.rad2deg(wc0 * wb_mask).max()), 1),
                after_max=round(float(torch.rad2deg(wc1 * wb_mask).max()), 1),
                before_mean=round(float(torch.rad2deg(wc0 * wb_mask).sum() / wb_mask.sum().clamp_min(1)), 1),
                after_mean=round(float(torch.rad2deg(wc1 * wb_mask).sum() / wb_mask.sum().clamp_min(1)), 1),
            ),
        )
        if wb_on
        else None,
        wrist_prior=wp_info_,
        **{}
        if rel_room is None
        else {
            "release_room": (
                lambda d0_, d1_, m_: dict(
                    w=w_release_room,
                    margin_m=float(release_room_margin),
                    frames_from=int(f_o + scene_hold[1] + 1),
                    before_max_mm=round(float((d0_ * m_).max()), 1),
                    after_max_mm=round(float((d1_ * m_).max()), 1),
                    before_frames_over_0p75=int((d0_ * m_ > 0.75).sum()),
                    after_frames_over_0p75=int((d1_ * m_ > 0.75).sum()),
                )
            )(
                rel_room(o0.vertices)[1].detach().cpu().numpy(),
                rel_room(o.vertices)[1].detach().cpu().numpy(),
                (np.arange(F) > f_o + scene_hold[1]).astype(np.float64),
            )
        },
        **{}
        if rel_sup is None
        else {
            "release_support": (
                lambda b0_, b1_, m_: dict(
                    w=w_release_support,
                    margin_m=float(release_support_margin),
                    support=release_support.get("name"),
                    top_m=release_support.get("top_at_palm"),
                    palm_at_release_m=release_support.get("palm_height"),
                    margin_h_m=release_support.get("margin_h"),
                    frames_from=int(f_o + scene_hold[1] + 1),
                    before_max_mm=round(float((b0_ * m_).max()), 1),
                    after_max_mm=round(float((b1_ * m_).max()), 1),
                    before_frames_over_0p75=int((b0_ * m_ > 0.75).sum()),
                    after_frames_over_0p75=int((b1_ * m_ > 0.75).sum()),
                )
            )(
                rel_sup(o0.vertices)[1].detach().cpu().numpy(),
                rel_sup(o.vertices)[1].detach().cpu().numpy(),
                (np.arange(F) > f_o + scene_hold[1]).astype(np.float64),
            )
        },
        shoulder_band=dict(
            range_deg=[SB_LO, SB_HI],
            frames=wrist_band_frames,
            w=w_shoulder_band,
            excess_deg_max=dict(
                before=round(float(torch.rad2deg(sb0 * sb_mask).max()), 1),
                after=round(float(torch.rad2deg(sb1 * sb_mask).max()), 1),
            ),
            frames_over_5deg=dict(
                before=int(((torch.rad2deg(sb0) > 5) & (sb_mask > 0)).sum()),
                after=int(((torch.rad2deg(sb1) > 5) & (sb_mask > 0)).sum()),
            ),
        )
        if sb_on
        else None,
        weights=dict(
            w_hand=w_hand,
            w_dev=w_dev,
            w_vel=w_vel,
            w_acc=w_acc,
            w_prior=w_prior,
            w_keep=w_keep,
            keep_ramp=keep_ramp,
            w_hyper=w_hyper,
            w_self=w_self,
            w_jerk=w_jerk,
            taper=taper,
            w_scene=w_scene,
            scene_mode=scene_mode,
            w_speed=w_speed,
        ),
    )
    return (pose.reshape(F, 63).cpu().numpy(), info)


def sample_transforms_at(mats, ks, pivot=None):
    from scipy.spatial.transform import Rotation as R_, Slerp as Slerp_

    mats = np.asarray(mats, np.float64)
    k = len(mats)
    ks = np.clip(np.asarray(ks, np.float64), 0.0, k - 1)
    rots = Slerp_(np.arange(k), R_.from_matrix(mats[:, :3, :3]))(ks).as_matrix()
    trans = np.stack([np.interp(ks, np.arange(k), mats[:, i, 3]) for i in range(3)], 1)
    if pivot is not None:
        c_ = np.asarray(pivot, np.float64).reshape(3)
        P_ = np.einsum("kij,j->ki", mats[:, :3, :3], c_) + mats[:, :3, 3]
        tp_ = np.stack([np.interp(ks, np.arange(k), P_[:, i]) for i in range(3)], 1) - np.einsum("kij,j->ki", rots, c_)
        whole_ = np.abs(ks - np.round(ks)) < 1e-09
        tp_[whole_] = trans[whole_]
        trans = tp_
    out = np.tile(np.eye(4), (len(ks), 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = trans
    return out


def _rest_hand_centroid(z):
    try:
        files_ = getattr(z, "files", None) or list(z.keys())
        return np.asarray(z["deformed"][0], np.float64).mean(0) if "deformed" in files_ else None
    except Exception:
        return None


def path_index(e, n_path, z=None):
    prog = getattr(e, "path_progress", None)
    n_art = int(e.n_art)
    if z is not None:
        import fulldexart.body_motion.part_motion as PT_

        (idx_, mode_) = PT_.part_state_path_index(
            [float(f_.get("value", 0.0)) for f_ in e.art_frames[:n_art]],
            z,
            progress=prog,
            prefix=PT_.art_is_prefix(getattr(e, "art", None)),
        )
        pv_ = PT_.path_part_values(z)
        k_ = len(pv_) if pv_ is not None else len(np.asarray(z["G"]))
        if len(idx_) == n_art:
            return np.clip(idx_ * (n_path - 1) / max(k_ - 1, 1), 0.0, n_path - 1)
    if prog is not None and len(prog) == n_art:
        return np.clip(np.asarray(prog, np.float64) * (n_path - 1), 0.0, n_path - 1)
    return np.linspace(0.0, n_path - 1.0, n_art)


def part_free_tail(e, fr, f_o, F, follow_npz):
    from scipy.spatial.transform import Rotation as R_, Slerp as S_

    z_ = np.load(follow_npz, allow_pickle=True)
    if "is_release" not in z_.files or not np.asarray(z_["is_release"], bool).any():
        return ([fr[-1]] * (F - 1 - f_o), dict(note="no release frames in the hand simulation"))
    rel_ = np.asarray(z_["is_release"], bool)
    frs_ = np.asarray(z_["frames"]).astype(int)[rel_]
    th_ = np.asarray(z_["theta_deg"], np.float64)[rel_]
    joint_ = json.loads((Path(follow_npz).parent / "report.json").read_text(encoding="utf-8"))["meta"].get("joint") or "revolute"
    full_ = json.loads((Path(e.E) / "stage3/articulation_state.json").read_text(encoding="utf-8"))["frames"]
    vals_ = np.array([float(f_["value"]) for f_ in full_])
    Ts_ = np.array([np.asarray(f_["transform_local_yup"], np.float64) for f_ in full_])
    unit_ = np.pi / 180.0 if joint_ not in ("prismatic", "path") else 0.001
    sgn_ = 1.0 if vals_[-1] >= vals_[0] else -1.0
    con_ = ~rel_ & (~np.asarray(z_["is_approach"], bool) if "is_approach" in z_.files else True)
    thc_ = np.asarray(z_["theta_deg"], np.float64)[con_]
    s_map = sgn_
    if (
        len(thc_) > 1
        and abs(thc_[-1] - thc_[0]) > 1e-06
        and (abs(float(fr[-1]["value"]) - float(fr[0]["value"])) > 1e-09)
    ):
        s_map = float(np.sign((float(fr[-1]["value"]) - float(fr[0]["value"])) * (thc_[-1] - thc_[0])))
    th_anchor = float(thc_[-1]) if len(thc_) else float(th_[0])
    v_anchor = float(fr[-1]["value"])
    order_ = np.argsort(sgn_ * vals_, kind="stable")
    (vs_, Tsrt_) = (vals_[order_], Ts_[order_])

    def at_value(v):
        v = float(np.clip(v, vs_.min(), vs_.max()))
        k = int(np.clip(np.searchsorted(sgn_ * vs_, sgn_ * v), 1, len(vs_) - 1))
        (a_, b_) = (vs_[k - 1], vs_[k])
        w = 0.0 if abs(b_ - a_) < 1e-12 else float(np.clip((v - a_) / (b_ - a_), 0.0, 1.0))
        T = np.eye(4)
        T[:3, :3] = S_([0.0, 1.0], R_.from_matrix(np.stack([Tsrt_[k - 1][:3, :3], Tsrt_[k][:3, :3]])))([w]).as_matrix()[
            0
        ]
        T[:3, 3] = (1.0 - w) * Tsrt_[k - 1][:3, 3] + w * Tsrt_[k][:3, 3]
        return (v, T)

    by_f = {int(f_): v_anchor + s_map * unit_ * (float(t_) - th_anchor) for (f_, t_) in zip(frs_, th_)}
    (tail, last) = ([], fr[-1])
    for f_ in range(f_o + 1, F):
        if f_ in by_f:
            (v_, T_) = at_value(by_f[f_])
            last = dict(fr[-1], value=float(v_), transform_local_yup=T_.tolist())
        tail.append(last)
    moved_ = float(np.degrees(abs(float(tail[-1]["value"]) - float(fr[-1]["value"])))) if tail else 0.0
    return (
        tail,
        dict(
            release_frames=[int(frs_.min()), int(frs_.max())],
            value_end=round(float(tail[-1]["value"]), 4) if tail else None,
            moved_after_manip=round(moved_, 2),
            joint=joint_,
        ),
    )


def part_gravity_load(e):
    import trimesh
    import fulldexart.scene.episode_object as EO
    from fulldexart.scene.episode_frame import world_to_solver
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation as R_

    art = json.loads((e.E / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    aff = set((int(p_) for p_ in art.get("affected_pids") or [art.get("actuated_pid")]))
    pw = EO.load_object(e.E / "stage3")["part_world"]
    W4 = np.asarray(world_to_solver(e.E), np.float64)
    meshes = [
        (np.asarray(v_, float) @ W4[:3, :3].T + W4[:3, 3], np.asarray(f_))
        for (pid, (v_, f_)) in pw.items()
        if int(pid) in aff
    ]
    V = np.concatenate([v_ for (v_, f_) in meshes])
    off = np.cumsum([0] + [len(v_) for (v_, f_) in meshes])
    F = np.concatenate([f_ + o_ for ((v_, f_), o_) in zip(meshes, off)])
    tm = trimesh.Trimesh(V, F, process=False)
    from fulldexart.body_motion.part_volume import filled_volume
    vol = filled_volume(tm, 0.005)
    obb = tm.bounding_box_oriented
    ext = np.asarray(obb.primitive.extents, float)
    axes = np.asarray(obb.primitive.transform, float)[:3, :3]
    order = np.argsort(ext)
    slab = bool(ext[order[0]] < 0.25 * ext[order[1]])
    if slab:
        vol = max(vol, float(ConvexHull(V @ axes[:, order[1:]]).volume) * 0.025)
    m = float(np.clip(vol * 400.0, 0.05, 15.0))
    m_src = "slab"
    if getattr(e, "part_mass_mode", "slab") == "asset":
        import fulldexart.scene.part_mass as PMS_

        (m_as, _) = PMS_.moving_part_mass(e.E, aff, V=V)
        if m_as is not None:
            (m, m_src) = (float(m_as), "asset")
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    com = (tri.mean(1) * area[:, None]).sum(0) / max(area.sum(), 1e-12)
    M = np.asarray(e.M, np.float64)
    (Rl, tl) = (M[-1][:3, :3], M[-1][:3, 3])
    rv = R_.from_matrix(Rl).as_rotvec()
    if np.linalg.norm(rv) < 0.001:
        return (
            0.0,
            dict(mass_kg=round(m, 3), mass_source=m_src, slab=slab, note="no rotation in the run (prismatic or still)"),
        )
    a = rv / np.linalg.norm(rv)
    pnt = np.linalg.lstsq(np.eye(3) - Rl, tl, rcond=None)[0]
    g = np.array([0.0, -9.81, 0.0]) * m
    sg = np.array([float(np.cross(Mk[:3, :3] @ com + Mk[:3, 3] - pnt, g) @ a) for Mk in M])
    tq = np.abs(sg)
    info = dict(
        mass_kg=round(m, 3),
        mass_source=m_src,
        volume_l=round(vol * 1000.0, 2),
        slab=slab,
        com_lever_m=round(float(np.linalg.norm(np.cross(com - pnt, a))), 3),
        axis_solver=[round(float(x_), 3) for x_ in a],
        raw_torque_nm=round(float(tq.max()), 2),
    )
    th = np.array([float(np.linalg.norm(R_.from_matrix(Mk[:3, :3]).as_rotvec())) for Mk in M])
    mid = int(np.argmin(np.abs(th - 0.5 * th[-1])))
    horiz = abs(float(a[1])) < 0.5
    k_s = 0.8 * sg[mid] / th[mid] if horiz and m > 1.0 and (abs(th[mid]) > 0.001) else 0.0
    net = np.abs(-sg + k_s * th)
    info.update(
        net_torque_nm=round(float(net.max()), 2),
        k_s_nm_per_rad=round(float(k_s), 3),
        horizontal=bool(horiz),
        travel_deg=round(float(np.degrees(th[-1])), 2),
    )
    if getattr(e, "manip_load_model", "raw") == "sim":
        return (float(net.max()), dict(info, load_model="sim"))
    return (float(tq.max()), info)


def early_peak_progress(n, peak=0.35):
    t = np.linspace(0.0, 1.0, 4097)
    sm = lambda x_: x_ * x_ * (3.0 - 2.0 * x_)
    v = np.where(t <= peak, sm(np.clip(t / peak, 0, 1)), sm(np.clip((1.0 - t) / (1.0 - peak), 0, 1)))
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    s /= s[-1]
    return np.interp(np.linspace(0.0, 1.0, n), t, s)


def retime_manipulation(e, hand_path, lin_mps=0.4, ang_dps=90.0, min_s=0.5):
    import fulldexart.body_motion.manipulation_timing as MT_

    z_ = np.load(hand_path, allow_pickle=True)
    if "G" not in z_.files:
        return None
    G_ = np.asarray(z_["G_timing" if "G_timing" in z_.files else "G"], np.float64)
    if "transl_timing" in z_.files and len(z_["transl_timing"]) == len(G_):
        wp_ = np.asarray(z_["transl_timing"], np.float64).reshape(len(G_), 3)
    elif "transl" in z_.files and len(z_["transl"]) == len(G_):
        wp_ = np.asarray(z_["transl"], np.float64).reshape(len(G_), 3)
    elif "deformed" in z_.files and len(z_["deformed"]) == len(G_):
        wp_ = np.asarray(z_["deformed"], np.float64).mean(1)
    else:
        return None
    import fulldexart.body_motion.part_motion as PT_

    cut_info = None
    if PT_.art_is_prefix(getattr(e, "art", None)):
        pa_ = PT_.path_part_values(z_)
        if pa_ is not None and len(pa_) == len(G_) and (len(G_) > 1):
            q_end = abs(float(e.art_frames[-1].get("value", 0.0)) - float(e.art_frames[0].get("value", 0.0)))
            env_ = np.maximum.accumulate(pa_) + np.arange(len(pa_)) * (1e-09 * max(float(pa_.max()), 1e-09))
            i_end = float(
                np.clip(
                    np.interp(min(q_end, float(env_[-1])), env_, np.arange(len(pa_), dtype=np.float64)),
                    0.0,
                    len(pa_) - 1.0,
                )
            )
            k_ = int(np.floor(i_end))
            w_ = i_end - k_
            if k_ + 1 < len(G_) and w_ > 1e-06:
                from scipy.spatial.transform import Slerp as _Sl

                G_l = np.eye(4)
                G_l[:3, :3] = _Sl([0.0, 1.0], R.from_matrix(G_[[k_, k_ + 1], :3, :3]))([w_]).as_matrix()[0]
                G_l[:3, 3] = (1.0 - w_) * G_[k_, :3, 3] + w_ * G_[k_ + 1, :3, 3]
                G_ = np.concatenate([G_[: k_ + 1], G_l[None]])
                wp_ = np.concatenate([wp_[: k_ + 1], ((1.0 - w_) * wp_[k_] + w_ * wp_[k_ + 1])[None]])
            else:
                (G_, wp_) = (G_[: max(k_ + 1, 2)], wp_[: max(k_ + 1, 2)])
            cut_info = dict(path_samples=int(len(pa_)), cut_at_sample=round(i_end, 2), part_travel=round(q_end, 4))
    info = MT_.derive_manipulation_timing(
        wp_,
        G_[:, :3, :3],
        fps=30.0,
        linear_speed_mps=lin_mps,
        angular_speed_deg_s=ang_dps,
        postural_allowance_s=0.0,
        minimum_seconds=min_s,
        peak_factor=1.0,
    )
    if cut_info is not None:
        info["path_cut"] = cut_info
    n0 = int(e.n_art)
    n = int(info["frames"])
    law = str(getattr(e, "manip_law", "path") or "path")
    if law == "human":
        (L_, R_deg) = (float(info["wrist_linear_arc_m"]), float(info["wrist_angular_arc_deg"]))
        win = float(getattr(e, "manip_intercept_s", 0.906)) + max(L_ / float(lin_mps), R_deg / float(ang_dps))
        (tq_, tq_info) = (0.0, None)
        try:
            (tq_, tq_info) = part_gravity_load(e)
        except Exception as exc:
            tq_info = dict(error=f"{type(exc).__name__}: {str(exc)[:160]}")
        cap_ = str(getattr(e, "manip_load_cap", "linear") or "linear")
        if cap_ == "angular":
            gi_ = tq_info or {}
            loaded = (
                bool(gi_.get("horizontal"))
                and float(gi_.get("mass_kg") or 0.0) > 1.0
                and (float(gi_.get("com_lever_m") or 0.0) > 0.02)
            )
            if loaded:
                win = max(win, float(gi_.get("travel_deg") or 0.0) / float(getattr(e, "manip_loaded_dps", 28.5)))
        else:
            loaded = tq_ > float(getattr(e, "manip_loaded_nm", 3.0))
            if loaded:
                win = max(win, L_ / float(getattr(e, "manip_loaded_mps", 0.182)))
        n = int(round(win * 30.0)) + 1
        info.update(
            law="human",
            window_s=round(win, 3),
            gravity_torque_nm=round(tq_, 2),
            loaded=bool(loaded),
            load_cap=cap_,
            gravity_info=tq_info,
        )
    if n % 2 == 0:
        n += 1
    prof = str(getattr(e, "manip_profile", "authored") or "authored")
    K_dw = max(int(getattr(e, "manip_dwell", 0) or 0), 0)
    if prof == "minjerk":
        t_ = np.linspace(0.0, 1.0, n)
        s_ = t_**3 * (10.0 - 15.0 * t_ + 6.0 * t_ * t_)
        u_ = np.linspace(0.0, 1.0, 4097)
        p_ = u_ * u_ * (3.0 - 2.0 * u_)
        ks = np.interp(s_, p_, u_) * (n0 - 1)
    elif prof == "early":
        s_ = early_peak_progress(n, float(getattr(e, "manip_peak_frac", 0.35)))
        u_ = np.linspace(0.0, 1.0, 4097)
        p_ = u_ * u_ * (3.0 - 2.0 * u_)
        ks = np.interp(s_, p_, u_) * (n0 - 1)
    else:
        ks = np.linspace(0.0, n0 - 1.0, n)
    if K_dw > 0:
        ks = np.r_[np.zeros(K_dw), ks]
        if len(ks) % 2 == 0:
            ks = np.r_[0.0, ks]
        n = len(ks)
    e.path_progress = ks / max(n0 - 1, 1)
    if n != n0 or prof in ("minjerk", "early") or K_dw > 0:
        e.M = sample_transforms_at(np.asarray(e.M, np.float64), ks)
        local = sample_transforms_at(np.array([f_["transform_local_yup"] for f_ in e.art_frames], np.float64), ks)
        vals = np.interp(ks, np.arange(n0), [float(f_.get("value", 0.0)) for f_ in e.art_frames])
        e.art_frames = [
            dict(frame=k, value=float(v), transform_local_yup=L.tolist()) for (k, (v, L)) in enumerate(zip(vals, local))
        ]
        e.n_art = n
    info.update(
        authored_frames=n0,
        frames=n,
        duration_s=round((n - 1) / 30.0, 3),
        authored_duration_s=round((n0 - 1) / 30.0, 3),
        mean_speed_basis=dict(lin_mps=float(lin_mps), ang_dps=float(ang_dps), min_s=float(min_s)),
        profile=prof,
        dwell_frames=int(n - len(np.unique(np.round(ks, 9))) + 1) if K_dw > 0 else 0,
    )
    e.manip_timing_info = info
    return info


def sample_rigid_about(mats, xs, pivot):
    from scipy.spatial.transform import Rotation as R_, Slerp as Slerp_

    mats = np.asarray(mats, np.float64)
    k = len(mats)
    xs = np.clip(np.asarray(xs, np.float64), 0.0, k - 1)
    c = np.asarray(pivot, np.float64).reshape(3)
    rots = (
        Slerp_(np.arange(k), R_.from_matrix(mats[:, :3, :3]))(xs).as_matrix()
        if k > 1
        else np.repeat(mats[:1, :3, :3], len(xs), 0)
    )
    pc = np.einsum("kij,j->ki", mats[:, :3, :3], c) + mats[:, :3, 3]
    pcs = np.stack([np.interp(xs, np.arange(k), pc[:, i]) for i in range(3)], 1)
    out = np.tile(np.eye(4), (len(xs), 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = pcs - np.einsum("nij,j->ni", rots, c)
    return out


def apply_part_motion_from_path(e, path, f0=None):
    from fulldexart.scene.episode_frame import world_to_solver
    from fulldexart.scene.episode_object import object_world_matrix as _owm

    pz_ = np.load(path, allow_pickle=True)
    Mw_raw_ = np.asarray(pz_["part_motion"], np.float64)
    n_ = len(e.M)
    piv_ = np.asarray(pz_["axis_point"], np.float64).reshape(3) if "axis_point" in pz_.files else np.zeros(3)
    bf_ = np.asarray(pz_["body_frames"]).astype(np.float64) if "body_frames" in pz_.files else None
    if (
        f0 is not None
        and bf_ is not None
        and (len(bf_) == len(Mw_raw_))
        and (len(bf_) > 0)
        and np.all(np.diff(bf_) > 0)
    ):
        x_ = np.interp(float(f0) + np.arange(n_), bf_, np.arange(len(bf_), dtype=np.float64))
    else:
        x_ = np.linspace(0, len(Mw_raw_) - 1, n_)
    Mw_ = sample_rigid_about(Mw_raw_, x_, piv_)
    W4_ = np.asarray(world_to_solver(e.E), np.float64)
    Wi_ = np.linalg.inv(W4_)
    (Mo_, _) = _owm(e.E)
    Moi_ = np.linalg.inv(Mo_)
    ref_ = int(getattr(e, "art", {}).get("reference_frame", 0) or 0)
    L0_ = np.asarray(
        e.art["reference_local_yup"]
        if (getattr(e, "art", None) or {}).get("reference_local_yup") is not None
        else e.art_frames[ref_]["transform_local_yup"],
        np.float64,
    )
    joint_ = str(pz_["joint"]) if "joint" in pz_.files else "revolute"
    if "theta_deg" in pz_.files:
        th_raw_ = np.asarray(pz_["theta_deg"], np.float64)
        th_ = th_raw_ / 1000.0 if joint_ in ("prismatic", "path") else np.radians(th_raw_)
        th_ = np.interp(x_, np.arange(len(th_)), th_)
    else:
        th_ = np.array([float(f_.get("value", 0.0)) for f_ in e.art_frames])
    presc_end = float(e.art_frames[-1].get("value", 0.0))
    e.M = np.array([W4_ @ M_ @ Wi_ for M_ in Mw_])
    e.art_frames = [
        dict(frame=k, value=float(th_[k]), transform_local_yup=(Moi_ @ Mw_[k] @ Mo_ @ L0_).tolist()) for k in range(n_)
    ]
    return (float(th_[-1]), presc_end)


def sim_to_grasp_path(follow_npz, ref_path, out_path, side, q0=None, sign=None):
    z = dict(np.load(follow_npz, allow_pickle=True))
    if (
        "is_release" in z
        and np.asarray(z["is_release"]).any()
        or ("is_approach" in z and np.asarray(z["is_approach"]).any())
    ):
        keep_ = np.ones(len(np.asarray(z["frames"])), bool)
        for k_rows in ("is_release", "is_approach"):
            if k_rows in z:
                keep_ &= ~np.asarray(z[k_rows], bool)
        for k_ in list(z):
            v_ = np.asarray(z[k_])
            if v_.ndim >= 1 and len(v_) == len(keep_):
                z[k_] = v_[keep_]
    rp = np.load(ref_path, allow_pickle=True)
    D = np.asarray(z["mano_vertices_deformed"], np.float64)
    Hr = np.asarray(z["mano_vertices_settled_rigid"], np.float64)
    meta_ = json.loads((Path(follow_npz).parent / "report.json").read_text(encoding="utf-8"))["meta"]
    joint = str(meta_.get("joint") or "revolute")
    th_raw = np.asarray(z["theta_deg"], np.float64)
    th = np.radians(th_raw) if joint not in ("prismatic", "path") else th_raw / 1000.0
    ax_p = np.asarray(rp["axis_point"], float).reshape(3)
    ax_d = np.asarray(rp["axis_dir"], float).reshape(3)
    ax_d = ax_d / np.linalg.norm(ax_d)
    T = len(D)
    Mp = np.tile(np.eye(4), (T, 1, 1))
    if joint == "path":
        pm_ = np.asarray(rp["part_motion"], np.float64)
        pv_ = np.asarray(rp["part_value"], np.float64)
        Mp = sample_transforms_at(pm_, np.interp(th, pv_, np.arange(len(pv_))), pivot=_rest_hand_centroid(rp))
        try:
            rows_ = json.loads((Path(follow_npz).parent / "report.json").read_text(encoding="utf-8"))["frames"]
            byf_ = {
                int(r_["frame"]): r_["lid_T_world"]
                for r_ in rows_
                if r_.get("lid_T_world") is not None and (not r_.get("approach")) and (not r_.get("release"))
            }
            fr_ = np.asarray(z["frames"]).astype(int)
            if byf_ and all((int(f_) in byf_ for f_ in fr_)):
                Mp = np.stack([np.asarray(byf_[int(f_)], np.float64) for f_ in fr_])
        except Exception as exc_:
            print(f"not computed: the simulated poses of the carried part ({type(exc_).__name__}: {exc_})", flush=True)
    (q0_, s_) = (None, None)
    if joint != "path":
        jf_ = meta_.get("joint_frame") or {}
        unit_ = 1000.0 if joint == "prismatic" else float(np.degrees(1.0))
        tp_ = np.asarray(z["theta_presc_deg"], np.float64) / unit_
        if jf_.get("q0") is not None:
            q0_ = float(jf_["q0"])
        elif q0 is not None:
            q0_ = float(q0)
        else:
            q0_ = float(tp_[0])
        if jf_.get("axis_dir") is not None:
            s_ = 1.0 if float(np.asarray(jf_["axis_dir"], float).reshape(3) @ ax_d) >= 0.0 else -1.0
        elif sign is not None:
            s_ = 1.0 if float(sign) >= 0.0 else -1.0
        else:
            d_ = tp_ - q0_
            s_ = (
                (1.0 if d_[int(np.argmax(np.abs(d_)))] >= 0.0 else -1.0)
                if len(d_) and np.abs(d_).max() > 1e-09
                else 1.0
            )
    if joint == "prismatic":
        for t in range(T):
            Mp[t, :3, 3] = s_ * (th[t] - q0_) * ax_d
    elif joint != "path":
        for t in range(T):
            Rr = R.from_rotvec(s_ * (th[t] - q0_) * ax_d).as_matrix()
            Mp[t, :3, :3] = Rr
            Mp[t, :3, 3] = ax_p - Rr @ ax_p
    Hs = np.asarray(rp["deformed"], np.float64)[0]
    G = np.stack([np.eye(4) for _ in range(T)])
    for t in range(T):
        (a_, b_) = (Hs - Hs.mean(0), Hr[t] - Hr[t].mean(0))
        (U, _, Vt) = np.linalg.svd(b_.T @ a_)
        Rr = U @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
        G[t, :3, :3] = Rr
        G[t, :3, 3] = Hr[t].mean(0) - Rr @ Hs.mean(0)
    idx = np.round(np.linspace(0, len(rp["stance_xy"]) - 1, T)).astype(int)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        G=G,
        part_motion=Mp,
        axis_point=ax_p,
        axis_dir=ax_d,
        deformed=D.astype(np.float32),
        ik_hand=Hr.astype(np.float32),
        global_orient=np.asarray(z["global_orient"]),
        hand_pose=np.asarray(z["hand_pose"]),
        transl=np.asarray(z["transl"]),
        mano_convention=np.array("deformable hand simulation"),
        pressure=np.asarray(z["mano_pressure_kpa"], np.float32),
        contact=np.asarray(z["mano_contact"]),
        is_rhand=np.array(side == "right"),
        scale=np.array(1.0),
        stance_xy=np.asarray(rp["stance_xy"])[idx],
        stance_heading=np.asarray(rp["stance_heading"])[idx],
        theta_deg=np.asarray(z["theta_deg"]),
        joint=np.array(joint),
        theta_presc_deg=np.asarray(z["theta_presc_deg"]),
        body_frames=np.asarray(z["frames"]),
        joint_q0=np.array(np.nan if q0_ is None else q0_),
        joint_sign=np.array(np.nan if s_ is None else s_),
    )
    return dict(
        frames=T,
        joint=joint,
        q0=None if q0_ is None else round(float(q0_), 6),
        sign=s_,
        theta_end_deg=round(float(np.degrees(th[-1])), 2) if joint not in ("prismatic", "path") else None,
        value_end=round(float(th[-1]), 4),
        theta_presc_end_deg=round(float(np.asarray(z["theta_presc_deg"])[-1]), 2),
    )


PAR22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def _global_rots(go, bp):
    F_ = len(go)
    loc = [R.from_rotvec(np.asarray(go, np.float64))] + [
        R.from_rotvec(np.asarray(bp, np.float64).reshape(F_, 21, 3)[:, i]) for i in range(21)
    ]
    G = [None] * 22
    for j in range(22):
        G[j] = loc[j] if PAR22[j] < 0 else G[PAR22[j]] * loc[j]
    return np.stack([g.as_matrix() for g in G], 1)


def hand_loop_interleave(e, a, go, bp, tl, lh, rh, side, link, dev, out_dir, f_c):
    from fulldexart.scene.episode_frame import world_to_solver

    W4 = np.asarray(world_to_solver(e.E), np.float64)
    Wi = np.linalg.inv(W4)
    (m0, m1) = [int(x) for x in link.ready["contact_segment"]]
    F = len(go)
    wj = PM.WRIST_JOINT[side]
    ej = wj - 2
    rid = torch.as_tensor(e.rid, device=dev).long()
    palm = torch.nonzero(e.model.lbs_weights.detach()[rid][:, wj] > 0.9).flatten()
    slots = torch.tensor(list(e.slots), device=dev)
    T_ = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    base = np.asarray(bp, np.float64).reshape(F, 21, 3).copy()
    rv_cont_ = a.role == "cosimulation"
    if rv_cont_:
        for j_rv in list(e.slots):
            for f_rv in range(1, F):
                th_rv = float(np.linalg.norm(base[f_rv, j_rv]))
                if th_rv > 1e-09:
                    u_rv = base[f_rv, j_rv] / th_rv
                    k_rv = round((float(base[f_rv - 1, j_rv] @ u_rv) - th_rv) / (2.0 * np.pi))
                    if k_rv:
                        base[f_rv, j_rv] = base[f_rv, j_rv] + 2.0 * np.pi * k_rv * u_rv
    deltas = np.zeros((F, len(e.slots), 3))

    from fulldexart.body_motion.key_poses_gpu import _LeanSMPLX

    # All solves share the same shape. Update the frame buffers in place so
    # both the predictor and the correction graph see the current hand poses.
    frames = [T_(x) for x in (base, go, tl, lh, rh)]
    active = [x[:1].clone() for x in frames]
    pose0, orient, translation, left, right = active
    body = _LeanSMPLX(e.model, e.betas, left, right, ordered=True)
    current = None

    def set_frame(f):
        nonlocal current
        if current != f:
            for dst, src in zip(active, frames):
                dst.copy_(src[f:f + 1])
            current = f

    def fk1(d):
        pose = pose0[0].clone()
        pose[slots] = pose[slots] + d
        o = body(pose, orient, translation)
        return o.vertices[0, rid][palm], o.joints[0]

    from fulldexart.priors.models.fastgraph import Graphed

    fk_eval = Graphed(fk1, "hand follow geometry")
    w_hlb_ = 0.0 if a.role == "plan" else 1000.0
    hl_wb_ = None
    if w_hlb_ > 0 and wj - 1 in list(e.slots):
        import fulldexart.body_motion.wrist_comfort as WC_hl
        from fulldexart.priors.models.decoder import wrist_axes as wrist_axes_hl, WRIST_ROM as WRIST_ROM_hl

        if not hasattr(e, "_w_axes"):
            e._w_axes = wrist_axes_hl(e.nfk, torch.device("cpu"))
        band_hl_ = WRIST_ROM_hl[side]
        axes = {side: e._w_axes[side].to(device=dev, dtype=torch.float32)}
        total = WC_hl.ROM_TOTAL[side] if rv_cont_ else None
        hl_wb_ = list(e.slots).index(wj - 1)

        def excess(rv):
            return wrist_band_excess(rv, side, axes, band_hl_, total)

    # The two losses differ only in the wrist constraint. The target and
    # temporal anchors are fixed for all 80 or 120 iterations of each solve.
    tp = pose0.new_empty((len(palm), 3))
    tpc = torch.empty_like(tp)
    r2 = pose0.new_empty(())
    d_last = pose0.new_empty((len(e.slots), 3))
    d_before = torch.empty_like(d_last)
    ref = pose0.new_zeros(())
    losses = {}

    def make_loss(w_band):
        weight = w_hlb_ if w_band is None else w_band

        def loss(d):
            Vp, _ = fk1(d)
            Vc = Vp - Vp.mean(0)
            value = (
                25.0 * ((Vp - tp) * 100).pow(2).sum(-1).mean()
                + 30000.0 * (Vc - tpc).pow(2).sum(-1).mean() / r2
                + 1500.0 * (d - d_last).pow(2).sum()
                + 3000.0 * (d - 2 * d_last + d_before).pow(2).sum()
                + 20.0 * d.pow(2).sum()
            )
            if hl_wb_ is not None and weight > 0:
                penalty = excess(pose0[0, wj - 1] + d[hl_wb_])
                if rv_cont_ and w_band is None:
                    penalty = torch.relu(penalty - ref)
                value = value + weight * penalty.pow(2)
            return value

        if pose0.is_cuda and not torch.cuda.is_current_stream_capturing():
            return _ik_replay(loss, d_last.clone().requires_grad_(), "hand follow")
        return loss

    def ik(f, tgt_s, d_prev, d_prev2, steps=80, w_band=None, d_init=None):
        set_frame(f)
        tp.copy_(T_(tgt_s))
        tpc.copy_(tp - tp.mean(0))
        r2.copy_(tpc.pow(2).sum(-1).mean().clamp_min(1e-08))
        d_last.copy_(T_(d_prev))
        d_before.copy_(T_(d_prev2))
        if hl_wb_ is not None and rv_cont_ and w_band is None:
            ref.copy_(excess(pose0[0, wj - 1]))
        if w_band not in losses:
            losses[w_band] = make_loss(w_band)
        objective = losses[w_band]
        # Adam state is intentionally fresh for every solve.
        d = (d_last.clone() if d_init is None else T_(d_init)).requires_grad_()
        opt = torch.optim.Adam([d], lr=0.003)
        for _ in range(steps):
            opt.zero_grad()
            objective(d).backward()
            opt.step()
        with torch.no_grad():
            Vp, Jf = fk_eval(d)
            err = float(((Vp - tp) * 1000).norm(dim=-1).mean())
        return (
            d.detach().cpu().numpy().astype(np.float64),
            Vp.cpu().numpy().astype(np.float64),
            Jf.cpu().numpy().astype(np.float64),
            err,
        )

    def frames_world(f, d):
        set_frame(f)
        with torch.no_grad():
            (Vp, Jf) = fk1(T_(d))
        Vp = Vp.cpu().numpy().astype(np.float64)
        Jf = Jf.cpu().numpy().astype(np.float64)
        bpf = base[f].copy()
        bpf[list(e.slots)] += d
        G = _global_rots(np.asarray(go[f : f + 1], np.float64), bpf[None])[0]
        Tw = np.eye(4)
        Tw[:3, :3] = G[wj]
        Tw[:3, 3] = Jf[wj]
        Tf = np.eye(4)
        Tf[:3, :3] = G[ej]
        Tf[:3, 3] = Jf[ej]
        return (Vp, Wi @ Tw, Wi @ Tf)

    def kab(A, B_):
        (a_, b_) = (A - A.mean(0), B_ - B_.mean(0))
        (U, _, Vt) = np.linalg.svd(b_.T @ a_)
        Rr = U @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
        M_ = np.eye(4)
        M_[:3, :3] = Rr
        M_[:3, 3] = B_.mean(0) - Rr @ A.mean(0)
        return M_

    (Vp0, Tw0, _) = frames_world(m0, deltas[m0])
    Vp0_w = Vp0 @ Wi[:3, :3].T + Wi[:3, 3]
    (rows, t0) = ([], time.time())
    Vk_prev = None
    nM = len(e.M)
    th_real_prev = None
    presc_val = np.array([float(f_.get("value", 0.0)) for f_ in e.art_frames])
    hp_ref = np.load(e.hand_path_file, allow_pickle=True)
    drive_ = "realised" if a.role != "cosimulation" else "path"
    dv = np.zeros_like(deltas)
    Hpath_w = None
    if drive_ == "path":
        D_s = np.asarray(hp_ref["deformed"], np.float64) @ W4[:3, :3].T + W4[:3, 3]
        Mp_ = np.einsum("ij,tjk,kl->til", W4, np.asarray(hp_ref["part_motion"], np.float64), Wi)
        Q_ = np.einsum("tvj,tjk->tvk", D_s - Mp_[:, None, :3, 3], Mp_[:, :3, :3])
        Me_ = np.asarray(e.M, np.float64)
        tau_ = path_index(e, len(Q_), hp_ref) if len(Me_) == int(e.n_art) else np.linspace(0.0, len(Q_) - 1.0, len(Me_))
        i0_ = np.floor(tau_).astype(int)
        i1_ = np.minimum(i0_ + 1, len(Q_) - 1)
        al_ = (tau_ - i0_)[:, None, None]
        Qr_ = (1.0 - al_) * Q_[i0_] + al_ * Q_[i1_]
        Hs_ = np.einsum("tvj,tkj->tvk", Qr_, Me_[:, :3, :3]) + Me_[:, None, :3, 3]
        pal_ = palm.cpu().numpy()
        Hpath_w = Hs_[:, pal_] @ Wi[:3, :3].T + Wi[:3, 3]
        Hp0_w = Hpath_w[int(np.clip(m0 - f_c, 0, len(Hpath_w) - 1))]
    app_seg = link.ready.get("approach_segment") if isinstance(link.ready, dict) else None
    if app_seg:
        app_P = {}
        for f in range(int(app_seg[0]), int(app_seg[1])):
            (Vb, Tw_f, Tf_f) = frames_world(f, deltas[f])
            app_P[f] = (kab(Vp0_w, Vb @ Wi[:3, :3].T + Wi[:3, 3]) @ Tw0, Tf_f)
        planned = None
        if a.role == "cosimulation":
            fr_a = sorted(app_P)
            ans_p = link.plan_approach([app_P[f_][0] for f_ in fr_a], Tw0, budget_s=240.0)
            planned = {f_: np.asarray(P_, np.float64) for (f_, P_) in zip(fr_a, ans_p["palms_T_world"])}
            plan_rec = dict(chosen=ans_p["chosen"], server_seconds=ans_p["seconds"], follow_err_mm=[])
            print(f"hand simulation: approach planned in {ans_p['seconds']} s", flush=True)
        for f in range(int(app_seg[0]), int(app_seg[1])):
            if planned is not None:
                d1 = deltas[f - 1] if f - 1 >= 0 else deltas[f]
                d2 = deltas[f - 2] if f - 2 >= 0 else d1
                Dp_ = planned[f] @ np.linalg.inv(Tw0)
                tgt_s = (Vp0_w @ Dp_[:3, :3].T + Dp_[:3, 3]) @ W4[:3, :3].T + W4[:3, 3]
                (deltas[f], _, _, err_) = ik(f, tgt_s, d1, d2, steps=120)
                plan_rec["follow_err_mm"].append(round(err_, 2))
                (Vb, Tw_f, Tf_f) = frames_world(f, deltas[f])
                P_f = kab(Vp0_w, Vb @ Wi[:3, :3].T + Wi[:3, 3]) @ Tw0
                app_P[f] = (P_f, Tf_f)
                ans = link.step(
                    f,
                    P_f,
                    Tf_f,
                    palm_ref=Tw0,
                    palm_ahead=[planned[f + j] for j in (1, 2) if f + j in planned],
                    palm_path=[planned[f_] for f_ in sorted(planned)] if f == int(app_seg[0]) else None,
                )
            else:
                (P_f, Tf_f) = app_P[f]
                ans = link.step(
                    f,
                    P_f,
                    Tf_f,
                    palm_ref=Tw0,
                    palm_ahead=[app_P[f + j][0] for j in (1, 2) if f + j in app_P],
                    palm_path=[app_P[f_][0] for f_ in sorted(app_P)] if f == int(app_seg[0]) else None,
                )
            row_ = ans.get("row") or {}
            rows.append(
                dict(
                    frame=f,
                    approach=True,
                    held=row_.get("approach_held"),
                    extended=row_.get("approach_extended"),
                    unresolved=row_.get("approach_unresolved"),
                    goal_gap_deg=row_.get("approach_goal_gap_deg"),
                    lost=False,
                    sliding=False,
                )
            )
    fp_mode_ = "last" if a.role == "plan" else "predict"
    fp_lead_ = None
    fp_band_ = 0.0 if a.role == "plan" else 100000.0
    for f in range(m0, m1):
        d1 = deltas[f - 1] if f - 1 >= 0 else deltas[f]
        d2 = deltas[f - 2] if f - 2 >= 0 else d1
        if drive_ == "path":
            (Vb, Tw_f, Tf_f) = frames_world(f, deltas[f - 1] if f - 1 >= m0 else deltas[f])
            k_ = int(np.clip(f - f_c, 0, len(Hpath_w) - 1))
            (H_ref, lead_deg) = (Hpath_w[k_], 0.0)
            P_f = kab(Hp0_w, H_ref) @ Tw0
            fp_rec_ = None
            d_p_ = None
            if fp_mode_ == "predict":
                Pp_ = (fp_lead_ if fp_lead_ is not None else np.eye(4)) @ P_f
                Dp_ = Pp_ @ np.linalg.inv(Tw0)
                tgt_p_ = (Vp0_w @ Dp_[:3, :3].T + Dp_[:3, 3]) @ W4[:3, :3].T + W4[:3, 3]
                (d_p_, _, _, err_p_) = ik(f, tgt_p_, d1, d2, w_band=fp_band_ if fp_band_ > 0 else None)
                Tf_p_ = frames_world(f, d_p_)[2]
                fp_rec_ = dict(
                    deg=round(
                        float(np.degrees(np.linalg.norm(R.from_matrix(Tf_p_[:3, :3] @ Tf_f[:3, :3].T).as_rotvec()))), 2
                    ),
                    err_mm=round(float(err_p_), 2),
                    band=fp_band_,
                )
                Tf_f = Tf_p_
            pp_ = (
                [kab(Hp0_w, Hpath_w[int(np.clip(g_ - f_c, 0, len(Hpath_w) - 1))]) @ Tw0 for g_ in range(m0, m1)]
                if f == m0
                else None
            )
            ans = link.step(f, P_f, Tf_f, palm_path=pp_)
            R_f = np.asarray(ans["palm_T_world_realized"], np.float64)
            if fp_mode_ == "predict":
                try:
                    Rd_ = R.from_rotvec(np.asarray(ans.get("offset_rot") or [0.0, 0.0, 0.0], np.float64)).as_matrix()
                    dt_ = np.asarray(ans.get("offset_trans") or [0.0, 0.0, 0.0], np.float64)
                    c_ = np.asarray(ans.get("wrist_point"), np.float64).reshape(3) - dt_
                    Pc_ = np.eye(4)
                    Pc_[:3, :3] = Rd_.T @ R_f[:3, :3]
                    Pc_[:3, 3] = Rd_.T @ (R_f[:3, 3] - c_ - dt_) + c_
                    fp_lead_ = Pc_ @ np.linalg.inv(P_f)
                    if fp_rec_ is not None:
                        fp_rec_["lead_deg"] = round(
                            float(np.degrees(np.linalg.norm(R.from_matrix(fp_lead_[:3, :3]).as_rotvec()))), 2
                        )
                except Exception as exc_fp_:
                    fp_lead_ = None
                    if fp_rec_ is not None:
                        fp_rec_["error"] = f"{type(exc_fp_).__name__}: {str(exc_fp_)[:80]}"
            Dr_ = R_f @ np.linalg.inv(Tw0)
            tgt_w = Vp0_w @ Dr_[:3, :3].T + Dr_[:3, 3]
            tgt_s = tgt_w @ W4[:3, :3].T + W4[:3, 3]
            (deltas[f], Vk_prev, _, err) = ik(f, tgt_s, d1, d2, d_init=d_p_)
            th_real_prev = float(ans.get("theta_deg", np.nan))
            fl = ans.get("flags") or {}
            k_ = int(np.clip(f - f_c, 0, nM - 1))
            rows.append(
                dict(
                    frame=f,
                    theta_deg=round(float(ans.get("theta_deg", np.nan)), 2),
                    lag_deg=round(float(np.degrees(presc_val[k_])) - th_real_prev, 2),
                    offset_deg=round(float(np.degrees(np.linalg.norm(ans.get("offset_rot") or [0, 0, 0]))), 2),
                    offset_mm=round(float(np.linalg.norm(ans.get("offset_trans") or [0, 0, 0]) * 1000), 1),
                    body_to_realised_mm=round(err, 2),
                    ref_lead_deg=round(lead_deg, 2),
                    **{"forearm_pred": fp_rec_} if fp_rec_ is not None else {},
                    lost=bool(fl.get("lost", False)),
                    sliding=bool(fl.get("sliding", False)),
                )
            )
            if (f - m0) % 10 == 0:
                print(
                    f"hand simulation: frame {f}, part at {rows[-1]['theta_deg']}, hand {rows[-1]['offset_mm']} mm from the body's palm",
                    flush=True,
                )
            continue
        if drive_ == "intent":
            turn_ = 0.0
            (Vb, Tw_f, Tf_f) = frames_world(f, dv[f])
            Vb_w = Vb @ Wi[:3, :3].T + Wi[:3, 3]
            P_f = kab(Vp0_w, Vb_w) @ Tw0
            ans = link.step(f, P_f, Tf_f)
            R_f = np.asarray(ans["palm_T_world_realized"], np.float64)
            off = R_f @ np.linalg.inv(P_f)
            tgt_w = Vb_w @ off[:3, :3].T + off[:3, 3]
            tgt_s = tgt_w @ W4[:3, :3].T + W4[:3, 3]
            (deltas[f], Vk_prev, _, err) = ik(f, tgt_s, d1, d2)
            th_real_prev = float(ans.get("theta_deg", np.nan))
            fl = ans.get("flags") or {}
            k_ = int(np.clip(f - f_c, 0, nM - 1))
            rows.append(
                dict(
                    frame=f,
                    theta_deg=round(float(ans.get("theta_deg", np.nan)), 2),
                    lag_deg=round(float(np.degrees(presc_val[k_])) - th_real_prev, 2),
                    offset_deg=round(float(np.degrees(np.linalg.norm(ans.get("offset_rot") or [0, 0, 0]))), 2),
                    offset_mm=round(float(np.linalg.norm(ans.get("offset_trans") or [0, 0, 0]) * 1000), 1),
                    body_to_realised_mm=round(err, 2),
                    intent_turn_deg=round(float(np.degrees(turn_)), 2),
                    lost=bool(fl.get("lost", False)),
                    sliding=bool(fl.get("sliding", False)),
                )
            )
            if (f - m0) % 10 == 0:
                print(
                    f"hand simulation: frame {f}, part at {rows[-1]['theta_deg']}, hand {rows[-1]['offset_mm']} mm from the body's palm",
                    flush=True,
                )
            continue
        if Vk_prev is not None:
            (k_, k1_) = (int(np.clip(f - f_c, 0, nM - 1)), int(np.clip(f - 1 - f_c, 0, nM - 1)))
            Mpart = np.asarray(e.M[k_], np.float64) @ np.linalg.inv(np.asarray(e.M[k1_], np.float64))
            tgt_s = Vk_prev @ Mpart[:3, :3].T + Mpart[:3, 3]
            (deltas[f], _, _, _) = ik(f, tgt_s, d1, d2)
        (Vb, Tw_f, Tf_f) = frames_world(f, deltas[f])
        Vb_w = Vb @ Wi[:3, :3].T + Wi[:3, 3]
        P_f = kab(Vp0_w, Vb_w) @ Tw0
        ans = link.step(f, P_f, Tf_f)
        R_f = np.asarray(ans["palm_T_world_realized"], np.float64)
        off = R_f @ np.linalg.inv(P_f)
        tgt_w = Vb_w @ off[:3, :3].T + off[:3, 3]
        tgt_s = tgt_w @ W4[:3, :3].T + W4[:3, 3]
        (deltas[f], Vk_prev, _, err) = ik(f, tgt_s, deltas[f], d1)
        th_real_prev = float(ans.get("theta_deg", np.nan))
        fl = ans.get("flags") or {}
        rows.append(
            dict(
                frame=f,
                theta_deg=round(float(ans.get("theta_deg", np.nan)), 2),
                offset_deg=round(float(np.degrees(np.linalg.norm(ans.get("offset_rot") or [0, 0, 0]))), 2),
                offset_mm=round(float(np.linalg.norm(ans.get("offset_trans") or [0, 0, 0]) * 1000), 1),
                body_to_realised_mm=round(err, 2),
                lost=bool(fl.get("lost", False)),
                sliding=bool(fl.get("sliding", False)),
            )
        )
        if (f - m0) % 10 == 0:
            print(
                f"hand simulation: frame {f}, part at {rows[-1]['theta_deg']}, hand {rows[-1]['offset_mm']} mm from the body's palm",
                flush=True,
            )
    m_last = m1 - 1
    rel_seg = link.ready.get("release_segment") if isinstance(link.ready, dict) else None
    if rel_seg:
        for f in range(int(rel_seg[0]), min(int(rel_seg[1]), F)):
            d1 = deltas[f - 1]
            d2 = deltas[f - 2] if f - 2 >= 0 else d1
            (Vb, Tw_f, Tf_f) = frames_world(f, d1)
            Vb_w = Vb @ Wi[:3, :3].T + Wi[:3, 3]
            P_f = kab(Vp0_w, Vb_w) @ Tw0
            n_ah = int(getattr(a, "release_ahead_frames", 0) or 0)
            d_ah_ = np.zeros_like(d1) if a.role == "cosimulation" else d1
            P_ah = [
                kab(Vp0_w, frames_world(f + j, d_ah_)[0] @ Wi[:3, :3].T + Wi[:3, 3]) @ Tw0
                for j in range(1, n_ah + 1)
                if f + j < F
            ]
            ans = link.step(f, P_f, Tf_f, palm_ahead=P_ah if n_ah > 0 else None)
            R_f = np.asarray(ans["palm_T_world_realized"], np.float64)
            off = R_f @ np.linalg.inv(P_f)
            tgt_w = Vb_w @ off[:3, :3].T + off[:3, 3]
            tgt_s = tgt_w @ W4[:3, :3].T + W4[:3, 3]
            (deltas[f], Vk_prev, _, err) = ik(f, tgt_s, d1, d2)
            row_ = ans.get("row") or {}
            rows.append(
                dict(
                    frame=f,
                    release=True,
                    theta_deg=round(float(ans.get("theta_deg", np.nan)), 2),
                    offset_deg=round(float(np.degrees(np.linalg.norm(ans.get("offset_rot") or [0, 0, 0]))), 2),
                    offset_mm=round(float(np.linalg.norm(ans.get("offset_trans") or [0, 0, 0]) * 1000), 1),
                    body_to_realised_mm=round(err, 2),
                    passes=row_.get("release_passes"),
                    pushed_mm=row_.get("release_pushed_mm"),
                    unresolved=row_.get("release_unresolved"),
                    lost=False,
                    sliding=False,
                )
            )
            m_last = f
            if row_.get("release_end"):
                break
    tail_a_ = 0.0 if a.role != "cosimulation" else 6.55
    if tail_a_ > 0 and m_last >= 3 and (m_last + 1 < F):
        v0_ = (deltas[m_last] - deltas[m_last - 3]) / 3.0
        z_ = np.zeros_like(deltas[m_last])
        (w0_, w1_, w2_) = (frames_world(m_last, d_)[1][:3, 3] for d_ in (z_, deltas[m_last], deltas[m_last] - v0_))
        (D_, S_, left_, N_) = (float(np.linalg.norm(w1_ - w0_)), float(np.linalg.norm(w1_ - w2_)), F - 1 - m_last, 11)
        while N_ < left_ + 1 and 6.0 * D_ / N_**2 + 4.0 * S_ / N_ > tail_a_ / 900.0:
            N_ += 1
        for k in range(1, N_):
            f = m_last + k
            if f < F:
                t_ = k / N_
                deltas[f] = (2.0 * t_**3 - 3.0 * t_**2 + 1.0) * deltas[m_last] + (t_**3 - 2.0 * t_**2 + t_) * N_ * v0_
    else:
        for k in range(1, 11):
            f = m_last + k
            if f < F:
                deltas[f] = smoothstep(1 - k / 11) * deltas[m_last]
    out = base.copy()
    out[:, list(e.slots)] += deltas
    if rv_cont_:
        from scipy.spatial.transform import Rotation as R_rv

        for j_rv in list(e.slots):
            out[:, j_rv] = R_rv.from_rotvec(out[:, j_rv]).as_rotvec()
    bp[:] = out.reshape(F, 63)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    link.save(out_dir)
    rows_c = [r_ for r_ in rows if not r_.get("release") and (not r_.get("approach"))]
    info = dict(
        contact_segment=[m0, m1],
        seconds=round(time.time() - t0, 1),
        frames=rows,
        approach_segment=[int(app_seg[0]), int(app_seg[1])] if app_seg else None,
        **{"approach_path_plan": plan_rec} if app_seg and a.role == "cosimulation" else {},
        body_to_realised_mm=dict(
            mean=round(float(np.mean([r_["body_to_realised_mm"] for r_ in rows_c])), 2),
            max=round(float(np.max([r_["body_to_realised_mm"] for r_ in rows_c])), 2),
        ),
        lost_frames=int(sum((r_["lost"] for r_ in rows_c))),
        theta_end_deg=rows_c[-1]["theta_deg"] if rows_c else None,
        release_segment=[int(rel_seg[0]), int(m_last)] if rel_seg else None,
        release_skipped=None,
    )
    return info


def _aa_to_rotmat(aa):
    th = aa.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    k = aa / th
    K = torch.zeros(*aa.shape[:-1], 3, 3, device=aa.device, dtype=aa.dtype)
    (K[..., 0, 1], K[..., 0, 2], K[..., 1, 0]) = (-k[..., 2], k[..., 1], k[..., 2])
    (K[..., 1, 2], K[..., 2, 0], K[..., 2, 1]) = (-k[..., 0], -k[..., 1], k[..., 0])
    (s_, c_) = (torch.sin(th)[..., None], torch.cos(th)[..., None])
    I = torch.eye(3, device=aa.device, dtype=aa.dtype).expand(K.shape)
    return I + s_ * K + (1 - c_) * (K @ K)


def _kabsch(A, B):
    (a_, b_) = (A - A.mean(0), B - B.mean(0))
    (U, _, Vt) = np.linalg.svd(b_.T @ a_)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return U @ D @ Vt


def paste_release_hand(e, V, J, follow_npz, side):
    from fulldexart.scene.episode_frame import world_to_solver

    z = np.load(follow_npz, allow_pickle=True)
    if "is_release" not in z.files or not np.asarray(z["is_release"]).any():
        return (V, None)
    sel = np.asarray(z["is_release"], bool)
    frs = np.asarray(z["frames"])[sel].astype(int)
    W4 = np.asarray(world_to_solver(e.E), np.float64)
    D_s = np.asarray(z["mano_vertices_deformed"], np.float64)[sel] @ W4[:3, :3].T + W4[:3, 3]
    rid = np.asarray(e.rid)
    V = np.asarray(V, np.float64).copy()
    wj = PM.WRIST_JOINT[side]
    mcp = 28 if side == "left" else 43
    (n, moved) = (len(frs), [])
    for i, f in enumerate(frs):
        if not 0 <= f < len(V):
            continue
        ax = J[f, mcp] - J[f, wj]
        s_ = (V[f, rid] - J[f, wj]) @ ax / max(float(ax @ ax), 1e-12)
        w_v = np.clip((s_ - 0.0) / 0.35, 0.0, 1.0)
        w_v = (w_v * w_v * (3 - 2 * w_v))[:, None]
        a_ = 1.0 if i < n - 4 else 1.0 - smoothstep((i - (n - 4) + 1) / 5)
        d_ = D_s[i] - V[f, rid]
        V[f, rid] = V[f, rid] + a_ * w_v * d_
        moved.append(float(np.linalg.norm(d_, axis=1).max() * 1000))
    return (
        V.astype(np.float32),
        dict(
            frames=[int(frs[0]), int(frs[-1])],
            n=int(n),
            fade_frames=4,
            moved_max_mm=dict(mean=round(float(np.mean(moved)), 1), max=round(float(np.max(moved)), 1))
            if moved
            else None,
        ),
    )


def paste_approach_hand(e, V, J, follow_npz, side):
    from fulldexart.scene.episode_frame import world_to_solver

    z = np.load(follow_npz, allow_pickle=True)
    if "is_approach" not in z.files or not np.asarray(z["is_approach"]).any():
        return (V, None)
    sel = np.asarray(z["is_approach"], bool)
    frs = np.asarray(z["frames"])[sel].astype(int)
    W4 = np.asarray(world_to_solver(e.E), np.float64)
    D_s = np.asarray(z["mano_vertices_deformed"], np.float64)[sel] @ W4[:3, :3].T + W4[:3, 3]
    rid = np.asarray(e.rid)
    V = np.asarray(V, np.float64).copy()
    wj = PM.WRIST_JOINT[side]
    mcp = 28 if side == "left" else 43
    moved = []
    for i, f in enumerate(frs):
        if not 0 <= f < len(V):
            continue
        ax = J[f, mcp] - J[f, wj]
        s_ = (V[f, rid] - J[f, wj]) @ ax / max(float(ax @ ax), 1e-12)
        w_v = np.clip((s_ - 0.0) / 0.35, 0.0, 1.0)
        w_v = (w_v * w_v * (3 - 2 * w_v))[:, None]
        a_ = smoothstep((i + 1) / 5) if i < 4 else 1.0
        d_ = D_s[i] - V[f, rid]
        V[f, rid] = V[f, rid] + a_ * w_v * d_
        moved.append(float(np.linalg.norm(d_, axis=1).max() * 1000))
    return (
        V.astype(np.float32),
        dict(
            frames=[int(frs[0]), int(frs[-1])],
            n=int(len(frs)),
            fade_in=4,
            moved_max_mm=dict(mean=round(float(np.mean(moved)), 1), max=round(float(np.max(moved)), 1))
            if moved
            else None,
        ),
    )


def pin_release_hand(e, V, J, f_o, side, hold, fade):
    rid = np.asarray(e.rid)
    V = np.asarray(V, np.float64).copy()
    F = len(V)
    wj = PM.WRIST_JOINT[side]
    mcp = 28 if side == "left" else 43
    D = V[f_o, rid].copy()
    moved = []
    for i in range(1, hold + fade + 1):
        f = f_o + i
        if f >= F:
            break
        a_ = 1.0 if i <= hold else 1.0 - smoothstep((i - hold) / (fade + 1))
        ax = J[f, mcp] - J[f, wj]
        s_ = (V[f, rid] - J[f, wj]) @ ax / max(float(ax @ ax), 1e-12)
        w_v = np.clip((s_ - 0.0) / 0.35, 0.0, 1.0)
        w_v = (w_v * w_v * (3 - 2 * w_v))[:, None]
        d_ = D - V[f, rid]
        moved.append(float(np.linalg.norm(d_, axis=1).max() * 1000))
        V[f, rid] = V[f, rid] + a_ * w_v * d_
    return (
        V.astype(np.float32),
        dict(hold=int(hold), fade=int(fade), offset_max_mm=round(max(moved), 1) if moved else None),
    )


def approach_close_capped(e, go, bp, tl, hands, act, side, f_s, f_c, start_hand, target_hand, grid_npz, hblend):
    from fulldexart.scene.episode_frame import world_to_solver
    from scipy.ndimage import map_coordinates

    g = np.load(grid_npz, allow_pickle=False)
    (org, sp_) = (np.asarray(g["grid_origin"], np.float64), float(g["grid_spacing"]))
    vals = np.asarray(g["grid_values"], np.float32)
    top = np.array(vals.shape) - 1
    Wi = np.linalg.inv(np.asarray(world_to_solver(e.E), np.float64))
    rid = np.asarray(e.rid)
    base = 25 if side == "left" else 40
    lbs = e.model.lbs_weights.detach().cpu().numpy()[rid]
    fing = np.nonzero(lbs[:, base : base + 15].sum(1) > 0.5)[0]
    f_s = max(0, min(int(f_s), int(f_c) - 16 - 1))
    frames = list(range(f_s + 1, f_c))
    if not frames:
        return dict(skipped="no reach frames")

    def states(ws=None):
        out = []
        for k, f in enumerate(frames):
            hh = {"left_hand_pose": hands["left_hand_pose"][f], "right_hand_pose": hands["right_hand_pose"][f]}
            if ws is not None:
                hh[act] = hblend(start_hand, target_hand, float(ws[k]))
            out.append(dict(global_orient=go[f], body_pose=bp[f], transl=tl[f], **hh))
        return out

    def sd_min(sts):
        (V_, _) = e.fk(sts)
        out = np.full(len(sts), np.inf)
        for k in range(len(sts)):
            X = np.asarray(V_[k][rid][fing], np.float64) @ Wi[:3, :3].T + Wi[:3, 3]
            u = (X - org) / sp_
            inb = ((u >= 0) & (u <= top)).all(1)
            if inb.any():
                out[k] = float(map_coordinates(vals, u[inb].T, order=1, mode="nearest").min())
        return out

    (_, J_) = e.fk(
        states()
        + [
            dict(
                global_orient=go[f_c],
                body_pose=bp[f_c],
                transl=tl[f_c],
                left_hand_pose=hands["left_hand_pose"][f_c],
                right_hand_pose=hands["right_hand_pose"][f_c],
            )
        ]
    )
    w_t = np.array([smoothstep(float(np.clip((f - (f_c - 16 - 1)) / 17.0, 0.0, 1.0))) for f in frames])
    m_before = sd_min(states())
    fr_ = np.linspace(0.0, 1.0, 8)
    M = np.stack([sd_min(states(w_t * q_)) for q_ in fr_], 1)
    ok = M[:, -1] >= -0.0015
    w = np.empty(len(frames))
    for k in range(len(frames)):
        good_ = np.nonzero(M[k] >= -0.0015)[0]
        w[k] = w_t[k] * fr_[good_[-1] if len(good_) else int(np.argmax(np.where(np.isfinite(M[k]), M[k], 1e9)))]
    w = np.minimum.accumulate(w[::-1])[::-1]
    for k in range(len(w)):
        w[k] = min(w[k], (w[k - 1] if k else 0.0) + 0.1)
    for k, f in enumerate(frames):
        hands[act][f] = hblend(start_hand, target_hand, float(w[k]))
    m_after = sd_min(states())
    fin_ = np.isfinite(m_before) | np.isfinite(m_after)
    return dict(
        frames=[int(frames[0]), int(frames[-1])],
        key="time",
        closing_from=int(frames[int(np.argmax(w_t > 0))]) if (w_t > 0).any() else None,
        capped_frames=int((~ok).sum()),
        w_last=round(float(w[-1]), 3),
        w_t_last=round(float(w_t[-1]), 3),
        switch_rad=round(float(np.abs(hblend(start_hand, target_hand, float(w[-1])) - target_hand).max()), 3),
        min_sd_mm=dict(
            before=round(float(m_before[fin_].min()) * 1000, 2) if fin_.any() else None,
            after=round(float(m_after[fin_].min()) * 1000, 2) if fin_.any() else None,
        ),
        frames_in_before=int((m_before < 0).sum()),
        frames_in_after=int((m_after < 0).sum()),
    )


def deformable_hand(
    e, V, J, hand_path, f_c, f_o, side, palm_edges=False, edge_project=15, edge_mode="offset", ramp_in=0, end_full=0
):
    from fulldexart.scene.episode_frame import world_to_solver

    p = np.load(hand_path, allow_pickle=True)
    if "deformed" not in p.files:
        return (V, dict(skipped="no deformed hand in the path"))
    W4 = world_to_solver(e.E)
    Wi4 = np.linalg.inv(W4)
    D_s = np.asarray(p["deformed"], np.float64) @ W4[:3, :3].T + W4[:3, 3]
    Mp = np.einsum("ij,tjk,kl->til", W4, np.asarray(p["part_motion"], np.float64), Wi4)
    Q = np.einsum("tvj,tjk->tvk", D_s - Mp[:, None, :3, 3], Mp[:, :3, :3])
    Me = np.asarray(e.M, np.float64)
    n = min(len(Me), f_o - f_c + 1)
    tau = path_index(e, len(Q), p)[:n] if len(Me) == int(e.n_art) else np.linspace(0.0, len(Q) - 1.0, n)
    i0_ = np.floor(tau).astype(int)
    i1_ = np.minimum(i0_ + 1, len(Q) - 1)
    al_ = (tau - i0_)[:, None, None]
    Qr = (1.0 - al_) * Q[i0_] + al_ * Q[i1_]
    D = np.einsum("tvj,tkj->tvk", Qr, Me[:n, :3, :3]) + Me[:n, None, :3, 3]
    rid = np.asarray(e.rid)
    V0 = np.asarray(V, np.float64)
    V = V0.copy()
    wj = PM.WRIST_JOINT[side]
    mcp = 28 if side == "left" else 43
    ax = J[f_c, mcp] - J[f_c, wj]
    s = (V0[f_c, rid] - J[f_c, wj]) @ ax / max(float(ax @ ax), 1e-12)
    w_v = np.clip((s - 0.0) / 0.35, 0.0, 1.0)
    w_v = (w_v * w_v * (3 - 2 * w_v))[:, None]
    palm = np.nonzero(w_v[:, 0] >= 0.99)[0]
    try:
        palm_r = np.nonzero(e.model.lbs_weights.detach().cpu().numpy()[rid][:, wj] > 0.9)[0]
        if len(palm_r) < 20:
            palm_r = palm
    except AttributeError:
        palm_r = palm
    band = (w_v[:, 0] > 0.05) & (w_v[:, 0] < 0.6)
    off = np.array([np.median(np.linalg.norm(D[t][palm] - V0[f_c + t, rid][palm], axis=1)) * 1000 for t in range(n)])
    b = np.clip((25.0 - off) / 15.0, 0.0, 1.0)
    if n > 2:
        from scipy.ndimage import gaussian_filter1d, minimum_filter1d

        b = gaussian_filter1d(minimum_filter1d(b, 7, mode="nearest"), 2.0, mode="nearest")
    (seam, moved) = ([], [])
    fing_m = None
    if ramp_in > 0:
        try:
            fing_m = e.model.lbs_weights.detach().cpu().numpy()[rid][:, 25:].sum(1) > 0.5
        except AttributeError:
            fing_m = None
    for t in range(n):
        f = f_c + t
        Rr = _kabsch(D[t][palm_r], V0[f, rid][palm_r])
        D_al = (D[t] - D[t][palm_r].mean(0)) @ Rr.T + V0[f, rid][palm_r].mean(0)
        Dm = b[t] * D[t] + (1.0 - b[t]) * D_al
        d_ = Dm - V0[f, rid]
        seam.append(float(np.linalg.norm(d_[band], axis=1).mean() * 1000))
        moved.append(float(np.linalg.norm(d_, axis=1).max() * 1000))
        if fing_m is not None and t < ramp_in:
            V[f, rid] = V0[f, rid] + w_v * d_ * np.where(fing_m, smoothstep((t + 1) / (ramp_in + 1)), 1.0)[:, None]
        else:
            V[f, rid] = V0[f, rid] + w_v * d_
        D[t] = Dm
    f_l = f_c + n - 1
    ends = ((f_c, -1, D[0] - V0[f_c, rid]), (f_l, 1, D[n - 1] - V0[f_l, rid]))
    w_edge = w_v
    if palm_edges:
        try:
            Wl = e.model.lbs_weights.detach().cpu().numpy()[rid]
            fing = Wl[:, 25:].sum(1) > 0.5
            w_edge = w_v * (~fing)[:, None]
        except AttributeError:
            pass
    for f_ref, sgn, o_end in ends:
        if edge_mode == "rigid":
            P0_ = V0[f_ref, rid][palm_r]
            P1_ = (V0[f_ref, rid] + o_end)[palm_r]
            R_e = _kabsch(P0_, P1_)
            (c0_, c1_) = (P0_.mean(0), P1_.mean(0))
            from scipy.spatial.transform import Rotation as R__, Slerp as S__

            sl_ = S__([0.0, 1.0], R__.from_matrix(np.stack([np.eye(3), R_e])))
            for j in range(1, 5):
                f = f_ref + sgn * j
                if not 0 <= f < len(V) or f_c <= f <= f_l:
                    continue
                a_ = 1.0 - smoothstep(j / 5)
                Rr = _kabsch(V0[f_ref, rid][palm_r], V0[f, rid][palm_r])
                Ra = sl_([a_]).as_matrix()[0]
                Rf = Rr @ Ra @ Rr.T
                cf = V0[f, rid][palm_r].mean(0)
                tgt = (V0[f, rid] - cf) @ Rf.T + cf + a_ * ((c1_ - c0_) @ Rr.T)
                V[f, rid] = V0[f, rid] + w_v * (tgt - V0[f, rid])
            continue
        full_ = sgn > 0 and end_full > 0
        L_ = max(4, int(end_full)) if full_ else 4
        for j in range(1, L_ + 1):
            f = f_ref + sgn * j
            if not 0 <= f < len(V) or f_c <= f <= f_l:
                continue
            a_ = 1.0 - smoothstep(j / (L_ + 1))
            Rr = _kabsch(V0[f_ref, rid][palm_r], V0[f, rid][palm_r])
            V[f, rid] = V0[f, rid] + a_ * (w_v if full_ else w_edge) * (o_end @ Rr.T)
    info = dict(
        frames=n,
        edge_frames=4,
        ring=[0.0, 0.35],
        vertices_blended=int((w_v[:, 0] < 0.99).sum()),
        edge_projection=None,
        vertices_full=int(len(palm)),
        seam_mm=dict(mean=round(float(np.mean(seam)), 1), max=round(float(np.max(seam)), 1)),
        palm_offset_mm=dict(mean=round(float(off.mean()), 1), max=round(float(off.max()), 1)),
        placed_at_path=dict(
            mean=round(float(b.mean()), 2), min=round(float(b.min()), 2), frames_full=int((b > 0.99).sum())
        ),
        resettle=None,
        moved_max_mm=dict(mean=round(float(np.mean(moved)), 1), max=round(float(np.max(moved)), 1)),
        note="the deformed hand of the hand path, blended into the body's hand at the wrist",
    )
    return (V.astype(np.float32), info)


def _parser():
    """The options of a pass (names as in run's keyword arguments)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--stance-dir", type=Path, required=True, help="stance plan run of the grasp candidate (its standing bodies)"
    )
    p.add_argument("--out-run", required=True, help="name of the run; its folder is written inside the stance plan run")
    p.add_argument(
        "--ik-release-support",
        type=float,
        default=0.0,
        help="arm IK: weight of the hand's height above the surface the object stands on after the release (0: off)",
    )
    p.add_argument("--ik-release-support-margin", type=float, default=0.02, help="that height (m)")
    p.add_argument(
        "--ik-release-support-margin-h", type=float, default=0.015, help="width added around the surface's outline (m)"
    )
    p.add_argument(
        "--ik-release-room",
        type=float,
        default=0.0,
        help="arm IK: weight of the hand's clearance from the room after the release (0: off)",
    )
    p.add_argument("--ik-release-room-margin", type=float, default=0.02, help="that clearance (m)")
    p.add_argument(
        "--reuse-output",
        default="",
        help="run whose drawn motion and key body poses are used again instead of drawing new ones",
    )
    p.add_argument(
        "--program-twist",
        type=float,
        default=0.0,
        help="weight of the spine twist beyond 20 degrees in the key body poses (0: off)",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--device", default="cuda:0", help="torch device")
    p.add_argument(
        "--hold-upright",
        default="",
        help="table of a held tool in use: standing trunk, the look on where the tool acts",
    )
    p.add_argument("--receive-spec", default="", help="second hand with a target of its own (json)")
    p.add_argument("--bimanual-spec", default="", help="two-handed opening: the grasp of the second hand (json)")
    p.add_argument(
        "--ik-scene-head",
        type=float,
        default=0.0,
        help="arm IK: weight of the clearance between the head and the scene (0: off)",
    )
    p.add_argument(
        "--release-ahead-frames",
        type=int,
        default=0,
        help="palms of the release given to the hand simulation ahead of time (frames)",
    )
    p.add_argument(
        "--manip-timing",
        choices=["authored", "human"],
        default="authored",
        help="duration of the manipulation: 'human' (from the hand's travel and the part's resistance) or 'authored' (the articulation's frames)",
    )
    p.add_argument(
        "--articulation-override", default="", help="part motion to follow instead of the episode's (articulation json)"
    )
    p.add_argument(
        "--part-free-tail",
        choices=["off", "on"],
        default="off",
        help="after the release the part follows the hand simulation ('on') or holds its last pose ('off')",
    )
    p.add_argument("--program-carry-from", default="", help="run whose key body poses join the seeds")
    p.add_argument(
        "--ik-trunk-own",
        choices=["on", "off"],
        default="off",
        help="arm IK: the trunk and neck corrections answer only to the head's clearance",
    )
    p.add_argument(
        "--ik-idle-part",
        type=float,
        default=0.0,
        help="arm IK: weight of the clearance between the idle arm and the moving part (0: off)",
    )
    p.add_argument("--ik-idle-part-margin", type=float, default=0.01, help="that clearance (m)")
    p.add_argument(
        "--select-hold-trunk",
        choices=["on", "off"],
        default="off",
        help="sample choice for two-handed use: prefer a trunk that keeps its pose over the strokes",
    )
    p.add_argument(
        "--select-hold-trunk-free", type=float, default=10.0, help="trunk drift that costs nothing (degrees)"
    )
    p.add_argument(
        "--select-hold-trunk-bin", type=float, default=5.0, help="trunk drift per step of the preference (degrees)"
    )
    p.add_argument("--samples", type=int, default=1, help="motions drawn; the best one is kept")
    p.add_argument(
        "--reach-rot-bound",
        choices=["wrist", "hand"],
        default="wrist",
        help="the hand's turn during the reach is limited at the wrist joint ('wrist') or for the hand itself ('hand')",
    )
    p.add_argument(
        "--reach-rot-clear",
        type=float,
        default=0.0,
        help="clearance of the turning hand from the scene during the reach (m; 0: off)",
    )
    p.add_argument(
        "--reach-rot-clear-shape",
        choices=["line", "box"],
        default="line",
        help="shape of the hand for that clearance: its axis ('line') or a box around it ('box')",
    )
    p.add_argument(
        "--reach-rot-clear-box", type=float, nargs=2, default=[0.09, 0.03], help="width and thickness of that box (m)"
    )
    p.add_argument(
        "--layout-fixed",
        default="",
        help="'free': the motion starts standing at the stance, without a walk-in (with start_mode 'nostart')",
    )
    p.add_argument(
        "--start-mode",
        choices=["walk", "nostart"],
        default="walk",
        help="start of the motion: 'walk' (walks in) or 'nostart' (stands at the stance)",
    )
    p.add_argument(
        "--manip-pelvis",
        choices=["feet", "budget"],
        default="feet",
        help="pelvis during the manipulation: 'feet' (free over the planted feet) or 'budget' (a bounded travel)",
    )
    p.add_argument("--hand-path", type=Path, required=True, help="hand path of the grasp candidate (grasp_path.npz)")
    p.add_argument(
        "--grasp-keyframe",
        choices=["off", "program", "program2"],
        default="off",
        help="key body poses: 'program2' (feet may step between them), 'program' (one stance), 'off' (the plan pass)",
    )
    p.add_argument("--grasp-keyframe-from", default="", help="run whose samples seed the key body poses")
    p.add_argument(
        "--role",
        choices=["plan", "body", "cosimulation"],
        required=True,
        help="pass: 'plan' (samples that seed the key body poses), 'body', or 'cosimulation' (with the deformable hand simulation)",
    )
    p.add_argument("--whole-carry", action="store_true", help="the whole object moves with the hand")
    p.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="same result in every run on a GPU (slightly slower)",
    )
    return p


def _generate(a, simulation=None, bundle=None):
    """One pass; returns the folder of its results."""
    from fulldexart.priors.models.api import PosePrior
    from fulldexart.priors.models.generation import HandPromptedGenerator

    dev = a.device
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    prior = PosePrior.load(device="cpu", canonicalize_inputs=True)
    gen = None if a.reuse_output else HandPromptedGenerator.load_prefill(device=dev)
    (Fa, n_ap) = (a.reach_frames, 6 if a.role == "plan" else 10)
    t0 = time.time()
    e = PM.Episode(
        a.stance_dir,
        dev,
        prior,
        articulation=a.articulation_override,
        whole_carry=a.whole_carry,
        deterministic=a.deterministic,
    )
    e.leg_fill = None if a.role == "plan" else (0.5, float(e.floor))
    if getattr(a, "layout_fixed", ""):
        layout_fixed_setup(e, a)
    elif getattr(a, "start_mode", "walk") != "walk":
        raise ValueError("start_mode='nostart' is given with layout_fixed='free'")
    if getattr(a, "manip_timing", "authored") in ("path", "human") and a.hand_path:
        hp_mt = a.hand_path
        e.manip_law = a.manip_timing
        e.manip_intercept_s = 0.906
        e.manip_loaded_mps = 0.182
        e.manip_loaded_nm = 3.0
        e.part_mass_mode = "asset"
        e.manip_peak_frac = 0.35
        e.manip_load_model = "raw"
        e.manip_load_cap = "linear" if a.role == "plan" else "angular"
        e.manip_loaded_dps = 28.5
        e.manip_profile = "authored" if a.role == "plan" else "early"
        e.manip_dwell = 0
        e.hand_lead = 0
        mt_ = retime_manipulation(
            e,
            hp_mt,
            0.4 if a.role == "plan" else 0.64,
            90.0 if a.role == "plan" else 178.0,
            0.5 if a.role == "plan" else 0.6,
        )
        if mt_ is not None:
            print(f"{e.key}: manipulation {mt_['authored_frames']} -> {mt_['frames']} frames", flush=True)
    (tm_, tlast_) = ({}, [t0])

    def mark_(label):
        now_ = time.time()
        tm_[label] = round(now_ - tlast_[0], 1)
        tlast_[0] = now_

    plan_info = None
    (e.relaxed_shoulder_deg, relaxed_info) = (86.0, None)
    (e.relaxed_shoulder_deg, relaxed_info) = clear_relaxed_shoulder(e)
    if a.hand_path:
        import fulldexart.body_motion.episode_stance as SPE

        e.stance_margin_m = 0.04
        plan_info = SPE.apply(e, a.hand_path, None, None, no_step=True)
        e.hand_path_file = str(a.hand_path)
        pz_hp = np.load(a.hand_path, allow_pickle=True)
        if "ik_hand" in pz_hp.files:
            import fulldexart.body_motion.stance_atlas as SFG_

            Hk_ = np.asarray(pz_hp["ik_hand"], np.float64)
            n_ = e.n_art
            if len(Hk_) != n_:
                tt_ = path_index(e, len(Hk_), pz_hp)
                i0_ = np.floor(tt_).astype(int)
                i1_ = np.minimum(i0_ + 1, len(Hk_) - 1)
                w_ = (tt_ - i0_)[:, None, None]
                Hk_ = (1 - w_) * Hk_[i0_] + w_ * Hk_[i1_]
            e.ik_targets = np.asarray(SFG_._to_solver(e._case, Hk_.reshape(-1, 3)), np.float32).reshape(n_, -1, 3)
            plan_info["ik_targets"] = "the hand path ik_hand (a hand-physics step)"
        e.release_spread = [int(x) for x in ["3"]]
        plan_info["release_spread_frames"] = e.release_spread
    if a.grasp_keyframe != "off":
        import fulldexart.body_motion.episode_stance as SPE

        if plan_info is None:
            plan_info = {}
    if a.grasp_keyframe in ("program", "program2"):
        import pickle as _pk

        (_prog_in, _prog_out) = ([], [])
        _pc_src = e.base / e.run / a.reuse_output / "program_cache.pkl" if a.reuse_output else None
        if float(getattr(a, "program_twist", 0.0) or 0.0) > 0 and _pc_src is not None and _pc_src.exists():
            try:
                _w_src = (
                    (
                        json.loads((_pc_src.parent / "prior_motion_report.json").read_text(encoding="utf-8")).get("stance_plan") or {}
                    ).get("grasp_keyframe")
                    or {}
                ).get("weights") or {}
            except Exception:
                _w_src = {}
            _same_twist = (
                abs(float(_w_src.get("w_twist", 0.0) or 0.0) - float(a.program_twist)) < 1e-09
                and abs(float(_w_src.get("twist_free_deg", -1.0)) - 20.0) < 1e-09
            )
            if not _same_twist:
                raise ValueError(
                    f"reuse_output: the key body poses of {_pc_src.parent.name} were solved with another twist weight"
                )
        if _pc_src is not None and _pc_src.exists():
            with open(_pc_src, "rb") as _f:
                _prog_in = list(_pk.load(_f))

        def _solve_prog(*args_, **kw_):
            fc_ = kw_.get("face")
            if isinstance(fc_, dict) and fc_.get("per_pose"):
                gr_ = args_[2] if len(args_) > 2 else kw_.get("grasp")
                st_ = args_[3] if len(args_) > 3 else kw_.get("stand")
                st_l = [] if st_ is None else [st_] if isinstance(st_, dict) else list(st_)
                n_mm = len(e.M)
                ids_ = [int(g_.get("idx") or 0) for g_ in gr_] + [
                    n_mm - 1 if s_.get("name") == "stand_open" else 0 for s_ in st_l
                ]
                pc_ = part_centres(e, ids_)
                if pc_ is None:
                    kw_ = {k_: v_ for (k_, v_) in kw_.items() if k_ not in ("face", "w_face", "face_free_deg")}
                else:
                    for g_, c_ in zip(list(gr_) + st_l, pc_):
                        g_["face_point"] = np.asarray(c_, np.float64)
            if _prog_in:
                r_ = _prog_in.pop(0)
                return r_
            import fulldexart.body_motion.key_poses_gpu as GKF

            r_ = GKF.solve_program(*args_, **kw_)
            _prog_out.append(r_)
            return r_

        import fulldexart.scene.scene_occupancy as SO
        import fulldexart.body_motion.episode_stance as SPE

        if plan_info is None:
            plan_info = {}
        (K0, K1) = e.K
        (P_g, R_g) = e.wrist_targets()
        stand_bp = relaxed_arms(e.seed["body_pose"], shoulder_deg=e.relaxed_shoulder_deg).reshape(63).astype(np.float32)
        (ic, io) = ([dict(K0)], [dict(K1, left_hand_pose=K0["left_hand_pose"], right_hand_pose=K0["right_hand_pose"])])
        if a.grasp_keyframe_from:
            md_ = e.base / e.run / a.grasp_keyframe_from
            sg_ = json.loads((md_ / "prior_motion_report.json").read_text(encoding="utf-8"))["segments"]["manipulation"]
            S_ = np.load(md_ / "samples.npz", allow_pickle=True)
            for s_ in range(min(8, len(S_["global_orient"]))):
                for lst, f_g in ((ic, int(sg_[0])), (io, int(sg_[1]))):
                    lst.append(
                        dict(
                            global_orient=S_["global_orient"][s_][f_g],
                            transl=S_["transl"][s_][f_g],
                            body_pose=S_["body_pose"][s_][f_g],
                            left_hand_pose=K0["left_hand_pose"],
                            right_hand_pose=K0["right_hand_pose"],
                        )
                    )
        if a.role != "plan" and len(ic) > 1:
            n_s0_ = len(ic)
            (tw_c_, tw_o_) = ([], [])
            for lst_, tw_ in ((ic, tw_c_), (io, tw_o_)):
                (V0_, J0_) = e.fk([dict(lst_[0], body_pose=np.asarray(lst_[0]["body_pose"], np.float32).reshape(63))])
                up_ = dict(lst_[0], smplx_vertices=V0_[0], smplx_joints=J0_[0])
                for k_ in range(1, n_s0_):
                    (Vk_, Jk_) = e.fk(
                        [dict(lst_[k_], body_pose=np.asarray(lst_[k_]["body_pose"], np.float32).reshape(63))]
                    )
                    pl_ = e.placed_like(up_, dict(lst_[k_], smplx_vertices=Vk_[0], smplx_joints=Jk_[0]))
                    tw_.append(
                        {k2_: v2_ for (k2_, v2_) in pl_.items() if k2_ not in ("smplx_vertices", "smplx_joints")}
                    )
            (ic, io) = (ic + tw_c_, io + tw_o_)
            plan_info["program_upright_seeds"] = dict(twins=len(tw_c_), starts=list(range(n_s0_, n_s0_ + len(tw_c_))))
        if a.role != "plan":
            import fulldexart.body_motion.recorded_openings as _DSD

            n_d0_ = len(ic)
            tg_c_ = e.to_y(np.asarray(P_g[0], np.float64) + np.array([0.0, 0.0, float(e.d_closed)]))
            tg_o_ = e.to_y(np.asarray(P_g[-1], np.float64) + np.array([0.0, 0.0, float(e.d_open)]))
            rows_ = _DSD.pick(e, ic[0], tg_c_, census=float(PD.opening_posture_model()["h50"]))
            ds_c_ = _DSD.placed(e, ic[0], tg_c_, rows_)
            ds_o_ = _DSD.placed(e, io[0], tg_o_, rows_)
            (ic, io) = (ic + ds_c_, io + ds_o_)
            plan_info["program_data_seeds"] = dict(
                n=len(ds_c_), starts=list(range(n_d0_, n_d0_ + len(ds_c_))), src=[r_["src"] for r_ in rows_]
            )
        if getattr(a, "program_carry_from", ""):
            pc_cf_ = e.base / e.run / a.program_carry_from / "program_cache.pkl"
            if pc_cf_.exists():
                with open(pc_cf_, "rb") as _f:
                    sol_cf_ = list(_pk.load(_f))[-1][0]
                cut_cf_ = lambda p_: {k_: v_ for (k_, v_) in p_.items() if k_ not in ("smplx_vertices", "smplx_joints")}
                hands_cf_ = dict(left_hand_pose=ic[0]["left_hand_pose"], right_hand_pose=ic[0]["right_hand_pose"])
                n_cf_ = len(ic)
                (ic, io) = (
                    ic + [dict(cut_cf_(sol_cf_["closed"]), **hands_cf_)],
                    io + [dict(cut_cf_(sol_cf_["open"]), **hands_cf_)],
                )
                plan_info["program_carry"] = dict(run=str(a.program_carry_from), start=n_cf_)
        if a.role != "plan":
            ref_mode_ = "part"
            n_m_s = len(e.M)
            cc_ = part_centres(e, [0, n_m_s - 1])
            (W0_, W1_) = (cc_[0], cc_[1]) if cc_ is not None else (None, None)
            rot_log_ = []
            lim_ = 30.0
            for lst_, W_, tag_ in ((ic, W0_, "closed"), (io, W1_, "open")):
                if W_ is None:
                    continue
                for k_ in range(len(lst_)):
                    (Vk_, Jk_) = e.fk(
                        [dict(lst_[k_], body_pose=np.asarray(lst_[k_]["body_pose"], np.float32).reshape(63))]
                    )
                    d_ = np.asarray(W_, np.float64) - np.asarray(Jk_[0][0], np.float64)
                    phi_ = float(np.arctan2(d_[0], d_[2]) - hip_heading(Jk_[0]))
                    phi_ = (phi_ + np.pi) % (2 * np.pi) - np.pi
                    if abs(np.degrees(phi_)) > 35.0:
                        turn_ = float(np.sign(phi_)) * (abs(phi_) - np.radians(lim_))
                        (c_k, _h) = e.feet_frame(dict(lst_[k_], smplx_vertices=Vk_[0], smplx_joints=Jk_[0]))
                        lst_[k_] = yaw_state_about(e, lst_[k_], turn_, c_k)
                        rot_log_.append((tag_, k_, round(float(np.degrees(turn_)), 1)))
            plan_info["program_face_seeds"] = dict(
                ref=ref_mode_,
                turned=rot_log_,
                points=[np.round(w_, 3).tolist() if w_ is not None else None for w_ in (W0_, W1_)],
            )
        if a.role != "plan":
            fs_ = [12, 15, 17, 19] if e.side == "right" else [13, 16, 18, 20]
            for lst_ in (ic, io):
                for s_ in lst_:
                    bp_ = np.asarray(s_["body_pose"], np.float64).reshape(21, 3).copy()
                    bp_[fs_] = relaxed_arms(bp_, shoulder_deg=e.relaxed_shoulder_deg).reshape(21, 3)[fs_]
                    s_["body_pose"] = bp_.reshape(np.asarray(s_["body_pose"]).shape).astype(
                        np.asarray(s_["body_pose"]).dtype
                    )
        ist = []
        for s_ in ic:
            (V_, J_) = e.fk([dict(s_, body_pose=np.asarray(s_["body_pose"], np.float32).reshape(63))])
            ist.append(e.placed_like(e.seed, dict(s_, smplx_vertices=V_[0], smplx_joints=J_[0])))
            ist[-1]["body_pose"] = stand_bp.copy()
        allp = np.concatenate([np.asarray(s_["smplx_vertices"]).reshape(-1, 3) for s_ in ist])
        (lo_, hi_) = (allp.min(0) - 1.2, allp.max(0) + 1.2)
        sol_c = SO.episode_solids(e.E, lo_, hi_, leg_fill=e.leg_fill)
        parts_o = SO.episode_solids(e.E, lo_, hi_, part_T=e.M[-1], parts_only=True, leg_fill=e.leg_fill)
        sol_o = [c for c in sol_c if not c.name.startswith("object:")] + parts_o
        mov_o = [c for c in parts_o if c.name.endswith("@moved")]
        mid_var_ = None
        if a.role != "plan":
            n_st_ = len(ic)
            (ic, io, ist) = (ic + [dict(x_) for x_ in ic], io + [dict(x_) for x_ in io], ist + [dict(x_) for x_ in ist])
            mid_var_ = ["nearest"] * n_st_ + ["lerp"] * n_st_
            plan_info["program_mid_init"] = dict(mode="both", starts_per_seeding=n_st_)
        if a.reuse_output:
            rr_ = json.loads((e.base / e.run / a.reuse_output / "prior_motion_report.json").read_text(encoding="utf-8"))
            ch_ = ((rr_.get("stance_plan") or {}).get("grasp_keyframe") or {}).get("chosen")
            ch_ = ch_[0] if isinstance(ch_, list) and ch_ else ch_
            if isinstance(ch_, dict) and "start" in ch_ and (int(ch_["start"]) < len(ic)):
                s_keep_ = int(ch_["start"])
                (ic, io, ist) = ([ic[s_keep_]], [io[s_keep_]], [ist[s_keep_]])
                mid_var_ = [mid_var_[s_keep_]] if mid_var_ is not None else None
                plan_info["program_reused_start"] = dict(start=s_keep_, from_run=a.reuse_output)
        grasp_ = [
            dict(name="closed", wrist_p=P_g[0], wrist_R=R_g[0], d=e.d_closed, solids=sol_c, inits=ic),
            dict(name="open", wrist_p=P_g[-1], wrist_R=R_g[-1], d=e.d_open, solids=sol_o, inits=io),
        ]
        v29_kw = {}
        if a.role != "plan":
            v29_kw["w_stack"] = 1.0
        if a.role != "plan":
            v29_kw["w_drop"] = 5.0
        if a.role != "plan":
            v29_kw["select_prior"] = 0.5
        if a.role != "plan":
            v29_kw["w_wpeople"] = 1.0
        if a.role != "plan":
            v29_kw["arm_branch_deg"] = 45.0
        if float(getattr(a, "program_twist", 0.0) or 0.0) > 0:
            v29_kw["w_twist"] = float(a.program_twist)
            v29_kw["twist_free_deg"] = 20.0
        if a.role != "plan":
            v29_kw["select_data"] = dict(name="census")
            v29_kw["select_data"]["lean_tight"] = True
            v29_kw["select_data"]["anat"] = dict(gate=True, knee_back_deg=20.6, elbow_over_deg=0.0)
            arm_gauge_apply(e, np.zeros((2, 63), np.float32), 0)
            g_tw_ = e._gauge_arm[e.side]
            v29_kw["select_data"]["anat"].update(
                t_arm=dict(
                    a=g_tw_["a"],
                    ei=g_tw_["ei"],
                    wi=g_tw_["wi"],
                    lo=g_tw_["wrist"][0] + g_tw_["elbow"][0],
                    hi=g_tw_["wrist"][1] + g_tw_["elbow"][1],
                ),
                twist_over_deg=10.0,
                balance_cm=5.0,
            )
            v29_kw["select_data"]["veto"] = 27.4
            import fulldexart.body_motion.stance_clearance as BG_

            v29_kw["select_data"]["gate"] = BG_.make_gate(e)
        if a.role != "plan":
            v29_kw["cont_height"] = 0.25
        v29_kw.update(
            lean_free_deg=10.0,
            w_self=0.0 if a.role == "plan" else 50.0,
            w_hang=0.0 if a.role == "plan" else 20.0,
            w_lean=0.0 if a.role == "plan" else 0.05,
            w_reach=0.0 if a.role == "plan" else 1.0,
            reach_max=0.6,
        )
        if a.role != "plan":
            v29_kw.update(select="objective")
        if a.role != "plan":
            v29_kw.update(fallback="objective")
        if a.role != "plan":
            v29_kw.update(w_effort=50.0)
        if a.role != "plan":
            v29_kw.update(w_cont=20.0)
            v29_kw.update(cont_pelvis=4.0)
        if a.role != "plan":
            v29_kw.update(w_ext=3.0, ext_max=0.85)
        if a.role != "plan":
            v29_kw["w_prior"] = 1.0
        if a.role != "plan":
            v29_kw["w_wrist_rot"] = 200.0
        if a.role != "plan":
            v29_kw.update(w_step=2.0, step_free_cm=2.0)
        if a.role != "plan":
            v29_kw["keep_best"] = True
        if a.role != "plan":
            v29_kw["feet_relative_balance"] = True
        if a.role != "plan":
            gw_ = None
            (P_c, _R_c) = e.wrist_targets()
            gw_ = e.to_y(np.asarray(P_c[0], np.float64) + np.array([0.0, 0.0, e.d_closed]))
            c_info = object_centre_band(e, K0, grasp_wrist=gw_)
            if c_info is not None:
                v29_kw.update(face=-np.asarray(c_info["front"], np.float64), w_face=1.0, face_free_deg=35.0)
                v29_kw.update(face=dict(per_pose=True))
                plan_info["program_face_ref"] = dict(mode="part")
            if c_info is not None:
                plan_info["centre_band"] = {
                    k_: np.round(np.asarray(v_), 3).tolist() if hasattr(v_, "__len__") else v_
                    for (k_, v_) in c_info.items()
                }
        n_m = len(e.M)
        k_lead = int(round((0.0 if a.role == "plan" else 0.2) * (n_m - 1)))
        lead_at = lambda i0: (
            [
                c
                for c in SO.episode_solids(
                    e.E,
                    lo_,
                    hi_,
                    part_Ts=[e.M[j] for j in range(i0, min(i0 + k_lead, n_m - 1) + 1)],
                    parts_only=True,
                    leg_fill=e.leg_fill,
                )
                if c.name.endswith("@moved")
            ]
            if k_lead > 0 and i0 < n_m - 1
            else []
        )
        if k_lead > 0:
            lead0 = lead_at(0)
            grasp_[0]["solids"] = sol_c + lead0
        sweep_all = sweep_o = None
        ps_ = "off" if a.role == "plan" else "split"
        if ps_ in ("on", "split"):
            mids_u_ = sorted((float(x) for x in ["0.4", "0.7"])) if a.role != "plan" else []
            two_ = ps_ == "split" and a.role != "plan"
            (i_lo, i_hi) = (0, n_m - 1)
            if two_:
                u0_ = max([u for u in mids_u_ if u < 0.5], default=1 / 3)
                u1_ = min([u for u in mids_u_ if u >= 0.5], default=2 / 3)
                (i_lo, i_hi) = (int(round(u0_ * (n_m - 1))), int(round(u1_ * (n_m - 1))))
            states_ = lambda j0, j1: [e.M[j] for j in range(j0, j1 + 1, 2)] + [e.M[j1]]
            sweep_all = [
                c
                for c in SO.episode_solids(
                    e.E, lo_, hi_, part_Ts=states_(0, i_hi), parts_only=True, leg_fill=e.leg_fill
                )
                if c.name.endswith("@moved")
            ]
            grasp_[0]["sweep"] = sweep_all
            if two_:
                sweep_o = [
                    c
                    for c in SO.episode_solids(
                        e.E, lo_, hi_, part_Ts=states_(i_lo, n_m - 1), parts_only=True, leg_fill=e.leg_fill
                    )
                    if c.name.endswith("@moved")
                ]
                grasp_[1]["sweep"] = sweep_o
            plan_info["program_sweep"] = dict(
                mode=ps_, solids=len(sweep_all), closed_states=[0, i_hi], open_states=[i_lo, n_m - 1] if two_ else None
            )

        def _lerp_init(s0_, s1_, u_):
            from scipy.spatial.transform import Rotation as R_l, Slerp as S_l

            out_ = dict(s1_ if u_ >= 0.5 else s0_)
            for k_l in ("global_orient", "body_pose"):
                p0_ = np.asarray(s0_[k_l], np.float64).reshape(-1, 3)
                p1_ = np.asarray(s1_[k_l], np.float64).reshape(-1, 3)
                v_ = np.stack(
                    [
                        S_l([0.0, 1.0], R_l.from_rotvec(np.stack([p0_[j_], p1_[j_]])))([float(u_)]).as_rotvec()[0]
                        for j_ in range(len(p0_))
                    ]
                )
                out_[k_l] = v_.reshape(np.asarray(s0_[k_l]).shape).astype(np.asarray(s0_[k_l]).dtype)
            if "transl" in s0_ and "transl" in s1_:
                out_["transl"] = (
                    (1.0 - u_) * np.asarray(s0_["transl"], np.float64) + u_ * np.asarray(s1_["transl"], np.float64)
                ).astype(np.asarray(s0_["transl"]).dtype)
            return out_

        mids = []
        for k_, u_ in enumerate((float(x) for x in (["0.4", "0.7"] if a.role != "plan" else []))):
            i_ = int(round(u_ * (len(P_g) - 1)))
            parts_m = SO.episode_solids(e.E, lo_, hi_, part_T=e.M[i_], parts_only=True, leg_fill=e.leg_fill)
            grasp_.append(
                dict(
                    name=f"mid{k_}",
                    wrist_p=P_g[i_],
                    wrist_R=R_g[i_],
                    d=(1 - u_) * e.d_closed + u_ * e.d_open,
                    solids=[c for c in sol_c if not c.name.startswith("object:")] + parts_m + lead_at(i_),
                    inits=[
                        _lerp_init(c_, o_, u_) if v_ == "lerp" else dict(o_ if u_ >= 0.5 else c_)
                        for (c_, o_, v_) in zip(ic, io, mid_var_)
                    ]
                    if mid_var_ is not None
                    else [dict(x) for x in (io if u_ >= 0.5 else ic)],
                    sweep=(sweep_all if u_ < 0.5 else sweep_o) if sweep_all else None,
                )
            )
            mids.append((f"mid{k_}", u_, i_))
        idx_all_ = dict([("closed", 0), ("open", n_m - 1)] + [(m_, int(i_)) for (m_, _u, i_) in mids])
        for g_ in grasp_:
            g_["idx"] = idx_all_.get(g_["name"])
        if a.role != "plan":
            ist_o = []
            for s_ in io:
                (V_, J_) = e.fk([dict(s_, body_pose=np.asarray(s_["body_pose"], np.float32).reshape(63))])
                ist_o.append(e.placed_like(e.seed, dict(s_, smplx_vertices=V_[0], smplx_joints=J_[0])))
                ist_o[-1]["body_pose"] = stand_bp.copy()
            stand_ = [
                dict(
                    name="stand",
                    body_pose=stand_bp,
                    solids=sol_c + (lead0 if k_lead > 0 else []),
                    inits=ist,
                    sweep=sweep_all,
                ),
                dict(name="stand_open", body_pose=stand_bp, solids=sol_o, inits=ist_o),
            ]
            (sol, gk_info) = _solve_prog(
                e,
                prior,
                grasp_,
                stand_,
                steps=1200,
                feet_groups=[
                    ["closed", "stand"] + [m_ for (m_, u_, _) in mids if u_ < 0.5],
                    ["open", "stand_open"] + [m_ for (m_, u_, _) in mids if u_ >= 0.5],
                ],
                w_wrist_rom=200.0,
                **v29_kw,
            )

            def _feet_xz(st_):
                J_ = np.asarray(st_["smplx_joints"], np.float64)
                return J_[[7, 8]][:, [0, 2]]

            moved_ = float(np.linalg.norm(_feet_xz(sol["closed"]) - _feet_xz(sol["open"]), axis=1).max())
            gk_info["stance_moved_m"] = round(moved_, 3)
            if moved_ < 0.06:
                names_ = ["closed", "stand", "open", "stand_open"] + [m_ for (m_, u_, _) in mids]
                (sol, gk_info2) = _solve_prog(
                    e, prior, grasp_, stand_, steps=1200, feet_groups=[names_], w_wrist_rom=200.0, **v29_kw
                )
                gk_info2["resolved_shared_feet"] = dict(first_stance_moved_m=round(moved_, 3))
                gk_info = gk_info2
        else:
            stand_ = dict(body_pose=stand_bp, solids=sol_c + mov_o, inits=ist, sweep=sweep_all)
            (sol, gk_info) = _solve_prog(e, prior, grasp_, stand_, steps=1200, w_wrist_rom=0.0, **v29_kw)
        cp = lambda s_: {k: np.array(v, copy=True) if hasattr(v, "shape") else v for (k, v) in s_.items()}
        (Kc, Ko) = (cp(K0), cp(K0))
        Kc.update(sol["closed"])
        Ko.update(sol["open"])
        e.K = [Kc, Ko]
        e.mid_keyframes = []
        e.program_mids = []
        for m_, u_, i_ in mids:
            Km_ = cp(K0)
            Km_.update(sol[m_])
            e.program_mids.append((float(u_), int(i_), Km_, (1 - u_) * e.d_closed + u_ * e.d_open))
        gap_ = 0 if a.role == "plan" else 20
        (last_, prev_) = (len(P_g) - 1, 0)
        for m_, u_, i_ in mids:
            if gap_ > 0 and (int(i_) - prev_ < gap_ or last_ - int(i_) < gap_):
                continue
            Km = cp(K0)
            Km.update(sol[m_])
            e.mid_keyframes.append((i_, Km, (1 - u_) * e.d_closed + u_ * e.d_open))
            prev_ = int(i_)
        if gap_ > 0:
            plan_info["program_mid_kf_gap"] = dict(
                gap=gap_, kept=[int(i_) for (i_, _K, _d) in e.mid_keyframes], mids=[int(i_) for (_m, _u, i_) in mids]
            )
        e.stand_open = sol.get("stand_open", sol["stand"])
        e.arrival = sol["stand"]
        if a.role != "plan":
            fa_info = {}
            prior.to("cpu")
            for nm_, get_, set_, pT, d_ in (
                ("closed", lambda: e.K[0], lambda v: e.K.__setitem__(0, v), e.M[0], e.d_closed),
                ("open", lambda: e.K[1], lambda v: e.K.__setitem__(1, v), e.M[-1], e.d_open),
                ("stand", lambda: e.arrival, lambda v: setattr(e, "arrival", v), e.M[0], e.d_closed),
                ("stand_open", lambda: e.stand_open, lambda v: setattr(e, "stand_open", v), e.M[-1], e.d_open),
            ):
                try:
                    (st_new, fi_) = free_arm_select(e, get_(), d_, pT, prior)
                    set_(st_new)
                    fa_info[nm_] = fi_
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    fa_info[nm_] = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
            for j_, (u_, i_, Km_, dm_) in enumerate(e.program_mids):
                try:
                    (Km2, fi_) = free_arm_select(e, Km_, dm_, e.M[int(np.clip(i_, 0, len(e.M) - 1))], prior)
                    e.program_mids[j_] = (u_, i_, Km2, dm_)
                    fa_info[f"mid{j_}"] = fi_
                    e.mid_keyframes = [
                        (ik_, Km2 if ik_ == i_ else Kk_, dk_)
                        for (ik_, Kk_, dk_) in getattr(e, "mid_keyframes", None) or []
                    ]
                except Exception as exc:
                    fa_info[f"mid{j_}"] = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
            gk_info["free_arm"] = fa_info
        e.open_keyframe = a.grasp_keyframe == "program2"
        b_ = gk_info["chosen_start"]
        ch = next((s_ for s_ in gk_info["starts"] if s_["start"] == b_))
        gk_info["d_shift_m"] = dict(
            closed=round(float(SPE._d_of(e, Kc) - e.d_closed), 4),
            open=round(float(SPE._d_of(e, Ko) - e.d_open), 4),
            stand=round(float(SPE._d_of(e, sol["stand"]) - e.d_stand_open), 4),
            stand_open=round(float(SPE._d_of(e, e.stand_open) - e.d_stand_open), 4),
        )
        if a.role != "plan":
            (e.d_closed, e.d_open) = (float(SPE._d_of(e, Kc)), float(SPE._d_of(e, Ko)))
            e.d_stand_open = float(SPE._d_of(e, e.stand_open))
            e.program_mids = [(u_, i_, Km_, float(SPE._d_of(e, Km_))) for (u_, i_, Km_, _) in e.program_mids]
            e.mid_keyframes = [(i_, Km, float(SPE._d_of(e, Km))) for (i_, Km, _) in e.mid_keyframes]
            gk_info["d_per_pose"] = dict(
                closed=round(e.d_closed, 4),
                open=round(e.d_open, 4),
                stand_open=round(e.d_stand_open, 4),
                seed=round(float(e.d_seed), 4),
            )
            pts_ = sorted(
                [(0, e.d_closed), (n_m - 1, e.d_open)] + [(int(i_), float(dm_)) for (_u, i_, _K, dm_) in e.program_mids]
            )
            e.wrist_d_sched = np.interp(np.arange(n_m), [x_ for (x_, _) in pts_], [y_ for (_, y_) in pts_])
            gk_info["d_per_pose"]["wrist_d_keyframes"] = [[int(x_), round(float(y_), 4)] for (x_, y_) in pts_]
        plan_info["grasp_keyframe"] = dict(
            {k: v for (k, v) in gk_info.items() if k != "starts"},
            mode=a.grasp_keyframe,
            chosen=ch["poses"],
            starts=[{k: v for (k, v) in st.items() if k != "history"} for st in gk_info["starts"]],
            starts_from=a.grasp_keyframe_from or None,
        )
    if a.grasp_keyframe in ("program", "program2") and _prog_out:
        try:
            _pc_dst = e.base / e.run / a.out_run
            _pc_dst.mkdir(parents=True, exist_ok=True)
            with open(_pc_dst / "program_cache.pkl", "wb") as _f:
                _pk.dump(_prog_out, _f)
        except Exception as exc:
            print(f"not computed: the key body poses (storing) ({type(exc).__name__}: {exc})", flush=True)
    if a.reach_speed > 0:
        if plan_info is None:
            plan_info = {}
        wj_ = 20 if e.side.startswith("l") else 21
        arr_ = getattr(e, "arrival", None) or e.seed
        st_open_ = getattr(e, "stand_open", None) or arr_

        def frames_for(p_from, p_to, release_=False):
            d_w = float(np.linalg.norm(np.asarray(p_from["smplx_joints"])[wj_] - np.asarray(p_to["smplx_joints"])[wj_]))
            drop = abs(float(np.asarray(p_from["smplx_joints"])[0, 1] - np.asarray(p_to["smplx_joints"])[0, 1]))
            t_ = max(d_w / a.reach_speed, drop / 0.3)
            lo_ = 25 if a.role == "plan" else 12
            return (int(np.clip(round(30.0 * t_), lo_, 60)), round(d_w, 3), round(drop, 3))

        (a.reach_frames, dw_r, dp_r) = frames_for(arr_, e.K[0])
        if a.role != "plan":
            rs_ = a.reach_speed
            a.reach_speed = 0.45
            (a.release_frames, dw_l, dp_l) = frames_for(e.K[1], st_open_, release_=True)
            a.reach_speed = rs_
        else:
            (a.release_frames, dw_l, dp_l) = frames_for(e.K[1], st_open_, release_=True)
        Fa = a.reach_frames
        plan_info["reach_timing"] = dict(
            reach_frames=a.reach_frames,
            reach_hand_m=dw_r,
            reach_drop_m=dp_r,
            release_frames=a.release_frames,
            release_hand_m=dw_l,
            release_rise_m=dp_l,
            speeds=dict(hand=a.reach_speed, pelvis=0.3),
        )
    if a.reuse_output:
        import pickle as _pk

        src_ = e.base / e.run / a.reuse_output / "prior_call.pkl"
        if src_.exists():
            with open(src_, "rb") as f_:
                fr_ = _pk.load(f_)["frames"]
            a.walk_frames = int(fr_["walk"][1])
            a.reach_frames = int(fr_["reach"][1] - fr_["reach"][0] + 1)
            a.release_frames = int(fr_["release"][1] + 1 - fr_["release"][0])
            Fa = a.reach_frames
    import pickle as _pk2

    try:
        import fulldexart.body_motion.approach_plan as _APL

        _ac_src = e.base / e.run / a.reuse_output / "approach_cache.pkl" if a.reuse_output else None
        if _ac_src is not None and _ac_src.exists():
            with open(_ac_src, "rb") as _f:
                _ac_ = _pk2.load(_f)
            _APL._CACHE.update(_ac_)
    except Exception as exc:
        print(f"not computed: the stored approach plans ({type(exc).__name__}: {exc})", flush=True)
    bw = build_window(e, a)
    if a.role != "plan" and (not a.reuse_output):
        rt_ = (bw.get("conditions") or {}).get("reach_timing") or {}
        pm_ = float(rt_.get("path_m") or 0.0)
        if pm_ > 0:
            try:
                pi_ = plan_info.get("reach_timing", {})
            except NameError:
                pi_ = {}
            hold_ = 0
            lead_ = int(rt_.get("lead", 0) or 0)
            t_path_ = pm_ / max(float(a.reach_speed), 0.001)
            t_drop_ = float(pi_.get("reach_drop_m", 0.0) or 0.0) / 0.3
            t_rot_ = 0.0
            if rt_.get("rot_deg") is not None:
                t_rot_ = float(rt_["rot_deg"]) / 150.0 + float(rt_.get("ap_frames", 10) or 0) / 30.0
            n_stroke_ = int(round(30.0 * max(t_path_, t_drop_, t_rot_)))
            n_new_ = int(np.clip(n_stroke_ - lead_, 12, 60)) + hold_
            if n_new_ != int(a.reach_frames):
                a.reach_frames = n_new_
                Fa = a.reach_frames
                try:
                    plan_info["reach_timing"] = dict(
                        pi_,
                        reach_frames=n_new_,
                        from_path_m=pm_,
                        stroke_frames=n_stroke_,
                        **{"turn_bound_frames": int(round(30 * t_rot_)), "rot_deg": rt_.get("rot_deg")}
                        if t_rot_ > 0
                        else {},
                    )
                except NameError:
                    pass
                bw = build_window(e, a)
    try:
        import fulldexart.body_motion.approach_plan as _APL

        if _APL._CACHE:
            _ac_dst = e.base / e.run / a.out_run
            _ac_dst.mkdir(parents=True, exist_ok=True)
            with open(_ac_dst / "approach_cache.pkl", "wb") as _f:
                _pk2.dump(dict(_APL._CACHE), _f)
    except Exception as exc:
        print(f"not computed: the approach plans (storing) ({type(exc).__name__}: {exc})", flush=True)
    if getattr(a, "bimanual_spec", ""):
        import fulldexart.pipeline.plans.bottle_episode as BE_

        bw = BE_.extend_window(e, a, bw, prior, dev)
    if getattr(a, "receive_spec", ""):
        import fulldexart.pipeline.plans.receive_hand as RH_

        bw = RH_.extend_window(e, a, bw, prior, dev)
    if getattr(a, "hold_upright", "") and (not getattr(a, "reuse_output", None)):
        import fulldexart.pipeline.plans.hold_upright as HU_

        bw = HU_.extend_window(e, a, bw)
    (win, F, f_s, f_c, f_o, n, wrists, feet, planted, conditions, walk_info, L, side, other) = (
        bw[k]
        for k in (
            "win",
            "F",
            "f_s",
            "f_c",
            "f_o",
            "n",
            "wrists",
            "feet",
            "planted",
            "conditions",
            "walk_info",
            "L",
            "side",
            "other",
        )
    )
    Fr = bw["Fr"]
    if bw.get("layout") is not None:
        Fa = int(bw["Fa"])
        lb_ = a._layout_base
        pad_lf = max(0, int(bw["layout"]["T"]) - (int(F) + int(lb_["end_settle"])))
        (a.end_settle, a.end_still) = (int(lb_["end_settle"]) + pad_lf, int(lb_["end_still"]) + pad_lf)
        bw["layout"].update(
            end_settle=int(a.end_settle),
            end_still=int(a.end_still),
            end_pad_still=int(pad_lf),
            F_delivered=int(F) + int(a.end_settle),
        )
    kwargs = {}
    kwargs["order"] = "anchor_first"
    kwargs["n_try_max"] = 32
    kwargs["n_try"] = 4 if a.role == "plan" else 32
    kwargs["split"] = "even"
    kwargs["rom"] = True
    if a.role != "plan":
        kwargs["wrist_rom"] = 10.0
    kwargs["t0"] = "mean"
    kwargs["hinge_arc"] = 10.0
    if gen is not None:
        kwargs["reach_frac"] = 1.0
    kwargs["refine"] = 4
    kwargs["plan"] = "plan" if a.role == "plan" else "body"
    kwargs["plan_temperature"] = 0.0
    kwargs["plan_overlap"] = 16
    if a.role != "plan" and (not getattr(a, "reuse_output", None)):
        kwargs["plan_align_kf"] = 25
        kwargs["plan_align_mode"] = "pinend2"
        kwargs["plan_commit_kf"] = 25
    if a.role != "plan":
        (km_, km_info) = floor_keepout_map(e, bw, device=dev)
        kwargs["keepout"] = km_
        kwargs["keepout_radius"] = (0.15, 0.06)
        conditions["keepout"] = dict(km_info, radius=kwargs["keepout_radius"])
    if a.role != "plan":
        (scene_, scene_info) = generator_scene(e, bw, device=dev, lead=int(round(0.2 * (bw["n"] - 1))))
        conditions["scene_collide"] = dict(scene_info, mode="reject")
        from fulldexart.priors.models.scene import Scene

        posed_ok = gen is not None
        kwargs["collide"] = {"scene": scene_ if posed_ok else Scene(scene_.parts[:1])}
        conditions["scene_collide"]["reject_moving_part"] = bool(posed_ok and len(scene_.parts) > 1)
    n_samples = max(1, int(a.samples))
    reused = None
    if a.reuse_output:
        import pickle

        src = e.base / e.run / a.reuse_output / "prior_call.pkl"
        with open(src, "rb") as f_:
            reused = pickle.load(f_)
        if int(reused["num_frames"]) != F or list(reused["frames"]["manipulation"]) != [f_c, f_o]:
            raise ValueError(f"reuse_output: {src} has another frame layout")
        (outs, stats, n_samples) = ([reused["output"]], dict(reused.get("last_stats") or {}), 1)
        conditions["reused_output_from"] = str(src)
    else:
        mark_("setup")
        outs = gen.generate_prefill(first_step_windows(e, a, win, f_s, n_samples, conditions), num_frames=F, **kwargs)
        stats = dict(getattr(gen, "last_stats", {}) or {})
        mark_("generate")
        if a.role != "plan":
            sm_ = [lowpass_motion(o_, 6.0) for o_ in outs]
            outs = [x_[0] for x_ in sm_]
            conditions["smooth"] = dict(hz=6.0, per_sample=[x_[1] for x_ in sm_])
        ks_hz = 0.0 if a.role == "plan" else 2.0
        if ks_hz > 0 and (win.get("keyframes") or {}).get("frames"):
            kfr_ = [int(f_) for f_ in win["keyframes"]["frames"]]
            sk_ = [soften_keyframes(o_, kfr_, ks_hz) for o_ in outs]
            outs = [x_[0] for x_ in sk_]
            conditions["keyframe_soften"] = dict(hz=ks_hz, half=10, frames=kfr_, per_sample=[x_[1] for x_ in sk_])
    d_end = e.d_open if bw.get("b_open", bool(planted)) else e.d_stand_open
    d_st_ = float(bw["layout"]["d_start"]) if bw.get("layout") is not None else e.d_seed
    dvec = np.concatenate(
        [
            np.full(f_s, d_st_),
            np.linspace(d_st_, e.d_closed, Fa),
            np.linspace(e.d_closed, e.d_open, n)[1:],
            np.linspace(e.d_open, d_end, Fr)[1:],
            np.full(0, d_end),
        ]
    )
    assert len(dvec) == F, (len(dvec), F)
    sample_scores = None
    object_scene = None
    if n_samples > 1:
        grid_ = None
        try:
            if a.role != "plan":
                object_scene = generator_scene(e, bw, device=dev, room=False)[0]
                sg_ = object_scene
            else:
                sg_ = generator_scene(e, bw, device=dev)[0]
            from fulldexart.priors.models.scene import Scene as _Scene

            sg_ = _Scene(sg_.parts[:2])
            grid_ = (sg_, float(np.median([e.d_seed, e.d_closed, e.d_open])))
        except Exception as exc:
            print(f"not computed: the scene grid of the sample selection ({type(exc).__name__}: {exc})", flush=True)
        dvecs = [pose_dvec(e, o) if a.role != "plan" else dvec for o in outs]
        sample_scores = [
            object_penetration(
                e, o, dv_, f_c, n, dev, bal_frames=range(f_s, f_o + 1), grid=grid_, grid_room=a.role != "plan"
            )
            for (o, dv_) in zip(outs, dvecs)
        ]
        for o, sc in zip(outs, sample_scores):
            go_ = torch.tensor(np.asarray(o["global_orient"], np.float32))
            bp_ = torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3))
            with torch.no_grad():
                Jw = e.nfk(go_, bp_).numpy() + np.asarray(o["pelvis"], np.float32)[:, None]
            fr_ = list(wrists["frames"])
            miss = np.linalg.norm(Jw[fr_, PM.WRIST_JOINT[side]] - np.asarray(wrists[side], np.float32), axis=-1) * 1000
            sc["wrist_far"] = int((miss > 30.0).sum())
            sc["wrist_miss_max_mm"] = round(float(miss.max()), 1)
            hx_ = elbow_hyperextension_deg(o["body_pose"])
            sc["elbow_hyper_frames"] = int((hx_ > 15.0).sum())
            sc["elbow_hyper_max_deg"] = round(float(hx_.max()), 1)
            try:
                from fulldexart.priors.models.decoder import wrist_axes, wrist_excess

                if not hasattr(e, "_w_axes"):
                    e._w_axes = wrist_axes(e.nfk, torch.device("cpu"))
                wx_ = sum(
                    (wrist_excess(bp_[:, k], s_, e._w_axes, 0.0) for (k, s_) in ((19, "left"), (20, "right")))
                ).numpy()
                sc["wrist_rom_frames"] = int((np.degrees(wx_) > 15.0).sum())
                sc["wrist_rom_max_deg"] = round(float(np.degrees(wx_).max()), 1)
            except ImportError:
                pass
            if a.role != "plan":
                try:
                    import fulldexart.body_motion.arm_anatomy as SP_st
                    from fulldexart.body_motion.anatomical_ranges import (
                        SHOULDER_TWIST_MIN_DEG as SLO_st,
                        SHOULDER_TWIST_MAX_DEG as SHI_st,
                        side_signed as ss_st,
                    )

                    if getattr(e, "_sh_axis_side", None) != side:
                        e._sh_axis = SP_st.shoulder_twist_axis(
                            e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", side
                        )
                        e._sh_axis_side = side
                    si_st = SP_st.ARM[side]["shoulder"] - 1
                    ax_st = (
                        e._sh_axis.detach().cpu().float()
                        if hasattr(e._sh_axis, "detach")
                        else torch.tensor(np.asarray(e._sh_axis, np.float32))
                    )
                    tw_st = ss_st(SP_st.twist_about(bp_[:, si_st], ax_st), side).detach().cpu().numpy().astype(float)
                    shx_st = np.maximum(0.0, np.maximum(SLO_st - tw_st, tw_st - SHI_st))[f_s : f_o + 1]
                    sc["shoulder_ex_max_deg"] = round(float(shx_st.max()), 1) if len(shx_st) else 0.0
                except Exception as exc:
                    print(f"not computed: a sample's shoulder twist ({type(exc).__name__}: {exc})", flush=True)
            Jo_ = None
            try:
                from fulldexart.body_motion.body_self_collision import BodySelfCollision

                if not hasattr(e, "_self_sc"):
                    e._self_sc = BodySelfCollision(e.model, e.betas, device=dev, deterministic=e.deterministic)
                    e._self_keep = _self_pair_keep(e._self_sc.pairs, every_part=a.role != "plan")
                (Vs_, Jo_) = _sample_geometry(e, o, dvec)
                Vt_ = torch.tensor(np.asarray(Vs_[f_s:], np.float32), device=dev)
                with torch.no_grad():
                    dep_ = (
                        torch.cat(
                            [
                                e._self_sc.penetration_depths(Vt_[k_ : k_ + 48], e._self_keep).amax((-1, -2))
                                for k_ in range(0, len(Vt_), 48)
                            ]
                        )
                        .cpu()
                        .numpy()
                        * 1000
                    )
                sc["self_frames_10mm"] = int((dep_ > 10.0).sum())
                sc["self_max_mm"] = round(float(dep_.max()), 1)
            except Exception as exc:
                print(f"not computed: a sample's self-penetration ({type(exc).__name__}: {exc})", flush=True)
            if a.role != "plan":
                try:
                    if getattr(e, "_ob_setup", None) is None:
                        e._ob_setup = obj_body_setup(e, f_c, int(bw["n"]))
                    if Jo_ is None:
                        _, Jo_ = _sample_geometry(e, o, dvec)
                    dob_ = obj_body_depths(np.asarray(Jo_, np.float64), e._ob_setup, side, hold=(f_c - 6, f_o + 4))
                    sc["obj_body_max_mm"] = round(float(dob_.max()) * 1000, 1)
                    sc["obj_body_frames_10mm"] = int((dob_ > 0.01).sum())
                except Exception as exc:
                    print(f"not computed: a sample's object-in-body depth ({type(exc).__name__}: {exc})", flush=True)
            try:
                from fulldexart.priors import abrupt_motion as AB

                if not hasattr(e, "_abrupt_thr"):
                    e._abrupt_thr = AB.load_thresholds()
                fl_ = AB.flags(Jw[None, :, :22].astype(np.float32), e._abrupt_thr)[0]
                sc["abrupt_pct"] = round(100.0 * float(fl_.any(-1).mean()), 1)
            except Exception as exc:
                print(f"not computed: a sample's abrupt motion ({type(exc).__name__}: {exc})", flush=True)
                sc["abrupt_pct"] = 0.0
        for o, sc in zip(outs, sample_scores):
            sc["quality"] = sample_quality(e, o, bw, side, f_s)
            pz_ = np.asarray(o["pelvis"], np.float64).reshape(-1, 3)[: f_s + 1, 2]
            sc["walk_dip_cm"] = round(float((np.median(pz_[:10]) - pz_).max() * 100), 1)
            if a.role != "plan":
                try:
                    nl_ = len(pz_)
                    zl_ = np.interp(np.arange(nl_), [0, nl_ - 1], [float(np.mean(pz_[:5])), float(np.mean(pz_[-5:]))])
                    sc["walk_dip_line_cm"] = (
                        round(float((zl_ - pz_)[8 : max(nl_ - 12, 9)].max() * 100), 1) if nl_ > 21 else 0.0
                    )
                    with torch.no_grad():
                        Jw_ = e.nfk(
                            torch.tensor(np.asarray(o["global_orient"], np.float32)[: f_s + 1]),
                            torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[: f_s + 1]),
                        ).numpy()
                    Jw_ = Jw_ + np.asarray(o["pelvis"], np.float32).reshape(-1, 3)[: f_s + 1, None]
                    bm_ = np.ones(max(len(Jw_) - 1, 0), bool)
                    for j_ in (7, 8):
                        bm_ &= np.linalg.norm(np.diff(Jw_[:, j_, :2].astype(np.float64), axis=0), axis=1) * 30.0 > 0.25
                    sc["walk_both_moving_f"] = int(bm_.sum())
                    uw_ = (Jw_[:, 12] - Jw_[:, 0]).astype(np.float64)
                    pw_ = np.degrees(np.arctan2(np.hypot(uw_[:, 0], uw_[:, 1]), uw_[:, 2]))
                    vw_ = (
                        np.linalg.norm(
                            np.diff(np.asarray(o["pelvis"], np.float64).reshape(-1, 3)[: f_s + 1, :2], axis=0), axis=1
                        )
                        * 30.0
                    )
                    g0_ = int(np.argmax(vw_ > 0.1)) if (vw_ > 0.1).any() else 0
                    g1_ = max(g0_ + 2, f_s - 8)
                    sc["walk_lean_deg"] = round(float(pw_[g0_:g1_].max() - pw_[:3].mean()), 1)
                except Exception as exc:
                    print(f"not computed: a sample's walk measures ({type(exc).__name__}: {exc})", flush=True)
                    (sc["walk_dip_line_cm"], sc["walk_both_moving_f"]) = (0.0, 0)
            try:
                w_end_ = min(len(pz_) - 1, f_s + 6)
                with torch.no_grad():
                    Jg_ = e.nfk(
                        torch.tensor(np.asarray(o["global_orient"], np.float32)[: w_end_ + 1]),
                        torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[: w_end_ + 1]),
                    ).numpy()
                Jg_ = Jg_ + np.asarray(o["pelvis"], np.float32).reshape(-1, 3)[: w_end_ + 1, None]
                ank_ = Jg_[:, [7, 8], 2]
                sc["walk_flight_frames"] = int((ank_ - np.percentile(ank_, 5, axis=0) > 0.1).all(1).sum())
                try:
                    zA_ = Jg_[0, [7, 8, 10, 11], 2].astype(np.float64)
                    n_w = min(len(Jg_), f_s + 1)
                    clL_ = np.minimum(Jg_[:n_w, 7, 2] - zA_[0], Jg_[:n_w, 10, 2] - zA_[2])
                    clR_ = np.minimum(Jg_[:n_w, 8, 2] - zA_[1], Jg_[:n_w, 11, 2] - zA_[3])
                    sc["walk_float_frames"] = int(((clL_ > 0.03) & (clR_ > 0.03)).sum())
                    if a.role != "plan":
                        sc["walk_flight_frames"] = sc["walk_float_frames"]
                    mL_ = 0.5 * (Jg_[:n_w, 7, :2] + Jg_[:n_w, 10, :2])
                    mR_ = 0.5 * (Jg_[:n_w, 8, :2] + Jg_[:n_w, 11, :2])
                    off_ = (
                        (clL_ > 0.02)
                        | (clR_ > 0.02)
                        | (np.linalg.norm(mL_ - mL_[0], axis=1) > 0.05)
                        | (np.linalg.norm(mR_ - mR_[0], axis=1) > 0.05)
                    )
                    pxy_ = np.asarray(o["pelvis"], np.float64).reshape(-1, 3)[:n_w, :2]
                    wd_ = pxy_[-1] - pxy_[0]
                    wd_ = wd_ / max(float(np.linalg.norm(wd_)), 1e-09)
                    sc["walk_start_lean_cm"] = (
                        round(float((pxy_[int(np.argmax(off_))] - pxy_[0]) @ wd_) * 100.0, 1) if off_.any() else None
                    )
                except Exception as exc_:
                    print(f"not computed: a sample's start lean ({type(exc_).__name__}: {exc_})", flush=True)
                try:
                    n_w2 = min(len(Jg_), f_s + 1)
                    sp_ = lambda j: (
                        np.r_[0.0, np.linalg.norm(np.diff(Jg_[:n_w2, j, :2].astype(np.float64), axis=0), axis=1)] * 30.0
                    )
                    fl_ = np.minimum(sp_(7), sp_(10))
                    fr_ = np.minimum(sp_(8), sp_(11))
                    sc["walk_noplant_frames"] = int(((fl_ > 0.5) & (fr_ > 0.5))[5 : max(5, n_w2 - 3)].sum())
                    js_ = (16, 18, 20) if side == "right" else (17, 19, 21)
                    u_ = (Jg_[:n_w2, js_[0]] - Jg_[:n_w2, js_[1]]).astype(np.float64)
                    v_ = (Jg_[:n_w2, js_[2]] - Jg_[:n_w2, js_[1]]).astype(np.float64)
                    cos_ = (u_ * v_).sum(1) / np.maximum(np.linalg.norm(u_, axis=1) * np.linalg.norm(v_, axis=1), 1e-09)
                    sc["walk_free_elbow_deg"] = (
                        round(float(np.degrees(np.pi - np.arccos(np.clip(cos_, -1.0, 1.0)))[5:].max()), 1)
                        if n_w2 > 6
                        else 0.0
                    )
                except Exception as exc_:
                    print(f"not computed: a sample's support phases ({type(exc_).__name__}: {exc_})", flush=True)
                try:
                    st_ = []
                    for ja_ in (7, 8):
                        q_ = Jg_[:n_w2, ja_, :2].astype(np.float64)
                        v_ = np.r_[0.0, np.linalg.norm(np.diff(q_, axis=0), axis=1)] * 30.0
                        pl_ = v_ < 0.15
                        last_ = None
                        k_ = 0
                        while k_ < len(q_):
                            if pl_[k_]:
                                if last_ is not None and k_ - last_ > 3:
                                    st_.append((last_, float(np.linalg.norm(q_[k_] - q_[last_])) * 100.0))
                                while k_ < len(q_) and pl_[k_]:
                                    k_ += 1
                                last_ = k_ - 1
                            else:
                                k_ += 1
                    st_ = [d_ for (_, d_) in sorted(st_) if d_ > 8.0][:-1]
                    sc["walk_stride_jump_cm"] = round(
                        max([abs(st_[j_ + 1] - st_[j_]) for j_ in range(len(st_) - 1)] + [0.0]), 1
                    )
                except Exception as exc_:
                    print(f"not computed: a sample's stride evenness ({type(exc_).__name__}: {exc_})", flush=True)
                sc["walk_lift_cm"] = round(float((ank_ - np.percentile(ank_, 5, axis=0)).max() * 100), 1)
                kn_ = Jg_[:, [4, 5]].astype(np.float64)
                sc["walk_pop_cm"] = (
                    round(float(np.linalg.norm(kn_[1:-1] - 0.5 * (kn_[:-2] + kn_[2:]), axis=-1).max() * 100.0), 1)
                    if len(kn_) > 2
                    else 0.0
                )
                (a0_, a1_) = (max(f_s - 10, 0), min(f_c, len(o["global_orient"]) - 1))
                with torch.no_grad():
                    Ja_ = e.nfk(
                        torch.tensor(np.asarray(o["global_orient"], np.float32)[a0_ : a1_ + 1]),
                        torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[a0_ : a1_ + 1]),
                    ).numpy()
                Ja_ = Ja_ + np.asarray(o["pelvis"], np.float32).reshape(-1, 3)[a0_ : a1_ + 1, None]
                sk_ = 0.0
                for j_ in (7, 8):
                    h_ = Ja_[:, j_, 2] - np.percentile(ank_[:, 0 if j_ == 7 else 1], 5)
                    dxy_ = np.linalg.norm(np.diff(Ja_[:, j_, :2], axis=0), axis=1)
                    sk_ += float((dxy_ * ((h_[1:] < 0.03) & (h_[:-1] < 0.03))).sum())
                sc["arrival_skate_cm"] = round(sk_ * 100, 1)
                dd_ = np.linalg.norm(Ja_[:, PM.WRIST_JOINT[side]] - Ja_[-1, PM.WRIST_JOINT[side]], axis=1).astype(
                    np.float64
                )
                if len(dd_) > 5:
                    pr_ = (dd_[:-4] - dd_[4:]) / 4.0
                    sc["reach_stall_frames"] = int(((dd_[2:-2] > 0.08) & (pr_ < 0.004)).sum())
                    dm_ = np.convolve(dd_, np.ones(3) / 3.0, mode="valid")
                    sc["reach_pull_cm"] = round(float(np.clip(np.diff(dm_), 0.0, None).sum()) * 100.0, 1)
                else:
                    (sc["reach_stall_frames"], sc["reach_pull_cm"]) = (0, 0.0)
                with torch.no_grad():
                    Jw_ = e.nfk(
                        torch.tensor(np.asarray(o["global_orient"], np.float32)[: a1_ + 1]),
                        torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[: a1_ + 1]),
                    ).numpy()
                Jw_ = (Jw_ + np.asarray(o["pelvis"], np.float32).reshape(-1, 3)[: a1_ + 1, None]).astype(np.float64)
                aw_ = PM.WRIST_JOINT[side]
                fw_ = 41 - aw_
                ash_ = 16 if aw_ == 20 else 17
                (fsh_, fel_) = (17, 19) if aw_ == 20 else (16, 18)
                dn2_ = np.array([0.0, 0.0, -1.0])
                ua2_ = Jw_[:, fel_] - Jw_[:, fsh_]
                fa2_ = Jw_[:, fw_] - Jw_[:, fel_]
                fhang_ = (
                    1 - ua2_ @ dn2_ / np.linalg.norm(ua2_, axis=1) + (1 - fa2_ @ dn2_ / np.linalg.norm(fa2_, axis=1))
                )
                act_up_ = Jw_[:, aw_, 2] > np.maximum(Jw_[:, ash_, 2], Jw_[-1, aw_, 2] + 0.1)
                sc["arm_up_frames"] = int(((fhang_ > 0.8) | act_up_).sum())
                hz_ = Jw_[max(f_s - 20, 0) :, aw_, 2]
                sc["reach_rise_cm"] = round(max(0.0, float(hz_.max() - max(hz_[0], hz_[-1]))) * 100.0, 1)
                wv_ = np.linalg.norm(np.diff(Jw_[min(f_s, len(Jw_) - 1) :, aw_], axis=0), axis=1) * 30.0
                sc["reach_spike_ms"] = (
                    round(float((wv_[1:-1] - 0.5 * (wv_[:-2] + wv_[2:])).max()), 2) if len(wv_) > 2 else 0.0
                )
                tr_ = Jw_[max(len(Jw_) - 8, 1) :, 9] - Jw_[max(len(Jw_) - 8, 1) :, 0]
                tr_ = tr_ / np.linalg.norm(tr_, axis=1, keepdims=True)
                sc["grasp_trunk_step"] = (
                    round(float(np.degrees(np.arccos(np.clip((tr_[1:] * tr_[:-1]).sum(1), -1.0, 1.0))).max()), 2)
                    if len(tr_) > 1
                    else 0.0
                )
                pxy_ = np.asarray(o["pelvis"], np.float64).reshape(-1, 3)[:, :2]
                v_ = np.r_[0.0, np.linalg.norm(np.diff(pxy_, axis=0), axis=1) * 30.0]
                v_ = np.convolve(v_, np.ones(3) / 3.0, mode="same")
                acc_ = np.diff(v_) * 30.0
                sc["walk_brake_ms2"] = round(float(-acc_[max(f_s - 25, 0) : f_s + 8].min()), 1) if f_s > 5 else 0.0
                if f_s > 12:
                    vw_ = np.r_[0.0, np.linalg.norm(np.diff(pxy_[: f_s + 1], axis=0), axis=1) * 30.0]
                    vw9_ = np.convolve(np.pad(vw_, 4, mode="edge"), np.ones(9) / 9.0, mode="valid")
                    uw_ = np.arange(f_s + 1, dtype=np.float64) / f_s
                    vpl_ = float(np.linalg.norm(pxy_[f_s] - pxy_[0])) / f_s * 30.0 * 6.0 * uw_ * (1.0 - uw_)
                    if (
                        a.role != "plan"
                        or int(getattr(a, "walk_init_frames", 0) or 0) > 0
                        or callable(getattr(e, "_walk_prof", None))
                    ):
                        t0_ = min(float(getattr(a, "walk_init_frames", 0) or 0) / max(f_s, 1), 0.5)
                        sp_ = np.array(
                            [
                                walk_progress(u_, getattr(e, "_walk_prof", None) or walk_profile_spec(a, f_s, t0_), t0_)
                                for u_ in uw_
                            ]
                        )
                        vpl_ = float(np.linalg.norm(pxy_[f_s] - pxy_[0])) * np.gradient(sp_) * 30.0
                    sc["walk_pace_dev"] = round(float(np.abs(vw9_ - vpl_)[5 : f_s - 2].max()), 2)
                    sc["walk_peak_ms"] = round(float(vw9_[3 : f_s - 2].max()), 2)
                    if f_s >= 48:
                        vt_ = vw9_[16 : f_s - 16]
                        sc["walk_tempo_u"] = round(float((vt_.max() - vt_.min()) / max(float(vt_.mean()), 1e-06)), 3)
                    else:
                        sc["walk_tempo_u"] = 0.0
                    v3_ = np.convolve(np.pad(vw_, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
                    ch_ = float(np.linalg.norm(pxy_[f_s] - pxy_[0]))
                    sc["walk_peak3_ms"] = round(float(v3_[5 : f_s - 2].max()), 2)
                    sc["walk_plan_peak_ms"] = round(float(np.max(vpl_)) * (float(L) / ch_ if ch_ > 0.2 else 1.0), 2)
                else:
                    (sc["walk_pace_dev"], sc["walk_peak_ms"], sc["walk_tempo_u"]) = (0.0, 0.0, 0.0)
                sc["walk_end_speed"] = round(float(v_[min(f_s, len(v_) - 1)]), 2) if f_s > 2 else 0.0
                with torch.no_grad():
                    Ja_ = (
                        e.nfk(
                            torch.tensor(np.asarray(o["global_orient"], np.float32)),
                            torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)),
                        )
                        .numpy()
                        .astype(np.float64)
                    )
                hx_ = Ja_[:, 1] - Ja_[:, 2]
                hx_[:, 2] = 0.0
                hx_ /= np.maximum(np.linalg.norm(hx_, axis=1, keepdims=True), 1e-09)
                hy_ = np.cross(np.array([0.0, 0.0, 1.0]), hx_)
                rf_ = Ja_[:, fw_] - Ja_[:, 0]
                loc_ = np.stack([np.sum(rf_ * hx_, 1), np.sum(rf_ * hy_, 1), rf_[:, 2]], 1)
                sc["free_hand_cm"] = (
                    round(float(np.linalg.norm(np.diff(loc_[f_s:], axis=0), axis=1).sum()) * 100.0, 1)
                    if len(loc_) - f_s > 2
                    else 0.0
                )
                dn_ = np.array([0.0, 0.0, -1.0])
                hang_ = []
                for sh_, el_, wr_ in ((16, 18, 20), (17, 19, 21)):
                    ua_ = Jg_[:, el_] - Jg_[:, sh_]
                    fa_ = Jg_[:, wr_] - Jg_[:, el_]
                    hang_.append(
                        1 - ua_ @ dn_ / np.linalg.norm(ua_, axis=1) + (1 - fa_ @ dn_ / np.linalg.norm(fa_, axis=1))
                    )
                hw_ = np.max(np.stack(hang_), 0)[: max(1, f_s - 8)]
                sc["walk_arm_frames"] = int((hw_ > (0.8 if a.role == "plan" else 0.5)).sum())
                sc["walk_arm_hang_p90"] = round(float(np.percentile(hw_, 90)), 2)
                zp_ = Jg_[:, 0, 2]
                if len(zp_) > 31:
                    hp_ = (zp_ - np.convolve(zp_, np.ones(15) / 15.0, mode="same"))[15:-15]
                    sc["walk_bounce_cm"] = round(float(100.0 * (hp_.max() - hp_.min())), 1)
                else:
                    sc["walk_bounce_cm"] = 0.0
                nh_ = min(f_s + 1, len(Jg_))
                pwh_ = Jg_[:nh_, 0, :2].astype(np.float64)
                mvh_ = np.r_[0.0, np.linalg.norm(np.diff(pwh_, axis=0), axis=1) * 30.0] > 0.3
                if mvh_.sum() >= 5:
                    lrh_ = (Jg_[:nh_, 1] - Jg_[:nh_, 2]).astype(np.float64)
                    fwh_ = np.stack([-lrh_[:, 1], lrh_[:, 0]], 1)
                    fwh_ /= np.maximum(np.linalg.norm(fwh_, axis=1, keepdims=True), 1e-09)
                    seph_ = ((Jg_[:nh_, 7, :2] - Jg_[:nh_, 8, :2]).astype(np.float64) * fwh_).sum(1)
                    sc["walk_stride_cm"] = round(float(np.abs(seph_[mvh_]).max()) * 100.0, 1)
                    (hlh_, hrh_) = (Jg_[:nh_, 7, 2][mvh_].astype(np.float64), Jg_[:nh_, 8, 2][mvh_].astype(np.float64))
                    sc["walk_ankle_cor"] = (
                        round(float(np.corrcoef(hlh_, hrh_)[0, 1]), 2)
                        if hlh_.std() > 1e-06 and hrh_.std() > 1e-06
                        else 0.0
                    )
                else:
                    (sc["walk_stride_cm"], sc["walk_ankle_cor"]) = (None, None)

                def _kflex(h_, k_, a_):
                    u_ = (Jg_[:nh_, k_] - Jg_[:nh_, h_]).astype(np.float64)
                    w_ = (Jg_[:nh_, a_] - Jg_[:nh_, k_]).astype(np.float64)
                    c_ = (u_ * w_).sum(1) / np.maximum(np.linalg.norm(u_, axis=1) * np.linalg.norm(w_, axis=1), 1e-09)
                    return np.degrees(np.arccos(np.clip(c_, -1.0, 1.0)))

                sc["walk_crouch_frames"] = int((np.minimum(_kflex(1, 4, 7), _kflex(2, 5, 8)) > 40.0).sum())
                nsw_ = len(Jg_)
                swm_ = 0
                for ja_ in (7, 8):
                    on_ = (
                        np.r_[0.0, np.linalg.norm(np.diff(Jg_[:, ja_, :2].astype(np.float64), axis=0), axis=1) * 30.0]
                        > 0.25
                    )
                    k_ = 0
                    while k_ < nsw_:
                        if on_[k_]:
                            s0_ = k_
                            while k_ < nsw_ and (on_[k_] or (k_ + 2 < nsw_ and on_[k_ + 1 : k_ + 3].any())):
                                k_ += 1
                            if k_ - s0_ >= 3:
                                swm_ = max(swm_, k_ - s0_)
                        k_ += 1
                sc["walk_swing_max_f"] = int(swm_)
                con_ = []
                for ja_, jt_ in ((7, 10), (8, 11)):
                    sp_ = (
                        np.minimum(
                            np.r_[0.0, np.linalg.norm(np.diff(Jg_[:nh_, ja_].astype(np.float64), axis=0), axis=1)],
                            np.r_[0.0, np.linalg.norm(np.diff(Jg_[:nh_, jt_].astype(np.float64), axis=0), axis=1)],
                        )
                        * 30.0
                    )
                    low_ = Jg_[:nh_, jt_, 2].astype(np.float64)
                    low_ = low_ - float(low_.min())
                    con_.append((sp_ < 0.2) & (low_ < 0.04))
                one_ = con_[0] ^ con_[1]
                ssm_ = 0
                k_ = 0
                while k_ < nh_:
                    if one_[k_]:
                        s0_ = k_
                        while k_ < nh_ and one_[k_]:
                            k_ += 1
                        ssm_ = max(ssm_, k_ - s0_)
                    else:
                        k_ += 1
                sc["walk_single_max_f"] = int(ssm_)
                nsh_ = min(f_s + 1, len(Jg_))
                sax_ = (Jg_[:nsh_, 16] - Jg_[:nsh_, 17]).astype(np.float64)
                sax_[:, 2] = 0.0
                sax_ /= np.maximum(np.linalg.norm(sax_, axis=1, keepdims=True), 1e-09)
                ao_ = []
                for wj_, sj_, sg_ in ((20, 16, 1.0), (21, 17, -1.0)):
                    pr_ = sg_ * ((Jg_[:nsh_, wj_] - Jg_[:nsh_, sj_]).astype(np.float64) * sax_).sum(1)
                    ao_.append(int(((pr_ - pr_[: min(5, nsh_)].mean()) * 100.0 > 12.0).sum()))
                sc["walk_arm_out_frames"] = int(max(ao_))
                if a.role != "plan":
                    with torch.no_grad():
                        Jr_ = e.nfk(
                            torch.tensor(np.asarray(o["global_orient"], np.float32)[f_s : f_c + 1]),
                            torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[f_s : f_c + 1]),
                        ).numpy()
                    Jr_ = Jr_ + np.asarray(o["pelvis"], np.float32).reshape(-1, 3)[f_s : f_c + 1, None]
                    md_ = 0.5 * (Jr_[:, [7, 8], :2] + Jr_[:, [10, 11], :2]).astype(np.float64)
                    sc["reach_foot_cm"] = round(float(np.linalg.norm(md_[-1] - md_[0], axis=-1).sum()) * 100.0, 1)
                if a.role != "plan" and f_o > f_c > f_s:
                    with torch.no_grad():
                        Jb_ = (
                            e.nfk(
                                torch.tensor(np.asarray(o["global_orient"], np.float32)[f_s : f_o + 1]),
                                torch.tensor(np.asarray(o["body_pose"], np.float32).reshape(-1, 21, 3)[f_s : f_o + 1]),
                            )
                            .numpy()
                            .astype(np.float64)
                        )
                    Jb_ = Jb_ + np.asarray(o["pelvis"], np.float64).reshape(-1, 3)[f_s : f_o + 1, None]
                    hb_ = 100.0 * (Jb_[:, 0, 2] - 0.5 * (Jb_[:, 7, 2] + Jb_[:, 8, 2]))
                    ub_ = Jb_[:, 12] - Jb_[:, 0]
                    pb_ = np.degrees(np.arctan2(np.hypot(ub_[:, 0], ub_[:, 1]), ub_[:, 2]))
                    (ia_, ic_) = (min(f_c + 8, f_o) - f_s, f_c - f_s)
                    sc["reach_bounce_cm"] = round(motion_backtrack(hb_[: ia_ + 1]) + motion_backtrack(hb_[ic_:]), 2)
                    sc["reach_bounce_deg"] = round(motion_backtrack(pb_[: ia_ + 1]) + motion_backtrack(pb_[ic_:]), 2)
            except Exception as exc:
                print(f"not computed: a sample's flight phases ({type(exc).__name__}: {exc})", flush=True)
        deep = lambda sc: int(sum((1 for x in sc["per_frame_mm"] if x > 8.0)))
        dip_t0 = lambda i: int(
            max(0.0, sample_scores[i].get("walk_dip_cm", 0.0) - (5.0 if a.role == "plan" else 3.0))
            // max(5.0 if a.role == "plan" else 3.0, 1e-06)
        )
        gait_on = a.role != "plan"
        dip_t1 = lambda i: (
            dip_t0(i)
            + (
                (int(sample_scores[i].get("walk_flight_frames", 0) or 0) + 1) // 2
                + int(
                    max(0.0, float(sample_scores[i].get("walk_bounce_cm", 0.0) or 0.0) - 6.0)
                    // max(5.0 if a.role == "plan" else 3.0, 1e-06)
                )
                if gait_on
                else 0
            )
        )
        if a.role != "plan":
            dip_t1b_ = dip_t1
            dip_t1 = lambda i: (
                dip_t1b_(i)
                + int(math.ceil(max(0.0, float(sample_scores[i].get("walk_start_lean_cm") or 0.0) - 28.0) / 4.0))
            )
        brake_on = a.role != "plan"
        bbin_ = 2.0 if a.role == "plan" else 1.0
        walk_bad = lambda i: (
            int(max(0.0, float(sample_scores[i].get("walk_brake_ms2", 0.0) or 0.0) - 3.0) // bbin_)
            + int(max(0.0, float(sample_scores[i].get("walk_lift_cm", 0.0) or 0.0) - 25.0) // 5.0)
            + int(max(0.0, float(sample_scores[i].get("arrival_skate_cm", 0.0) or 0.0) - 10.0) // 10.0)
            if brake_on
            else 0
        )
        sup_on_ = a.role != "plan"
        elb_lim_ = 0.0 if a.role == "plan" else 75.0
        even_lim_ = 0.0 if a.role == "plan" else 25.0
        if sup_on_ or elb_lim_ > 0 or even_lim_ > 0:
            walk_bad_b_ = walk_bad
            walk_bad = lambda i: (
                walk_bad_b_(i)
                + (
                    int(math.ceil(max(0.0, float(sample_scores[i].get("walk_noplant_frames", 0) or 0) - 2.0) / 3.0))
                    if sup_on_
                    else 0
                )
                + (
                    int(
                        math.ceil(
                            max(0.0, float(sample_scores[i].get("walk_free_elbow_deg", 0.0) or 0.0) - elb_lim_) / 10.0
                        )
                    )
                    if elb_lim_ > 0
                    else 0
                )
                + (
                    int(
                        math.ceil(
                            max(0.0, float(sample_scores[i].get("walk_stride_jump_cm", 0.0) or 0.0) - even_lim_) / 10.0
                        )
                    )
                    if even_lim_ > 0
                    else 0
                )
            )
        reach_on = a.role != "plan"
        pop_on = a.role != "plan"
        pop_t = lambda i: (
            int(math.ceil(max(0.0, float(sample_scores[i].get("walk_pop_cm", 0.0) or 0.0) - 2.5))) if pop_on else 0
        )
        reach_t = lambda i: (
            max(0, int(sample_scores[i].get("reach_stall_frames", 0) or 0) - 2) // 5
            + int(float(sample_scores[i].get("reach_pull_cm", 0.0) or 0.0) // 3.0)
            if reach_on
            else 0
        )
        dip_t = dip_t1
        sw_ = "off" if a.role == "plan" else "tier2"
        pace_on = a.role != "plan"
        rft_on = a.role != "plan"
        rft_t = lambda i: (
            int(math.ceil(round(max(0.0, float(sample_scores[i].get("reach_foot_cm", 0.0) or 0.0) - 6.0), 6) / 4.0))
            if rft_on
            else 0
        )
        rb_on = a.role != "plan"
        rb_t = lambda i: (
            int(math.ceil(round(max(0.0, float(sample_scores[i].get("reach_bounce_cm", 0.0) or 0.0) - 4.0), 6) / 4.0))
            + int(
                math.ceil(round(max(0.0, float(sample_scores[i].get("reach_bounce_deg", 0.0) or 0.0) - 8.0), 6) / 6.0)
            )
            if rb_on
            else 0
        )
        surge_on = a.role != "plan"
        surge_t = lambda i: (
            int(
                math.ceil(
                    round(
                        max(
                            0.0,
                            float(sample_scores[i].get("walk_peak3_ms", 0.0) or 0.0)
                            - 1.3 * float(sample_scores[i].get("walk_plan_peak_ms", 99.0) or 99.0),
                        ),
                        6,
                    )
                    / 0.1
                )
            )
            if surge_on
            else 0
        )
        pace_t = lambda i: (
            int(max(0.0, float(sample_scores[i].get("walk_pace_dev", 0.0) or 0.0) - 0.45) // 0.2)
            + int(max(0.0, float(sample_scores[i].get("walk_peak_ms", 0.0) or 0.0) - 1.0) // 0.15)
            if pace_on
            else 0
        )
        dip2_t = lambda i: dip_t(i) if sw_ == "tier2" else 0
        skate_on = a.role != "plan"
        up_on = a.role != "plan"
        up_t = lambda i: (
            (int(sample_scores[i].get("arm_up_frames", 0) or 0) + 1) // 2
            + int(max(0.0, float(sample_scores[i].get("reach_rise_cm", 0.0) or 0.0) - 10.0) // 5.0)
            if up_on
            else 0
        )
        fl_on = a.role != "plan"
        fl_body_ = a.role != "plan"
        gs_on = a.role != "plan"
        as_on = a.role != "plan"
        (as_thr, as_u) = (0.3, 0.15)
        as_t = lambda i: (
            int(max(0.0, float(sample_scores[i].get("walk_end_speed", 0.0) or 0.0) - as_thr) // as_u) if as_on else 0
        )
        gs_t = lambda i: (
            int(math.ceil(max(0.0, float(sample_scores[i].get("grasp_trunk_step", 0.0) or 0.0) - 1.5))) if gs_on else 0
        )
        fl_t = lambda i: (
            int(sample_scores[i].get("floor_frames_over_10mm", 0) or 0) // 5
            + int(max(0.0, float(sample_scores[i].get("floor_max_mm", 0.0) or 0.0) - 20.0) // 10.0)
            if fl_on
            else 0
        )
        wsk_t = lambda i: (
            int(
                max(0.0, float((sample_scores[i].get("quality") or {}).get("walk_slide_cm", 0.0) or 0.0) - 40.0) // 20.0
            )
            if skate_on
            else 0
        )
        sev_mm = 0.0 if a.role == "plan" else 15.0
        sev_t = lambda i: (
            round(sample_scores[i].get("grid_frames_3mm", 0) / 5.0)
            if sev_mm > 0 and float(sample_scores[i].get("grid_max_mm", 0.0) or 0.0) > sev_mm
            else 0
        )
        swing_lim_ = 0.0 if a.role == "plan" else 27.0
        arm_unit_ = 5.0
        vis_w_ = 0.0 if a.role == "plan" else 5.0
        va_min_ = 3
        vo_min_ = 8
        vs_lim_ = 27.0
        single_lim_ = 0.0 if a.role == "plan" else 24.0
        vis_n = lambda i: (
            int(int(sample_scores[i].get("walk_arm_frames", 0) or 0) >= va_min_)
            + int(float(sample_scores[i].get("walk_swing_max_f", 0) or 0) > vs_lim_)
            + int(single_lim_ > 0 and float(sample_scores[i].get("walk_single_max_f", 0) or 0) > single_lim_)
            + int(int(sample_scores[i].get("walk_arm_out_frames", 0) or 0) >= vo_min_)
        )
        arm_t = lambda i: (
            (round(int(sample_scores[i].get("walk_arm_frames", 0) or 0) / arm_unit_) if a.role != "plan" else 0)
            + walk_bad(i)
            + (
                int(math.ceil(max(0.0, float(sample_scores[i].get("walk_swing_max_f", 0) or 0) - swing_lim_) / 5.0))
                if swing_lim_ > 0
                else 0
            )
            + (vis_w_ * vis_n(i) if vis_w_ > 0 else 0)
        )
        crouch_on = a.role != "plan"
        cr_t = lambda i: int(sample_scores[i].get("walk_crouch_frames", 0) or 0) // 5 if crouch_on else 0
        key_sel_ = lambda i: (
            round(sample_scores[i]["wrist_far"] / 5.0),
            sev_t(i)
            + arm_t(i)
            + reach_t(i)
            + pop_t(i)
            + pace_t(i)
            + dip2_t(i)
            + wsk_t(i)
            + up_t(i)
            + (0 if fl_body_ else fl_t(i))
            + gs_t(i)
            + as_t(i)
            + cr_t(i)
            + surge_t(i)
            + rft_t(i)
            + rb_t(i),
            dip_t(i) if sw_ == "first" else 0,
            round(sample_scores[i].get("elbow_hyper_frames", 0) / 5.0),
            round(sample_scores[i].get("wrist_rom_frames", 0) / 5.0),
            dip_t(i) if sw_ == "on" else 0,
            round(sample_scores[i].get("self_frames_10mm", 0) / 5.0),
            round((sample_scores[i].get("balance_frames") or 0) / 10.0),
            deep(sample_scores[i])
            + sample_scores[i]["floor_frames_over_10mm"]
            + sample_scores[i]["scene_frames_over_10mm"]
            + sample_scores[i].get("grid_frames_3mm", 0),
            round(sample_scores[i].get("abrupt_pct", 0.0)),
            round(
                sample_scores[i]["quality"]["score"] + 0.2 * sample_scores[i].get("scene_arm_frames_over_10mm", 0), 1
            ),
            round(sample_scores[i]["p95_mm"] + sample_scores[i]["floor_max_mm"], 1),
            round(sample_scores[i]["max_mm"]),
        )
        tiers_sel_ = [
            "wrist far (per 5 frames)",
            "severe scene + walk arms up (per 5 frames) + walk brake / leg lift + reach stall / pull-back + knee pop + walk pace / peak + walk dip (tier2) + walk skate + arms up / reach rise + floor + grasp snap + arrival speed",
            "walk dip (first)",
            "elbow hyperextension (per 5)",
            "wrist range (per 5)",
            "walk dip (on)",
            "arm in body (per 5)",
            "off balance (per 10)",
            "deep + floor + scene + grid frames",
            "abrupt %",
            "motion score + scene arm",
            "p95 + floor max (mm)",
            "max (mm)",
        ]
        if a.role != "plan":

            def bf_t(i):
                sc_ = sample_scores[i]
                u_ = int(math.ceil(max(0.0, float(sc_.get("walk_both_moving_f", 0) or 0) - 2.0) / 2.0))
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("walk_dip_line_cm", 0.0) or 0.0) - 6.0), 6) / 2.0))
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("reach_bounce_cm", 0.0) or 0.0) - 4.0), 6) / 4.0))
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("reach_bounce_deg", 0.0) or 0.0) - 8.0), 6) / 6.0))
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("reach_foot_cm", 0.0) or 0.0) - 20.0), 6) / 10.0))
                lean_d_ = 10.0
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("walk_lean_deg", 0.0) or 0.0) - lean_d_), 6) / 5.0))
                tempo_lim_ = 0.45
                u_ += int(math.ceil(round(max(0.0, float(sc_.get("walk_tempo_u", 0.0) or 0.0) - tempo_lim_), 6) / 0.1))
                if fl_body_:
                    u_ += fl_t(i)
                if vis_w_ > 0:
                    u_ += int(
                        round(
                            vis_w_
                            * (
                                int(int(sc_.get("walk_arm_frames", 0) or 0) >= va_min_)
                                + int(int(sc_.get("walk_arm_out_frames", 0) or 0) >= vo_min_)
                            )
                        )
                    )
                return u_

            key1_ = key_sel_
            key_sel_ = lambda i: key1_(i)[:1] + (bf_t(i),) + key1_(i)[1:]
            tiers_sel_ = (
                tiers_sel_[:1]
                + ["body first (walk: both feet moving, mid-walk dip; reach / opening bounce; steps after the arrival)"]
                + tiers_sel_[1:]
            )
        if a.role != "plan":
            (sf_free_, sf_bin_) = (20.0, 10.0)
            (sh_free_, sh_bin_) = (30.0, 15.0)
            (ob_free_, ob_bin_) = (20.0, 10.0)
            ob_u_ = lambda i: int(
                math.ceil(
                    round(max(0.0, float(sample_scores[i].get("obj_body_max_mm", 0.0) or 0.0) - ob_free_), 6) / ob_bin_
                )
            )
            st_t = lambda i: (
                int(
                    math.ceil(
                        round(max(0.0, float(sample_scores[i].get("self_max_mm", 0.0) or 0.0) - sf_free_), 6) / sf_bin_
                    )
                )
                + int(
                    math.ceil(
                        round(max(0.0, float(sample_scores[i].get("shoulder_ex_max_deg", 0.0) or 0.0) - sh_free_), 6)
                        / sh_bin_
                    )
                )
                + ob_u_(i)
            )
            key3_ = key_sel_
            st_lab_ = f"arm in own body beyond {sf_free_:g} mm (per {sf_bin_:g}) + shoulder twist beyond {sh_free_:g} deg (per {sh_bin_:g})"
            bf_ix_ = next((k_ for (k_, nm_) in enumerate(tiers_sel_) if str(nm_).startswith("body first")), None)
            if bf_ix_ is not None:
                key_sel_ = lambda i: key3_(i)[:bf_ix_] + (key3_(i)[bf_ix_] + st_t(i),) + key3_(i)[bf_ix_ + 1 :]
                tiers_sel_ = (
                    tiers_sel_[:bf_ix_] + [str(tiers_sel_[bf_ix_]) + " + " + st_lab_] + tiers_sel_[bf_ix_ + 1 :]
                )
            else:
                key_sel_ = lambda i: key3_(i)[:1] + (st_t(i),) + key3_(i)[1:]
                tiers_sel_ = tiers_sel_[:1] + [st_lab_] + tiers_sel_[1:]
        if a.role != "plan":
            cg_t = lambda i: int(
                float(sample_scores[i].get("walk_dip_cm", 0.0) or 0.0) > 10.0
                and int(sample_scores[i].get("walk_crouch_frames", 0) or 0) >= 10
            )
            key4_ = key_sel_
            key_sel_ = lambda i: key4_(i)[:1] + (cg_t(i),) + key4_(i)[1:]
            tiers_sel_ = (
                tiers_sel_[:1]
                + ["crouched walk-up (dip > 10 cm, both knees > 40 deg on >= 10 frames)"]
                + tiers_sel_[1:]
            )
        floor_all_invalid_ = False
        if a.role != "plan":
            fv_t = lambda i: int(int(sample_scores[i].get("body_floor_frames", 0) or 0) >= 5)
            floor_all_invalid_ = all((fv_t(i) for i in range(n_samples)))
            if not floor_all_invalid_:
                key5_ = key_sel_
                key_sel_ = lambda i: key5_(i)[:1] + (fv_t(i),) + key5_(i)[1:]
                tiers_sel_ = (
                    tiers_sel_[:1]
                    + [f"through the floor (>= 5 frames of a body vertex deeper than {BODY_FLOOR_MM:g} mm)"]
                    + tiers_sel_[1:]
                )
        ix_ht_ = None
        if getattr(a, "select_hold_trunk", "off") == "on" and getattr(e, "bimanual", None):
            sg_ = e.bimanual["plan"]["segments"]
            (ha_, hb_, hk_) = (int(sg_["strokes"][0][0]), int(sg_["strokes"][-1][1]), int(sg_["reach_cap"][1]))
            (ht_free_, ht_bin_) = (float(a.select_hold_trunk_free), max(float(a.select_hold_trunk_bin), 1e-06))
            ht_d_ = []
            for o_ in outs:
                (go_, bp_) = to_subject(
                    e, {k: np.asarray(o_[k], np.float32) for k in ("global_orient", "body_pose", "pelvis")}, dvec
                )[:2]
                Rc_ = R.from_rotvec(np.asarray(go_, np.float64))
                for j_ in (2, 5, 8):
                    Rc_ = Rc_ * R.from_rotvec(np.asarray(bp_, np.float64).reshape(-1, 21, 3)[:, j_])
                tl_ = np.degrees(np.arccos(np.clip(Rc_.apply([0.0, 1.0, 0.0])[:, 1], -1.0, 1.0)))
                ht_d_.append(float(tl_[ha_ : hb_ + 1].mean() - tl_[hk_]))
            ht_t = lambda i: int(math.ceil(round(max(0.0, ht_d_[i] - ht_free_), 6) / ht_bin_))
            ix_ht_ = 1 + max(
                (
                    i_
                    for (i_, t_) in enumerate(tiers_sel_)
                    if any((w_ in str(t_) for w_ in ("wrist far", "through the floor", "crouched")))
                )
            )
            keyht_ = key_sel_
            key_sel_ = lambda i: keyht_(i)[:ix_ht_] + (ht_t(i),) + keyht_(i)[ix_ht_:]
            tiers_sel_ = (
                tiers_sel_[:ix_ht_]
                + [f"hold trunk (chest drift over the strokes beyond {ht_free_:g} deg, per {ht_bin_:g})"]
                + tiers_sel_[ix_ht_:]
            )
        best = min(range(n_samples), key=key_sel_)
        if a.role != "plan":
            sp_ = [wrist_spin_frames(o_, side, max(int(f_s) - 25, 0), int(f_c)) for o_ in outs]
            ix_sp_ = 3 + int(ix_ht_ is not None and ix_ht_ <= 3)
            key6_ = key_sel_
            key_sel_ = lambda i: key6_(i)[:ix_sp_] + (int(sp_[i] >= SPIN_FRAMES),) + key6_(i)[ix_sp_:]
            tiers_sel_ = (
                tiers_sel_[:ix_sp_]
                + [f"wrist spin (> {SPIN_DEG:g} deg / frame on >= {SPIN_FRAMES} frames)"]
                + tiers_sel_[ix_sp_:]
            )
            best = min(range(n_samples), key=key_sel_)
        bq_rows_ = None
        if a.role != "plan":
            try:
                import fulldexart.body_motion.motion_checks as BQ_

                bq_rows_ = []
                for o_ in outs:
                    with torch.no_grad():
                        Jq_ = (
                            e.nfk(
                                torch.tensor(np.asarray(o_["global_orient"], np.float32)),
                                torch.tensor(np.asarray(o_["body_pose"], np.float32).reshape(-1, 21, 3)),
                            )
                            .numpy()
                            .astype(np.float64)
                        )
                    Jq_ = Jq_ + np.asarray(o_["pelvis"], np.float64)[:, None]
                    bq_rows_.append(
                        BQ_.flags(np.stack([Jq_[..., 0], Jq_[..., 2], -Jq_[..., 1]], -1), f_s, f_c, f_o, side)
                    )
                    gt_ = BQ_.gait(
                        np.stack([Jq_[..., 0], Jq_[..., 2], -Jq_[..., 1]], -1),
                        f_s,
                        flight=sample_scores[len(bq_rows_) - 1].get("walk_flight_frames"),
                    )
                    bq_rows_[-1]["fail"] = list(bq_rows_[-1]["fail"]) + gt_["fail"]
                    bq_rows_[-1]["gait"] = gt_
                ix_bq_ = 1 + max(
                    (
                        i_
                        for (i_, t_) in enumerate(tiers_sel_)
                        if any((w_ in str(t_) for w_ in ("wrist far", "through the floor", "crouched", "wrist spin")))
                    )
                )
                key7_ = key_sel_
                key_sel_ = lambda i: key7_(i)[:ix_bq_] + (len(bq_rows_[i]["fail"]),) + key7_(i)[ix_bq_:]
                tiers_sel_ = (
                    tiers_sel_[:ix_bq_]
                    + ["body QC on the raw sample (Q17, Q18, Q19, walk bounce: flags failed)"]
                    + tiers_sel_[ix_bq_:]
                )
                best = min(range(n_samples), key=key_sel_)
                key8_ = key_sel_
                key_sel_ = lambda i: (
                    key8_(i)[: ix_bq_ + 1]
                    + (int((bq_rows_[i].get("gait") or {}).get("soft", 0)),)
                    + key8_(i)[ix_bq_ + 1 :]
                )
                tiers_sel_ = (
                    tiers_sel_[: ix_bq_ + 1] + ["first step past people's upper range"] + tiers_sel_[ix_bq_ + 1 :]
                )
                best = min(range(n_samples), key=key_sel_)
                print(f"{e.key}: sample {best} of {n_samples} chosen", flush=True)
            except Exception as exc_:
                bq_rows_ = None
                print(f"not computed: the body checks ({type(exc_).__name__}: {exc_})", flush=True)
        (guard_rows_, all_fail_) = (None, [])
        if a.role != "plan":
            (guard_rows_, guard_bad_) = sample_guard(outs, sample_scores)
            try:
                ks_ = [key_sel_(i) for i in range(n_samples)]
                all_fail_ = [
                    str(t_)
                    for (t_i_, t_) in enumerate(list(tiers_sel_)[:5])
                    if (
                        "wrist far" in str(t_)
                        or "floor" in str(t_)
                        or "crouched" in str(t_)
                        or ("spin" in str(t_))
                        or ("body QC" in str(t_))
                    )
                    and min((float(k_[t_i_]) for k_ in ks_)) > 0
                ]
            except Exception:
                all_fail_ = []
            sd_g_ = e.base / e.run / a.out_run
            sd_g_.mkdir(parents=True, exist_ok=True)
            if len(guard_bad_) == n_samples:
                why_g_ = sorted({w_ for r_ in guard_rows_ for w_ in r_["why"]})
                (sd_g_ / "guard_failed.json").write_text(json.dumps(dict(why=why_g_, samples=guard_rows_)), encoding="utf-8")
                raise BodyMotionStop("invalid_samples", dict(reasons=why_g_, samples=guard_rows_))
            if guard_bad_:
                best = min([i for i in range(n_samples) if i not in guard_bad_], key=key_sel_)
            (sd_g_ / "validity.json").write_text(
                json.dumps(
                    dict(
                        all_fail=all_fail_,
                        guard_invalid=guard_bad_,
                        samples=guard_rows_,
                        chosen=int(best),
                        body_qc=bq_rows_,
                    )
                ), encoding="utf-8"
            )
            if all_fail_:
                print(
                    f"{e.key}: every sample misses a check ({all_fail_}); the best one is kept, the checks are in validity.json",
                    flush=True,
                )
        sub = [
            to_subject(e, {k: np.asarray(o_[k], np.float32) for k in ("global_orient", "body_pose", "pelvis")}, dvec)
            for o_ in outs
        ]
        sd = e.base / e.run / a.out_run
        sd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            sd / "samples.npz",
            global_orient=np.stack([x[0] for x in sub]),
            body_pose=np.stack([x[1] for x in sub]),
            transl=np.stack([x[2] for x in sub]),
            chosen=int(best),
            dvec=np.asarray(dvec, np.float32),
            scores_json=np.array(
                json.dumps([{k: v for (k, v) in sc.items() if k != "per_frame_mm"} for sc in sample_scores])
            ),
        )
        conditions["chosen_sample"] = int(best)
        conditions["sample_select"] = dict(rule="motion", pen_mm=8.0)
        try:
            conditions["sample_select"]["key"] = [float(x) for x in key_sel_(best)]
            conditions["sample_select"]["tiers"] = list(tiers_sel_)
            conditions["sample_select"]["floor_all_invalid"] = floor_all_invalid_
            conditions["sample_select"]["all_fail"] = list(all_fail_)
        except Exception:
            pass
        conditions["sample_penetration"] = [
            {k: v for (k, v) in sc.items() if k != "per_frame_mm"} for sc in sample_scores
        ]
    else:
        best = 0
        if reused is not None:
            c0 = reused.get("conditions") or {}
            for k in ("chosen_sample", "sample_select", "sample_penetration"):
                if k in c0:
                    conditions[k] = c0[k]
            if c0.get("sample_penetration") and c0.get("chosen_sample") is not None:
                sample_scores = [c0["sample_penetration"][int(c0["chosen_sample"])]]
            kwargs = dict(reused.get("kwargs") or {})
    out = outs[best]
    if a.role != "plan":
        dvec = pose_dvec(e, out)
    if a.role != "plan" and reused is None:
        (out, uf_info) = arm_unflip(e, out, f_s, f_c, f_o, F, hold=3 if a.role == "body" else 12)
        conditions["arm_unflip"] = uf_info
        if uf_info:
            dvec = pose_dvec(e, out)
    if a.role != "plan":
        (bp_g_, g_info_) = arm_gauge_apply(e, out["body_pose"], f_c)
        out = dict(out, body_pose=bp_g_)
        conditions["arm_twist_gauge"] = g_info_
    call_dir = e.base / e.run / a.out_run
    call_dir.mkdir(parents=True, exist_ok=True)
    save_call(call_dir / "prior_call.pkl", e, a, bw, kwargs, out, stats)
    print(
        f"{e.key}: {F} frames: walk {f_s}, reach {Fa}, manipulation {n}, release {Fr} ({time.time() - t0:.0f} s)",
        flush=True,
    )
    seq = {k: np.array(out[k], np.float32) for k in ("global_orient", "body_pose", "pelvis")}
    import fulldexart.body_motion.key_poses as GK_toes

    bp_ = seq["body_pose"].reshape(F, 21, 3)
    bp_[:, [9, 10]] = GK_toes.run_toes(e)
    seq["body_pose"] = bp_.reshape(seq["body_pose"].shape)
    settle_ = int(getattr(a, "end_settle", 0) or 0)
    if settle_ > 0 and F - 1 - f_o >= 4:
        seq = settle_release(seq, f_o, F, settle_, hold=int(getattr(a, "end_still", 0) or 0))
        F = F + settle_
        Fr = Fr + settle_
        dvec = np.concatenate([np.asarray(dvec, np.float64), np.full(settle_, float(np.asarray(dvec)[-1]))])
        conditions["end_settle"] = dict(
            frames=settle_, release_frames_generated=int(Fr - settle_), release_frames=int(Fr)
        )
    segments = dict(walk=(0, f_s), reach=(f_s, f_c), manipulation=(f_c, f_o), release=(f_o, F - 1))
    audit = PM.prefill_audit(e, out, wrists, side)
    audit.update(prefill_detail(e, out, wrists, side, feet, bw.get("keyframes"), bw.get("head"), bw.get("gaze_target")))
    if getattr(a, "hold_upright", ""):
        import fulldexart.pipeline.plans.hold_upright as HU_

        conditions["hold_trunk"] = HU_.trunk_up(e, a, seq, f_c)
    gen_head_ = np.asarray(seq["body_pose"], np.float64).reshape(-1, 21, 3)[:, [11, 14]].copy()
    if a.role != "plan" and bw.get("gaze_target") is not None:
        try:
            (gp_target, gp_end, gp_hold_end, gp_above) = (bw["gaze_target"], f_c, False, 0.0)
            if getattr(e, "bimanual", None) is not None:
                import fulldexart.pipeline.plans.bottle_episode as BE_

                (gp_target, gp_end) = BE_.gaze_targets(e, bw["gaze_target"], F, f_c)
                gp_hold_end = bool((e.bimanual.get("motion") or {}).get("look_to_end"))
                gp_above = float((e.bimanual.get("motion") or {}).get("look_above_deg") or 0.0)
            elif getattr(a, "hold_upright", ""):
                import fulldexart.pipeline.plans.hold_upright as HU_

                (gp_target, gp_end, conditions["hold_look"]) = HU_.gaze_targets(e, a, bw, F, f_c, f_o)
            elif a.role == "cosimulation":
                with torch.no_grad():
                    Jg_ = (
                        e.nfk(
                            torch.tensor(np.asarray(seq["global_orient"], np.float32).reshape(-1, 3)),
                            torch.tensor(np.asarray(seq["body_pose"], np.float32).reshape(-1, 21, 3)),
                        )
                        .numpy()
                        .astype(np.float64)
                    )
                Jg_ = Jg_ + np.asarray(seq["pelvis"], np.float64).reshape(-1, 3)[:, None]
                tg0_ = np.asarray(bw["gaze_target"], np.float64).reshape(3)
                gp_target = np.repeat(tg0_[None], F, 0)
                gp_end = F - 2
            ease_gp = (
                (f_o, F - 1 - int(getattr(a, "end_still", 0) or 0))
                if a.role == "cosimulation" or getattr(a, "hold_upright", "")
                else None
            )
            (seq["body_pose"], gp_info) = gaze_post_pitch(
                e,
                a,
                prior,
                seq,
                gp_target,
                gp_end,
                dev,
                pct_gate=99.0,
                mode="look",
                eye_deg=0.0 if a.role != "cosimulation" else 30.0,
                ease_out=ease_gp,
                hold_end=gp_hold_end,
                above_deg=gp_above,
                eye_share=0.0 if a.role != "cosimulation" else 0.35,
                neck_max=0.0 if a.role != "cosimulation" else 35.0,
                eye_phase=(f_s - 8, f_c - 8) if a.role == "cosimulation" else None,
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            gp_info = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
        conditions["gaze_post"] = gp_info
    (go, bp, tl) = to_subject(e, seq, dvec)
    (act, oth) = (f"{side}_hand_pose", f"{other}_hand_pose")
    hands = {act: np.zeros((F, 45), np.float32), oth: np.zeros((F, 45), np.float32)}
    (s_a, c_a, o_a) = (e.seed[act], e.K[0][act], e.K[1][act])
    (s_o, c_o, o_o) = (e.seed[oth], e.K[0][oth], e.K[1][oth])

    def hblend(p_, q_, w_):
        from scipy.spatial.transform import Rotation as R_, Slerp as S_

        (p3, q3) = (np.asarray(p_, np.float64).reshape(15, 3), np.asarray(q_, np.float64).reshape(15, 3))
        out_ = np.stack(
            [S_([0.0, 1.0], R_.from_rotvec(np.stack([p3[j], q3[j]])))([float(w_)]).as_rotvec()[0] for j in range(15)]
        )
        return out_.reshape(45).astype(np.float32)

    (pre_c, pre_o) = (hblend(s_a, c_a, 0.5), hblend(s_a, o_a, 0.5))
    k_seq = 0 if a.role == "plan" else 12
    for f in range(F):
        if f <= f_s:
            (hands[act][f], hands[oth][f]) = (s_a, s_o)
        elif f <= f_c and k_seq > 0:
            g = f - f_s
            if g <= Fa - 1 - k_seq:
                hands[act][f] = s_a
            else:
                w = smoothstep((g - (Fa - 1 - k_seq)) / k_seq)
                hands[act][f] = hblend(s_a, c_a, w)
            w = smoothstep(g / (Fa - 1))
            hands[oth][f] = hblend(s_o, c_o, w)
        elif f <= f_c:
            g = f - f_s
            if g <= Fa - 1 - n_ap:
                w = smoothstep(g / (Fa - 1 - n_ap))
                hands[act][f] = hblend(s_a, pre_c, w)
            else:
                w = smoothstep((g - (Fa - 1 - n_ap)) / n_ap)
                hands[act][f] = hblend(pre_c, c_a, w)
            w = smoothstep(g / (Fa - 1))
            hands[oth][f] = hblend(s_o, c_o, w)
        elif f <= f_o:
            w = (f - f_c) / (f_o - f_c)
            hands[act][f] = hblend(c_a, o_a, w)
            hands[oth][f] = hblend(c_o, o_o, w)
        elif k_seq > 0:
            g = f - f_o
            if a.role != "plan":
                loose = hblend(o_a, s_a, 0.35)
                if g <= k_seq:
                    hands[act][f] = hblend(o_a, loose, smoothstep(g / k_seq))
                else:
                    hands[act][f] = hblend(loose, s_a, smoothstep((g - k_seq) / max(Fr - 1 - k_seq, 1)))
            elif g <= k_seq:
                w = smoothstep(g / k_seq)
                hands[act][f] = hblend(o_a, s_a, w)
            else:
                hands[act][f] = s_a
            w = smoothstep(g / (Fr - 1))
            hands[oth][f] = hblend(o_o, s_o, w)
        else:
            g = f - f_o
            if g <= n_ap:
                w = smoothstep(g / n_ap)
                hands[act][f] = hblend(o_a, pre_o, w)
            else:
                w = smoothstep((g - n_ap) / (Fr - 1 - n_ap))
                hands[act][f] = hblend(pre_o, s_a, w)
            w = smoothstep(g / (Fr - 1))
            hands[oth][f] = hblend(o_o, s_o, w)
    if bw.get("layout") is not None and int(f_c) == 0:
        (hands[act][0], hands[oth][0]) = (c_a, c_o)

    def release_hands(o_start):
        H_hold = 0 if a.role != "cosimulation" else 6
        loose_ = hblend(o_start, s_a, 0.35 if a.role != "cosimulation" else 0.6)
        pre_o_ = hblend(s_a, o_start, 0.5)
        for f in range(f_o + 1, F):
            if f - f_o <= H_hold:
                hands[act][f] = o_start
                continue
            g = f - f_o - H_hold
            if k_seq > 0:
                if a.role != "plan":
                    hands[act][f] = (
                        hblend(o_start, loose_, smoothstep(g / k_seq))
                        if g <= k_seq
                        else hblend(loose_, s_a, smoothstep((g - k_seq) / max(Fr - 1 - k_seq, 1)))
                    )
                else:
                    hands[act][f] = hblend(o_start, s_a, smoothstep(g / k_seq)) if g <= k_seq else s_a
            else:
                hands[act][f] = (
                    hblend(o_start, pre_o_, smoothstep(g / n_ap))
                    if g <= n_ap
                    else hblend(pre_o_, s_a, smoothstep((g - n_ap) / (Fr - 1 - n_ap)))
                )

    if getattr(e, "bimanual", None) is not None:
        import fulldexart.pipeline.plans.bottle_episode as BE_

        conditions["bimanual_fingers"] = BE_.close_hand_fingers(e, hands, hblend)
    if getattr(e, "receive", None) is not None:
        import fulldexart.pipeline.plans.receive_hand as RH_

        conditions["receive_fingers"] = RH_.fingers(e, hands, hblend)
    (lh, rh) = (hands["left_hand_pose"], hands["right_hand_pose"])
    mk = lambda: [
        dict(global_orient=go[f], body_pose=bp[f], transl=tl[f], left_hand_pose=lh[f], right_hand_pose=rh[f])
        for f in range(F)
    ]
    W = e.model.lbs_weights.detach()
    hand_only = torch.nonzero(W[torch.as_tensor(e.rid, device=dev).long()][:, :20].sum(1) <= 0.01).flatten()
    ho = hand_only.cpu().numpy()
    (Vc, Vo) = (e.K[0]["smplx_vertices"][e.rid], e.K[1]["smplx_vertices"][e.rid])
    Minv_end = np.linalg.inv(e.M[-1])
    tg = np.array(
        [
            (1 - t / (n - 1)) * (Vc @ e.M[t][:3, :3].T + e.M[t][:3, 3])
            + t / (n - 1) * (Vo @ (e.M[t] @ Minv_end)[:3, :3].T + (e.M[t] @ Minv_end)[:3, 3])
            for t in range(n)
        ],
        np.float32,
    )
    if getattr(e, "ik_targets", None) is not None:
        tg = np.asarray(e.ik_targets, np.float32)
    sl = slice(f_c, f_o + 1)
    (V_raw, _) = e.fk(mk())
    err_raw = np.linalg.norm(V_raw[sl][:, e.rid][:, ho] - tg[:, ho], axis=-1) * 1000
    ik_info = None
    ik_scene_g = None
    ik_room = None
    if a.role != "plan":
        try:
            from fulldexart.priors.models.scene import Scene as _Scene

            if object_scene is None:
                object_scene = generator_scene(e, bw, device=dev, room=False)[0]
            ik_scene_g = _Scene(object_scene.parts[:2])
            ik_scene_g.room_only = True
            import fulldexart.scene.scene_environment_collision as SEC_

            ik_room = SEC_.build_environment_field(
                e.E,
                SEC_.swept_bounds(np.asarray(V_raw).reshape(-1, 3), horizontal_pad_m=0.6, vertical_pad_m=0.3),
                device=dev,
                use_cache=True,
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"not computed: the arm IK's scene term ({type(exc).__name__}: {exc})", flush=True)
    _ob_ik_ = None
    if a.role != "plan":
        try:
            if getattr(e, "_ob_setup", None) is None:
                e._ob_setup = obj_body_setup(e, f_c, int(bw["n"]))
            _ob_ik_ = e._ob_setup
        except Exception as exc:
            print(f"not computed: the arm IK's object-in-body term ({type(exc).__name__}: {exc})", flush=True)
    _ip_ik_ = None
    if float(getattr(a, "ik_idle_part", 0.0) or 0.0) > 0 and getattr(e, "bimanual", None) is None:
        try:
            k_ip_ = (int(f_c), int(bw["n"]), int(len(go)))
            if getattr(e, "_ip_setup", None) is None or e._ip_setup[0] != k_ip_:
                e._ip_setup = (
                    k_ip_,
                    idle_part_setup(
                        e,
                        f_c,
                        int(bw["n"]),
                        len(go),
                        pad=max(0.03, float(getattr(a, "ik_idle_part_margin", 0.01) or 0.01) + 0.01),
                    ),
                )
            _ip_ik_ = e._ip_setup[1]
            conditions["ik_idle_part"] = (_ip_ik_ or {}).get("info") or dict(skipped="no moving part")
        except Exception as exc:
            import traceback

            traceback.print_exc()
            conditions["ik_idle_part"] = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
            print(f"not computed: the arm IK's idle-arm term ({type(exc).__name__}: {exc})", flush=True)
    _rsup_ = None
    if float(getattr(a, "ik_release_support", 0.0) or 0.0) > 0:
        try:
            import fulldexart.pipeline.plans.release_support as RSUP_m

            W_rs = e.model.lbs_weights.detach().cpu().numpy()
            palm_rs = W_rs[np.asarray(e.rid, int)][:, PM.WRIST_JOINT[side]] > 0.9
            _rsup_ = RSUP_m.support_columns(
                e.E,
                np.asarray(tg, np.float64)[-1][palm_rs].mean(0),
                margin_h=float(getattr(a, "ik_release_support_margin_h", 0.015)),
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            print(f"not computed: the arm IK's support term ({type(exc).__name__}: {exc})", flush=True)
    (bp_new, ik_info) = arm_ik_smooth(
        e,
        go,
        bp,
        tl,
        lh,
        rh,
        tg,
        hand_only,
        f_c,
        f_o,
        prior=prior,
        approach=None,
        lr_anneal=0 if a.role == "plan" else 150,
        keep_spread=(f_s, max(f_c - f_s, 1)) if a.role == "cosimulation" else None,
        keep_palm=a.role == "cosimulation",
        grasp_hold=0,
        grasp_arrive=0 if a.role == "plan" else 8,
        spine_mult=0.0,
        head_mult=float(getattr(a, "ik_scene_head", 0.0) or 0.0),
        head_near=0.0 if a.role == "plan" else 0.03,
        head_hz=2.0,
        trunk_own=getattr(a, "ik_trunk_own", "off") == "on",
        arrive_mode="fixed" if a.role == "plan" else "reach",
        reach_start=f_s,
        collar_mult=1.0,
        arrive_round=0.0,
        arrive_hold=0,
        arrive_slide=_arrive_slide_of(a),
        wrist_dev_mult=1.0 if a.role != "cosimulation" else 5.0,
        trace=None,
        go_z=seq["global_orient"],
        h=seq["pelvis"][:, 2],
        steps=500,
        w_prior=0.5,
        w_vel=1500.0,
        w_keep=1.0,
        w_hand=25.0,
        w_self=0.0 if a.role == "plan" else 25.0,
        taper=0,
        w_jerk=0.0 if a.role == "plan" else 10000.0,
        release_hold=0 if a.role == "plan" else 3 if a.role == "body" else 12,
        jerk_arms="active",
        scene_g=ik_scene_g,
        d_g=float(np.median([e.d_seed, e.d_closed, e.d_open])),
        scene_room=ik_room,
        release_plateau=int((0 if a.role == "plan" else 4 if a.role == "body" else 6) or 0),
        w_scene=0.0 if a.role == "plan" else 1000.0,
        scene_hold_ramp=0 if a.role == "plan" else 12,
        scene_hold_parts="all",
        scene_mode="sum" if a.role == "plan" else "mean",
        w_speed=0.0 if a.role == "plan" else 10000.0,
        w_acc_cap=0.0 if a.role == "plan" else 10.0,
        w_wrist_band=0.0 if a.role == "plan" else 1000.0,
        wrist_total=False,
        wrist_band=None,
        wrist_band_frames="off_manip" if a.role == "plan" else "all",
        w_wrist_comfort=0.0,
        w_shoulder_band=0.0 if a.role == "plan" else 1000.0,
        hand_tube_deg=0.0,
        obj_head_w=0.0,
        retime_world=False,
        w_wrist_prior=0.0 if a.role == "plan" else 150.0,
        wrist_prior_manip=0.25 if a.role == "plan" else 0.0,
        wrist_prior_p0=0.6,
        wrist_prior_dps=150.0,
        wrist_prior_hold=0 if a.role == "plan" else 4,
        w_wrist_people=0.0 if a.role == "plan" else 30.0,
        reach_rot=0.0 if a.role == "plan" else 1.0,
        w_arm_people=0.0 if a.role == "plan" else 30.0,
        cap_ramp=0 if a.role == "plan" else 12,
        w_hand_rot=0.0 if a.role == "plan" else 30000.0,
        obj_body=_ob_ik_,
        w_obj=0.0 if a.role == "plan" else 25.0,
        w_release_room=float(getattr(a, "ik_release_room", 0.0) or 0.0),
        release_room_margin=float(getattr(a, "ik_release_room_margin", 0.02)),
        w_release_support=float(getattr(a, "ik_release_support", 0.0) or 0.0),
        release_support=_rsup_,
        release_support_margin=float(getattr(a, "ik_release_support_margin", 0.02)),
        idle_part=_ip_ik_,
        w_idle=float(getattr(a, "ik_idle_part", 0.0) or 0.0),
        idle_margin=float(getattr(a, "ik_idle_part_margin", 0.01) or 0.01),
        idle_ramp=8,
    )
    bp[:] = bp_new
    if a.role != "plan":
        (bp[:], ik_info["arm_twist_gauge"]) = arm_gauge_apply(e, bp, f_c)
        if getattr(e, "bimanual", None) is None:
            (bp[:], rt_info_) = arm_route_apply(e, bp, f_c, f_o)
            if rt_info_:
                ik_info["arm_twist_route"] = rt_info_
                (bp[:], _g_rt_) = arm_gauge_apply(e, bp, f_c)
    if getattr(e, "bimanual", None) is not None:
        import fulldexart.pipeline.plans.bottle_episode as BE_

        (bp_b2_, ik2_) = BE_.second_arm_ik(e, a, go, bp, tl, lh, rh, prior, seq, arm_ik_smooth)
        bp[:] = bp_b2_
        conditions["bimanual_second_ik"] = {
            k_: v_ for (k_, v_) in ik2_.items() if k_ in ("hand_error_mm", "joint_change_max_deg")
        }
    if getattr(e, "receive", None) is not None:
        import fulldexart.pipeline.plans.receive_hand as RH_

        (bp_r_, ikr_) = RH_.second_arm_ik(e, a, go, bp, tl, lh, rh, prior, seq, arm_ik_smooth)
        bp[:] = bp_r_
        conditions["receive_second_ik"] = {
            k_: v_ for (k_, v_) in ikr_.items() if k_ in ("hand_error_mm", "joint_change_max_deg")
        }
    if a.role == "cosimulation":
        sim_dir = e.base / e.run / a.out_run / "hand_sim"
        mark_("before_hand_loop")
        hl_info = hand_loop_interleave(e, a, go, bp, tl, lh, rh, side, simulation, dev, sim_dir, f_c)
        mark_("hand_loop")
        (bp[:], g_hl_) = arm_gauge_apply(e, bp, f_c)
        fz_ = sim_dir / "follow.npz"
        hp_sim = sim_dir / "grasp_path.npz"
        e.follow_npz = fz_
        zfa_ = np.load(fz_, allow_pickle=True)
        if "is_approach" in zfa_.files and np.asarray(zfa_["is_approach"], bool).any():
            sel_a_ = np.asarray(zfa_["is_approach"], bool)
            frs_a_ = np.asarray(zfa_["frames"])[sel_a_].astype(int)
            mean_a_ = (
                (e.model.right_hand_mean if side == "right" else e.model.left_hand_mean)
                .detach()
                .cpu()
                .numpy()
                .reshape(45)
            )
            for f_, h_ in zip(frs_a_, (np.asarray(zfa_["hand_pose"], np.float64)[sel_a_] - mean_a_).astype(np.float32)):
                if 0 <= f_ < f_c:
                    hands[act][f_] = h_
            e.approach_sim = [int(frs_a_[0]), int(frs_a_[-1]) + 1]
            hl_info["approach_sim"] = dict(frames=e.approach_sim)
        (q0_pl_, s_pl_) = (None, None)
        try:
            v_pl_ = np.array([float(f_.get("value", 0.0)) for f_ in e.art_frames])
            if len(v_pl_):
                q0_pl_ = float(v_pl_[0])
                d_pl_ = v_pl_ - q0_pl_
                k_pl_ = int(np.argmax(np.abs(d_pl_)))
                s_pl_ = (1.0 if d_pl_[k_pl_] >= 0.0 else -1.0) if abs(d_pl_[k_pl_]) > 1e-09 else None
        except Exception as exc_:
            print(f"not computed: the planned joint frame ({type(exc_).__name__}: {exc_})", flush=True)
        hl_info["path"] = sim_to_grasp_path(fz_, e.hand_path_file, hp_sim, side, q0=q0_pl_, sign=s_pl_)
        e.hand_path_file = str(hp_sim)
        (v_end_, presc_end_) = apply_part_motion_from_path(e, hp_sim, f0=f_c)
        hl_info["part_value_end"] = round(v_end_, 4)
        hl_info["authored_value_end"] = round(presc_end_, 4)
        zf_ = np.load(fz_, allow_pickle=True)
        keep_ = ~np.asarray(zf_["is_release"], bool) if "is_release" in zf_.files else np.ones(len(zf_["frames"]), bool)
        if "is_approach" in zf_.files:
            keep_ &= ~np.asarray(zf_["is_approach"], bool)
        frs_ = np.asarray(zf_["frames"])[keep_].astype(int)
        mean_ = (
            (e.model.right_hand_mean if side == "right" else e.model.left_hand_mean).detach().cpu().numpy().reshape(45)
        )
        hp_s_ = (np.asarray(zf_["hand_pose"], np.float64)[keep_] - mean_).astype(np.float32)
        if len(frs_):
            for f_, h_ in zip(frs_, hp_s_):
                if f_c <= f_ <= f_o:
                    hands[act][f_] = h_
            for f_ in range(int(frs_[-1]) + 1, f_o + 1):
                hands[act][f_] = hp_s_[-1]
            release_hands(hp_s_[-1])
            hl_info["release_from_sim"] = dict(
                frames=[int(frs_[0]), int(frs_[-1])],
                release_start_change_rad=round(float(np.abs(hp_s_[-1] - e.K[1][act]).max()), 3),
            )
            if "is_release" in zf_.files and np.asarray(zf_["is_release"], bool).any():
                sel_r_ = np.asarray(zf_["is_release"], bool)
                frs_r_ = np.asarray(zf_["frames"])[sel_r_].astype(int)
                hp_r_ = (np.asarray(zf_["hand_pose"], np.float64)[sel_r_] - mean_).astype(np.float32)
                for f_, h_ in zip(frs_r_, hp_r_):
                    if f_o < f_ < F:
                        hands[act][f_] = h_
                f_st_ = int(frs_r_[-1]) + 1
                n_rem_ = max(int(Fr) - (f_st_ - f_o), 8)
                for f_ in range(f_st_, F):
                    hands[act][f_] = hblend(hp_r_[-1], s_a, smoothstep(min(1.0, (f_ - f_st_ + 1) / n_rem_)))
                hl_info["release_follow_sim"] = dict(frames=[int(frs_r_[0]), int(frs_r_[-1])], relax_frames=int(n_rem_))
        seat_ = Path(bundle) / "seat.json"
        grid_ = seat_.parent / json.loads(seat_.read_text(encoding="utf-8"))["grid"]
        try:
            tgt_h_ = hands[act][f_c].copy()
            f_ac_ = f_c
            if getattr(e, "approach_sim", None):
                f_ac_ = int(e.approach_sim[0])
                tgt_h_ = np.asarray(hands[act][f_ac_], np.float32).copy()
            ac_ = approach_close_capped(e, go, bp, tl, hands, act, side, f_s, f_ac_, s_a, tgt_h_, grid_, hblend)
            ac_["grid_bundle"] = seat_.parent.name
            K_gc = 0 if getattr(e, "approach_sim", None) else 12
            if K_gc > 0:
                h_prev_ = np.asarray(hands[act][f_c - 1], np.float32).copy()
                for j_ in range(K_gc):
                    if f_c + j_ <= f_o:
                        hands[act][f_c + j_] = hblend(h_prev_, hands[act][f_c + j_], smoothstep((j_ + 1) / (K_gc + 1)))
                ac_["grasp_close_frames"] = K_gc
        except Exception as exc:
            ac_ = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
        hl_info["approach_close"] = ac_
        conditions["hand_loop"] = hl_info
    if a.role != "plan":
        try:
            import zlib as _zl
            import fulldexart.body_motion.look as BLK_

            bim_ = getattr(e, "bimanual", None) is not None and (e.bimanual.get("motion") or {}).get("look_part")
            if bw.get("gaze_target") is None or (getattr(e, "bimanual", None) is not None and (not bim_)):
                raise RuntimeError("only for the look at the part in one-handed episodes")
            (_, J0_) = e.fk(mk())
            J0_ = np.asarray(J0_, np.float64)
            Ms_ = np.asarray(e.M, np.float64)
            n_m_ = len(Ms_)
            part_T_ = np.stack([Ms_[int(np.clip(f_ - f_c, 0, n_m_ - 1))] for f_ in range(F)])
            old_tg_ = np.asarray(e.to_y(np.asarray(bw["gaze_target"], np.float64).reshape(3)), np.float64)
            seg_l = dict(
                walk=[0, int(f_s)],
                reach=[int(f_s), int(f_c)],
                manipulation=[int(f_c), int(f_o)],
                release=[int(f_o), int(F)],
            )
            seed_l = _zl.crc32(f"{e.key}|{getattr(a, 'seed', 0)}|bm_look".encode()) & 2147483647
            gb_ = gaze_bound_of(a)
            pl_ = dict(
                cone_deg=70.0,
                bound=tuple(gb_) if gb_ else None,
                steep=(0.1, 0.3),
                ease_in=45,
                share_deg=0.0 if a.role != "cosimulation" else 30.0,
                share=0.0 if a.role != "cosimulation" else 0.35,
                neck_max=0.0 if a.role != "cosimulation" else 35.0,
                share_lead=0 if a.role != "cosimulation" else 8,
                share_phase="all" if a.role != "cosimulation" else "walk",
                span="reach" if a.role != "cosimulation" else "all",
                release="hold" if a.role != "cosimulation" else "ease",
                end_still=int(getattr(a, "end_still", 0) or 0),
                neck_share=0.5,
                hold_look=conditions.get("hold_look") or bool(getattr(a, "hold_upright", "")),
            )
            side_l = side
            if bim_:
                import fulldexart.pipeline.plans.bottle_episode as BE_

                (part_T_, old_tg_, side_l, seg_l, pl_) = BE_.look_inputs(e, bw, F, f_s, f_c, part_T_, seg_l, pl_)
            (bp_l, _Hl, _el, _tl, hm_info) = BLK_.apply(
                np.asarray(go, np.float64),
                np.asarray(bp, np.float64),
                J0_,
                part_T_,
                old_tg_,
                side_l,
                seg_l,
                seed_l,
                pl_,
            )
            bp = np.asarray(bp_l, np.float32).reshape(np.shape(bp)).astype(np.asarray(bp).dtype)
            hm_info["seed"] = int(seed_l)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            hm_info = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
        conditions["head_model"] = hm_info
    if a.role != "plan":
        try:
            if getattr(e, "_ob_setup", None) is None:
                e._ob_setup = obj_body_setup(e, f_c, int(bw["n"]))
            (bp, hc_info) = head_clear_guard(
                e,
                lambda b_: [
                    dict(
                        global_orient=go[f], body_pose=b_[f], transl=tl[f], left_hand_pose=lh[f], right_hand_pose=rh[f]
                    )
                    for f in range(F)
                ],
                bp,
                gen_head_,
                F,
                ik_scene_g,
                float(np.median([e.d_seed, e.d_closed, e.d_open])),
                ik_room,
                e._ob_setup,
                dev,
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            hc_info = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
        conditions["head_clear"] = hc_info
    (V, J) = e.fk(mk())
    err = np.linalg.norm(V[sl][:, e.rid][:, ho] - tg[:, ho], axis=-1) * 1000
    deform_info = None
    if a.role != "plan" and getattr(e, "hand_path_file", None):
        (V, deform_info) = deformable_hand(
            e,
            V,
            J,
            e.hand_path_file,
            f_c,
            f_o,
            side,
            palm_edges=True,
            edge_mode="offset",
            edge_project=15,
            ramp_in=0 if getattr(e, "approach_sim", None) else 0 if a.role != "cosimulation" else 12,
            end_full=0 if a.role != "cosimulation" else 6,
        )
        if getattr(e, "follow_npz", None) is not None:
            (V, rel_info_) = paste_release_hand(e, V, J, e.follow_npz, side)
            if rel_info_ is not None:
                deform_info["release_sim"] = rel_info_
            (V, app_info_) = paste_approach_hand(e, V, J, e.follow_npz, side)
            if app_info_ is not None:
                deform_info["approach_sim"] = app_info_
        pin_ = [int(x) for x in [""] if x.strip()]
        if len(pin_) == 2 and pin_[0] + pin_[1] > 0:
            (V, deform_info["release_pin"]) = pin_release_hand(e, V, J, f_o, side, pin_[0], pin_[1])
    o_dir = e.base / e.run / a.out_run
    o_dir.mkdir(parents=True, exist_ok=True)
    z = e.zmeta
    np.savez_compressed(
        o_dir / "manipulation_motion_full.npz",
        body_pose=bp.astype(np.float32),
        global_orient=go.astype(np.float32),
        transl=tl.astype(np.float32),
        left_hand_pose=lh,
        right_hand_pose=rh,
        smplx_vertices=V.astype(np.float32),
        smplx_joints=J.astype(np.float32),
        smplx_faces=e.faces,
        smplx_frame_ids=np.arange(F, dtype=np.int32),
        fps=np.float32(30.0),
        coord_system=np.array("right_handed_yup_v1"),
        backend=np.array("motion_prior"),
        production_betas=e.betas_np,
        native_smplx_hand_json=z["native_smplx_hand_json"],
        active_side=np.array(side),
        segment_boundaries_json=np.array(json.dumps(segments)),
        keyframe_run=np.array(e.run),
    )
    import fulldexart.body_motion.part_motion as PT_

    art = json.loads(PT_.episode_articulation_json(e.E, e.articulation).read_text(encoding="utf-8"))
    fr = e.art_frames
    tail_ = [fr[-1]] * (F - 1 - f_o)
    free_tail_info = None
    if getattr(a, "part_free_tail", "off") == "on" and getattr(e, "follow_npz", None) is not None:
        try:
            (tail_, free_tail_info) = part_free_tail(e, fr, f_o, F, e.follow_npz)
        except Exception as exc:
            free_tail_info = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
    art["frames"] = [dict(f_, frame=i) for (i, f_) in enumerate([fr[0]] * f_c + fr + tail_)]
    art["whole_episode_padding"] = dict(
        walk_and_reach_frames=f_c,
        release_frames=F - 1 - f_o,
        authored_frames=len(fr),
        **{"free_tail": free_tail_info} if free_tail_info is not None else {},
    )
    art["run_timing"] = getattr(e, "manip_timing_info", None)
    (o_dir / "articulation_state.timeline.json").write_text(json.dumps(art), encoding="utf-8")
    layout_rec_ = None
    if bw.get("layout") is not None:
        layout_rec_ = write_layout_clip(
            o_dir,
            e,
            bw["layout"],
            F,
            segments,
            art,
            dict(
                body_pose=bp,
                global_orient=go,
                transl=tl,
                left_hand_pose=lh,
                right_hand_pose=rh,
                smplx_vertices=V,
                smplx_joints=J,
            ),
            z,
            side,
        )
    if getattr(e, "bimanual", None) is not None:
        import fulldexart.pipeline.plans.bottle_episode as BE_

        conditions["bimanual_objects"] = BE_.write_objects(e, o_dir)
    report = dict(
        stance_dir=str(e.base / e.run),
        episode=e.E.name,
        grasp=e.grasp,
        side=side,
        frames=F,
        fps=30.0,
        generator="motion prior, one motion for the whole episode",
        plant=None,
        conditions=conditions,
        segments=segments,
        walk=dict(walk_info, length_m=round(L, 3), speed_m_s=None if a.role == "plan" else 0.6),
        prefill_last_stats=stats,
        prefill_audit=audit,
        ik="smooth",
        hand_error_raw_mm=dict(mean=float(err_raw.mean()), max=float(err_raw.max())),
        hand_error_mm=dict(mean=float(err.mean()), max=float(err.max())),
        prior_sequence={k: v.tolist() for (k, v) in seq.items()},
        dvec=dvec.tolist(),
    )
    if relaxed_info is not None:
        report["relaxed_arms"] = relaxed_info
    if plan_info is not None:
        report["stance_plan"] = plan_info
        report["hand_path"] = plan_info.get("hand_path")
        report["hand_path_final"] = getattr(e, "hand_path_file", None)
        report["generator_options"] = {
            k: v
            if not isinstance(v, dict)
            else {k_: "<Scene: see conditions.scene_collide>" if k_ == "scene" else x for (k_, x) in v.items()}
            for (k, v) in kwargs.items()
        }
    report["foot_slide"] = RM.foot_slide(J, segments)
    report["summary"] = {
        f"foot slide {k} (cm, L/R)": f"{v['left']['slide_cm']}/{v['right']['slide_cm']}"
        for (k, v) in report["foot_slide"].items()
    }
    report["summary"]["hand error before / after IK (mean/max mm)"] = (
        f"{err_raw.mean():.1f}/{err_raw.max():.1f} -> {err.mean():.1f}/{err.max():.1f}"
    )
    if ik_info is not None:
        report["ik_smooth"] = ik_info
    if deform_info is not None:
        report["deformable_hand"] = deform_info
    (hx_raw, hx) = (elbow_hyperextension_deg(seq["body_pose"]), elbow_hyperextension_deg(bp))
    report["elbow_hyperextension"] = dict(
        raw_max_deg=[round(float(x), 1) for x in hx_raw.max(0)],
        final_max_deg=[round(float(x), 1) for x in hx.max(0)],
        final_frames_over_15deg=[int(x) for x in (hx > 15.0).sum(0)],
        order="left, right",
    )
    report["summary"]["elbow hyperextension max (deg, L/R) raw -> final"] = (
        f"{hx_raw.max(0)[0]:.0f}/{hx_raw.max(0)[1]:.0f} -> {hx.max(0)[0]:.0f}/{hx.max(0)[1]:.0f}"
    )
    report["summary"]["walk (m), real-level walk slide (cm, both feet)"] = f"{L:.2f}, {27 * L:.0f}"
    if "gaze_miss_deg" in audit:
        report["summary"]["gaze miss (deg) mean/max"] = (
            f"{audit['gaze_miss_deg']['mean']:.1f}/{audit['gaze_miss_deg']['max']:.1f}"
        )
    if sample_scores is not None:
        report["summary"]["object penetration of the chosen sample (mm) max/p95"] = (
            f"{sample_scores[best]['max_mm']}/{sample_scores[best]['p95_mm']}"
        )
        report["summary"]["scene penetration of the chosen sample (mm) max, frames > 10 mm"] = (
            f"{sample_scores[best].get('scene_max_mm')}, {sample_scores[best].get('scene_frames_over_10mm')}"
        )
    mark_("select_ik_report")
    report["manip_timing"] = getattr(e, "manip_timing_info", None)
    report["timing_s"] = dict(
        tm_,
        total=round(time.time() - t0, 1),
        n_try=4 if a.role == "plan" else 32,
        n_try_max=32,
        refine=4,
        samples=n_samples,
    )
    if layout_rec_ is not None:
        report["layout_fixed"] = layout_rec_
    (o_dir / "prior_motion_report.json").write_text(
        json.dumps(
            report,
            indent=1,
            default=lambda o_: o_.tolist() if hasattr(o_, "tolist") else f"<{type(o_).__name__}: see conditions>",
        ), encoding="utf-8"
    )
    print(f"{e.key}: hand {err.mean():.1f} mm (max {err.max():.1f}) from its target; written to {o_dir}", flush=True)
    RM.process(o_dir, dev, prior, articulation=e.articulation)
    return o_dir


def _options(role, cfg, options):
    """The options of a pass: the pass's own values, the settings of cfg's body_motion section, then `options`."""
    s = (config.load() if cfg is None else cfg).body_motion
    values = dict(samples=s.samples)
    if role != "plan":
        values.update(
            grasp_keyframe="program2",
            manip_timing="human",
            ik_idle_part=s.ik.idle_part_weight,
            ik_idle_part_margin=s.ik.idle_part_margin,
            ik_scene_head=s.ik.head_scene_weight,
            ik_trunk_own="on" if s.ik.trunk_own else "off",
            program_twist=s.key_poses.twist_weight,
        )
    if role == "cosimulation":
        values["release_ahead_frames"] = 58
    a = namespace(_parser(), {**values, **options, "role": role})
    (a.reach_frames, a.release_frames) = (25, 37)
    (a.reach_speed, a.end_settle) = (0.0, 0) if role == "plan" else (0.5, 12)
    (a.end_still, a.walk_frames, a.walk_init_frames) = (0, 0, 0)
    return a


def _result(a, simulation=None, bundle=None):
    """One pass as an explicit result: its folder, or why the motion stops."""
    try:
        run_dir = _generate(a, simulation, bundle)
    except BodyMotionStop as stop:
        return dict(status=stop.status, info=stop.info, run_dir=None)
    return dict(status="ok", run_dir=str(run_dir))


def run(role, cfg=None, **options):
    """One pass of body motion generation. role 'plan': a first draw without key body poses, whose samples seed them; role
    'body': the motion through the key body poses. options: those of _parser by name (stance_dir, hand_path and out_run at
    least); cfg: the pipeline configuration (fulldexart.config.load() when None).

    Returns {'status': 'ok', 'run_dir'}, or why the motion stops: {'status', 'info', 'run_dir': None}.
    """
    if role not in ("plan", "body"):
        raise ValueError(f"role {role!r}: 'plan' or 'body' (the pass with the hand simulation: run_client)")
    return _result(_options(role, cfg, options))


def run_client(server, bundle, cfg=None, **options):
    """The body pass driven by the deformable hand simulation: the stored motion of a body pass (option reuse_output, its run
    name) is followed frame by frame, the arm toward the simulated hand.

    server: the running simulation (hand_simulation.cosimulation.hand_server.start); it is left running. bundle: the
    folder of its inputs. Returns as run.
    """
    if not options.get("reuse_output"):
        raise ValueError("reuse_output: the body pass the simulation follows")
    return _result(_options("cosimulation", cfg, options), _Simulation(server), bundle)


def main(argv=None):
    p = _parser()
    for action in p._actions:  # options that are not given keep the configuration's values
        action.default = argparse.SUPPRESS
        action.help = (action.help or "").removesuffix(" (default: %(default)s)")
    res = run(**vars(p.parse_args(argv)))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
