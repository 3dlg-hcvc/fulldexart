"""The planned stance put into an episode: its hand path, its stances at the start and the end, and the standing poses
there.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R


def _world_rz(e, theta: float) -> np.ndarray:
    from fulldexart.scene.episode_frame import world_to_solver

    W = world_to_solver(e.E)[:3, :3]
    return W @ R.from_euler("z", theta).as_matrix() @ W.T


def _body_heading_of_state(e, s) -> float:
    import fulldexart.scene.hand_comfort_gate as HC
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG

    if not hasattr(e, "_case"):
        (_, e._case, _) = FS._episode_case_bundle(e.E)
    (_, hd) = HC.stance_frame(SFG, e._case, np.asarray(s["smplx_joints"])[:1], s["global_orient"])
    return float(hd)


def _standing_at(e, xy_world, heading, hand_pose_act):
    import fulldexart.body_motion.stance_atlas as SFG

    seed = e.seed
    d_h = heading - _body_heading_of_state(e, seed)
    Rs = _world_rz(e, d_h)
    go = (R.from_matrix(Rs) * R.from_rotvec(np.asarray(seed["global_orient"], float))).as_rotvec().astype(np.float32)
    st = dict(
        global_orient=go,
        body_pose=np.asarray(seed["body_pose"], np.float32).copy(),
        transl=np.asarray(seed["transl"], np.float32).copy(),
        left_hand_pose=np.asarray(seed["left_hand_pose"], np.float32).copy(),
        right_hand_pose=np.asarray(seed["right_hand_pose"], np.float32).copy(),
    )
    st[f"{e.side}_hand_pose"] = np.asarray(hand_pose_act, np.float32)
    (_V, J) = e.fk([st])
    target = np.asarray(SFG._to_solver(e._case, np.array([[xy_world[0], xy_world[1], 0.0]])), float)[0]
    shift = np.array([target[0] - J[0, 0, 0], 0.0, target[2] - J[0, 0, 2]], np.float32)
    st["transl"] = st["transl"] + shift
    (V, J) = e.fk([st])
    (st["smplx_vertices"], st["smplx_joints"]) = (V[0], J[0])
    return st


def _d_of(e, s) -> float:
    from fulldexart.body_motion.part_motion import FOOT_JOINTS

    Jn = e.neutral_joints(s["global_orient"], s["body_pose"], e.to_z(s["smplx_joints"][0]))
    return float(Jn[FOOT_JOINTS, 2].min() - e.to_z(s["smplx_joints"][FOOT_JOINTS])[:, 2].min())


def apply(
    e, hand_path: Path, plan_path: Path | None = None, step_frames: int | None = None, no_step: bool = False
) -> dict:
    import torch
    from fulldexart.scene.episode_frame import world_to_solver
    import fulldexart.scene.native_smplx_hand as NH
    import fulldexart.scene.hand_comfort_gate as HC
    import fulldexart.body_motion.stance_atlas as SFG
    import fulldexart.body_motion.solver_case as FS
    from fulldexart.body_motion.part_motion import resample_transforms

    if not hasattr(e, "_case"):
        (_, e._case, _) = FS._episode_case_bundle(e.E)
    z = np.load(hand_path)
    cid = Path(hand_path).parent.parent.name
    import fulldexart.grasp_synthesis.grasp_fits as GF

    fit_dir = GF.fit_dir(e.E, cid)
    tr = np.load(fit_dir / "joint_grasp_trace.npz", allow_pickle=True)
    ctx = json.loads(str(tr["native_smplx_hand_json"]))
    params = dict(
        native_smplx_hand=ctx,
        is_rhand=bool(tr["hand_is_rhand"]),
        scale=1.0,
        hand_pose=np.asarray(tr["hand_pose"][-1], np.float32),
        global_orient=np.asarray(tr["hand_global_orient"][-1], np.float32),
        transl=np.asarray(tr["hand_transl"][-1], np.float32),
    )
    with torch.no_grad():
        (Vh, Jh) = NH.forward(params, "cpu")
    (Vh, Jh) = (Vh.numpy().astype(np.float64), Jh.numpy().astype(np.float64))
    hand_v = np.asarray(tr["hand_vertices"][-1], np.float64)
    side = "right" if bool(tr["hand_is_rhand"]) else "left"
    if side != e.side:
        raise ValueError(f"the grasp is for the hand {side}, the episode for {e.side}")
    hc = HC.HandComfort(e.E)
    (p_w0, R_w0) = hc.wrist(Jh, side)
    pins = np.unique(np.asarray(tr["hand_faces"])[np.asarray(tr["contact_faces"])])
    u0 = p_w0 - hand_v[pins].mean(0)
    u0 /= np.linalg.norm(u0)
    G = np.asarray(z["G"], float)
    G_src = G
    n = e.n_art
    import fulldexart.body_motion.part_motion as PT_

    (idx_path, idx_mode) = PT_.part_state_path_index(
        [float(f_.get("value", 0.0)) for f_ in e.art_frames[:n]],
        z,
        progress=getattr(e, "path_progress", None),
        prefix=PT_.art_is_prefix(getattr(e, "art", None)),
    )
    if len(idx_path) != n:
        (idx_path, idx_mode) = (np.linspace(0.0, len(G) - 1.0, n), "uniform")
    (e.path_sample_index, e.path_sample_mode) = (idx_path, idx_mode)
    if idx_mode == "uniform":
        if len(G) != n:
            G = resample_transforms(G, n, pivot=hand_v.mean(0))
    else:
        G = PT_.sample_transforms_at(G, idx_path, pivot=hand_v.mean(0))
    mean = NH.pose_mean(ctx, side).numpy()
    hp_act = np.asarray(tr["hand_pose"][-1], np.float64) - mean
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8")) if plan_path else None
    if "stance_xy" in z.files:
        (sxy, shd) = (np.asarray(z["stance_xy"], float), np.asarray(z["stance_heading"], float))
        if len(sxy) != n or idx_mode != "uniform":
            idx = (
                np.round(np.linspace(0, len(sxy) - 1, n))
                if idx_mode == "uniform" or len(sxy) != len(G_src)
                else np.round(idx_path)
            ).astype(int)
            (sxy, shd) = (sxy[idx], shd[idx])
    elif plan is not None:
        st = plan["best_whole_opening"]
        sxy = np.repeat(np.asarray(st["pelvis_xy"], float)[None], n, 0)
        shd = np.full(n, np.radians(st["heading_deg"]))
    else:
        raise ValueError("the hand path has no stance")
    if no_step:
        (sxy, shd) = (np.repeat(sxy[:1], n, 0), np.repeat(shd[:1], n))
    moving = np.linalg.norm(np.diff(sxy, axis=0), axis=1) > 1e-06
    turning = np.abs(np.diff(shd)) > 1e-06
    changing = np.flatnonzero(moving | turning)
    step = None
    if len(changing):
        (t1, t2) = (int(changing[0]), int(changing[-1]) + 1)
        if step_frames:
            mid = (t1 + t2) // 2
            (t1, t2) = (max(1, mid - step_frames // 2), min(n - 1, mid + step_frames // 2))
        step = (t1, t2)
    import fulldexart.scene.hand_comfort_gate as HC_
    import fulldexart.body_motion.stance_atlas as SFG_

    (given_xy, given_heading) = HC_.stance_frame(SFG_, e._case, np.asarray(e.K[0]["smplx_joints"])[:1], e.K[0]["global_orient"])
    same = lambda xy, hd: (
        np.linalg.norm(np.asarray(xy) - np.asarray(given_xy)) < 0.02
        and abs((hd - given_heading + np.pi) % (2 * np.pi) - np.pi) < np.radians(2.0)
    )
    keep_stance = same(sxy[0], shd[0]) and same(sxy[-1], shd[-1])

    def given_body(s):
        st = {k: np.asarray(v).copy() if hasattr(v, "copy") else v for (k, v) in s.items()}
        st[f"{e.side}_hand_pose"] = np.asarray(hp_act, np.float32)
        return st

    if keep_stance:
        (K0, K1) = (given_body(e.K[0]), given_body(e.K[0]))
    else:
        K0 = _standing_at(e, sxy[0], shd[0], hp_act)
        K1 = _standing_at(e, sxy[-1], shd[-1], hp_act)
    backoff = [0.0, 0.0]
    blocked = [None, None]
    first = [None, None]
    margin = float(getattr(e, "stance_margin_m", 0.04))
    try:
        import fulldexart.scene.scene_occupancy as SO

        W_ = e.model.lbs_weights.detach().cpu().numpy()
        dom = W_.argmax(1)
        arm = set(range(16, 22)) | set(range(25, W_.shape[1]))
        mask = np.array([int(j) not in arm for j in dom])
        allv = np.concatenate([np.asarray(K0["smplx_vertices"]), np.asarray(K1["smplx_vertices"])])
        solids = SO.episode_solids(e.E, allv.min(0) - 0.8, allv.max(0) + 0.8, leg_fill=e.leg_fill)
        for i, K in enumerate((K0, K1)):
            fwd = R.from_rotvec(np.asarray(K["global_orient"], float)).apply([0.0, 0.0, 1.0])
            fwd[1] = 0.0
            fwd /= max(np.linalg.norm(fwd), 1e-09)
            (xy_i, hd_i) = (sxy[0], shd[0]) if i == 0 else (sxy[-1], shd[-1])
            Vall = np.asarray((_standing_at(e, xy_i, hd_i, hp_act) if keep_stance else K)["smplx_vertices"])
            keep_ = mask & (Vall[:, 1] - float(getattr(e, "floor", 0.0)) >= 0.08)
            Vk = Vall[keep_]
            lab_ = dom[keep_]
            side = np.cross([0.0, 1.0, 0.0], fwd)
            dirs = [
                -(np.cos(a_) * fwd + np.sin(a_) * side)
                for a_ in sorted(np.radians(np.arange(0, 360, 22.5)), key=lambda a_: abs(np.angle(np.exp(1j * a_))))
            ]
            (mv, hits) = (np.zeros(3), None)
            for k_ in range(0, 41):
                dlt = 0.01 * k_
                for u_ in dirs if k_ else dirs[:1]:
                    X = Vk + margin * fwd + dlt * u_
                    hits = [(c.name, c.inside(X)) for c in solids]
                    hits = [(n_, h_) for (n_, h_) in hits if h_.any()]
                    if k_ == 0:
                        first[i] = {
                            n_: {"vertices": int(h_.sum()), "joints": sorted({int(j) for j in lab_[h_]})[:8]}
                            for (n_, h_) in hits
                        }
                    if not hits:
                        mv = dlt * u_
                        break
                if not hits:
                    break
            if hits:
                blocked[i] = {
                    n_: {"vertices": int(h_.sum()), "joints": sorted({int(j) for j in lab_[h_]})[:8]}
                    for (n_, h_) in hits
                }
            if np.linalg.norm(mv) > 0:
                shift = mv.astype(np.float32)
                K["transl"] = np.asarray(K["transl"], np.float32) + shift
                K["smplx_vertices"] = np.asarray(K["smplx_vertices"]) + shift
                K["smplx_joints"] = np.asarray(K["smplx_joints"]) + shift
            backoff[i] = [round(float(mv[0]), 3), round(float(mv[2]), 3)]
    except Exception as exc:
        print("   stance clearance check failed:", type(exc).__name__, str(exc)[:160], flush=True)
    e.K = [K0, K1]
    (e.d_closed, e.d_open) = (_d_of(e, K0), _d_of(e, K1))
    e.d_by_keyframe = [e.d_seed, e.d_closed, e.d_open]
    e.stand_open = e.placed_like(e.seed, K1)
    e.d_stand_open = e.d_seed
    to_prior = lambda p, d: (
        e.to_z(np.asarray(SFG._to_solver(e._case, np.asarray(p, float).reshape(-1, 3)), float))
        - np.array([0.0, 0.0, d])
    )
    Pz0 = np.asarray([to_prior(G[t][:3, :3] @ p_w0 + G[t][:3, 3], 0.0)[0] for t in range(n)])
    Rm = np.asarray([G[t][:3, :3] @ R_w0 for t in range(n)])

    def wrist_targets():
        sched = getattr(e, "wrist_d_sched", None)
        if sched is None or len(sched) != n:
            w_ = np.arange(n) / max(n - 1, 1)
            sched = (1 - w_) * e.d_closed + w_ * e.d_open
        return (Pz0 - np.stack([np.zeros(n), np.zeros(n), np.asarray(sched, float)], 1), Rm)

    e.wrist_targets = wrist_targets
    (P, _) = wrist_targets()
    uT = G[-1][:3, :3] @ u0

    def approach_targets(k, F, n=6, dist=0.06, reach=True):
        (P, _) = e.wrist_targets()
        (p, Rk, u) = (P[0], Rm[0], u0) if reach else (P[-1], Rm[-1], uT)
        spread = getattr(e, "approach_spread", None)
        if not reach and getattr(e, "release_spread", None):
            spread = e.release_spread
        if spread:
            offs = sorted((int(o) for o in spread))
            frames = [F - 1 - o for o in offs[::-1]] if reach else [o for o in offs]
            return e.wrist_prompt(
                frames,
                [p + 0.01 * float(o) * u for o in (offs[::-1] if reach else offs)],
                np.repeat(Rk[None], len(frames), 0),
            )
        frames = list(range(F - 1 - n, F - 1)) if reach else list(range(1, n + 1))
        amount = [(F - 1 - f) / n for f in frames] if reach else [f / n for f in frames]
        return e.wrist_prompt(frames, [p + dist * w_ * u for w_ in amount], np.repeat(Rk[None], len(frames), 0))

    e.approach_targets = approach_targets
    e.escape = [u0, uT]
    Hs = np.asarray(SFG._to_solver(e._case, hand_v), float)
    W4 = world_to_solver(e.E)
    Wi = np.linalg.inv(W4)
    e.ik_targets = np.array([Hs @ (W4 @ G[t] @ Wi)[:3, :3].T + (W4 @ G[t] @ Wi)[:3, 3] for t in range(n)], np.float32)
    e.step_plan = step
    info = dict(
        hand_path=str(hand_path),
        stance_plan=str(plan_path) if plan_path else None,
        cid=cid,
        start_stance=dict(pelvis_xy=sxy[0].round(4).tolist(), heading_deg=round(float(np.degrees(shd[0])), 1)),
        end_stance=dict(pelvis_xy=sxy[-1].round(4).tolist(), heading_deg=round(float(np.degrees(shd[-1])), 1)),
        step_manipulation_frames=list(step) if step else None,
        d=dict(closed=e.d_closed, open=e.d_open, seed=e.d_seed),
        delivery="the optimized hand along the hand path (arm IK), with its finger pose",
        path_sample_mode=idx_mode,
        stance_bodies="the standing body of the stance plan (feet, pelvis)"
        if keep_stance
        else "the standing body at the planned stance",
        stance_backoff_m=dict(start=backoff[0], end=backoff[1]),
        stance_margin_m=margin,
        stance_still_blocked=dict(start=blocked[0], end=blocked[1]),
        stance_hits_before_backoff=dict(start=first[0], end=first[1]),
    )
    e.stance_plan_info = info
    return info
