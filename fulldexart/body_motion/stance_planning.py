"""Stance planning: where to stand for a grasp. Stances on a grid around the object are scored with the learned hand
comfort of the wrist along the part's motion; the best stance on free floor is kept, or two with a step between them
when that is clearly more comfortable.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np

FOOTPRINT = 0.15
FRAMES = 9
HEADING_STEP = 10.0
RMAX = 0.95
RMIN = 0.15
SECOND_LAT = 0.05
STEP = 0.04
STEP_GAIN = 8.0


def floor_occupancy(
    E: Path, xy: np.ndarray, M: np.ndarray, split: int, z_lo: float = 0.05, z_hi: float = 1.7, door_frames: int = 24
):
    """Floor points a standing body would hit: the room and the object's fixed parts, and the sweep of the moving part before
    and after frame `split` of its motion.
    """
    import trimesh
    import fulldexart.scene.episode_object as EO
    import fulldexart.body_motion.solver_case as FS
    import fulldexart.body_motion.stance_atlas as SFG
    from fulldexart.scene.scene_environment_collision import load_environment_geometry

    (_, case, _) = FS._episode_case_bundle(E)
    floor_y = 0.0
    (lo_w, hi_w) = (xy.min(0) - 0.4, xy.max(0) + 0.4)
    corners = np.array([[x, y, 0.0] for x in (lo_w[0], hi_w[0]) for y in (lo_w[1], hi_w[1])])
    cs = np.asarray(SFG._to_solver(case, corners))
    low = np.array([cs[:, 0].min(), floor_y + z_lo, cs[:, 2].min()])
    high = np.array([cs[:, 0].max(), floor_y + z_hi, cs[:, 2].max()])
    to_w = lambda v: np.asarray(SFG._from_solver(case, np.asarray(v, float).reshape(-1, 3)))
    floor_z = float(to_w(np.array([[0.0, floor_y, 0.0]]))[0, 2])

    def flat(v, f):
        (v, f) = (np.asarray(v, float), np.asarray(f, np.int64))
        if not len(f):
            return np.zeros((0, 2))
        zr = v[f][:, :, 2]
        keep = (zr.max(1) >= floor_z + z_lo) & (zr.min(1) <= floor_z + z_hi)
        if not keep.any():
            return np.zeros((0, 2))
        m = trimesh.Trimesh(v, f[keep], process=False)
        (pts, _) = trimesh.sample.sample_surface(m, max(200, int(m.area * 2000.0)), seed=0)
        pts = pts[(pts[:, 2] >= floor_z + z_lo) & (pts[:, 2] <= floor_z + z_hi)]
        return pts[:, :2]

    (vs, ts, _) = load_environment_geometry(E, (low, high))
    static = [flat(to_w(vs), ts)] if len(ts) else []
    art = json.loads((E / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    moving = set((int(p) for p in art.get("affected_pids", [art.get("actuated_pid")])))
    door = []
    for pid, (v, f) in EO.load_object(E / "stage3")["part_world"].items():
        if int(pid) >= 10000:
            continue
        (door if int(pid) in moving else static).append(
            (np.asarray(v, float), np.asarray(f)) if int(pid) in moving else flat(v, f)
        )
    static = np.concatenate([p for p in static if len(p)]) if static else np.zeros((0, 2))
    ts_ = np.unique(np.round(np.linspace(0, len(M) - 1, door_frames)).astype(int))
    (s1, s2) = ([], [])
    for t in ts_:
        for v, f in door:
            pts = flat(v @ M[t][:3, :3].T + M[t][:3, 3], f)
            (s1 if t <= split else s2).append(pts)
    cat = lambda L: np.concatenate(L) if L else np.zeros((0, 2))
    return (static, cat(s1), cat(s2))


def run(
    episode_dir,
    cid,
    out_name="stance_comfort",
    face_max_deg=0.0,
    front_max_deg=0.0,
    front_part="off",
    access="off",
    second_hand=None,
):
    """Plans the stance of candidate `cid` and writes it to the episode (out_name: the name of the plan).

    face_max_deg, front_max_deg: the body faces the grasp / the object's front within this angle (0: any); part_face_stances
    'on': or the inner face of the open part; access 'on': no wall between the body and the hand and free floor to
    walk in on; second_hand: the pose of a second hand, both wrists are scored. Returns {'status': 'ok',
    'stance_json'}, or 'no_access' when no stance has access.
    """
    (face_max_deg, front_max_deg) = (float(face_max_deg), float(front_max_deg))
    second_hand = None if second_hand is None else Path(second_hand)
    import torch
    import fulldexart.scene.hand_comfort_gate as HC
    import fulldexart.scene.native_smplx_hand as NH

    E = Path(episode_dir)
    import fulldexart.grasp_synthesis.grasp_fits as GF

    fit_dir = GF.fit_dir(E, cid)
    z = np.load(fit_dir / "joint_grasp_trace.npz", allow_pickle=True)
    side = (
        str(np.asarray(z["hand_side"]).reshape(()))
        if "hand_side" in z.files
        else "right"
        if bool(np.asarray(z["hand_is_rhand"]).reshape(()))
        else "left"
    )
    params = dict(
        native_smplx_hand=json.loads(str(z["native_smplx_hand_json"])),
        is_rhand=bool(z["hand_is_rhand"]),
        scale=float(np.asarray(z["hand_scale"]).reshape(())),
        hand_pose=np.asarray(z["hand_pose"][-1], np.float32),
        global_orient=np.asarray(z["hand_global_orient"][-1], np.float32),
        transl=np.asarray(z["hand_transl"][-1], np.float32),
    )
    with torch.no_grad():
        (_V, J) = NH.forward(params, "cpu")
    J = J.cpu().numpy().astype(np.float64)
    hc = HC.HandComfort(E)
    (p0, R0) = hc.wrist(J, side)
    import fulldexart.body_motion.hand_path as CGP

    (M, _art) = CGP.part_motion(E, 1)
    idx = np.unique(np.round(np.linspace(0, len(M) - 1, FRAMES)).astype(int))
    P = np.stack([M[t][:3, :3] @ p0 + M[t][:3, 3] for t in idx])
    Rw = np.stack([M[t][:3, :3] @ R0 for t in idx])
    c = P[0, :2]
    g = np.arange(-0.95, 0.95 + 1e-09, STEP)
    (X, Y) = np.meshgrid(g, g, indexing="ij")
    r = np.hypot(X, Y)
    keep = (r >= RMIN) & (r <= RMAX)
    xy = np.stack([X[keep], Y[keep]], 1) + c
    heads = np.radians(np.arange(-180.0, 180.0, HEADING_STEP))
    (model, ctx) = (hc.model, hc.ctx)

    def pct(pos, rot, pxy, hd):
        n = len(pos)
        pos = np.asarray(pos, np.float64) - np.array([0.0, 0.0, hc.floor_z])
        with torch.no_grad():
            cost = model.score(
                torch.tensor(pos, dtype=torch.float32),
                torch.tensor(rot, dtype=torch.float32),
                torch.tensor(pxy, dtype=torch.float32),
                torch.tensor(hd, dtype=torch.float32),
                ctx.expand(n, -1),
                side=side,
                planted=True,
            )
            return model.percentile(cost).numpy().astype(float)

    S = len(xy) * len(heads)
    sxy = np.repeat(xy, len(heads), 0)
    shd = np.tile(heads, len(xy))
    Q = np.zeros((S, len(idx)))
    for k in range(len(idx)):
        for lo in range(0, S, 20000):
            hi = min(S, lo + 20000)
            n = hi - lo
            Q[lo:hi, k] = pct(np.repeat(P[k][None], n, 0), np.repeat(Rw[k][None], n, 0), sxy[lo:hi], shd[lo:hi])
    mean = Q.mean(1)
    two_ok = two_pick = None
    if second_hand is not None:
        sh_ = np.load(second_hand, allow_pickle=True)
        Jc = np.asarray(sh_["joints_world"], np.float64)
        Jc = Jc[None] if Jc.ndim == 2 else Jc
        side2 = "left" if side == "right" else "right"
        fa = shd - np.pi / 2
        lat = np.stack([-np.sin(fa), np.cos(fa)], 1)
        (Q2b, two_pick) = (np.full(S, 1e9), np.zeros(S, int))
        for ci in range(len(Jc)):
            (p2, R2) = hc.wrist(Jc[ci], side2)
            Q2 = np.zeros(S)
            for lo in range(0, S, 20000):
                hi = min(S, lo + 20000)
                n_ = hi - lo
                with torch.no_grad():
                    cost = model.score(
                        torch.tensor(
                            np.repeat((p2 - np.array([0.0, 0.0, hc.floor_z]))[None], n_, 0), dtype=torch.float32
                        ),
                        torch.tensor(np.repeat(R2[None], n_, 0), dtype=torch.float32),
                        torch.tensor(sxy[lo:hi], dtype=torch.float32),
                        torch.tensor(shd[lo:hi], dtype=torch.float32),
                        ctx.expand(n_, -1),
                        side=side2,
                        planted=True,
                    )
                    Q2[lo:hi] = model.percentile(cost).numpy().astype(float)
            mid = 0.5 * (P[0, :2] + p2[:2])
            off = ((mid[None] - sxy) * lat).sum(1)
            Qc = np.where(np.abs(off) <= SECOND_LAT, Q2, 1e9)
            b_ = Qc < Q2b
            (Q2b[b_], two_pick[b_]) = (Qc[b_], ci)
        two_ok = Q2b < 100000000.0
        Q2f = np.where(two_ok, Q2b, 100.0)
        mean = 0.5 * (mean + Q2f)
        Q = 0.5 * (Q + Q2f[:, None])
    half = len(idx) // 2
    (static_pts, sweep1, sweep2) = floor_occupancy(E, xy, M, idx[half])
    from scipy.spatial import cKDTree

    dist = lambda pts: cKDTree(pts).query(xy)[0] if len(pts) else np.full(len(xy), np.inf)
    (d_static, d1, d2) = (dist(static_pts), dist(sweep1), dist(sweep2))
    clear_pos = dict(
        all=(d_static >= FOOTPRINT) & (d1 >= FOOTPRINT) & (d2 >= FOOTPRINT),
        first=(d_static >= FOOTPRINT) & (d1 >= FOOTPRINT),
        second=(d_static >= FOOTPRINT) & (d2 >= FOOTPRINT),
    )
    clear = {k: np.repeat(v, len(heads)) for (k, v) in clear_pos.items()}
    if two_ok is not None:
        clear = {k: v & two_ok for (k, v) in clear.items()}
    face_info = None
    if face_max_deg > 0:
        dir_ = np.arctan2(c[1] - sxy[:, 1], c[0] - sxy[:, 0])
        dev_ = np.abs(np.angle(np.exp(1j * (shd - np.pi / 2 - dir_))))
        ok_face = dev_ <= np.radians(face_max_deg)
        clear = {k: v & ok_face for (k, v) in clear.items()}
        face_info = dict(max_deg=face_max_deg, stances_kept=int(ok_face.sum()), of=int(len(ok_face)))
    clear_nofront = dict(clear)
    if front_max_deg > 0:
        from fulldexart.scene.episode_object import object_front

        fr_ = np.asarray(object_front(E)["front_zup"], float)[:2]
        into = np.arctan2(-fr_[1], -fr_[0])
        dev_f = np.abs(np.angle(np.exp(1j * (shd - np.pi / 2 - into))))
        ok_front = dev_f <= np.radians(front_max_deg)
        fp_info = None
        if front_part == "on":
            import fulldexart.pipeline.part_face_stances as _FP

            (_okp, fp_info) = _FP.part_face_mask(E, sxy, shd, front_max_deg)
            ok_front = ok_front | _okp
        clear = {k: v & ok_front for (k, v) in clear.items()}
        face_info = dict(
            face_info or {},
            front_max_deg=front_max_deg,
            front_kept=int(ok_front.sum()),
            of=int(len(ok_front)),
            front_zup=[round(float(v), 3) for v in fr_],
        )
        if front_part == "on":
            face_info["front_part"] = fp_info

    def select(clear):
        best_all = int(np.argmin(np.where(clear["all"], mean, 1e9)))
        best_start = int(np.argmin(np.where(clear["first"], Q[:, 0], 1e9)))
        best_end = int(np.argmin(np.where(clear["second"], Q[:, -1], 1e9)))
        (first, second) = (Q[:, : half + 1].mean(1), Q[:, half:].mean(1))
        (first, second) = (np.where(clear["first"], first, 1e9), np.where(clear["second"], second, 1e9))
        (o1, o2) = (np.argsort(first)[:300], np.argsort(second)[:300])
        d = np.linalg.norm(sxy[o1][:, None] - sxy[o2][None], axis=-1)
        pair = np.where(d <= 0.6, first[o1][:, None] + second[o2][None], np.inf)
        (i1, i2) = np.unravel_index(int(np.argmin(pair)), pair.shape)
        step = (int(o1[i1]), int(o2[i2]))
        return (best_all, best_start, best_end, first, second, step)

    (best_all, best_start, best_end, first, second, step) = select(clear)
    access_info = None
    if access == "on":
        from fulldexart.scene.room_access import RoomAccess

        ra = RoomAccess(E, centre_xy=c)
        step_wins = (
            two_ok is None
            and 0.5 * (float(first[step[0]]) + float(second[step[1]])) <= float(mean[best_all]) - STEP_GAIN
        )
        used = sorted({step[0], step[1]}) if step_wins else [best_all]
        chosen_ok = ra.mask(sxy[used], P) & bool(clear["all"].any())
        access_info = dict(
            has_walls=ra.has_walls,
            shoulder_m=round(ra.shoulder_m, 3),
            plan_ok=bool(chosen_ok.all()),
            walls=int(len(ra.walls)),
            action="kept",
        )
        if not chosen_ok.all():
            pos_ok = ra.mask(xy, P)
            acc = np.repeat(pos_ok, len(heads))
            access_info.update(
                positions_passing=int(pos_ok.sum()),
                positions=int(len(xy)),
                positions_line=int(ra.line_ok(xy, P).sum()),
                plan_was=dict(
                    pelvis_xy=[round(float(v), 4) for v in sxy[best_all]],
                    heading_deg=round(float(np.degrees(shd[best_all])), 1),
                ),
            )
            c2 = {k: v & acc for (k, v) in clear_nofront.items()}
            access_info["action"] = "chosen among the stances with access"
            if not c2["all"].any():
                od_ = E / "stage3/stance_comfort" / cid
                od_.mkdir(parents=True, exist_ok=True)
                (od_ / f"{out_name}.no_access.json").write_text(
                    json.dumps(
                        dict(episode=E.name, cid=cid, status="no_access", access=dict(access_info, action="none left")),
                        indent=1,
                    ), encoding="utf-8"
                )
                return dict(status="no_access", stance_json=None)
            clear = c2
            (best_all, best_start, best_end, first, second, step) = select(clear)

    def stance(i):
        return dict(
            pelvis_xy=[round(float(v), 4) for v in sxy[i]],
            heading_deg=round(float(np.degrees(shd[i])), 1),
            facing_deg=round(float((np.degrees(shd[i]) - 90.0 + 180.0) % 360.0 - 180.0), 1),
            pct_along_opening=[round(float(v), 1) for v in Q[i]],
            pct_mean=round(float(mean[i]), 1),
        )

    out = dict(
        episode=E.name,
        cid=cid,
        side=side,
        frames=idx.tolist(),
        grid_step_m=STEP,
        floor_z_world=round(float(hc.floor_z), 4),
        heading_step_deg=HEADING_STEP,
        stances_scored=int(S),
        footprint_m=FOOTPRINT,
        clear_positions=dict(
            all=int(clear_pos["all"].sum()),
            first_half=int(clear_pos["first"].sum()),
            second_half=int(clear_pos["second"].sum()),
            total=int(len(xy)),
        ),
        heading_convention="the body faces heading - 90 degrees in the world xy plane (z up)",
        facing_restriction=face_info,
        access=access_info,
        best_whole_opening=stance(best_all),
        best_start=stance(best_start),
        best_end=stance(best_end),
        step_plan=dict(
            start=stance(step[0]),
            end=stance(step[1]),
            distance_m=round(float(np.linalg.norm(sxy[step[0]] - sxy[step[1]])), 3),
        ),
    )
    cands = []
    cands.append(
        (
            "single",
            out["best_whole_opening"],
            out["best_whole_opening"],
            out["best_whole_opening"]["pct_mean"],
            "best clear stance",
        )
    )
    sp_mean = 0.5 * (float(first[step[0]]) + float(second[step[1]]))
    best_single = min((c[3] for c in cands))
    if two_ok is not None:
        ci_ = int(two_pick[best_all])
        out["second_hand"] = dict(
            candidate=ci_,
            yaw_deg=float(np.asarray(sh_["yaw_deg"]).reshape(-1)[ci_]) if "yaw_deg" in sh_.files else None,
            lat_max_m=SECOND_LAT,
        )
        ch_ = second_hand.with_name("receive_choice.json")
        d_ = json.loads(ch_.read_text(encoding="utf-8")) if ch_.exists() else {}
        d_[cid] = out["second_hand"]
        ch_.write_text(json.dumps(d_, indent=1), encoding="utf-8")
    if sp_mean <= best_single - STEP_GAIN and two_ok is None:
        cands.append(("step", out["step_plan"]["start"], out["step_plan"]["end"], round(sp_mean, 1), "step plan"))
    (mode, st0, st1, score, why) = min(cands, key=lambda c: c[3])
    out["chosen_plan"] = dict(
        mode=mode,
        start=dict(pelvis_xy=st0["pelvis_xy"], heading_deg=st0["heading_deg"]),
        end=dict(pelvis_xy=st1["pelvis_xy"], heading_deg=st1["heading_deg"]),
        pct_mean=score,
        source=why,
        step_gain_required=STEP_GAIN,
        candidates={c[4]: c[3] for c in cands},
    )
    od = E / "stage3/stance_comfort" / cid
    od.mkdir(parents=True, exist_ok=True)
    if out_name != "stance_comfort" and (od / f"{out_name}.json").exists():
        raise FileExistsError(od / f"{out_name}.json")
    (od / f"{out_name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return dict(status="ok", stance_json=str(od / f"{out_name}.json"))
