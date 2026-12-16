"""The hand path: the optimized grasp carried along the part's motion. The hand moves with the part; at every sample it
may stay, follow or let a contact slip, whichever costs least in grip, penetration, hand deformation and wrist comfort
for the planned stance.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

MU = 1.0
PEN_FREE_MM = 1.0
RANDOM = 4
RANDOM_DEG = 0.5
RANDOM_MM = 0.2
SEED = 0
STEP_FRAMES = 20
SUBSTEPS = 1
W_COMFORT = 0.02
W_DRIVE = 1.0
W_GRIP = 1.0
W_PEN = 0.001
W_RIGID = 1.0
STEPS_MM = [0.05, 0.1, 0.2, 0.3]
VERSION = "hand_path"


def part_motion(ep: Path, substeps: int = 1) -> tuple[np.ndarray, dict]:
    """World motions of the moving part from its first state (T, 4, 4), one per articulation frame (substeps: more between),
    and the articulation.
    """
    from fulldexart.scene.episode_object import object_world_matrix

    art = json.loads((ep / "stage3/articulation_state.json").read_text(encoding="utf-8"))
    (Mo, _) = object_world_matrix(ep)
    L = np.array([np.asarray(f["transform_local_yup"], float) for f in art["frames"]])
    L0i = np.linalg.inv(L[0])
    Moi = np.linalg.inv(Mo)
    M = np.array([Mo @ Lt @ L0i @ Moi for Lt in L])
    if substeps > 1:
        from fulldexart.body_motion.part_motion import resample_transforms

        M = resample_transforms(M, (len(M) - 1) * substeps + 1)
    return (M, art)


def screw_axis(M_end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Axis of a rigid motion: a point on it and its direction."""
    rv = R.from_matrix(M_end[:3, :3]).as_rotvec()
    ang = np.linalg.norm(rv)
    if ang < 1e-06:
        t = M_end[:3, 3]
        return (np.zeros(3), t / max(np.linalg.norm(t), 1e-12))
    a = rv / ang
    A = np.eye(3) - M_end[:3, :3]
    p = np.linalg.lstsq(A, M_end[:3, 3], rcond=None)[0]
    p = p - a * (p @ a)
    return (p, a)


def j_root(is_rhand: bool) -> np.ndarray:
    import fulldexart.hand_simulation.deformable_hand.settle as ST

    J0 = ST._mano().forward(np.zeros(10), np.zeros(3), np.zeros(45))[1][0]
    return J0 if is_rhand else J0 * np.array([-1.0, 1.0, 1.0])


def apply_rigid(pose: dict, Rw: np.ndarray, tw: np.ndarray, J: np.ndarray) -> dict:
    go = (R.from_matrix(Rw) * R.from_rotvec(np.asarray(pose["global_orient"], float))).as_rotvec()
    tr = Rw @ (np.asarray(pose["transl"], float) + J) + tw - J
    return dict(global_orient=go, hand_pose=np.asarray(pose["hand_pose"], float).copy(), transl=tr)


def root_frame(pose: dict, J: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(np.asarray(pose["global_orient"], float)).as_matrix()
    T[:3, 3] = np.asarray(pose["transl"], float) + J
    return T


def twist_matrix(w: np.ndarray, v: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    Rm = R.from_rotvec(w).as_matrix()
    T[:3, :3] = Rm
    T[:3, 3] = pivot - Rm @ pivot + v
    return T


class Comfort:
    def __init__(self, episode: Path, fit_dir: Path, stance_dir: Path, device="cpu"):
        import torch
        import fulldexart.scene.hand_comfort_gate as HC
        import fulldexart.scene.native_smplx_hand as NH
        import fulldexart.body_motion.stance_atlas as SFG
        import fulldexart.body_motion.solver_case as FS

        self.torch = torch
        self.episode = Path(episode)
        self.hc = HC.HandComfort(episode)
        z = np.load(fit_dir / "joint_grasp_trace.npz", allow_pickle=True)
        self.side = (
            str(np.asarray(z["hand_side"]).reshape(()))
            if "hand_side" in z.files
            else "right"
            if bool(np.asarray(z["hand_is_rhand"]).reshape(()))
            else "left"
        )
        context = json.loads(str(z["native_smplx_hand_json"]))
        params = dict(
            native_smplx_hand=context,
            is_rhand=bool(z["hand_is_rhand"]),
            scale=float(np.asarray(z["hand_scale"]).reshape(())),
            hand_pose=np.asarray(z["hand_pose"][-1], np.float32),
            global_orient=np.asarray(z["hand_global_orient"][-1], np.float32),
            transl=np.asarray(z["hand_transl"][-1], np.float32),
        )
        with torch.no_grad():
            (V, J) = NH.forward(params, "cpu")
        J = J.cpu().numpy().astype(np.float64)
        V = V.cpu().numpy().astype(np.float64)
        trace_v = np.asarray(z["hand_vertices"][-1], float)
        self.fk_check_mm = float(np.abs(V - trace_v).max() * 1000.0) if V.shape == trace_v.shape else None
        (self.p0, self.R0) = self.hc.wrist(J, self.side)
        (_, case, _) = FS._episode_case_bundle(episode)
        import fulldexart.body_motion.part_motion as PT

        (s, _) = PT.last_state(stance_dir, "closed")
        (self.pelvis_xy, self.heading) = HC.stance_frame(SFG, case, s["smplx_joints"][:1], s["global_orient"])

    def set_stance_plan(self, plan: dict, mode: str, T: int, step_frames: int) -> list[dict]:
        if mode == "chosen":
            cp = plan["chosen_plan"]
            mode = cp["mode"]
            plan = dict(plan, best_whole_opening=cp["start"], step_plan=dict(start=cp["start"], end=cp["end"]))
        if mode == "single":
            st = plan["best_whole_opening"]
            xy = np.repeat(np.asarray(st["pelvis_xy"], float)[None], T, 0)
            hd = np.full(T, np.radians(st["heading_deg"]))
        else:
            (sp, frames) = (plan["step_plan"], plan["frames"])
            split = int(frames[len(frames) // 2])
            (a0, a1) = (max(0, split - step_frames // 2), min(T - 1, split + step_frames // 2))
            w = np.clip((np.arange(T) - a0) / max(a1 - a0, 1), 0.0, 1.0)
            w = w * w * (3.0 - 2.0 * w)
            (x0, x1) = (np.asarray(sp["start"]["pelvis_xy"], float), np.asarray(sp["end"]["pelvis_xy"], float))
            (h0, h1) = (np.radians(sp["start"]["heading_deg"]), np.radians(sp["end"]["heading_deg"]))
            dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
            xy = x0[None] + w[:, None] * (x1 - x0)[None]
            hd = h0 + w * dh
        (self.plan_xy, self.plan_heading) = (xy, hd)
        return [dict(pelvis_xy=xy[t].tolist(), heading_deg=float(np.degrees(hd[t]))) for t in range(T)]

    def set_stance_from_motion(self, md: Path, T: int) -> list[dict]:
        import fulldexart.scene.hand_comfort_gate as HC
        import fulldexart.body_motion.stance_atlas as SFG
        import fulldexart.body_motion.solver_case as FS

        z = np.load(md / "manipulation_motion_full.npz")
        (f_c, f_o) = json.loads((md / "prior_motion_report.json").read_text(encoding="utf-8"))["segments"]["manipulation"]
        (_, case, _) = FS._episode_case_bundle(self.episode)
        (J, go) = (np.asarray(z["smplx_joints"]), np.asarray(z["global_orient"]))
        (xy, hd) = ([], [])
        for t in range(T):
            f = int(round(f_c + t * (f_o - f_c) / max(T - 1, 1)))
            (p_, h_) = HC.stance_frame(SFG, case, J[f][:1], go[f])
            xy.append(np.asarray(p_, float))
            hd.append(float(h_))
        (self.plan_xy, self.plan_heading) = (np.asarray(xy), np.asarray(hd))
        return [
            dict(pelvis_xy=self.plan_xy[t].tolist(), heading_deg=float(np.degrees(self.plan_heading[t])))
            for t in range(T)
        ]

    def at(self, t: int) -> None:
        if getattr(self, "plan_xy", None) is not None:
            (self.pelvis_xy, self.heading) = (self.plan_xy[t], float(self.plan_heading[t]))

    def wrist(self, G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (G[:3, :3] @ self.p0 + G[:3, 3], G[:3, :3] @ self.R0)

    def nats(self, Gs: np.ndarray) -> np.ndarray:
        torch = self.torch
        pos = torch.tensor(
            np.stack([G[:3, :3] @ self.p0 + G[:3, 3] for G in Gs]) - np.array([0.0, 0.0, self.hc.floor_z]),
            dtype=torch.float32,
        )
        rot = torch.tensor(np.stack([G[:3, :3] @ self.R0 for G in Gs]), dtype=torch.float32)
        n = len(Gs)
        with torch.no_grad():
            c = self.hc.model.score(
                pos,
                rot,
                torch.tensor(np.repeat(np.asarray(self.pelvis_xy, np.float32)[None], n, 0)),
                torch.tensor([self.heading] * n, dtype=torch.float32),
                self.hc.ctx.expand(n, -1),
                side=self.side,
                planted=True,
            )
        return c.numpy().astype(float)

    def percentile(self, nats: np.ndarray) -> np.ndarray:
        torch = self.torch
        return self.hc.model.percentile(torch.tensor(np.asarray(nats, np.float32))).numpy().astype(float)

    def descent(self, G: np.ndarray, pivot: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        torch = self.torch
        xi = torch.zeros(6, dtype=torch.float32, requires_grad=True)
        (w, v) = (xi[:3], xi[3:])
        th = torch.sqrt((w**2).sum() + 1e-16)
        k = w / th
        K = torch.stack(
            [
                torch.stack([torch.zeros(()), -k[2], k[1]]),
                torch.stack([k[2], torch.zeros(()), -k[0]]),
                torch.stack([-k[1], k[0], torch.zeros(())]),
            ]
        )
        Rx = torch.eye(3) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)
        (p0, R0) = self.wrist(G)
        pv = torch.tensor(pivot, dtype=torch.float32)
        pos = (
            Rx @ (torch.tensor(p0, dtype=torch.float32) - pv)
            + pv
            + v
            - torch.tensor([0.0, 0.0, self.hc.floor_z], dtype=torch.float32)
        )
        rot = Rx @ torch.tensor(R0, dtype=torch.float32)
        c = self.hc.model.score(
            pos[None],
            rot[None],
            torch.tensor(np.asarray(self.pelvis_xy, np.float32)[None]),
            torch.tensor([self.heading], dtype=torch.float32),
            self.hc.ctx,
            side=self.side,
            planted=True,
        )
        c.sum().backward()
        g = xi.grad.numpy().astype(float)
        (gw, gv) = (g[:3], g[3:])
        self.last_grad = (gw.copy(), gv.copy())
        d = -np.concatenate([gw / 0.05, gv])
        nrm = np.linalg.norm(d)
        if nrm < 1e-12:
            return (np.zeros(3), np.zeros(3), 0.0)
        d = d / nrm
        return (d[:3] / 0.05, d[3:], float(-nrm))


def node_travel(nodes: dict | None, T_rel: np.ndarray) -> np.ndarray:
    if not nodes or len(nodes.get("x", [])) == 0:
        return np.zeros(0)
    x = np.asarray(nodes["x"], float)
    n = np.asarray(nodes["normal"], float)
    d = x @ T_rel[:3, :3].T + T_rel[:3, 3] - x
    dt = d - (d * n).sum(1, keepdims=True) * n
    return np.linalg.norm(dt, axis=1)


def carry_nodes(nodes: dict | None, M_step: np.ndarray) -> dict | None:
    if not nodes or len(nodes.get("x", [])) == 0:
        return nodes
    out = dict(nodes)
    out["x"] = np.asarray(nodes["x"], float) @ M_step[:3, :3].T + M_step[:3, 3]
    out["normal"] = np.asarray(nodes["normal"], float) @ M_step[:3, :3].T
    out["normal_force"] = np.asarray(nodes["normal_force"], float) @ M_step[:3, :3].T
    return out


def grip_energy(ev: dict | None, targets: dict) -> tuple[float, dict]:
    if ev is None:
        return (float("inf"), {})
    groups = ev.get("groups") or {}
    (pen, forces) = (0.0, {})
    for g, target in targets.items():
        f = float((groups.get(g) or {}).get("force_n", 0.0))
        forces[g] = f
        r = f / max(float(target), 1e-06)
        pen += max(0.0, 0.5 - r) ** 2 + max(0.0, r - 1.6) ** 2
    return (pen, forces)


def rigid_energy(ev: dict | None, nail_mm: float = 0.05, bone_mm: float = 0.5) -> tuple[float, dict]:
    if ev is None:
        return (0.0, {})
    (pen, worst) = (0.0, {})
    for g, v in (ev.get("groups") or {}).items():
        (nc, bc) = (v.get("nail_clearance_mm"), v.get("bone_clearance_mm"))
        if nc is not None:
            pen += max(0.0, nail_mm - float(nc)) ** 2
        if bc is not None:
            pen += max(0.0, bone_mm - float(bc)) ** 2
        if nc is not None or bc is not None:
            worst[g] = dict(
                nail=None if nc is None else round(float(nc), 2), bone=None if bc is None else round(float(bc), 2)
            )
    return (pen, worst)


def slip_drag(
    nodes: dict | None, T_rel: np.ndarray, axis_p: np.ndarray, axis_d: np.ndarray, prismatic: bool, mu: float
) -> float:
    if not nodes or len(nodes.get("x", [])) == 0:
        return 0.0
    x = np.asarray(nodes["x"], float)
    n = np.asarray(nodes["normal"], float)
    d = x @ T_rel[:3, :3].T + T_rel[:3, 3] - x
    dt = d - (d * n).sum(1, keepdims=True) * n
    L = np.linalg.norm(dt, axis=1)
    ok = L > 1e-09
    if not ok.any():
        return 0.0
    Fi = mu * np.linalg.norm(np.asarray(nodes["normal_force"], float), axis=1)[ok, None] * dt[ok] / L[ok, None]
    ax = np.asarray(axis_d, float) / np.linalg.norm(axis_d)
    if prismatic:
        return float((Fi @ ax).sum())
    return float((np.cross(x[ok] - np.asarray(axis_p, float), Fi) @ ax).sum())


def cap_unpinned(ev: dict | None, group_names: list, pinned: set, cap: dict | None) -> tuple[dict | None, dict]:
    if ev is None or cap is None or ev.get("node") is None or (len(ev["node"].get("x", [])) == 0):
        return (ev, {})
    nd = ev["node"]
    gid = np.asarray(nd["group"])
    fn = np.asarray(nd["normal_force"], float)
    mag = np.linalg.norm(fn, axis=1)
    scale = np.ones(len(gid))
    clipped = {}
    for i, g in enumerate(group_names):
        if g in pinned:
            continue
        sel = gid == i
        tot = float(mag[sel].sum())
        cg = cap["palm"] if g == "palm" else cap["digit"]
        if tot > cg:
            scale[sel] = cg / tot
            clipped[g] = round(tot, 2)
    if not clipped:
        return (ev, {})
    return (
        dict(
            ev, node=dict(nd, normal_force=fn * scale[:, None], force=np.asarray(nd["force"], float) * scale[:, None])
        ),
        clipped,
    )


def slide_drive(ev: dict | None, axis_d: np.ndarray, mu: float) -> dict:
    nd = (ev or {}).get("node")
    if nd is None or len(nd.get("x", [])) == 0:
        return dict(drive_normal=0.0, drive_total=0.0, friction_capacity=0.0)
    ax = np.asarray(axis_d, float) / np.linalg.norm(axis_d)
    fn = np.asarray(nd["normal_force"], float)
    n = np.asarray(nd["normal"], float)
    at = ax[None] - (n @ ax)[:, None] * n
    return dict(
        drive_normal=float((-fn @ ax).sum()),
        drive_total=float((-np.asarray(nd["force"], float) @ ax).sum()),
        friction_capacity=float((mu * np.linalg.norm(fn, axis=1) * np.linalg.norm(at, axis=1)).sum()),
    )


def run(episode_dir, cid, stance_dir, tag, stance_plan) -> dict:
    """Writes the hand path of candidate `cid` (tag: its name) for the planned stance (stance_plan) of the stance plan run
    stance_dir. Returns the path's file (grasp_path).
    """
    import fulldexart.hand_simulation.deformable_hand.settle as ST
    import fulldexart.grasp_synthesis.grasp_fits as GF

    (_, entry) = GF.registry_entry(Path(episode_dir).name, cid)
    ep = Path(episode_dir)
    fit_dir = GF.fit_dir(ep, cid)
    inputs = Path(entry["fem_inputs_dir"])
    z = dict(np.load(inputs / f"{ep.name}__{cid}.npz", allow_pickle=False))
    g = dict(np.load(inputs / str(z["grid_file"]), allow_pickle=False))
    pins = json.loads(str(g["pins_json"]))
    kw = json.loads(str(z["settle_kwargs"]))
    targets = kw.get("targets") or {k: 1.5 for k in pins if k != "palm"}
    (scale, start_clear) = (float(kw.get("scale", 1.0)), kw.get("start_clear"))
    is_r = bool(z["is_rhand"])
    J = j_root(is_r)
    sdf = (g["grid_origin"], float(g["grid_spacing"]), g["grid_values"])
    (M, art) = part_motion(ep, SUBSTEPS)
    T = len(M)
    (axis_p, axis_d) = screw_axis(M[-1])
    (n_rejected, limit_frames) = (0, [])
    is_slide = str(art.get("joint_type")) == "prismatic"
    pinned = set(pins)
    cap_n = dict(digit=1.6 * max(targets.values()), palm=1.6 * sum(targets.values())) if targets else None
    clip_frames = {}

    def drive_of(e_):
        if e_ is None:
            return {}
        if is_slide:
            return slide_drive(e_, axis_d, MU)
        return tk.moment_about(e_, axis_p, axis_d)

    comfort = Comfort(ep, fit_dir, Path(stance_dir), "cpu")
    stances = comfort.set_stance_plan(json.loads(Path(stance_plan).read_text(encoding="utf-8")), "chosen", T, STEP_FRAMES)
    out_dir = ep / "stage3" / "continuous_grasp" / cid / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    pose = dict(global_orient=z["global_orient"], hand_pose=z["hand_pose"], transl=z["transl"])
    seat_root0 = root_frame({k: np.asarray(v, float) for (k, v) in pose.items()}, J)
    s_out = ST.settle(
        pose["global_orient"],
        pose["hand_pose"],
        pose["transl"],
        pins=pins,
        targets=targets,
        is_rhand=is_r,
        mode="learned",
        add_mean=False,
        sdf=sdf,
        scale=scale,
        start_clear=start_clear,
        return_skin=False,
        **dict(warm={}),
        contact_network="grasp",
    )
    pose = {k: np.asarray(v, float) for (k, v) in s_out["settled_pose"].items()}
    seat_root = root_frame(pose, J)
    d_ = np.linalg.inv(seat_root0) @ seat_root
    frame0_vs_seat = dict(
        mode="seat",
        root_shift_mm=round(float(np.linalg.norm(d_[:3, 3])) * 1000.0, 2),
        root_rot_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(d_[:3, :3]) - 1) / 2, -1, 1)))), 2),
    )
    tk = ST.Tracker(
        sdf=sdf,
        is_rhand=is_r,
        scale=scale,
        mu=MU,
        history=s_out["history"],
        history_part_pose=None,
        contact_network="grasp",
    )
    ev = tk.evaluate(pose, part_pose=(np.eye(3), np.zeros(3)), commit=True)
    (ev, clip_) = cap_unpinned(ev, tk.group_names, pinned, cap_n)
    if clip_:
        clip_frames[0] = clip_
    nodes = ev.get("node")
    frames = []

    def record(t, pose, s_out, ev, chosen, energies, timing):
        comfort.at(t)
        G = root_frame(pose, J) @ np.linalg.inv(seat_root)
        c = float(comfort.nats(G[None])[0])
        mo = drive_of(ev)
        frames.append(
            dict(
                frame=t,
                G=G,
                pose={k: np.asarray(v, float) for (k, v) in pose.items()},
                comfort_nats=c,
                comfort_pct=float(comfort.percentile(np.array([c]))[0]),
                forces={k: float((s_out.get("groups") or {}).get(k, {}).get("force_n", 0.0)) for k in targets},
                blocked=[k for (k, v) in (s_out.get("groups") or {}).items() if v.get("blocked")],
                slip_fraction=float((ev or {}).get("slip_fraction") or 0.0),
                friction_ratio=float((ev or {}).get("friction_ratio") or 0.0),
                sliding=bool((ev or {}).get("sliding", False)),
                penetration_learned_mm=(ev or {}).get("penetration_learned_mm"),
                rigid_clearance=rigid_energy(ev)[1],
                drive_normal=mo.get("drive_normal"),
                drive_total=mo.get("drive_total"),
                friction_capacity=mo.get("friction_capacity"),
                chosen=chosen,
                energies=energies,
                deformed=np.asarray(s_out["mano_vertices_deformed"], np.float32),
                pressure=np.asarray(s_out.get("mano_pressure_kpa", np.zeros(778)), np.float32),
                skin=None,
                skin_pressure=None,
                seconds=timing,
            )
        )

    record(0, pose, s_out, ev, dict(kind="seat"), {}, dict(settle=round(time.time() - t0, 2)))
    for t in range(1, T):
        tic = time.time()
        comfort.at(t)
        (Rp, tp) = (M[t][:3, :3], M[t][:3, 3])
        step = M[t] @ np.linalg.inv(M[t - 1])
        stick = apply_rigid(pose, step[:3, :3], step[:3, 3], J)
        nodes_t = carry_nodes(nodes, step)
        G_stick = root_frame(stick, J) @ np.linalg.inv(seat_root)
        if nodes_t and len(nodes_t.get("x", [])):
            wts = np.linalg.norm(nodes_t["normal_force"], axis=1)
            pivot = (nodes_t["x"] * wts[:, None]).sum(0) / max(wts.sum(), 1e-09)
        else:
            pivot = G_stick[:3, :3] @ comfort.p0 + G_stick[:3, 3]
        (w_d, v_d, slope) = comfort.descent(G_stick, pivot)
        moves = [np.eye(4)]
        kinds = [dict(kind="stick")]
        (gw, gv) = comfort.last_grad
        families = [("descent", w_d, v_d)]
        if np.linalg.norm(gw) > 1e-12:
            families.append(("descent_rot", -gw / np.linalg.norm(gw), np.zeros(3)))
        if np.linalg.norm(gv) > 1e-12:
            families.append(("descent_trans", np.zeros(3), -gv / np.linalg.norm(gv)))
        for fam, wf, vf in families:
            probe = twist_matrix(wf * 0.0001, vf * 0.0001, pivot)
            travel = node_travel(nodes_t, probe).max() / 0.0001 if nodes_t and len(nodes_t.get("x", [])) else 1.0
            for mm in STEPS_MM:
                s = mm * 0.001 / max(travel, 1e-09)
                moves.append(twist_matrix(wf * s, vf * s, pivot))
                kinds.append(
                    dict(
                        kind=fam,
                        node_travel_mm=mm,
                        angle_deg=float(np.degrees(np.linalg.norm(wf * s))),
                        shift_mm=float(np.linalg.norm(vf * s) * 1000.0),
                    )
                )
        for _ in range(RANDOM):
            wr = rng.normal(size=3) * np.radians(RANDOM_DEG)
            vr = rng.normal(size=3) * RANDOM_MM * 0.001
            moves.append(twist_matrix(wr, vr, pivot))
            kinds.append(dict(kind="random"))
        cands = [apply_rigid(stick, Mv[:3, :3], Mv[:3, 3], J) for Mv in moves]
        Gs = np.stack([Mv @ G_stick for Mv in moves])
        c_n = comfort.nats(Gs)
        tk.freeze(stick, part_pose=(Rp, tp))
        evs = tk.evaluate_batch(cands, part_pose=(Rp, tp), graph="frozen", node=True)
        if cap_n is not None:
            evs = [cap_unpinned(e_, tk.group_names, pinned, cap_n)[0] for e_ in evs]
        energies = []
        for k, (Mv, evk) in enumerate(zip(moves, evs)):
            (grip, forces) = grip_energy(evk, targets)
            pen = float((evk or {}).get("penetration_learned_mm") or 0.0)
            work = (
                MU * float((np.linalg.norm(nodes_t["normal_force"], axis=1) * node_travel(nodes_t, Mv)).sum())
                if nodes_t and len(nodes_t.get("x", []))
                else 0.0
            )
            mo_k = drive_of(evk)
            drive = float(mo_k.get("drive_normal") or 0.0)
            drive_room = drive + float(mo_k.get("friction_capacity") or 0.0)
            (rigid, _clear) = rigid_energy(evk)
            e = (
                W_COMFORT * c_n[k]
                + W_GRIP * grip
                + W_PEN * max(0.0, pen - PEN_FREE_MM) ** 2
                + work
                + W_DRIVE * max(0.0, -drive_room) ** 2
                + W_RIGID * rigid
            )
            drag = 0.0
            energies.append(
                dict(
                    kind=kinds[k]["kind"],
                    E=e,
                    comfort=float(c_n[k]),
                    grip=grip,
                    pen_mm=pen,
                    work_J=work,
                    drive_normal=drive,
                    drive_room=drive_room,
                    forces=forces,
                    rigid_mm2=rigid,
                    slip_drag=drag,
                    feasible=True,
                )
            )
        order_all = list(np.argsort([en["E"] for en in energies]))
        order_e = [k for k in order_all if energies[k]["feasible"]]
        n_rejected += sum((not en["feasible"] for en in energies))
        if order_e[0] != order_all[0]:
            limit_frames.append(t)
        best = int(order_e[0])
        tic2 = time.time()
        tried = []
        prev = s_out
        for b in order_e[:4]:
            s_try = ST.settle(
                cands[b]["global_orient"],
                cands[b]["hand_pose"],
                cands[b]["transl"],
                pins=pins,
                targets=targets,
                is_rhand=is_r,
                mode="learned",
                add_mean=False,
                sdf=sdf,
                scale=scale,
                part_pose=(Rp, tp),
                warm=prev,
                return_skin=False,
                contact_network="grasp",
            )
            (viol, _w) = rigid_energy(dict(groups=s_try.get("groups") or {}), nail_mm=-0.5, bone_mm=0.0)
            tried.append((viol, int(b), s_try))
            if viol <= 0.0:
                break
        (viol, best, s_out) = min(tried, key=lambda x: (x[0], order_e.index(x[1])))
        chosen = dict(
            kinds[best],
            index=best,
            slope_nats_per_m=slope,
            settles=len(tried),
            rigid_violation_mm2=round(viol, 3),
            slip_drag=energies[best].get("slip_drag"),
        )
        pose = {k: np.asarray(v, float) for (k, v) in s_out["settled_pose"].items()}
        ev = tk.evaluate(pose, part_pose=(Rp, tp), commit=True)
        (ev, clip_) = cap_unpinned(ev, tk.group_names, pinned, cap_n)
        if clip_:
            clip_frames[t] = clip_
        nodes = ev.get("node") if ev is not None else None
        record(
            t,
            pose,
            s_out,
            ev,
            chosen,
            energies,
            dict(candidates=round(tic2 - tic, 2), settle=round(time.time() - tic2, 2)),
        )
        f = frames[-1]
        desc = [en for en in energies if en["kind"].startswith("descent")]
        if desc:
            bd = min(desc, key=lambda en: en["E"])
            chosen["best_descent"] = dict(
                dE=bd["E"] - energies[0]["E"],
                d_comfort_J=W_COMFORT * (bd["comfort"] - energies[0]["comfort"]),
                work_J=bd["work_J"],
                d_grip=bd["grip"] - energies[0]["grip"],
            )
        print(f"hand path: sample {t} of {T - 1}, wrist comfort {f['comfort_pct']:.0f} pct", flush=True)
    G = np.stack([f["G"] for f in frames])
    np.savez_compressed(
        out_dir / "grasp_path.npz",
        G=G,
        part_motion=M[: len(frames)],
        axis_point=axis_p,
        axis_dir=axis_d,
        global_orient=np.stack([f["pose"]["global_orient"] for f in frames]),
        hand_pose=np.stack([f["pose"]["hand_pose"] for f in frames]),
        transl=np.stack([f["pose"]["transl"] for f in frames]),
        deformed=np.stack([f["deformed"] for f in frames]),
        pressure=np.stack([f["pressure"] for f in frames]),
        comfort_nats=np.array([f["comfort_nats"] for f in frames]),
        comfort_pct=np.array([f["comfort_pct"] for f in frames]),
        is_rhand=is_r,
        scale=scale,
        **{}
        if stances is None
        else dict(stance_xy=comfort.plan_xy[: len(frames)], stance_heading=comfort.plan_heading[: len(frames)]),
    )
    slip_frames = [f["frame"] for f in frames if (f["chosen"] or {}).get("kind") not in ("stick", "seat")]
    rot = [
        float(
            np.degrees(np.linalg.norm(R.from_matrix(f["G"][:3, :3] @ np.linalg.inv(M[f["frame"]][:3, :3])).as_rotvec()))
        )
        for f in frames
    ]
    report = dict(
        version=VERSION,
        contact_network="grasp",
        episode=ep.name,
        cid=cid,
        stance_dir=str(stance_dir),
        tag=tag,
        params=dict(
            w_comfort=W_COMFORT,
            w_grip=W_GRIP,
            w_pen=W_PEN,
            pen_free_mm=PEN_FREE_MM,
            w_drive=W_DRIVE,
            w_rigid=W_RIGID,
            mu=MU,
            steps_mm=STEPS_MM,
            random=RANDOM,
            random_deg=RANDOM_DEG,
            random_mm=RANDOM_MM,
            substeps=SUBSTEPS,
            seed=SEED,
            graph="frozen",
            slip_drag_limit="none",
            part_hold=None,
            unpinned_force_cap="band",
            unpinned_cap_N=cap_n,
            drive_slide="force",
            stance_plan=str(stance_plan) if stance_plan else None,
            stance_mode="chosen",
            stance_from_motion=None,
            step_frames=STEP_FRAMES,
        ),
        stances=stances,
        frames=len(frames),
        joint=dict(
            type=art.get("joint_type"),
            travel=art["frames"][-1].get("value"),
            axis_point=axis_p.tolist(),
            axis_dir=axis_d.tolist(),
        ),
        comfort_fk_check_mm=comfort.fk_check_mm,
        frame0_vs_seat=frame0_vs_seat,
        summary=dict(
            slip_frames=len(slip_frames),
            first_slip_frame=slip_frames[0] if slip_frames else None,
            grasp_rotation_on_part_deg_end=rot[-1],
            comfort_pct_start=frames[0]["comfort_pct"],
            comfort_pct_end=frames[-1]["comfort_pct"],
            comfort_pct_max=max((f["comfort_pct"] for f in frames)),
            min_finger_force=min((min(f["forces"].values()) if f["forces"] else 0.0 for f in frames)),
            frames_any_finger_below_half_target=sum(
                (any((f["forces"].get(k, 0.0) < 0.5 * v for (k, v) in targets.items())) for f in frames)
            ),
            frames_sliding=sum((f["sliding"] for f in frames)),
            nail_clearance_min_mm=min(
                (
                    v["nail"]
                    for f in frames
                    for v in (f.get("rigid_clearance") or {}).values()
                    if v.get("nail") is not None
                ),
                default=None,
            ),
            bone_clearance_min_mm=min(
                (
                    v["bone"]
                    for f in frames
                    for v in (f.get("rigid_clearance") or {}).values()
                    if v.get("bone") is not None
                ),
                default=None,
            ),
            drive_normal_min=min(
                (f["drive_normal"] for f in frames[1:] if f["drive_normal"] is not None), default=None
            ),
            slip_candidates_rejected=n_rejected,
            drag_limited_frames=limit_frames,
            unpinned_capped_frames=len(clip_frames),
            unpinned_capped_max_N=max((v for d_ in clip_frames.values() for v in d_.values()), default=None),
            unpinned_capped_first=dict(frame=min(clip_frames), groups=clip_frames[min(clip_frames)])
            if clip_frames
            else None,
            seconds=round(time.time() - t0, 1),
        ),
        per_frame=[
            {k: v for (k, v) in f.items() if k not in ("G", "pose", "deformed", "pressure", "skin", "skin_pressure")}
            for f in frames
        ],
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return dict(status="ok", grasp_path=str(out_dir / "grasp_path.npz"))
