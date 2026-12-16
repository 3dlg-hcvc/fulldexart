"""Roll of the grip: the hand may turn about the axis of the handle it holds as the part moves, within the range that
keeps its contacts, so that the wrist stays comfortable.
"""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

LEVER_MIN = 0.03
MAX_STEP = 4.0
RADIUS = 0.035
RECLOSE = 0.012


def sdf_fn(gz):
    from scipy.ndimage import map_coordinates

    (o, h, Vg) = (
        np.asarray(gz["grid_origin"], float),
        float(gz["grid_spacing"]),
        np.asarray(gz["grid_values"], np.float32),
    )

    def f(P):
        idx = ((np.asarray(P, float) - o) / h).T
        return map_coordinates(Vg, idx, order=1, mode="constant", cval=1.0)

    return f


def palm_ids(side, wj):
    from fulldexart.scene.body_model import full_shape_smplx
    from fulldexart.scene.body_model import mano_smplx_vertex_ids as _mano_smplx_vertex_ids

    rid = np.asarray(_mano_smplx_vertex_ids(side))
    mdl = full_shape_smplx("cpu", "male")
    return np.nonzero(mdl.lbs_weights.detach().numpy()[rid][:, wj] > 0.9)[0]


def rot_about(u, c, phi):
    Rm = R.from_rotvec(np.radians(phi) * u).as_matrix()
    M = np.eye(4)
    M[:3, :3] = Rm
    M[:3, 3] = c - Rm @ c
    return M


def run(episode_dir, cid, body_bundle, base, out, spec_only=False):
    """Writes to `out` the hand path `base` with the roll of the grip solved for the body of body_bundle (the simulation
    inputs of a body pass). spec_only: the path unrolled with the axis and the range of its roll, for the key body
    poses. An existing `out` is returned as it is.
    """
    import trimesh
    import fulldexart.hand_simulation.wrist_range as WR

    ep = Path(episode_dir).name
    out = Path(out)
    if out.exists():
        return dict(status="ok", grasp_path=str(out / "grasp_path.npz"))
    bd = Path(body_bundle)
    hp = dict(np.load(base, allow_pickle=True))
    M = np.asarray(hp["part_motion"], float)
    G = np.asarray(hp["G"], float)
    D = np.asarray(hp["deformed"], float)
    T = len(M)
    gl_ = sorted(bd.glob("*.grid.npz")) if bd.exists() else []
    if not gl_:
        import fulldexart.grasp_synthesis.grasp_fits as GF_

        (_, ent_) = GF_.registry_entry(ep, cid)
        inp_ = Path(ent_["fem_inputs_dir"])
        fz_ = np.load(inp_ / f"{ep}__{cid}.npz", allow_pickle=False)
        gl_ = [inp_ / str(fz_["grid_file"])]
    gz = np.load(gl_[0], allow_pickle=True)
    sdf = sdf_fn(gz)
    Mi0 = np.linalg.inv(G[0])
    H0 = D[0] @ Mi0[:3, :3].T + Mi0[:3, 3]
    s0 = sdf(H0)
    C = np.nonzero(np.abs(s0) < 0.0015)[0]
    pen0 = float(max(0.0, -s0.min()))
    pm = trimesh.Trimesh(np.asarray(gz["part_vertices"], float), np.asarray(gz["part_faces"]), process=False)
    (S, _) = trimesh.sample.sample_surface_even(pm, 20000, seed=0) if len(pm.faces) else (np.zeros((0, 3)), None)
    cc = H0[C].mean(0) if len(C) else H0.mean(0)
    Sn = S[np.linalg.norm(S - cc, axis=1) < RADIUS]
    if len(Sn) < 50:
        Sn = S[np.argsort(np.linalg.norm(S - cc, axis=1))[:500]]
    ctr = Sn.mean(0)
    (ev, evec) = np.linalg.eigh(np.cov((Sn - ctr).T))
    u = evec[:, -1] / np.linalg.norm(evec[:, -1])
    elong = float(np.sqrt(ev[-1] / max(ev[-2], 1e-12)))
    ja_d = np.asarray(hp["axis_dir"], float).reshape(3)
    ja_d /= np.linalg.norm(ja_d)
    ja_p = np.asarray(hp["axis_point"], float).reshape(3)
    rot_end = float(np.degrees(np.linalg.norm(R.from_matrix(M[-1][:3, :3]).as_rotvec())))
    lever = float(np.linalg.norm(np.cross(ctr - ja_p, ja_d))) if rot_end > 1 else np.inf
    if (bd / "seat.json").exists():
        seat0 = json.loads((bd / "seat.json").read_text(encoding="utf-8"))
        pins = {g: np.asarray(v, int) for (g, v) in (seat0.get("pins") or {}).items()}
        b0 = np.load(bd / "bundle.npz", allow_pickle=True)
        palm = palm_ids(seat0["side"], int(b0["wrist_joint"]))
    else:
        pins = {g: np.asarray(v, int) for (g, v) in json.loads(str(gz["pins_json"])).items()}
        side0 = "right" if bool(np.asarray(hp["is_rhand"]).reshape(())) else "left"
        palm = palm_ids(side0, 21 if side0 == "right" else 20)
    ppen0 = float(max(0.0, -s0[palm].min()))
    grid = np.arange(-120, 121, 2.0)
    (pen, reach) = (np.zeros(len(grid)), np.zeros(len(grid)))
    for i, ph in enumerate(grid):
        Q = rot_about(u, ctr, ph)
        s = sdf(H0 @ Q[:3, :3].T + Q[:3, 3])
        pen[i] = max(0.0, -s[palm].min())
        reach[i] = max([float(np.abs(s[v]).min()) for v in pins.values()] or [0.0])
    i0 = int(np.argmin(np.abs(grid)))
    ok = (pen <= max(0.002, ppen0 + 0.001)) & (reach <= RECLOSE)
    ok[i0] = True
    (lo_, hi_) = (i0, i0)
    while lo_ - 1 >= 0 and ok[lo_ - 1]:
        lo_ -= 1
    while hi_ + 1 < len(grid) and ok[hi_ + 1]:
        hi_ += 1
    if lever < LEVER_MIN:
        lo_ = hi_ = i0
    allowed = grid[lo_ : hi_ + 1]
    if spec_only:
        rep = dict(
            version=out.name,
            base=Path(base).parent.name,
            spec_only=True,
            episode=ep,
            cid=cid,
            grid_from=str(bd),
            axis=dict(
                point=ctr.round(4).tolist(), dir=u.round(4).tolist(), elongation=round(elong, 2), samples=int(len(Sn))
            ),
            lever_m=round(lever, 3) if np.isfinite(lever) else None,
            contacts=int(len(C)),
            rest_penetration_mm=round(pen0 * 1000, 2),
            rest_palm_penetration_mm=round(ppen0 * 1000, 2),
            allowed_deg=[float(allowed[0]), float(allowed[-1])],
            max_step_deg=MAX_STEP,
        )
        hp2 = dict(hp)
        hp2.update(
            roll_axis_point=ctr,
            roll_axis_dir=u,
            roll_allowed_deg=np.array([allowed[0], allowed[-1]], float),
            roll_max_step_deg=4.0,
            roll_lever_m=float(lever) if np.isfinite(lever) else -1.0,
        )
        out.mkdir(parents=False)
        np.savez_compressed(out / "grasp_path.npz", **hp2)
        (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return dict(status="ok", grasp_path=str(out / "grasp_path.npz"))
    b = np.load(bd / "bundle.npz", allow_pickle=True)
    wx = np.load(bd / "wrist_extra.npz", allow_pickle=True)
    seat = json.loads((bd / "seat.json").read_text(encoding="utf-8"))
    side = seat["side"]
    bfr = list(np.asarray(b["frames"]).astype(int))
    (m0, m1) = seat["segments"]["manipulation"]
    Pt = np.asarray(b["part_T_world"], float)
    Pw = np.asarray(b["palm_T_world"], float)
    Fw = np.asarray(wx["forearm_T_world"], float)
    qm = [bfr.index(f) for f in range(m0, m1 + 1) if f in bfr]
    ang_b = np.array(
        [
            np.degrees(np.linalg.norm(R.from_matrix(Pt[q][:3, :3] @ Pt[qm[0]][:3, :3].T).as_rotvec()))
            + 1000 * np.linalg.norm(Pt[q][:3, 3] - Pt[qm[0]][:3, 3])
            for q in qm
        ]
    )
    ang_p = np.array(
        [
            np.degrees(np.linalg.norm(R.from_matrix(M[k][:3, :3]).as_rotvec()))
            + 1000 * np.linalg.norm(M[k][:3, 3] - M[0][:3, 3])
            for k in range(T)
        ]
    )
    (Bnd, Cnd) = (np.asarray(WR.ROM[side]), np.asarray(WR.COMFORT[side]))
    cost = np.zeros((T, len(allowed)))
    exc_r = np.zeros((T, len(allowed)))
    phi_b = np.zeros(T)
    exc_b = np.zeros(T)
    fk = []
    for k in range(T):
        j0 = fk[-1] if fk else 0
        j = j0 + int(np.argmin(np.abs(ang_b[j0:] - ang_p[k])))
        fk.append(j)
        q = qm[j]
        uk = M[k][:3, :3] @ u
        ck = M[k][:3, :3] @ ctr + M[k][:3, 3]
        Hb_ = WR.components(np.einsum("ji,jk->ik", Fw[q][:3, :3], Pw[q][:3, :3])[None], side)[0]
        exc_b[k] = np.maximum(0.0, np.maximum(Bnd[:, 0] - Hb_[:3], Hb_[:3] - Bnd[:, 1])).sum() + max(
            0.0, Hb_[3] - WR.ROM_TOTAL[side]
        )
        for i, ph in enumerate(allowed):
            Hk = rot_about(uk, ck, ph - phi_b[k]) @ Pw[q]
            cmp = WR.components(np.einsum("ji,jk->ik", Fw[q][:3, :3], Hk[:3, :3])[None], side)[0]
            er = np.maximum(0.0, np.maximum(Bnd[:, 0] - cmp[:3], cmp[:3] - Bnd[:, 1])).sum() + max(
                0.0, cmp[3] - WR.ROM_TOTAL[side]
            )
            ec = np.maximum(0.0, np.maximum(Cnd[:, 0] - cmp[:3], cmp[:3] - Cnd[:, 1])).sum() + max(
                0.0, cmp[3] - WR.COMFORT_TOTAL[side]
            )
            exc_r[k, i] = er
            cost[k, i] = er**2 + 0.01 * ec**2 + 0.02 * ph**2
    acc = cost[0].copy()
    back = np.zeros((T, len(allowed)), int)
    dd_ = allowed[:, None] - allowed[None, :]
    dphi = np.where(np.abs(dd_) <= 4.000000001, dd_**2 * 0.5, np.inf)
    for k in range(1, T):
        tot = acc[None, :] + dphi
        back[k] = np.argmin(tot, 1)
        acc = cost[k] + tot[np.arange(len(allowed)), back[k]]
    path_i = [int(np.argmin(acc))]
    for k in range(T - 1, 0, -1):
        path_i.append(int(back[k][path_i[-1]]))
    path_i = path_i[::-1]
    phi = allowed[path_i]
    i_zero = int(np.argmin(np.abs(allowed)))
    rep = dict(
        version=out.name,
        base=Path(base).parent.name,
        body=str(bd),
        body_path=None,
        episode=ep,
        cid=cid,
        wrist_model="range of motion",
        body_wrist_rom_excess_deg=dict(
            max=round(float(exc_b.max()), 1),
            frames=int((exc_b > 5).sum()),
            body_path_roll_deg=[float(phi_b.min()), float(phi_b.max())],
        ),
        axis=dict(
            point=ctr.round(4).tolist(), dir=u.round(4).tolist(), elongation=round(elong, 2), samples=int(len(Sn))
        ),
        lever_m=round(lever, 3) if np.isfinite(lever) else None,
        contacts=int(len(C)),
        rest_penetration_mm=round(pen0 * 1000, 2),
        rest_palm_penetration_mm=round(ppen0 * 1000, 2),
        allowed_deg=[float(allowed[0]), float(allowed[-1])],
        roll_deg=dict(
            min=float(phi.min()),
            max=float(phi.max()),
            start=float(phi[0]),
            end=float(phi[-1]),
            max_step=float(np.abs(np.diff(phi)).max()) if T > 1 else 0.0,
            cap=MAX_STEP,
        ),
        wrist_rom_excess_deg=dict(
            rigid_max=round(float(exc_r[:, i_zero].max()), 1),
            rolled_max=round(float(exc_r[np.arange(T), path_i].max()), 1),
            rigid_frames=int((exc_r[:, i_zero] > 5).sum()),
            rolled_frames=int((exc_r[np.arange(T), path_i] > 5).sum()),
        ),
    )
    Q = np.stack([rot_about(M[k][:3, :3] @ u, M[k][:3, :3] @ ctr + M[k][:3, 3], phi[k]) for k in range(T)])
    G2 = np.einsum("kij,kjl->kil", Q, G)
    D2 = np.einsum("kij,kvj->kvi", Q[:, :3, :3], D) + Q[:, None, :3, 3]
    go2 = np.stack(
        [
            (R.from_matrix(Q[k][:3, :3]) * R.from_rotvec(np.asarray(hp["global_orient"][k], float))).as_rotvec()
            for k in range(T)
        ]
    )
    tl2 = np.einsum("kij,kj->ki", Q[:, :3, :3], np.asarray(hp["transl"], float)) + Q[:, :3, 3]
    hp2 = dict(hp)
    hp2.update(
        G=G2,
        deformed=D2.astype(np.float32),
        global_orient=go2,
        transl=tl2,
        roll_deg=phi,
        roll_axis_point=ctr,
        roll_axis_dir=u,
    )
    out.mkdir()
    np.savez_compressed(out / "grasp_path.npz", **hp2)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return dict(status="ok", grasp_path=str(out / "grasp_path.npz"))
