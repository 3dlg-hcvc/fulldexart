"""The hand path of a one-sided contact (a press or a push): the contact keeps its place on the part while the hand turns
to the direction that keeps the wrist comfortable, and the pads stay on the surface.
"""

import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
import fulldexart.body_motion.hand_path as CGP
import fulldexart.grasp_synthesis.grasp_fits as GF
import fulldexart.hand_simulation.deformable_hand.settle as ST
import fulldexart.hand_simulation.cosimulation.press as PL
from fulldexart.hand_simulation.cosimulation.bundle import load_call
from fulldexart.hand_simulation.cosimulation.fields import _field_of

PAD_MM = 2.0
TILT_STEP_DEG = 5.0
DIRECTIONS = 96
EVERY = 4
SHIFT_ITERS = 8
SHIFT_STEP_MM = 3.0
SMOOTH_FRAMES = 2.0
STEP_MM = 0.3
COMFORT_PCT = 95.0


def run(bundle, base, out):
    """Writes to `out` the press path of a one-sided contact from the hand path `base` and the body of `bundle` (the
    simulation inputs of a body pass). Returns the path's file (grasp_path).
    """
    t0 = time.time()
    BD = Path(bundle)
    out = Path(out)
    call = load_call(BD)
    seat = call["seat"]
    side = seat["side"]
    is_r = side == "right"
    sdf = _field_of(call["grid"], call.get("grid_far"))
    sdf = ST._grid(*sdf) if isinstance(sdf, tuple) else sdf
    z = dict(np.load(base, allow_pickle=True))
    Mp = np.asarray(z["part_motion"], float)
    T = len(Mp)
    G_old = np.asarray(z["G"], float)
    (go0, hp0, tr0) = (
        np.asarray(z["global_orient"][0], float),
        np.asarray(z["hand_pose"][0], float),
        np.asarray(z["transl"][0], float),
    )
    scale = float(np.asarray(z["scale"]).reshape(()))
    pm = PL.PadModel(ST, is_r, scale)
    pins = {g: np.asarray(v, int) for (g, v) in seat["pins"].items() if g != "palm"}
    rows = {g: pm.rows_m[v] for (g, v) in pins.items()}
    J0 = np.asarray(ST._mano().forward(np.zeros(10), np.zeros(3), np.zeros(45))[1][0], float)
    Jm = J0 if is_r else J0 * np.array([-1.0, 1.0, 1.0])
    rel0 = pm.rel_of(go0, hp0)
    root0 = pm.root_t(tr0)
    X0 = {g: pm.points(rel0, root0, r) for (g, r) in rows.items()}
    Nrm = {}
    for g, x in X0.items():
        (_, n_) = sdf.query(x)
        Nrm[g] = n_ / np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-09)
    c0 = np.mean([x.mean(0) for x in X0.values()], axis=0)
    nbar = np.mean([n_.mean(0) for n_ in Nrm.values()], axis=0)
    nbar = nbar / max(np.linalg.norm(nbar), 1e-09)
    allg = list(X0)
    pair = [float(Nrm[p].mean(0) @ Nrm[q].mean(0)) for (i, p) in enumerate(allg) for q in allg[i + 1 :]]
    one_sided = min(pair) > 0.0 if pair else True
    Rpart = Mp[:, :3, :3]
    ck = np.einsum("tij,j->ti", Rpart, c0) + Mp[:, :3, 3]
    sd_plane = lambda x: sdf.query(np.asarray(x))[0]
    gap0 = {g: PL.soft_min(sd_plane(pm.points(rel0, root0, pm.tip[g]))) for g in rows}
    palm0 = float(sd_plane(pm.points(rel0, root0, pm.palm)).min())
    nail0 = {g: (float(sd_plane(pm.points(rel0, root0, pm.nail[g])).min()) - gap0[g]) * 1000.0 for g in rows}
    bone0 = min((float(sd_plane(pm.points(rel0, root0, pm.bone[g])).min()) for g in rows))
    STEP = np.radians(TILT_STEP_DEG)

    def hand_at(R_, shift):
        go = (Rot.from_matrix(R_) * Rot.from_rotvec(go0)).as_rotvec()
        tw = c0 - R_ @ c0 + shift * nbar
        return (go, R_ @ (tr0 + Jm) + tw - Jm)

    def reach(axis):
        hp = hp0.copy()
        shift = 0.0
        phi = 0.0
        while phi < np.pi:
            ph = phi + STEP
            R_ = Rot.from_rotvec(ph * axis).as_matrix()
            ok = False
            for it in range(SHIFT_ITERS):
                (go, tr) = hand_at(R_, shift)
                root_t = pm.root_t(tr)
                relc = pm.rel_of(go, hp)
                (miss, nail) = ({}, {})
                for g in rows:
                    (relc, inf) = PL.digit_on_surface(
                        pm, g, relc, root_t, sd_plane, gap0[g], iters=8, nail_mm=min(nail0[g], PL.NAIL_MM), seat=rel0
                    )
                    (miss[g], nail[g]) = (inf["miss_mm"], inf["nail_mm"])
                lift = max(miss.values())
                nail_in = any((nail[g] < min(nail0[g], 0.0) - 0.1 for g in rows))
                if abs(min(miss.values())) <= PAD_MM and lift <= PAD_MM and (not nail_in):
                    ok = True
                    break
                shift = shift - 0.001 * min(max(lift, SHIFT_STEP_MM if nail_in else 0.0), SHIFT_STEP_MM)
            palm_d = float(sd_plane(pm.points(relc, root_t, pm.palm)).min())
            bone_d = min((float(sd_plane(pm.points(relc, root_t, pm.bone[g])).min()) for g in rows))
            if not ok or palm_d < min(palm0, 0.0) or bone_d < min(bone0, ST.BONE_CLEAR):
                break
            (phi, hp) = (ph, pm.hp_of(relc))
        return phi

    def sphere(N):
        i_ = np.arange(N) + 0.5
        ph = np.arccos(1 - 2 * i_ / N)
        th = np.pi * (1 + 5**0.5) * i_
        return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)

    dirs = sphere(DIRECTIONS)
    phis = np.array([reach(u) for u in dirs]) if one_sided else np.zeros(len(dirs))
    spacing = np.sqrt(4 * np.pi / len(dirs))

    def radius(U):
        c = U @ dirs.T
        w = np.maximum(c - np.cos(1.5 * spacing), 0.0) ** 2 + 1e-12
        return (w * phis).sum(1) / w.sum(1)

    def inside(w):
        n_ = np.linalg.norm(w, axis=1)
        return (n_ < 1e-06) | (n_ <= radius(w / np.maximum(n_[:, None], 1e-09)))

    E = BD.parents[3]
    cid = BD.parents[0].name
    Krun = Path(seat["body_run"])
    comfort = CGP.Comfort(E, GF.fit_dir(E, cid), Krun.parent, "cpu")
    comfort.set_stance_from_motion(Krun, T)
    G0 = G_old[0]

    def Gs_of(t, W):
        Rt = Rot.from_rotvec(W).as_matrix()
        R_ = np.einsum("ij,njk->nik", Rpart[t], Rt)
        D = np.tile(np.eye(4), (len(W), 1, 1))
        D[:, :3, :3] = R_
        D[:, :3, 3] = ck[t] - np.einsum("nij,j->ni", R_, c0)
        return D @ G0

    pad_r = float(
        np.mean(
            [
                np.sqrt(
                    ((pm.points(rel0, root0, pm.tip[g]) - pm.points(rel0, root0, pm.tip[g]).mean(0)) ** 2).sum(1).mean()
                )
                for g in rows
            ]
        )
    )
    cap = STEP_MM * 0.001 / max(pad_r, 0.001)
    wt = np.zeros((T, 3))
    E3 = np.concatenate([np.eye(3), -np.eye(3)])
    w_old = np.stack([Rot.from_matrix(Rpart[t].T @ G_old[t][:3, :3] @ G0[:3, :3].T).as_rotvec() for t in range(T)])
    nats_ok = float(np.percentile(np.asarray(comfort.hc.model.meta["calib"], float), COMFORT_PCT))
    if one_sided:
        for t in range(T):
            comfort.at(t)
            w0 = wt[t - 1].copy() if t else np.zeros(3)
            wh = Rot.from_matrix(Rpart[t].T @ Rpart[max(t - 1, 0)] @ Rot.from_rotvec(w0).as_matrix()).as_rotvec()
            (d_h, d_o) = (wh - w0, w_old[t] - w0)
            hold = w0 + d_h * min(1.0, cap / max(float(np.linalg.norm(d_h)), 1e-09))
            toward = w0 + d_o * min(1.0, cap / max(float(np.linalg.norm(d_o)), 1e-09))
            w = hold
            for it in range(3):
                C = np.stack([hold, w0, toward, w] + [w + d * cap * e for d in (0.25, 0.5, 1.0) for e in E3])
                dn = np.linalg.norm(C - w0, axis=1)
                ok_ = inside(C) | (np.linalg.norm(C - w_old[t], axis=1) <= cap + 1e-09) | (np.arange(len(C)) == 2)
                C = C[ok_ & (dn <= cap + 1e-09)]
                if len(C) == 0:
                    w = w0
                    break
                over = np.maximum(comfort.nats(Gs_of(t, C)) - nats_ok, 0.0)
                w = C[int(np.argmin(over + 0.001 * np.degrees(np.linalg.norm(C - wh, axis=1))))]
            wt[t] = w
    wf = gaussian_filter1d(wt, SMOOTH_FRAMES, axis=0, mode="nearest")
    Rtilt = Rot.from_rotvec(wf).as_matrix()
    Rk = np.einsum("tij,tjk->tik", Rpart, Rtilt)
    sh = np.zeros(T)
    info_f = []
    if one_sided:
        hp = hp0.copy()
        shift = 0.0
        ks = sorted(set(list(range(0, T, max(1, int(EVERY)))) + [T - 1]))
        for k in ks:
            for it in range(SHIFT_ITERS):
                (go, tr) = hand_at(Rtilt[k], shift)
                root_t = pm.root_t(tr)
                relc = pm.rel_of(go, hp)
                (miss, nail) = ({}, {})
                for g in rows:
                    (relc, inf) = PL.digit_on_surface(
                        pm, g, relc, root_t, sd_plane, gap0[g], iters=8, nail_mm=min(nail0[g], PL.NAIL_MM), seat=rel0
                    )
                    (miss[g], nail[g]) = (inf["miss_mm"], inf["nail_mm"])
                lift = max(miss.values())
                if lift <= PAD_MM:
                    break
                shift = shift - 0.001 * min(lift, SHIFT_STEP_MM)
            hp = pm.hp_of(relc)
            sh[k] = shift
            info_f.append(
                dict(
                    sample=k,
                    tilt_deg=round(float(np.degrees(np.linalg.norm(wf[k]))), 1),
                    shift_mm=round(shift * 1000.0, 1),
                    miss={g: round(v, 2) for (g, v) in miss.items()},
                    nail={g: round(v, 2) for (g, v) in nail.items()},
                )
            )
        sh = np.interp(np.arange(T), ks, sh[ks])
    sh = gaussian_filter1d(sh, SMOOTH_FRAMES, mode="nearest")
    nk = np.einsum("tij,j->ti", Rpart, nbar)
    tk = ck - np.einsum("tij,j->ti", Rk, c0) + sh[:, None] * nk
    Dk = np.tile(np.eye(4), (T, 1, 1))
    Dk[:, :3, :3] = Rk
    Dk[:, :3, 3] = tk
    D0 = np.asarray(z["deformed"], float)[0]
    z2 = dict(z)
    z2.update(
        G_timing=G_old,
        transl_timing=np.asarray(z["transl"], float),
        G=np.einsum("tij,jl->til", Dk, G0),
        deformed=(np.einsum("tij,vj->tvi", Rk, D0) + tk[:, None]).astype(np.float32),
        global_orient=np.stack([(Rot.from_matrix(Rk[i]) * Rot.from_rotvec(go0)).as_rotvec() for i in range(T)]),
        transl=np.stack([Rk[i] @ (tr0 + Jm) + tk[i] - Jm for i in range(T)]),
        hand_pose=np.repeat(hp0[None], T, 0),
        press_tilt=wf,
        press_contact=c0,
        press_normal=nbar,
        press_pins=json.dumps({g: v.tolist() for (g, v) in pins.items()}),
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "grasp_path.npz", **z2)
    ang = lambda Rm: float(np.degrees(np.linalg.norm(Rot.from_matrix(Rm).as_rotvec())))
    nats_old = np.zeros(T)
    nats_new = np.zeros(T)
    for t in range(T):
        comfort.at(t)
        (nats_old[t], nats_new[t]) = comfort.nats(np.stack([G_old[t], z2["G"][t]]))
    rep = dict(
        version="press_path",
        nats_ok=round(nats_ok, 2),
        bundle=str(BD),
        base=str(base),
        one_sided=bool(one_sided),
        normals_min_dot=min(pair) if pair else None,
        pads=list(rows),
        contact=c0.tolist(),
        normal=nbar.tolist(),
        part_deg=ang(Rpart[-1]),
        path_palm_world_deg=ang(Rk[-1]),
        path_palm_in_part_deg=ang(Rtilt[-1]),
        old_palm_world_deg=ang(G_old[-1][:3, :3] @ G_old[0][:3, :3].T),
        comfort_old=[round(float(nats_old.mean()), 2), round(float(nats_old.max()), 2), round(float(nats_old[-1]), 2)],
        comfort_new=[round(float(nats_new.mean()), 2), round(float(nats_new.max()), 2), round(float(nats_new[-1]), 2)],
        cap_deg=round(float(np.degrees(cap)), 2),
        pad_r_mm=round(pad_r * 1000.0, 1),
        seconds=round(time.time() - t0, 1),
        samples=info_f,
        tilt_deg=[round(float(np.degrees(x)), 1) for x in np.linalg.norm(wf, axis=1)],
        reach_deg=[round(float(np.degrees(x)), 0) for x in phis],
        reach_dirs=np.round(dirs, 3).tolist(),
        shift_mm=[round(float(x) * 1000.0, 2) for x in sh],
    )
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return dict(status="ok", grasp_path=str(out / "grasp_path.npz"))
