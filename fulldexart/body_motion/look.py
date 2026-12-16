"""The look during the manipulation: the head follows the moving part within the range, speed and acceleration of a neck."""

import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

RX = R.from_euler("x", 90, degrees=True)
DEFAULTS = dict(
    lag_frames=(4.0, 8.0),
    alpha=(0.85, 1.0),
    wander_deg=(1.2, 2.2),
    wander_pitch=0.6,
    wander_sigma=(15.0, 24.0),
    wander_taper=12,
    cone_deg=70.0,
    bound=(40.0, 70.0),
    steep=(0.1, 0.3),
    ease_in=45,
    share_deg=30.0,
    share=0.35,
    neck_max=35.0,
    share_lead=8,
    share_phase="walk",
    span="all",
    release="ease",
    end_still=0,
    neck_share=0.5,
    delta_smooth=5.0,
    rom_twist=80.0,
    rom_flex=65.0,
    rom_ext=70.0,
    rom_lat=45.0,
    rom_knee=0.85,
    vmax_dps=120.0,
    guard_margin=2,
    guard_max_frames=90,
    guard_feather=3.0,
    guard_feather_pad=6,
    acc_max_dps2=1200.0,
    acc_sigma=2.5,
    acc_pad=5,
)
HOLD_DRIFT = dict(yaw_deg=2.83, sigma=8.0, fade=15, rms_cap_deg=2.4)


def smoothstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def damp(x, T):
    if T <= 0:
        return np.array(x, np.float64, copy=True)
    w0 = 1.0 / T
    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    v = np.zeros_like(x[0], dtype=np.float64)
    for i in range(1, len(x)):
        a_ = w0 * w0 * (x[i] - y[i - 1]) - 2.0 * w0 * v
        v = v + a_
        y[i] = y[i - 1] + v
    return y


def look_rotation(position, target, forward, cone_deg, bound_deg, steep):
    f = np.asarray(target, np.float64) - np.asarray(position, np.float64)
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
    f = f / (np.linalg.norm(f) + 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    hh = np.array([forward[0], forward[1], 0.0], np.float64)
    if np.linalg.norm(hh) > 1e-09:
        up = up + hh / np.linalg.norm(hh)
    u = up - up @ f * f
    u = u / (np.linalg.norm(u) + 1e-12)
    return np.stack([np.cross(u, f), u, f], 1)


def chain(go, bp):
    bp = np.asarray(bp, np.float64).reshape(len(go), -1, 3)
    G = R.from_rotvec(np.asarray(go, np.float64))
    out = {}
    for j in (3, 6, 9, 12, 15):
        G = G * R.from_rotvec(bp[:, j - 1])
        out[j] = G
    return out


def head_look(Jz15, tg_z, fw_z, G9z, f, f_s, f_c, p):
    R_t = look_rotation(Jz15, tg_z, fw_z, p["cone_deg"], p["bound"], p["steep"])
    R_full = R_t
    th = float(math.acos(float(np.clip(np.dot(G9z[:, 2], R_t[:, 2]), -1.0, 1.0))))
    e_ = math.radians(p["share_deg"])
    if p["share"] > 0:
        e_ = min(e_, p["share"] * th)
    if p["share_deg"] > 0:
        if th <= e_ + 1e-09:
            R_t = G9z
        else:
            fr_ = (th - e_) / th
            if p["neck_max"] > 0:
                fr_ = min(fr_, math.radians(p["neck_max"]) / th)
            R_t = Slerp([0.0, 1.0], R.from_matrix(np.stack([G9z, R_t])))([fr_]).as_matrix()[0]
        (e0, e1) = (f_s - p["share_lead"], f_c - p["share_lead"])
        w_e = 1.0 - smoothstep((f - e0) / max(e1 - e0, 1)) if p["share_phase"] == "walk" else 1.0
        if w_e < 1.0:
            R_t = Slerp([0.0, 1.0], R.from_matrix(np.stack([R_full, R_t])))([w_e]).as_matrix()[0]
    return R_t


def contact_point(J_fc, side):
    js = list(range(25, 40)) if side == "left" else list(range(40, 55))
    return np.asarray(J_fc, np.float64)[js].mean(0)


def _soft(a, L, knee):
    a = np.asarray(a, np.float64)
    k = knee * L
    m = np.abs(a)
    out = np.where(m <= k, m, k + (L - k) * np.tanh((m - k) / max(L - k, 1e-09)))
    return np.sign(a) * out


def rom_clamp(Q, p):
    q = Q.as_quat()
    tq = np.stack([np.zeros(len(q)), q[:, 1], np.zeros(len(q)), q[:, 3]], 1)
    n = np.linalg.norm(tq, axis=1, keepdims=True)
    tq = np.where(n > 1e-09, tq / np.maximum(n, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    T = R.from_quat(tq)
    S = Q * T.inv()
    tw = 2.0 * np.arctan2(tq[:, 1], tq[:, 3])
    tw = (tw + np.pi) % (2 * np.pi) - np.pi
    tw_c = _soft(tw, math.radians(p["rom_twist"]), p["rom_knee"])
    sw = S.as_rotvec()
    Lx = np.where(sw[:, 0] >= 0.0, math.radians(p["rom_flex"]), math.radians(p["rom_ext"]))
    Lz = math.radians(p["rom_lat"])
    r = np.sqrt((sw[:, 0] / Lx) ** 2 + (sw[:, 2] / Lz) ** 2)
    rc = _soft(r, 1.0, p["rom_knee"])
    sc = np.where(r > 1e-09, rc / np.maximum(r, 1e-09), 1.0)
    sw_c = np.stack([sw[:, 0] * sc, np.zeros(len(sw)), sw[:, 2] * sc], 1)
    Qc = R.from_rotvec(sw_c) * R.from_rotvec(tw_c[:, None] * np.array([0.0, 1.0, 0.0]))
    moved = np.degrees(np.linalg.norm((Qc * Q.inv()).as_rotvec(), axis=1))
    return (Qc, int((moved > 1.0).sum()))


def _mj(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def _qsmooth_local(Hm, frames, sigma, pad):
    F = len(Hm)
    qq = R.from_matrix(Hm).as_quat()
    for i in range(1, F):
        if qq[i] @ qq[i - 1] < 0:
            qq[i] = -qq[i]
    qs = gaussian_filter1d(qq, sigma, axis=0, mode="nearest")
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    wgt = np.zeros(F)
    for f0 in frames:
        for f in range(max(int(f0) - 2 * pad, 0), min(int(f0) + 2 * pad, F - 1) + 1):
            d_ = max(abs(f - int(f0)) - pad, 0)
            wgt[f] = max(wgt[f], 1.0 - smoothstep(d_ / max(pad, 1)))
    out = qq.copy()
    for f in np.where(wgt > 0)[0]:
        out[f] = Slerp([0.0, 1.0], R.from_quat(np.stack([qq[f], qs[f]])))([wgt[f]]).as_quat()[0]
    return R.from_quat(out).as_matrix()


def _speeds(Hm, fps=30.0):
    w = R.from_matrix(np.einsum("fij,fkj->fik", Hm[1:], Hm[:-1])).as_rotvec() * fps
    return (w, np.linalg.norm(w, axis=1))


def speed_guard(Hm, p):
    F = len(Hm)
    vmax = math.radians(p["vmax_dps"]) / 30.0
    H = np.array(Hm, copy=True)
    wins = []
    for _ in range(6):
        (_, sp) = _speeds(H, 1.0)
        bad = np.where(sp > vmax * 1.02)[0]
        if not len(bad):
            break
        cand = [[max(int(i) - p["guard_margin"], 0), min(int(i) + 1 + p["guard_margin"], F - 1)] for i in bad] + wins
        cand.sort()
        merged = []
        for a_, b_ in cand:
            if merged and a_ <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b_)
            else:
                merged.append([a_, b_])
        wins = []
        for a_, b_ in merged:
            while True:
                ang = float(np.linalg.norm(R.from_matrix(H[b_] @ H[a_].T).as_rotvec()))
                if b_ - a_ >= 1.875 * ang / vmax or b_ - a_ >= p["guard_max_frames"] or (a_ == 0 and b_ == F - 1):
                    break
                a_ = max(a_ - 1, 0)
                b_ = min(b_ + 1, F - 1)
            wins.append([a_, b_])
        wins.sort()
        mg = []
        for a_, b_ in wins:
            if mg and a_ <= mg[-1][1]:
                mg[-1][1] = max(mg[-1][1], b_)
            else:
                mg.append([a_, b_])
        wins = mg
        for a_, b_ in wins:
            sl = Slerp([0.0, 1.0], R.from_matrix(np.stack([H[a_], H[b_]])))
            t = _mj((np.arange(a_, b_ + 1) - a_) / max(b_ - a_, 1))
            H[a_ : b_ + 1] = sl(t).as_matrix()
    if wins and p.get("guard_feather", 0) > 0:
        fr_ = sorted({f for (a_, b_) in wins for f in (a_, b_)})
        H = _qsmooth_local(H, fr_, p["guard_feather"], int(p["guard_feather_pad"]))
    return (H, wins)


def accel_guard(Hm, p):
    (w, _) = _speeds(Hm, 30.0)
    acc = np.degrees(np.linalg.norm(np.diff(w, axis=0), axis=1)) * 30.0
    bad = np.where(acc > p["acc_max_dps2"])[0] + 1
    if not len(bad):
        return (Hm, [])
    return (_qsmooth_local(Hm, bad, p["acc_sigma"], int(p["acc_pad"])), [int(x) for x in bad])


def head_metrics(Hm):
    Hm = np.asarray(Hm, np.float64)
    w = R.from_matrix(np.einsum("fij,fkj->fik", Hm[1:], Hm[:-1])).as_rotvec() * 30.0
    sp = np.degrees(np.linalg.norm(w, axis=1))
    acc = np.degrees(np.linalg.norm(np.diff(w, axis=0), axis=1)) * 30.0
    jerk = np.degrees(np.linalg.norm(np.diff(w, 2, axis=0), axis=1)) * 30.0 * 30.0
    r = lambda x: round(float(x), 1)
    return dict(
        speed_p50=r(np.median(sp)),
        speed_p95=r(np.percentile(sp, 95)),
        speed_p99=r(np.percentile(sp, 99)),
        speed_max=r(sp.max()),
        acc_p95=r(np.percentile(acc, 95)),
        acc_max=r(acc.max()),
        jerk_p95=r(np.percentile(jerk, 95)),
        jerk_max=r(jerk.max()),
    )


def apply(go, bp, J, part_T, old_target, side, seg, seed, p=None):
    p = dict(DEFAULTS, **p or {})
    rng = np.random.default_rng(int(seed))
    U_ = lambda r: float(rng.uniform(*r))
    go = np.asarray(go, np.float64)
    F = len(go)
    bp3 = np.asarray(bp, np.float64).reshape(F, -1, 3).copy()
    J = np.asarray(J, np.float64)
    part_T = np.asarray(part_T, np.float64)
    (f_s, f_c, f_o) = (int(seg["reach"][0]), int(seg["manipulation"][0]), int(seg["release"][0]))
    f_c = int(np.clip(f_c, 0, F - 1))
    f_o = int(np.clip(f_o, f_c, F - 1))
    c_old = np.asarray(old_target, np.float64)
    c_fc = contact_point(J[f_c], side)
    Ti = np.linalg.inv(part_T[f_c])
    c_ref = Ti[:3, :3] @ c_fc + Ti[:3, 3]
    c_t = np.einsum("fij,j->fi", part_T[:, :3, :3], c_ref) + part_T[:, :3, 3]
    T_lag = U_(p["lag_frames"])
    alpha = U_(p["alpha"])
    anchor = c_t[f_c]
    tg = anchor[None] + alpha * (damp(c_t, T_lag) - anchor[None])
    ch = chain(go, bp3)
    G9 = ch[9]
    G12 = ch[12]
    G15 = ch[15]
    G9z = (RX * G9).as_matrix()
    G15m = G15.as_matrix()
    toz = lambda x: np.stack([x[..., 0], -x[..., 2], x[..., 1]], -1)
    Jz15 = toz(J[:, 15])
    tg_z = toz(tg)
    c_old_z = toz(c_old)
    G0z = RX * R.from_rotvec(go)
    fw_z = G0z.apply(np.array([0.0, 0.0, 1.0]))
    fw_z[:, 2] = 0.0
    w = np.zeros(F)
    e1_ = F - 1 - int(p["end_still"])
    f_end = F - 2 if p["span"] == "all" else min(f_c, F - 2)
    for f in range(1, f_end + 1):
        w[f] = smoothstep(f / max(p["ease_in"], 1)) if p["ease_in"] > 0 else 1.0
        if f >= f_o and p["release"] == "ease":
            w[f] *= 1.0 - smoothstep((f - f_o) / max(e1_ - f_o, 1))
    dv = np.zeros((F, 3))
    for f in range(1, F - 1):
        if w[f] <= 0.0:
            continue
        To = head_look(Jz15[f], c_old_z[f] if c_old_z.ndim == 2 else c_old_z, fw_z[f], G9z[f], f, f_s, f_c, p)
        Tn = head_look(Jz15[f], tg_z[f], fw_z[f], G9z[f], f, f_s, f_c, p)
        dv[f] = w[f] * R.from_matrix(Tn @ To.T).as_rotvec()
    if p["delta_smooth"] > 0:
        dv = gaussian_filter1d(dv, p["delta_smooth"], axis=0, mode="nearest")
    if p.get("hold_look"):
        dv[:] = 0.0
    turn = np.degrees(np.linalg.norm(dv, axis=1))
    Dy = RX.inv() * R.from_rotvec(dv) * RX
    Rnew = np.einsum("fij,fjk->fik", Dy.as_matrix(), G15m)
    sig_t = U_(p["wander_sigma"])
    amp = math.radians(U_(p["wander_deg"]))
    pad = int(4 * sig_t)
    n_ = gaussian_filter1d(rng.standard_normal((F + 2 * pad, 2)), sig_t, axis=0)[pad : pad + F]
    n_ = n_ / max(float(np.sqrt(np.mean(n_**2, axis=0)).mean()), 1e-09)
    n_[:, 0] *= amp
    n_[:, 1] *= amp * p["wander_pitch"]
    k = int(p["wander_taper"])
    if k > 0 and F > 2 * k + 2:
        tp = np.ones(F)
        tp[:k] = [smoothstep(i / k) for i in range(k)]
        tp[F - k :] = [smoothstep((F - 1 - i) / k) for i in range(F - k, F)]
        n_ *= tp[:, None]
    hold_drift = None
    if isinstance(p.get("hold_look"), dict):
        hl = p["hold_look"]
        (a_h, b_h) = (int(hl["shift_up"]["start"]) + int(hl["shift_up"]["frames"]), int(hl["shift_down"]["start"]))
        sg_h = float(HOLD_DRIFT["sigma"])
        pad_h = int(4 * sg_h)
        fd_h = float(HOLD_DRIFT["fade"])
        nh = gaussian_filter1d(
            np.random.default_rng([int(seed), 1104]).standard_normal((F + 2 * pad_h, 2)), sg_h, axis=0
        )[pad_h : pad_h + F] * math.sqrt(2.0 * math.sqrt(math.pi) * sg_h)
        amp_h = math.radians(float(HOLD_DRIFT["yaw_deg"]))
        nh[:, 0] *= amp_h
        nh[:, 1] *= amp_h * p["wander_pitch"]
        d_h = nh[a_h:b_h] - nh[a_h:b_h].mean(0)
        r_h = math.degrees(float(np.sqrt((d_h**2).sum(1).mean())))
        if r_h > float(HOLD_DRIFT["rms_cap_deg"]):
            nh = nh * (float(HOLD_DRIFT["rms_cap_deg"]) / r_h)
        wh = np.array([smoothstep((f - (a_h - fd_h)) / fd_h) * (1.0 - smoothstep((f - b_h) / fd_h)) for f in range(F)])
        n_ = n_ + nh * wh[:, None]
        hold_drift = dict(HOLD_DRIFT, frames=[a_h, b_h])
    up = np.array([0.0, 1.0, 0.0])
    for f in range(F):
        right = Rnew[f][:, 0]
        Rw = R.from_rotvec(n_[f, 0] * up) * R.from_rotvec(n_[f, 1] * right)
        Rnew[f] = Rw.as_matrix() @ Rnew[f]
    (Qh, rom_frames) = rom_clamp(G9.inv() * R.from_matrix(Rnew), p)
    (Rnew, guard_wins) = speed_guard((G9 * Qh).as_matrix(), p)
    (Qh, rom2) = rom_clamp(G9.inv() * R.from_matrix(Rnew), p)
    (Rnew, acc_frames) = accel_guard((G9 * Qh).as_matrix(), p)
    Q = R.from_matrix(np.einsum("fij,fkj->fik", Rnew, G15m))
    Qn = R.from_rotvec(p["neck_share"] * Q.as_rotvec())
    G12n = Qn * G12
    bp3[:, 11] = (G9.inv() * G12n).as_rotvec()
    bp3[:, 14] = (G12n.inv() * R.from_matrix(Rnew)).as_rotvec()
    Hn = (G12n * R.from_rotvec(bp3[:, 14])).as_matrix()
    eyes_o = 0.5 * (J[:, 23] + J[:, 24])
    J15n = J[:, 12] + (G12n * G12.inv()).apply(J[:, 15] - J[:, 12])
    eyes_n = J15n + (R.from_matrix(Hn) * G15.inv()).apply(eyes_o - J[:, 15])

    def off(Hm_, eyes_, pts):
        d = pts - eyes_
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-09)
        return np.degrees(np.arccos(np.clip(np.einsum("fi,fi->f", Hm_[:, :, 2], d), -1.0, 1.0)))

    ob = off(G15m, eyes_o, c_t)
    oa = off(Hn, eyes_n, c_t)
    ph = dict(walk=(0, f_s), reach=(f_s, f_c), manipulation=(f_c, f_o), release=(f_o, F))
    r1 = lambda x: round(float(x), 1)
    view = {
        k_: dict(before=r1(np.median(ob[a_:b_])), after=r1(np.median(oa[a_:b_])))
        for (k_, (a_, b_)) in ph.items()
        if b_ > a_
    }
    info = dict(
        rule="the target on the part, a slow wander, limits on range and speed",
        seed=int(seed),
        lag_frames=round(T_lag, 2),
        alpha=round(alpha, 3),
        wander_deg=round(math.degrees(amp), 2),
        **{} if hold_drift is None else dict(hold_drift=hold_drift),
        wander_sigma=round(sig_t, 1),
        contact=[round(float(x), 3) for x in c_fc],
        old_target=[round(float(x), 3) for x in c_old.reshape(-1, 3)[-1]],
        contact_travel_m=round(float(np.linalg.norm(c_t[-1] - c_t[0])), 3),
        turn_deg=dict(p50=r1(np.median(turn)), max=r1(turn.max())),
        rom_frames=rom_frames,
        rom_frames_after_guard=rom2,
        accel_guard_frames=acc_frames,
        speed_guard=dict(windows=guard_wins, frames=int(sum((b_ - a_ + 1 for (a_, b_) in guard_wins)))),
        part_off_axis_deg=view,
        before=head_metrics(G15m),
        after=head_metrics(Hn),
    )
    return (bp3.reshape(F, -1), Hn, eyes_n, tg, info)
