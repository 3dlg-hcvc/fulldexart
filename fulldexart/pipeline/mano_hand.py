"""The prediction's MANO hands and the exact wrist of its body motion.

Hands: stock MANO (zero shape, flat hand mean). On the frames of the deformable hand simulation the active hand is the simulated
hand (its root rotation, translation and finger pose as simulated); on every other frame, and for the other hand on every frame, a
hand is the body's hand: the SMPL-X wrist joint's world frame (G, p) carried by one fixed rigid map (C, t), R_root = G C,
root = p + G t. The map is the least-squares rigid fit of the MANO hand's vertices (relative to its root joint) onto the SMPL-X
hand's vertices (relative to its wrist joint) of the generated body at the T pose with flat hands, over all 778 vertices of the
MANO -> SMPL-X vertex correspondence.

Exact wrist: on the simulated frames the body's arm ends exactly at the simulated hand's wrist. The wrist frame that the map turns
into the simulated hand's root is the target; one Gauss-Newton / Levenberg-Marquardt solve over the simulated frames and a margin
on either side changes the spine and the active arm by the least amount that reaches it (see exact_wrist).
"""
import os
import pickle

import numpy as np
import torch
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation as Rot
from torch.func import jacfwd, vmap

from fulldexart import paths
from fulldexart.body_motion import wrist_comfort
from fulldexart.priors.models.fk import FK
from fulldexart.priors.models.decoder import wrist_axes

WRIST = {"left": 20, "right": 21}                     # SMPL-X wrist joints
ARM = {"left": [13, 16, 18, 20], "right": [14, 17, 19, 21]}   # collar, shoulder, elbow, wrist
SPINE = [3, 6, 9]                                     # spine1, spine2, spine3

# exact wrist: anatomical ranges (deg) of the elbow and the shoulder
ELBOW_FLEX_DEG = (0.0, 150.0)
ELBOW_SIDE_DEG = 5.0
ELBOW_TWIST_DEG = (-50.0, 70.0)
SHOULDER_TWIST_DEG = (-70.0, 10.0)
# exact wrist: window margin (frames) and the weights of the energy (lengths in mm, angles in rad)
MARGIN = 12            # frames on either side of the simulated frames over which the change blends in and out
W_POS = 1e4            # wrist position on the simulated frames (per mm^2)
W_ROT = 1e4            # wrist rotation on the simulated frames (half the squared Frobenius distance, in deg^2)
LAM_ARM = 1.0          # change of each arm joint (rad^2)
LAM_SPINE = 1.0        # change of each spine joint (rad^2)
LAM_DISP = 1.0         # displacement of the neck, the head, the other arm and the active shoulder joint (mm^2)
MU_VEL = 30.0          # first difference in time of the changes (rad^2)
MU_ACC = 1e4           # second difference in time of the changes (rad^2)
W_ANAT = 1e6           # anatomical range excess beyond the generated motion's own (rad^2)
W_LIM = 1e6            # change of the collar beyond COLLAR_LIM_DEG and of each spine joint beyond SPINE_LIM_DEG (rad^2)
COLLAR_LIM_DEG = 20.0
SPINE_LIM_DEG = 10.0
ITERATIONS = 40

_MANO = {}


def mano_file(side):
    return os.path.join(paths.get("mano_models"), "MANO_RIGHT.pkl" if side == "right" else "MANO_LEFT.pkl")


def mano_model(side):
    import smplx
    if side not in _MANO:
        _MANO[side] = smplx.create(mano_file(side), model_type="mano", is_rhand=side == "right", use_pca=False,
                                   flat_hand_mean=True, batch_size=1).eval()
    return _MANO[side]


def mano_rest(side):
    """stock MANO at the rest pose (zero shape, root at the origin): vertices (778, 3) and the root joint (3,)."""
    z3 = torch.zeros(1, 3)
    with torch.no_grad():
        o = mano_model(side)(global_orient=z3, hand_pose=torch.zeros(1, 45), transl=z3, betas=torch.zeros(1, 10))
    return o.vertices.numpy().astype(np.float64)[0], o.joints.numpy().astype(np.float64)[0, 0]


def hand_vertex_ids():
    """the MANO -> SMPL-X vertex correspondence: SMPL-X vertex ids of the 778 MANO vertices per hand."""
    with open(paths.get("mano_smplx_vertex_ids"), "rb") as f:
        d = pickle.load(f, encoding="latin1")
    return {"left": np.asarray(d["left_hand"], np.int64), "right": np.asarray(d["right_hand"], np.int64)}


def kabsch(A, B):
    """rigid (R, t) minimising |R A + t - B|^2 over corresponding rows."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return Rm, cb - Rm @ ca


def hand_map(model, betas, side, vids, posed):
    """(C, t, J0): the rigid map of MANO (relative to its root) onto the SMPL-X hand (relative to its wrist joint) of `model` with
    `betas` at the T pose with flat hands; J0 = MANO's rest root joint."""
    ml = model.left_hand_mean.detach().numpy().reshape(1, 45)
    mr = model.right_hand_mean.detach().numpy().reshape(1, 45)
    z = np.zeros((1, 3))
    V, J = posed(model, betas, z, np.zeros((1, 63)), z, -ml, -mr)
    V, J = V[0].numpy().astype(np.float64), J[0].numpy().astype(np.float64)
    S = V[vids[side]] - J[WRIST[side]]
    Mv, J0 = mano_rest(side)
    C, t = kabsch(Mv - J0, S)
    return C, t, J0


def wrist_world(model, go_s, bp_s, side, A, b, Jp_s):
    """the SMPL-X wrist joint's world frame per frame: rotation G (n, 3, 3) (the chain of global_orient + body_pose) and position
    p (n, 3) (the body's joints Jp_s, solver frame); x_world = A x_solver + b."""
    par = model.parents.numpy()
    n = len(go_s)
    Rl = Rot.from_rotvec(np.concatenate([np.asarray(go_s, np.float64)[:, None], np.asarray(bp_s, np.float64).reshape(n, 21, 3)], 1)
                         .reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3)
    chain = []
    j = WRIST[side]
    while j >= 0:
        chain.append(j)
        j = int(par[j])
    G = np.tile(np.eye(3), (n, 1, 1))
    for j in reversed(chain):
        G = G @ Rl[:, j]
    return np.einsum("ij,njk->nik", A, G), np.asarray(Jp_s, np.float64)[:, WRIST[side]] @ A.T + b


def body_hand(G, p, C, t, J0, hp_flat):
    """MANO parameters of a hand attached to the SMPL-X wrist frame (G, p) by the map (C, t)."""
    Rr = G @ C
    root = p + np.einsum("nij,j->ni", G, t)
    return dict(global_orient=Rot.from_matrix(Rr).as_rotvec(), transl=root - J0[None], hand_pose=np.asarray(hp_flat, np.float64).copy())


def hands(follow, model, betas, go_s, bp_s, lh_flat, rh_flat, Jp_s, A, b, vids, posed, active):
    """-> (params {side: dict(global_orient, hand_pose, transl) (F, k), world}, maps {side: (C, t, J0)}). follow: the deformable
    hand simulation's record of the active hand (frames, is_rhand, global_orient, hand_pose, transl)."""
    F = len(go_s)
    frames = np.asarray(follow["frames"], int)
    if not (np.all(np.diff(frames) == 1) and frames[0] >= 0 and frames[-1] < F):
        raise ValueError(f"simulated frames are not a contiguous range of the motion's {F} frames: {frames[:3]} .. {frames[-3:]}")
    sim_side = "right" if bool(np.asarray(follow["is_rhand"])) else "left"
    if active != sim_side:
        raise ValueError(f"the simulated hand ({sim_side}) is not the motion's active hand ({active})")
    params, maps = {}, {}
    for side in ("left", "right"):
        C, t, J0 = hand_map(model, betas, side, vids, posed)
        G, p = wrist_world(model, go_s, bp_s, side, A, b, Jp_s)
        prm = body_hand(G, p, C, t, J0, lh_flat if side == "left" else rh_flat)
        if side == sim_side:
            for k in ("global_orient", "hand_pose", "transl"):
                prm[k][frames] = np.asarray(follow[k], np.float64)
        params[side] = prm
        maps[side] = (C, t, J0)
    return params, maps


def wrist_targets(params, side, frames, C, t, J0, A, b):
    """the SMPL-X wrist frame that the map turns into the hand's root on `frames`: G = R_root C^T, p = J0_world - G t, in the solver
    frame (x_world = A x_solver + b)."""
    Rr = Rot.from_rotvec(np.asarray(params[side]["global_orient"], np.float64)[frames]).as_matrix()
    J0w = np.asarray(params[side]["transl"], np.float64)[frames] + np.asarray(J0, np.float64)[None]
    Gw = Rr @ np.asarray(C, np.float64).T
    pw = J0w - np.einsum("nij,j->ni", Gw, np.asarray(t, np.float64))
    return np.einsum("ji,njk->nik", A, Gw), (pw - b) @ A


def _rod(v):
    """rotation vectors (..., 3) -> matrices (..., 3, 3), differentiable."""
    th = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-24)
    k = v / th
    z = torch.zeros_like(k[..., 0])
    K = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1),
                     torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=v.dtype) + s * K + (1 - c) * (K @ K)


def _qexp(v):
    """rotation vectors (..., 3) -> unit quaternions (..., 4) [w, x, y, z], differentiable through 0."""
    th = v.norm(dim=-1, keepdim=True)
    s = torch.where(th > 1e-07, torch.sin(0.5 * th) / th.clamp_min(1e-12), 0.5 - th * th / 48.0)
    return torch.cat([torch.cos(0.5 * th), v * s], -1)


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _qmat(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _qlog(q):
    """unit quaternions -> rotation vectors (angle in [0, pi])."""
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(n, q[..., :1])
    return v * torch.where(n > 1e-09, ang / n.clamp_min(1e-12), 2.0 / q[..., :1].clamp_min(1e-06))


def _swing_twist(q, axis):
    """unit quaternions (..., 4), unit axis (3,) -> the twist angle about the axis (rad, (-pi, pi]) and the swing's rotation vector
    (R = swing twist)."""
    w, v = q[..., :1], q[..., 1:]
    tv = (v * axis).sum(-1, keepdim=True) * axis
    tn = torch.sqrt(w * w + (tv * tv).sum(-1, keepdim=True)).clamp_min(1e-12)
    tw_w, tw_v = w / tn, tv / tn
    sg = torch.where(tw_w < 0, -1.0, 1.0)
    tw_w, tw_v = tw_w * sg, tw_v * sg
    twist = 2.0 * torch.atan2((tw_v * axis).sum(-1), tw_w[..., 0])
    sw_w = w * tw_w + (v * tw_v).sum(-1, keepdim=True)
    sw_v = -w * tw_v + tw_w * v - torch.cross(v, tw_v, dim=-1)
    s2 = torch.where(sw_w < 0, -1.0, 1.0)
    sw_w, sw_v = sw_w * s2, sw_v * s2
    n = sw_v.norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(n, sw_w.clamp_min(1e-12))
    return twist, sw_v * torch.where(n > 1e-09, ang / n.clamp_min(1e-12), torch.full_like(n, 2.0))


def _exc(x, lo, hi):
    return torch.relu(lo - x) + torch.relu(x - hi)


def exact_wrist(model, betas, go_s, bp, tl_s, side, frames, G_t, p_t):
    """body_pose (F, 63) whose active arm ends at the wrist targets (G_t, p_t) (solver frame) on `frames`, solved once over the
    window W = [frames[0] - MARGIN, frames[-1] + MARGIN] (clipped to the motion).

    Unknowns: per window frame, a local increment on each joint of the chain pelvis -> spine1 -> spine2 -> spine3 -> collar ->
    shoulder -> elbow -> wrist: R_j = R_j,motion exp(d_j), so |d_j| is the joint's geodesic change. The pelvis (global_orient,
    transl), the legs, the neck and head, the other arm's own joint rotations and the fingers keep the motion's values.
    Energy, a sum of squares (Gauss-Newton / Levenberg-Marquardt over all window frames at once; the normal matrix is block-banded):
      W_POS |p_wrist - p*|^2 (mm^2) + W_ROT |G_wrist - G*|_F^2 / 2 (~ deg^2)        on `frames`: the exact wrist
      + LAM_ARM |d_arm|^2 + LAM_SPINE |d_spine|^2                                    the smallest change
      + LAM_DISP sum_k |x_k - x_k,motion|^2 (mm^2), k = neck, head, the other collar / shoulder / elbow / wrist and the active
            shoulder joint: the trunk and the collar pay for how far they carry the rest of the body and the shoulder joint, so they
            move only where the arm's own reach (shoulder, elbow, wrist) cannot get there
      + MU_VEL |d_f - d_f-1|^2 + MU_ACC |d_f+1 - 2 d_f + d_f-1|^2                    smooth in time; where the motion continues past
            the window the increments are 0, so the change blends in and out over the margins with no step at the window's edges
      + W_ANAT sum_k relu(excess_k(new) - excess_k(motion))^2                       anatomical ranges never worse than the motion's
            (k: the wrist range of wrist_comfort.ROM per axis and ROM_TOTAL about the pose prior's wrist axes; the elbow's flexion,
            its sideways swing and its axial twist about the rest forearm; the shoulder's twist about the rest upper arm)
      + W_LIM (relu(|d_collar| - COLLAR_LIM)^2 + sum_spine relu(|d_spine_j| - SPINE_LIM)^2)
            the shoulder girdle and the trunk change by at most COLLAR_LIM_DEG and SPINE_LIM_DEG per spine joint (soft limits:
            W_LIM x^2 for x rad past a limit against W_POS per mm^2 of wrist error)
    The temporal terms only choose among the exact solutions (21 degrees of freedom for 6 constraints) and shape the margins."""
    axes = wrist_axes(FK("cpu"), torch.device("cpu"))
    axes = {k: v.to(torch.float64) for k, v in axes.items()}
    dt = torch.float64
    frames = np.asarray(frames, int)
    bp = np.asarray(bp, np.float64)
    F = len(bp)
    f0, f1 = int(frames[0]), int(frames[-1])
    a_, b_ = max(0, f0 - MARGIN), min(F - 1, f1 + MARGIN)
    win = np.arange(a_, b_ + 1)
    n = len(win)
    tm = torch.as_tensor(np.isin(win, frames).astype(np.float64), dtype=dt)
    tidx = np.searchsorted(win, frames)
    nb = int(model.num_betas)
    bt = torch.zeros(nb, dtype=dt)
    bt[:min(nb, len(betas))] = torch.as_tensor(np.asarray(betas, np.float64)[:nb])
    with torch.no_grad():
        vsh = model.v_template.to(dt) + torch.einsum("vck,k->vc", model.shapedirs.to(dt)[:, :, :nb], bt)
        J = model.J_regressor.to(dt) @ vsh
    par = model.parents.numpy()
    arm = ARM[side]
    other = ARM["left" if side == "right" else "right"]
    chain = SPINE + arm
    k_ = len(chain)
    D = 3 * k_
    fixed_pre = []
    j = int(par[chain[0]])
    while j > 0:
        fixed_pre.append(j)
        j = int(par[j])
    fixed_pre = fixed_pre[::-1]
    go = torch.as_tensor(np.asarray(go_s, np.float64)[win], dtype=dt)
    tl = torch.as_tensor(np.asarray(tl_s, np.float64)[win], dtype=dt)
    bpw = torch.as_tensor(bp[win].reshape(n, 21, 3), dtype=dt)
    q_run = _qexp(torch.stack([bpw[:, j - 1] for j in chain], 1))
    G = _rod(go)
    p = J[0][None] + tl
    for j in fixed_pre:
        p = (G @ (J[j] - J[int(par[j])])[None, :, None])[..., 0] + p
        G = G @ _rod(bpw[:, j - 1])
    G_b, p_b, j_b = G, p, fixed_pre[-1] if fixed_pre else 0
    with torch.no_grad():
        Gr = {0: _rod(go)}
        pr = {0: J[0][None] + tl}
        for j in range(1, 22):
            pj = int(par[j])
            pr[j] = (Gr[pj] @ (J[j] - J[pj])[None, :, None])[..., 0] + pr[pj]
            Gr[j] = Gr[pj] @ _rod(bpw[:, j - 1])
        carried = [12, 15] + other
        Lk = torch.stack([(Gr[9].transpose(-1, -2) @ (pr[k] - pr[9])[..., None])[..., 0] for k in carried], 1)
        X0 = torch.stack([pr[k] for k in carried], 1)
        Xsh = pr[arm[1]]
    Gt = torch.zeros(n, 3, 3, dtype=dt)
    pt = torch.zeros(n, 3, dtype=dt)
    Gt[tidx] = torch.as_tensor(np.asarray(G_t, np.float64), dtype=dt)
    pt[tidx] = torch.as_tensor(np.asarray(p_t, np.float64), dtype=dt)
    Gt[tm == 0] = torch.eye(3, dtype=dt)
    sgn = 1.0 if side == "right" else -1.0
    k_sh, k_el, k_wr = chain.index(arm[1]), chain.index(arm[2]), chain.index(arm[3])
    fore = J[arm[3]] - J[arm[2]]
    fore = fore / fore.norm()
    hinge = torch.tensor([0.0, -1.0 if side == "left" else 1.0, 0.0], dtype=dt)
    hinge = hinge - hinge @ fore * fore
    hinge = hinge / hinge.norm()
    upper = J[arm[2]] - J[arm[1]]
    upper = upper / upper.norm()
    band, total = wrist_comfort.ROM[side], wrist_comfort.ROM_TOTAL[side]
    R_ = np.radians
    DEG = (180.0 / np.pi) ** 2
    lam = torch.tensor([LAM_SPINE if j in SPINE else LAM_ARM for j in chain], dtype=dt).repeat_interleave(3)
    lim_k = torch.tensor([R_(SPINE_LIM_DEG) if j in SPINE else R_(COLLAR_LIM_DEG) if j == arm[0] else 1000.0 for j in chain], dtype=dt)

    def anat1(q):
        ew = wrist_comfort.band_excess(_qlog(q[k_wr]), side, axes, band, total)
        tw_e, sw_e = _swing_twist(q[k_el], fore)
        flex = (sw_e * hinge).sum(-1)
        sideways = (sw_e - flex * hinge).norm(dim=-1)
        tw_s, _ = _swing_twist(q[k_sh], upper)
        return torch.stack([ew, _exc(flex, R_(ELBOW_FLEX_DEG[0]), R_(ELBOW_FLEX_DEG[1])), torch.relu(sideways - R_(ELBOW_SIDE_DEG)),
                            _exc(sgn * tw_e, R_(ELBOW_TWIST_DEG[0]), R_(ELBOW_TWIST_DEG[1])),
                            _exc(sgn * tw_s, R_(SHOULDER_TWIST_DEG[0]), R_(SHOULDER_TWIST_DEG[1]))], -1)

    def fk1(q, Gb, pb):
        G_, p_, pj = Gb, pb, j_b
        G9, p9, psh = None, None, None
        for kk, j in enumerate(chain):
            p_ = G_ @ (J[j] - J[pj]) + p_
            if j == arm[1]:
                psh = p_
            G_ = G_ @ _qmat(q[kk])
            pj = j
            if j == 9:
                G9, p9 = G_, p_
        return G_, p_, G9, p9, psh

    def res1(d1, qr, Gb, pb, gt, ptt, m, exr, lk, x0, xsh):
        q = _qmul(qr, _qexp(d1.reshape(k_, 3)))
        Gw, pw, G9, p9, psh = fk1(q, Gb, pb)
        r = [np.sqrt(W_POS) * m * (pw - ptt) * 1000.0, np.sqrt(W_ROT * 0.5 * DEG) * m * (Gw - gt).reshape(9), torch.sqrt(lam) * d1,
             np.sqrt(W_ANAT) * torch.relu(anat1(q) - exr), np.sqrt(LAM_DISP) * (psh - xsh) * 1000.0,
             np.sqrt(W_LIM) * torch.relu(torch.sqrt((d1.reshape(k_, 3) ** 2).sum(-1) + 1e-18) - lim_k),
             np.sqrt(LAM_DISP) * (p9[None] + lk @ G9.T - x0).reshape(-1) * 1000.0]
        return torch.cat(r)

    with torch.no_grad():
        ex_run = vmap(anat1)(q_run)
    args = (q_run, G_b, p_b, Gt, pt, tm, ex_run, Lk, X0, Xsh)
    RES = vmap(res1)
    JAC = vmap(jacfwd(res1))
    pad_l, pad_r = a_ > 0, b_ < F - 1
    m_ = n + 2 * pad_l + 2 * pad_r
    E_ = np.zeros((m_, n))
    E_[2 * pad_l + np.arange(n), np.arange(n)] = 1.0
    D1 = (np.eye(m_, k=1) - np.eye(m_))[:-1] @ E_
    D2 = (np.eye(m_, k=2) - 2 * np.eye(m_, k=1) + np.eye(m_))[:-2] @ E_
    Tq = MU_VEL * D1.T @ D1 + MU_ACC * D2.T @ D2
    bw = 3 * D - 1
    iu_a, iu_c = np.triu_indices(D)
    blk_r = np.tile(bw + iu_a - iu_c, n)
    blk_c = (np.arange(n)[:, None] * D + iu_c[None]).reshape(-1)
    tq_f, tq_f2 = [], []
    for f in range(n):
        for f2 in range(f, min(n, f + 3)):
            if Tq[f, f2] != 0:
                tq_f.append(f)
                tq_f2.append(f2)
    tq_f, tq_f2 = np.asarray(tq_f, int), np.asarray(tq_f2, int)
    tq_r = np.repeat(bw + (tq_f - tq_f2) * D, D)
    tq_c = (tq_f2[:, None] * D + np.arange(D)[None]).reshape(-1)
    tq_v = np.repeat(Tq[tq_f, tq_f2], D)

    def energy(d_):
        r = RES(d_.reshape(n, D), *args)
        dd = d_.reshape(n, D).numpy()
        return float((r ** 2).sum()) + float(np.einsum("fd,fg,gd->", dd, Tq, dd))

    d = torch.zeros(n * D, dtype=dt)
    E = energy(d)
    lm = 0.001
    for _ in range(ITERATIONS):
        dd = d.reshape(n, D)
        r = RES(dd, *args)
        Jm = JAC(dd, *args)
        Hb = torch.einsum("nmi,nmj->nij", Jm, Jm).numpy()
        g = torch.einsum("nmi,nm->ni", Jm, r).numpy() + Tq @ dd.numpy()
        ab = np.zeros((bw + 1, n * D))
        ab[blk_r, blk_c] += Hb[:, iu_a, iu_c].reshape(-1)
        ab[tq_r, tq_c] += tq_v
        diag = ab[bw].copy()
        accepted = False
        for _ in range(12):
            ab[bw] = diag * (1.0 + lm) + 1e-09
            step = solveh_banded(ab, -g.reshape(-1), lower=False)
            d_new = d + torch.as_tensor(step, dtype=dt)
            E_new = energy(d_new)
            if E_new < E:
                accepted = True
                break
            lm *= 10.0
        if not accepted:
            break
        rel = (E - E_new) / max(E, 1e-30)
        d, E = d_new, E_new
        lm = max(lm / 10.0, 1e-09)
        if rel < 1e-08 or float(np.abs(step).max()) < 1e-09:
            break
    with torch.no_grad():
        new_rv = _qlog(_qmul(q_run, _qexp(d.reshape(n, k_, 3)))).numpy()
    bp_o = bp.copy().reshape(F, 21, 3)
    for kk, j in enumerate(chain):
        bp_o[win, j - 1] = new_rv[:, kk]
    return bp_o.reshape(bp.shape)
