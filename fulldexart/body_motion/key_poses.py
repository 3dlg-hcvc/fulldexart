"""Key body poses: whole-body poses that hold the grasp at the start and the end of the manipulation (and standing before
and after). They are solved together from many starts: the hand on its target, the body clear of the scene and of
itself, balanced over the feet, and likely under the pose prior.
"""

from __future__ import annotations
from fulldexart.body_motion import posture_data as PD
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

RX = R.from_euler("x", 90, degrees=True)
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
(ELBOW_SLOT, FLEX_SIGN) = ({"left": 17, "right": 18}, {"left": -1.0, "right": 1.0})
TOE_SLOTS = [9, 10]


def run_toes(e):
    t_ = getattr(e, "toes", None)
    if t_ is None:
        t_ = np.asarray(e.seed["body_pose"], np.float32).reshape(21, 3)[TOE_SLOTS]
    return np.asarray(t_, np.float32).reshape(2, 3)


def sole_floor_offsets(e, toes=None):
    import torch

    toes = run_toes(e) if toes is None else np.asarray(toes, np.float32).reshape(2, 3)
    key = toes.tobytes()
    hit = getattr(e, "_sole_floor_off", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    W = e.model.lbs_weights
    bp = torch.zeros(1, 21, 3, dtype=W.dtype, device=W.device)
    bp[0, TOE_SLOTS] = torch.as_tensor(toes, dtype=W.dtype, device=W.device)
    z3 = torch.zeros(1, 3, dtype=W.dtype, device=W.device)
    with torch.no_grad():
        V = e.body_geometry(bp.reshape(1, 63), z3, z3, dict(model=e.model, betas=e.betas), return_verts=True).vertices[
            0, :, 1
        ]
    off = []
    for side in ("left", "right"):
        sole_ = torch.as_tensor(e.sole[side]["sole_vertex_ids"], device=V.device).long()
        anc_ = torch.as_tensor(e.sole[side]["anchor_vertex_ids"], device=V.device).long()
        off.append(V[anc_] - V[sole_].min())
    off = torch.cat(off).detach().cpu().numpy().astype(np.float32)
    assert len(off) == len(e.sole["anchor_vertex_ids"])
    e._sole_floor_off = (key, off)
    return off


SEG_FRAC = dict(
    head=0.0694, upt=0.1596, mpt=0.1633, lpt=0.1117, upper=0.0271, fore=0.0162, hand=0.0061, thigh=0.1416, shank=0.0433
)
MVT_STAND = 200.0
BODY_MASS = 75.0
CONT_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 14]


def posture_select_data(J, wj):
    J = np.asarray(J, np.float64)
    lr = J[:, 1] - J[:, 2]
    fw = np.stack([-lr[:, 2], np.zeros(len(J)), lr[:, 0]], -1)
    fw /= np.linalg.norm(fw, axis=1, keepdims=True).clip(1e-09)
    mid = 0.5 * (J[:, 7] + J[:, 8])
    ahead = ((J[:, 0] - mid) * fw).sum(-1) * 100.0
    up = J[:, 12] - J[:, 0]
    lean = np.degrees(np.arctan2((up * fw).sum(-1), up[:, 1]))

    def flex(a, b, c):
        (u, v) = (J[:, a] - J[:, b], J[:, c] - J[:, b])
        return 180.0 - np.degrees(
            np.arccos(
                np.clip(
                    (u * v).sum(-1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)).clip(1e-12), -1.0, 1.0
                )
            )
        )

    knee = 0.5 * (flex(1, 4, 7) + flex(2, 5, 8))
    h = (J[:, wj, 1] - mid[:, 1]) * 100.0
    d = ((J[:, wj] - mid) * fw).sum(-1) * 100.0
    r = np.stack([ahead, lean, knee], 1) - np.stack([h, d, np.ones(len(J))], 1) @ np.asarray(
        PD.opening_posture_model()["B"], np.float64
    )
    nll = 0.5 * np.einsum("ni,ij,nj->n", r, np.asarray(PD.opening_posture_model()["Si"], np.float64), r)
    w = 1.0 / (1.0 + np.exp(-(h - PD.opening_posture_model()["h50"]) / PD.opening_posture_model()["s"]))
    return (nll, w)


def standing_effort(J):
    g_ = 9.81 * BODY_MASS
    mid = lambda a, b, w=0.5: J[:, a] + w * (J[:, b] - J[:, a])
    above_l = [(SEG_FRAC["head"], J[:, 15]), (SEG_FRAC["upt"], mid(9, 12)), (SEG_FRAC["mpt"], mid(3, 9))]
    for sh, el, wr in ((16, 18, 20), (17, 19, 21)):
        above_l += [
            (SEG_FRAC["upper"], mid(sh, el, 0.436)),
            (SEG_FRAC["fore"], mid(el, wr, 0.43)),
            (SEG_FRAC["hand"], J[:, wr]),
        ]
    above_h = above_l + [(SEG_FRAC["lpt"], mid(0, 3))]
    above_k = above_h + [(SEG_FRAC["thigh"], mid(1, 4, 0.41)), (SEG_FRAC["thigh"], mid(2, 5, 0.41))]
    hx_ = J[:, 2] - J[:, 1]
    fwd_ = torch.stack([-hx_[:, 2], torch.zeros_like(hx_[:, 0]), hx_[:, 0]], -1)
    fwd_ = fwd_ / (fwd_.norm(dim=-1, keepdim=True) + 1e-09)

    def moment(parts, pivot, share=1.0):
        m_ = sum((m for (m, _) in parts))
        c_ = sum((m * c for (m, c) in parts)) / m_
        d_ = c_ - pivot
        return share * g_ * m_ * ((d_ * fwd_).sum(-1).pow(2) + 1e-10).sqrt()

    tau = dict(
        lumbar=moment(above_l, J[:, 3]),
        hip=moment(above_h, mid(1, 2)),
        knee_l=moment(above_k, J[:, 4], 0.5),
        knee_r=moment(above_k, J[:, 5], 0.5),
    )
    return (sum(((v / MVT_STAND).pow(2) for v in tau.values())), tau)


def com_of(J):
    tot = sum((m for (m, *_) in DE_LEVA))
    return sum((m * (J[:, a] + u * (J[:, b] - J[:, a])) for (m, a, b, u) in DE_LEVA)) / tot


def support_halfplanes(soles_xz):
    from scipy.spatial import ConvexHull

    h = ConvexHull(soles_xz)
    eq = h.equations.copy()
    eq[:, 2] += 0.02
    return eq


def spine_twist_deg(pose):
    M = None
    for j in (2, 5, 8):
        r = pose[:, j]
        th = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-12)
        k = r / th
        z = torch.zeros_like(k[:, 0])
        K = torch.stack([z, -k[:, 2], k[:, 1], k[:, 2], z, -k[:, 0], -k[:, 1], k[:, 0], z], -1).reshape(-1, 3, 3)
        Rj = (
            torch.eye(3, device=pose.device, dtype=pose.dtype)[None]
            + torch.sin(th)[..., None] * K
            + (1 - torch.cos(th))[..., None] * (K @ K)
        )
        M = Rj if M is None else M @ Rj
    return torch.rad2deg(torch.atan2(M[:, 2, 0] - M[:, 0, 2], M[:, 0, 0] + M[:, 2, 2]))


def solve_program(
    e,
    prior,
    grasp,
    stand=None,
    steps=1200,
    margin=0.01,
    w_wrist=50.0,
    w_wrist_rot=20.0,
    w_scene=100.0,
    w_prior=0.05,
    w_floor=20.0,
    w_balance=10.0,
    w_hyper=1000.0,
    w_init=2.0,
    w_feet=20.0,
    lr=0.008,
    contact_support=True,
    contact_m=0.015,
    feet_groups=None,
    w_wrist_rom=0.0,
    w_self=0.0,
    w_hang=0.0,
    w_lean=0.0,
    lean_free_deg=10.0,
    centre=None,
    w_centre=0.0,
    w_reach=0.0,
    reach_max=0.6,
    face=None,
    w_face=0.0,
    face_free_deg=35.0,
    w_step=0.0,
    step_free_cm=10.0,
    keep_best=False,
    feet_relative_balance=False,
    w_ext=0.0,
    ext_max=0.85,
    w_wrist_comfort=0.0,
    w_roll=4.0,
    roll_step_deg=4.0,
    select="score",
    w_effort=0.0,
    w_cont=0.0,
    cont_pelvis=0.0,
    fallback="depth",
    trace=None,
    w_stack=0.0,
    w_drop=0.0,
    cont_height=1.0,
    select_prior=0.0,
    w_wpeople=0.0,
    w_apeople=0.0,
    arm_branch_deg=0.0,
    select_data=None,
    w_twist=0.0,
    twist_free_deg=20.0,
):
    import fulldexart.scene.scene_occupancy as SO
    from fulldexart.priors.models.fk import FK
    from fulldexart.priors.models.state import quat_mul, quat_to_rotvec, rotvec_to_quat

    dev = e.dev
    T = lambda a_: torch.tensor(np.asarray(a_, np.float32), device=dev)
    nfk = FK(dev)
    qRX = T(RX.as_quat())[None]
    seed_toes = T(run_toes(e))
    W = e.model.lbs_weights.detach()
    dom = W.argmax(1)
    rid = torch.as_tensor(e.rid, device=dev).long()
    not_hand = torch.ones(W.shape[0], dtype=torch.bool, device=dev)
    not_hand[rid] = False
    not_hand = not_hand & ~torch.isin(
        dom,
        torch.tensor(
            [18, 20] + list(range(25, 40)) if e.side == "left" else [19, 21] + list(range(40, 55)), device=dev
        ),
    )
    try:
        from fulldexart.priors.models.decoder import wrist_axes, wrist_excess

        w_axes = wrist_axes(nfk, dev)
    except ImportError:
        wrist_excess = w_axes = None
        if w_wrist_rom > 0:
            raise
    (sc_self, self_keep) = (None, None)
    if w_self > 0:
        from fulldexart.body_motion.body_self_collision import BodySelfCollision

        sc_self = BodySelfCollision(e.model, e.betas, device=dev, deterministic=e.deterministic)
        arms_ = ("l_arm_upper", "l_arm_lower", "l_hand", "r_arm_upper", "r_arm_lower", "r_hand")
        bodyp_ = ("torso", "l_leg_upper", "r_leg_upper")
        self_keep = [
            i
            for (i, (a_, b_)) in enumerate(sc_self.pairs)
            if a_ in arms_ and b_ in bodyp_ or (b_ in arms_ and a_ in bodyp_)
        ]
    free_ = "left" if e.side == "right" else "right"
    free_j = (16, 18, 20) if free_ == "left" else (17, 19, 21)
    free_slots = [12, 15, 17, 19] if free_ == "left" else [13, 16, 18, 20]
    stands = (
        []
        if stand is None
        else [dict(stand, name=stand.get("name", "stand"))]
        if isinstance(stand, dict)
        else list(stand)
    )
    groups = [dict(g, kind="grasp") for g in grasp] + [dict(s_, kind="stand") for s_ in stands]
    (Pg, P_) = (len(grasp), len(groups))
    names = [g["name"] for g in groups]
    fg = [list(range(P_))] if not feet_groups else [[names.index(n_) for n_ in grp] for grp in feet_groups]
    assert sorted((i for grp in fg for i in grp)) == list(range(P_)), (
        f"feet_groups {feet_groups} must cover {names} once"
    )
    B = len(groups[0]["inits"])
    assert all((len(g["inits"]) == B for g in groups))
    Vs = []
    for g in groups:
        Vs.append(
            e.fk([dict(s, body_pose=np.asarray(s["body_pose"], np.float32).reshape(63)) for s in g["inits"]])[
                0
            ].reshape(-1, 3)
        )
    allv = np.concatenate(Vs)
    (lo, hi) = (allv.min(0) - 0.6, allv.max(0) + 0.6)
    sdfs = [SO.SceneSDF(g["solids"], e.floor, lo, hi, device=dev) for g in groups]
    sweep_sdfs = [SO.SceneSDF(g["sweep"], e.floor, lo, hi, device=dev) if g.get("sweep") else None for g in groups]
    has_sweep = any((s_ is not None for s_ in sweep_sdfs))
    act_j = [16, 18, 20] + list(range(25, 40)) if e.side == "left" else [17, 19, 21] + list(range(40, 55))
    not_arm = ~torch.isin(dom, torch.tensor(act_j, device=dev))
    N = P_ * B
    ctxN = T(np.asarray(e.ctx, np.float32)[None]).expand(N, -1)
    prior.to(dev)
    (sgn, el) = (FLEX_SIGN[e.side], ELBOW_SLOT[e.side])
    wj = 21 if e.side == "right" else 20
    sole_ids = torch.as_tensor(e.sole["anchor_vertex_ids"], device=dev).long()
    sole_h = T(sole_floor_offsets(e, run_toes(e)))
    trunk = torch.as_tensor(np.isin(dom.cpu().numpy(), [0, 1, 2, 3, 4, 5, 6, 9]), device=dev)
    allinit = [s for g in groups for s in g["inits"]]
    st_ = lambda k: T(np.stack([np.asarray(s_[k], np.float32).reshape(-1) for s_ in allinit]))
    (go_all, tl_all) = (st_("global_orient"), st_("transl"))
    bp_all = st_("body_pose").reshape(N, 21, 3).clone()
    for i_s, s_ in enumerate(stands):
        bp_all[(Pg + i_s) * B : (Pg + i_s + 1) * B] = T(np.asarray(s_["body_pose"], np.float32).reshape(21, 3))[None]
    bp_all[:, TOE_SLOTS] = seed_toes
    prep = dict(
        model=e.model, betas=e.betas, left_hand_pose=st_("left_hand_pose"), right_hand_pose=st_("right_hand_pose")
    )
    G = Pg * B
    (go_g, tl_g, bp_g) = (x[:G].clone().requires_grad_(True) for x in (go_all, tl_all, bp_all))
    bp0_g = bp_all[:G].clone()
    if stands:
        (go_s0, bp_s) = (go_all[G:], bp_all[G:])
        yaw = torch.zeros(N - G, device=dev, requires_grad=True)
        tl_s = tl_all[G:].clone().requires_grad_(True)
        params = [go_g, tl_g, bp_g, yaw, tl_s]
    else:
        params = [go_g, tl_g, bp_g]
    wp_t = T(np.stack([np.asarray(g["wrist_p"], np.float32) for g in grasp])).repeat_interleave(B, 0)
    wR_t = T(np.stack([np.asarray(g["wrist_R"], np.float32) for g in grasp])).repeat_interleave(B, 0)
    rolls = [g.get("roll") for g in grasp]
    has_roll = any((r_ is not None and float(r_["hi"]) > float(r_["lo"]) for r_ in rolls))
    if has_roll:
        lo_r = T([math.radians(float(r_["lo"])) if r_ else 0.0 for r_ in rolls]).repeat_interleave(B, 0)
        hi_r = T([math.radians(float(r_["hi"])) if r_ else 0.0 for r_ in rolls]).repeat_interleave(B, 0)
        (mid_r, half_r) = ((lo_r + hi_r) / 2, (hi_r - lo_r) / 2)
        psi = torch.atanh(((0.0 - mid_r) / half_r.clamp_min(1e-06)).clamp(-0.999, 0.999)).requires_grad_(True)
        c_r = T(np.stack([np.asarray(r_["c"] if r_ else np.zeros(3), np.float32) for r_ in rolls])).repeat_interleave(
            B, 0
        )
        u_r = T(
            np.stack([np.asarray(r_["u"] if r_ else [1.0, 0.0, 0.0], np.float32) for r_ in rolls])
        ).repeat_interleave(B, 0)
        u_r = u_r / u_r.norm(dim=-1, keepdim=True)
        Ku = torch.zeros(G, 3, 3, device=dev)
        (Ku[:, 0, 1], Ku[:, 0, 2], Ku[:, 1, 2]) = (-u_r[:, 2], u_r[:, 1], -u_r[:, 0])
        Ku = Ku - Ku.transpose(-1, -2)
        idx_r = [int(r_["idx"]) if r_ else None for r_ in rolls]
        order_r = sorted([i for i in range(Pg) if idx_r[i] is not None], key=lambda i: idx_r[i])
        params.append(psi)
    idx_c = [g.get("idx") for g in grasp]
    if all((i_ is not None for i_ in idx_c)):
        order_c = sorted(range(Pg), key=lambda i: int(idx_c[i]))
    else:
        nm_ = [g["name"] for g in grasp]
        order_c = (
            [nm_.index("closed")]
            + [i for (i, n_) in enumerate(nm_) if n_ not in ("closed", "open")]
            + ([nm_.index("open")] if "open" in nm_ else [])
        )

    def roll_now():
        return mid_r + half_r * torch.tanh(psi)

    opt = torch.optim.Adam(params, lr=lr)
    d_t = T([float(g["d"]) for g in grasp for _ in range(B)] + [float(e.d_seed)] * (N - G))
    hp = [None] * N
    hp_anchor = [None] * N
    is_grasp = torch.arange(N, device=dev) < G

    def assemble():
        g_ = torch.cat([bp_g[:, :9], seed_toes[None].expand(G, -1, -1), bp_g[:, 11:]], 1)
        if not stands:
            return (go_g, tl_g, g_)
        z = torch.zeros_like(yaw)
        qy = torch.stack([z, torch.sin(yaw / 2), z, torch.cos(yaw / 2)], -1)
        go_s = quat_to_rotvec(quat_mul(qy, rotvec_to_quat(go_s0)))
        return (torch.cat([go_g, go_s]), torch.cat([tl_g, tl_s]), torch.cat([g_, bp_s]))

    def terms():
        (go, tl, pose) = assemble()
        o = e.body_geometry(pose.reshape(N, 63), go, tl, prep, return_verts=True)
        (V, J) = (o.vertices, o.joints)
        go_z = quat_to_rotvec(quat_mul(qRX.expand(N, -1), rotvec_to_quat(go)))
        pj = J[:, 0]
        pel_z = torch.stack([pj[:, 0], -pj[:, 2], pj[:, 1] - e.floor - d_t], -1)
        t = {}
        (Jn, Gn) = nfk(go_z[:G], pose[:G], rotations=True)
        wn = Jn[:, wj] + pel_z[:G]
        (wp_e, wR_e) = (wp_t, wR_t)
        if has_roll:
            ph_ = roll_now()
            Rr_ = (
                torch.eye(3, device=dev)[None]
                + torch.sin(ph_)[:, None, None] * Ku
                + (1 - torch.cos(ph_))[:, None, None] * (Ku @ Ku)
            )
            wp_e = ((wp_t - c_r)[:, None, :] @ Rr_.transpose(-1, -2))[:, 0] + c_r
            wR_e = Rr_ @ wR_t
            t["roll"] = ph_.pow(2)
            st_r = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_r[:-1], order_r[1:]):
                cap_ = math.radians(roll_step_deg) * max(1, idx_r[b_] - idx_r[a_])
                d_ = (ph_[b_ * B : (b_ + 1) * B] - ph_[a_ * B : (a_ + 1) * B]).abs()
                st_r[b_ * B : (b_ + 1) * B] = st_r[b_ * B : (b_ + 1) * B] + torch.relu(d_ - cap_).pow(2)
            t["roll_step"] = st_r
            with torch.no_grad():
                t["roll_deg"] = torch.rad2deg(ph_)
        else:
            t["roll"] = torch.zeros(G, device=dev)
            t["roll_step"] = torch.zeros(G, device=dev)
        t["wrist_cm"] = ((wn - wp_e) * 100).norm(dim=-1)
        t["wrist_rot"] = (Gn[:, wj] - wR_e).pow(2).sum((-1, -2))
        with torch.no_grad():
            tr = (Gn[:, wj].transpose(-1, -2) @ wR_e).diagonal(dim1=-2, dim2=-1).sum(-1)
            t["wrist_rot_deg"] = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
        keep = not_hand[None] & (V[..., 1] - e.floor >= 0.08)
        sd = torch.cat([sdfs[p](V[p * B : (p + 1) * B].reshape(-1, 3)).view(B, -1) for p in range(P_)])
        sd_k = torch.where(keep, sd, torch.full_like(sd, 1.0))
        with torch.no_grad():
            touch = (sd_k < contact_m) & trunk[None] & is_grasp[:, None]
        t["contact"] = touch
        t["scene"] = (torch.relu(margin - sd_k) * 100).pow(2).sum(-1) / 100
        if has_sweep:
            (sw_rows, swm_rows) = ([], [])
            for p, s_ in enumerate(sweep_sdfs):
                Vp = V[p * B : (p + 1) * B]
                if s_ is None:
                    sw_rows.append(torch.zeros(B, device=dev))
                    swm_rows.append(torch.zeros(B, device=dev))
                    continue
                d_ = s_(Vp.reshape(-1, 3)).view(B, -1)
                d_ = torch.where(not_arm[None] & (Vp[..., 1] - e.floor >= 0.08), d_, torch.full_like(d_, 1.0))
                sw_rows.append((torch.relu(margin - d_) * 100).pow(2).sum(-1) / 100)
                swm_rows.append((torch.relu(-d_).amax(-1) * 100).detach())
            t["sweep"] = torch.cat(sw_rows)
            t["sweep_max_cm"] = torch.cat(swm_rows)
        else:
            t["sweep"] = torch.zeros(N, device=dev)
        t["prior"] = prior.energy(go_z, pose.reshape(N, 63), pel_z[:, 2:3], ctxN)
        sole = V[:, sole_ids]
        t["floor"] = ((sole[..., 1] - e.floor - sole_h) * 100).pow(2).sum(-1)
        sv = sole.view(P_, B, -1, 3)
        dev_ = torch.zeros_like(sv)
        for grp in fg:
            ref_ = sv[grp].mean(0, keepdim=True)
            dev_[grp] = sv[grp] - ref_
        t["feet_cm"] = (dev_ * 100).norm(dim=-1).amax(-1).reshape(N)
        t["feet"] = (dev_ * 100).pow(2).sum((-1, -2)).reshape(N)
        st_ = torch.zeros(P_, B, device=dev)
        if len(fg) == 2:
            mg = [sv[grp].mean((0, 2)) for grp in fg]
            d_cm = (mg[1] - mg[0])[:, [0, 2]].norm(dim=-1) * 100
            st_[fg[1]] = d_cm[None].expand(len(fg[1]), B)
            t["step_cm"] = st_.reshape(N).detach()
            t["step"] = (torch.relu(st_ - step_free_cm).pow(2) / len(fg[1])).reshape(N)
        else:
            t["step"] = torch.zeros(N, device=dev)
        c = com_of(J[:, :22])
        bal = []
        for k in range(N):
            if hp[k] is None:
                bal.append(torch.zeros((), device=dev))
            else:
                hpt = T(hp[k])
                ck = c[k, [0, 2]]
                if hp_anchor[k] is not None:
                    ck = ck - sole[k][:, [0, 2]].mean(0) + hp_anchor[k]
                bal.append(torch.relu((hpt[:, :2] @ ck + hpt[:, 2]).max()) * 100)
        t["balance_cm"] = torch.stack(bal)
        t["hyper"] = torch.relu(-sgn * pose[:G, el, 1] - math.radians(5.0)).pow(2)
        if w_effort > 0:
            (t["effort"], tau_) = standing_effort(J)
            with torch.no_grad():
                t["effort_knee_nm"] = torch.maximum(tau_["knee_l"], tau_["knee_r"])
                t["effort_hip_nm"] = tau_["hip"]
                t["effort_lumbar_nm"] = tau_["lumbar"]
        else:
            t["effort"] = torch.zeros(N, device=dev)
        if w_cont > 0 and Pg > 1:
            ct_ = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_c[:-1], order_c[1:]):
                (ra_, rb_) = (slice(a_ * B, (a_ + 1) * B), slice(b_ * B, (b_ + 1) * B))
                ct_[rb_] = (
                    ct_[rb_]
                    + (pose[rb_][:, CONT_SLOTS] - pose[ra_][:, CONT_SLOTS]).pow(2).sum((-1, -2))
                    + (go[rb_] - go[ra_]).pow(2).sum(-1)
                    + cont_height * ((J[rb_, 0, 1] - J[ra_, 0, 1]) / 0.2).pow(2)
                    + cont_pelvis
                    * (
                        (
                            J[rb_, 0][:, [0, 2]]
                            - 0.5 * (J[rb_, 7] + J[rb_, 8])[:, [0, 2]]
                            - (J[ra_, 0][:, [0, 2]] - 0.5 * (J[ra_, 7] + J[ra_, 8])[:, [0, 2]])
                        )
                        / 0.2
                    )
                    .pow(2)
                    .sum(-1)
                )
            t["cont"] = ct_
        else:
            t["cont"] = torch.zeros(G, device=dev)
        if w_wpeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            t["wrist_people"] = WP_.energy_t(pose[:G, wj - 1], e.side)
        else:
            t["wrist_people"] = torch.zeros(G, device=dev)
        if w_drop > 0 and N > G:
            h_st_ = J[G : G + B, 0, 1].detach()
            t["drop"] = (torch.relu(h_st_[None] - J[:G, 0, 1].reshape(Pg, B)) / 0.2).pow(2).reshape(G)
        else:
            t["drop"] = torch.zeros(G, device=dev)
        if w_wrist_comfort > 0 and w_axes is not None:
            import fulldexart.body_motion.wrist_comfort as WC

            exc_c = WC.comfort_excess(pose[:G, wj - 1], e.side, w_axes)
            t["wrist_comfort"] = exc_c.pow(2)
            with torch.no_grad():
                t["wrist_comfort_deg"] = torch.rad2deg(exc_c)
        else:
            t["wrist_comfort"] = torch.zeros(G, device=dev)
        if wrist_excess is not None:
            exc = wrist_excess(pose[:G, wj - 1], e.side, w_axes, 0.0)
            t["wrist_rom"] = exc.pow(2)
            with torch.no_grad():
                t["wrist_rom_deg"] = torch.rad2deg(exc)
        else:
            t["wrist_rom"] = torch.zeros(G, device=dev)
        if w_hang > 0:
            mask_ = torch.ones(21, device=dev)
            mask_[free_slots] = 0.0
            t["dev"] = ((pose[:G] - bp0_g).pow(2) * mask_[None, :, None]).sum((-1, -2))
            down_ = torch.tensor([0.0, -1.0, 0.0], device=dev)
            ua = J[:G, free_j[1]] - J[:G, free_j[0]]
            fa = J[:G, free_j[2]] - J[:G, free_j[1]]
            t["hang"] = (
                1 - ua / ua.norm(dim=-1, keepdim=True) @ down_ + (1 - fa / fa.norm(dim=-1, keepdim=True) @ down_)
            )
        else:
            t["dev"] = (pose[:G] - bp0_g).pow(2).sum((-1, -2))
            t["hang"] = torch.zeros(G, device=dev)
        if sc_self is not None:
            dp_ = sc_self.penetration_depths(V[:G])[:, self_keep] * 100
            t["self"] = dp_.topk(min(8, dp_.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1)
            with torch.no_grad():
                t["self_cm"] = dp_.amax((-1, -2))
        else:
            t["self"] = torch.zeros(G, device=dev)
        if w_lean > 0:
            upv = J[:G, 12] - J[:G, 0]
            upv = upv / upv.norm(dim=-1, keepdim=True)
            lt = J[:G, 1] - J[:G, 2]
            lt = torch.stack([lt[:, 0], torch.zeros_like(lt[:, 0]), lt[:, 2]], -1)
            lt = lt / lt.norm(dim=-1, keepdim=True)
            side_ = torch.rad2deg(torch.atan2((upv * lt).sum(-1), upv[:, 1]))
            t["lean"] = torch.relu(side_.abs() - float(lean_free_deg)).pow(2)
            with torch.no_grad():
                t["lean_side_deg"] = side_.abs()
        else:
            t["lean"] = torch.zeros(G, device=dev)
        if w_twist > 0:
            tw_ = spine_twist_deg(pose[:G])
            t["twist"] = torch.relu(tw_.abs() - float(twist_free_deg)).pow(2)
            with torch.no_grad():
                t["twist_deg"] = tw_.abs()
        if w_stack > 0:
            lr_s = J[:G, 1] - J[:G, 2]
            fw_s = torch.stack([-lr_s[:, 2], torch.zeros_like(lr_s[:, 0]), lr_s[:, 0]], -1)
            fw_s = fw_s / fw_s.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            ah_s = ((J[:G, 0] - 0.5 * (J[:G, 7] + J[:G, 8])) * fw_s).sum(-1) * 100.0
            up_s = J[:G, 12] - J[:G, 0]
            ln_s = torch.rad2deg(torch.atan2((up_s * fw_s).sum(-1), up_s[:, 1]))
            t["stack"] = torch.relu(-ln_s - 2.0).pow(2)
            t["stack"] = t["stack"] + torch.relu(-12.0 - ah_s).pow(2)
            with torch.no_grad():
                t["stack_ahead_cm"] = ah_s
                t["stack_lean_deg"] = ln_s
        else:
            t["stack"] = torch.zeros(G, device=dev)
        if w_reach > 0:
            hz_ = (J[:G, wj] - J[:G, 0])[:, [0, 2]].norm(dim=-1)
            t["reach"] = (torch.relu(hz_ - reach_max) * 100).pow(2)
            with torch.no_grad():
                t["reach_m"] = hz_
        else:
            t["reach"] = torch.zeros(G, device=dev)
        if w_ext > 0:
            (sh_j, el_j) = (17, 19) if e.side == "right" else (16, 18)
            Ls_ = (J[:G, el_j] - J[:G, sh_j]).norm(dim=-1) + (J[:G, wj] - J[:G, el_j]).norm(dim=-1)
            ext_ = (J[:G, wj] - J[:G, sh_j]).norm(dim=-1) / Ls_
            t["ext"] = (torch.relu(ext_ - ext_max) * 100).pow(2)
            with torch.no_grad():
                t["ext_ratio"] = ext_
        else:
            t["ext"] = torch.zeros(G, device=dev)
        if w_apeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            (sh_a, el_a) = (17, 19) if e.side == "right" else (16, 18)
            t["arm_people"] = WP_.arm_energy_t(J[:G, sh_a], J[:G, el_a], J[:G, wj])
        else:
            t["arm_people"] = torch.zeros(G, device=dev)
        if face is not None and w_face > 0:
            lr_ = J[:, 1] - J[:, 2]
            fw_ = torch.stack([-lr_[:, 2], torch.zeros_like(lr_[:, 0]), lr_[:, 0]], -1)
            fw_ = fw_ / fw_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            if isinstance(face, dict):
                fpt_ = (
                    T(np.stack([np.asarray(g_["face_point"], np.float32) for g_ in groups])).repeat_interleave(B, 0)
                    if face.get("per_pose")
                    else T(face["point"])
                )
                d_ = (fpt_ - J[:, 0]) * T([1.0, 0.0, 1.0])
                d_ = d_ / d_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
                ang_ = torch.rad2deg(torch.arccos((fw_ * d_).sum(-1).clamp(-0.999999, 0.999999)))
            else:
                fc_ = T(np.asarray(face, np.float32))
                fc_ = fc_ / fc_.norm().clamp_min(1e-06)
                ang_ = torch.rad2deg(torch.arccos((fw_ @ fc_).clamp(-0.999999, 0.999999)))
            t["face"] = torch.relu(ang_ - face_free_deg).pow(2)
            with torch.no_grad():
                t["face_deg"] = ang_
        else:
            t["face"] = torch.zeros(N, device=dev)
        if centre is not None and w_centre > 0:
            off_ = (J[:, 0] - T(centre["point"])) @ T(centre["lat"])
            (lo_c, hi_c) = (float(centre["band"][0]), float(centre["band"][1]))
            t["centre"] = ((torch.relu(lo_c - off_) + torch.relu(off_ - hi_c)) * 100).pow(2)
            with torch.no_grad():
                t["centre_offset_cm"] = off_ * 100
        else:
            t["centre"] = torch.zeros(N, device=dev)
        return (t, V, J, sole)

    def pad(x):
        return torch.cat([x, torch.zeros(N - G, device=dev)]) if N > G else x

    def objective_rows(t, ramp, w_dev):
        return (
            pad(
                w_wrist * t["wrist_cm"].pow(2)
                + w_wrist_rot * t["wrist_rot"]
                + w_hyper * t["hyper"]
                + w_dev * t["dev"]
                + w_prior * t["prior"][:G]
                + w_wrist_rom * t["wrist_rom"]
                + ramp * w_self * t["self"]
                + w_hang * t["hang"]
                + w_lean * t["lean"]
                + (w_twist * t["twist"] if w_twist > 0 else 0.0)
                + w_stack * t["stack"]
                + w_reach * t["reach"]
                + w_ext * t["ext"]
                + w_wrist_comfort * t["wrist_comfort"]
                + w_roll * t["roll"]
                + 1000.0 * t["roll_step"]
                + w_cont * t["cont"]
                + w_wpeople * t["wrist_people"]
                + w_apeople * t["arm_people"]
                + w_drop * t["drop"]
            )
            + ramp * w_scene * (t["scene"] + t["sweep"])
            + w_floor * t["floor"]
            + w_balance * t["balance_cm"].pow(2)
            + w_feet * t["feet"]
            + w_centre * t["centre"]
            + w_face * t["face"]
            + w_step * t["step"]
            + w_effort * t["effort"]
        )

    hist = []
    rows_b = torch.arange(N, device=dev) % B
    best_tot = torch.full((B,), float("inf"), device=dev)
    best_par = [p_.detach().clone() for p_ in params]
    best_it = [-1] * B
    t_best = int(0.3 * steps)
    for it in range(steps):
        ramp = min(1.0, (it + 1) / (0.3 * steps))
        (t, V, J, sole) = terms()
        if it % 25 == 0:
            for k in range(N):
                sxz = sole[k][:, [0, 2]].detach().cpu().numpy()
                if contact_support and bool(t["contact"][k].any()):
                    sxz = np.concatenate([sxz, V[k][t["contact"][k]][:, [0, 2]].detach().cpu().numpy()])
                try:
                    hp[k] = support_halfplanes(sxz)
                except Exception:
                    hp[k] = None
                hp_anchor[k] = sole[k][:, [0, 2]].mean(0).detach() if feet_relative_balance else None
        per_row = objective_rows(t, ramp, w_init)
        loss = per_row.sum()
        if trace is not None and (it % 25 == 0 or it == steps - 1):
            with torch.no_grad():
                trace(
                    it,
                    J[:, :22].detach().cpu().numpy(),
                    {
                        n_: t[n_].detach().float().cpu().numpy()
                        for n_ in (
                            "wrist_cm",
                            "wrist_rot_deg",
                            "scene",
                            "sweep",
                            "prior",
                            "balance_cm",
                            "feet_cm",
                            "effort",
                            "hang",
                            "cont",
                            "lean",
                            "wrist_rom_deg",
                            "self",
                        )
                        if n_ in t and torch.is_tensor(t[n_]) and (t[n_].dim() == 1)
                    },
                    per_row.detach().cpu().numpy(),
                    [g_["name"] for g_ in groups],
                    B,
                )
        if keep_best and it >= t_best:
            with torch.no_grad():
                tot = torch.zeros(B, device=dev).index_add_(0, rows_b, per_row.detach())
                imp = tot < best_tot
                if bool(imp.any()):
                    best_tot = torch.where(imp, tot, best_tot)
                    for b_ in torch.nonzero(imp).flatten().tolist():
                        best_it[b_] = it
                    for p_, bp_ in zip(params, best_par):
                        m_ = imp[torch.arange(p_.shape[0], device=dev) % B]
                        bp_[m_] = p_.detach()[m_]
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 100 == 0 or it == steps - 1:
            hist.append({n_: [round(float(x), 3) for x in v] for (n_, v) in t.items() if n_ != "contact"})
    with torch.no_grad():
        if keep_best and steps > t_best:
            for p_, bp_ in zip(params, best_par):
                p_.copy_(bp_)
            (t, V, J, sole) = terms()
            for k in range(N):
                sxz = sole[k][:, [0, 2]].detach().cpu().numpy()
                if contact_support and bool(t["contact"][k].any()):
                    sxz = np.concatenate([sxz, V[k][t["contact"][k]][:, [0, 2]].detach().cpu().numpy()])
                try:
                    hp[k] = support_halfplanes(sxz)
                except Exception:
                    hp[k] = None
                hp_anchor[k] = sole[k][:, [0, 2]].mean(0).detach() if feet_relative_balance else None
        (t, V, J, sole) = terms()
        (go, tl, pose) = assemble()
        obj_row = objective_rows(t, 1.0, 0.0).cpu().numpy()
    prior.to("cpu")
    lab = dom.cpu().numpy()
    per = []
    for k in range(N):
        (p, b) = divmod(k, B)
        Vn = V[k].cpu().numpy().astype(np.float64)
        keep = (not_hand & (V[k][:, 1] - e.floor >= 0.08)).cpu().numpy()
        depth = sdfs[p].depth(Vn)
        depth[~keep] = 0.0
        parts = {}
        for g_, js in (
            ("head", [12, 15, 22, 23, 24]),
            ("torso", [3, 6, 9, 13, 14]),
            ("hips", [0, 1, 2]),
            ("legs", [4, 5]),
            ("feet", [7, 8, 10, 11]),
            ("arms", list(range(16, 20))),
        ):
            m = np.isin(lab, js) & (depth > 0)
            if m.any():
                parts[g_] = round(100 * float(depth[m].max()), 1)
        src = allinit[k]
        st = dict(
            global_orient=go[k].cpu().numpy().astype(np.float32),
            transl=tl[k].cpu().numpy().astype(np.float32),
            body_pose=pose[k].cpu().numpy().reshape(63).astype(np.float32),
            left_hand_pose=np.asarray(src["left_hand_pose"], np.float32).reshape(45),
            right_hand_pose=np.asarray(src["right_hand_pose"], np.float32).reshape(45),
            smplx_vertices=Vn.astype(np.float32),
            smplx_joints=J[k].cpu().numpy().astype(np.float32),
        )
        sc = dict(
            pose=groups[p]["name"],
            start=b,
            depth_max_cm=round(100 * float(depth.max()), 2),
            parts_cm=parts,
            contact_support_points=int(t["contact"][k].sum()),
            feet_spread_cm=round(float(t["feet_cm"][k]), 2),
            prior_nll=round(float(t["prior"][k]), 2),
            balance_cm=round(float(t["balance_cm"][k]), 2),
            floor_cm2=round(float(t["floor"][k]), 2),
            objective=round(float(obj_row[k]), 2),
        )
        if k < G:
            hy = float(t["hyper"][k])
            sc.update(
                wrist_cm=round(float(t["wrist_cm"][k]), 2),
                wrist_rot_deg=round(float(t["wrist_rot_deg"][k]), 2),
                hyper_deg=round(float(np.degrees(math.sqrt(hy))) + 5.0, 1) if hy > 0 else 0.0,
                joint_change_rad2=round(float(t["dev"][k]), 3),
            )
            if "wrist_rom_deg" in t:
                sc["wrist_rom_excess_deg"] = round(float(t["wrist_rom_deg"][k]), 1)
            if "wrist_people" in t and k < G:
                sc["wrist_people_nats"] = round(float(t["wrist_people"][k]), 2)
            if "arm_people" in t and k < G:
                sc["arm_people_nats"] = round(float(t["arm_people"][k]), 2)
            if "wrist_comfort_deg" in t:
                sc["wrist_comfort_excess_deg"] = round(float(t["wrist_comfort_deg"][k]), 1)
            if "self_cm" in t:
                sc["self_penetration_cm"] = round(float(t["self_cm"][k]), 2)
            if "twist_deg" in t:
                sc["spine_twist_deg"] = round(float(t["twist_deg"][k]), 1)
            if "lean_side_deg" in t:
                sc["lean_side_deg"] = round(float(t["lean_side_deg"][k]), 1)
            if w_hang > 0:
                sc["free_arm_hang"] = round(float(t["hang"][k]), 3)
            if "reach_m" in t:
                sc["pelvis_wrist_horizontal_m"] = round(float(t["reach_m"][k]), 3)
            if "ext_ratio" in t:
                sc["arm_extension"] = round(float(t["ext_ratio"][k]), 3)
            if "roll_deg" in t:
                sc["roll_deg"] = round(float(t["roll_deg"][k]), 2)
        if "effort_knee_nm" in t:
            sc["effort"] = round(float(t["effort"][k]), 3)
            sc["torque_nm"] = dict(
                knee=round(float(t["effort_knee_nm"][k]), 1),
                hip=round(float(t["effort_hip_nm"][k]), 1),
                lumbar=round(float(t["effort_lumbar_nm"][k]), 1),
            )
        if w_cont > 0 and k < G:
            sc["posture_change"] = round(float(t["cont"][k]), 3)
        if "centre_offset_cm" in t:
            sc["centre_offset_cm"] = round(float(t["centre_offset_cm"][k]), 1)
        if "face_deg" in t:
            sc["facing_off_deg"] = round(float(t["face_deg"][k]), 1)
        if "step_cm" in t:
            sc["step_cm"] = round(float(t["step_cm"][k]), 1)
        if "sweep_max_cm" in t and sweep_sdfs[p] is not None:
            sc["sweep_depth_cm"] = round(float(t["sweep_max_cm"][k]), 2)
        per.append((st, sc))
    starts = []
    for b in range(B):
        rows = [per[p * B + b][1] for p in range(P_)]
        clean = (
            all((r["depth_max_cm"] <= 1.0 for r in rows))
            and all((r["wrist_cm"] <= 1.0 for r in rows[:Pg]))
            and all((r["feet_spread_cm"] <= 2.0 for r in rows))
            and all((r.get("sweep_depth_cm", 0.0) <= 1.0 for r in rows))
        )
        starts.append(
            dict(
                start=b,
                clean=clean,
                depth_max_cm=max((r["depth_max_cm"] for r in rows)),
                sweep_depth_cm=max((r.get("sweep_depth_cm", 0.0) for r in rows), default=0.0),
                score=round(
                    sum(
                        (
                            r["prior_nll"]
                            + 2.0 * r["balance_cm"]
                            + (0.5 * r.get("wrist_rom_excess_deg", 0.0) if w_wrist_rom > 0 else 0.0)
                            + (0.5 * r.get("wrist_comfort_excess_deg", 0.0) if w_wrist_comfort > 0 else 0.0)
                            for r in rows[:Pg]
                        )
                    ),
                    2,
                ),
                objective=round(sum((r["objective"] for r in rows)), 2),
                poses=rows,
                prior_sum=round(sum((r["prior_nll"] for r in rows[:Pg])), 2),
                history=[{n_: v[b::B] for (n_, v) in h.items()} for h in hist],
            )
        )
    if select_data is not None:
        for s_ in starts:
            Jg_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["smplx_joints"], np.float64)[:22] for p_ in range(Pg)]
            )
            if select_data.get("gate") is not None:
                s_["gate_mm"] = round(
                    float(
                        select_data["gate"](
                            np.stack(
                                [
                                    np.asarray(per[p_ * B + s_["start"]][0]["smplx_joints"], np.float64)[:22]
                                    for p_ in range(P_)
                                ]
                            )
                        )
                    ),
                    1,
                )
            (g_, w_) = posture_select_data(Jg_, wj)
            s_["data_minus_prior"] = round(
                float((w_ * (g_ - np.array([r_["prior_nll"] for r_ in s_["poses"][:Pg]]))).sum()), 2
            )
            if select_data.get("name") == "census":
                import fulldexart.body_motion.recorded_low_reaches as PCN_

                m2_ = PCN_.lean_m2(Jg_, wj)
                s_["lean_m2"] = [round(float(x_), 2) for x_ in m2_]
                s_["lean_ok"] = bool((m2_[w_ < 0.5] <= PCN_.CHI2_95).all())
                hq_ = PCN_.features(Jg_, wj)["h"]
                s_["lean_core"] = round(float(m2_[hq_ < 75.0].max()) if (hq_ < 75.0).any() else 0.0, 2)
    pool = [s for s in starts if s["clean"]] or starts
    if select_data is not None and select_data.get("anat") is not None:
        import fulldexart.body_motion.arm_twist as AT_ag_
        import fulldexart.body_motion.arm_anatomy as SP_ag_
        from fulldexart.body_motion.anatomical_ranges import side_signed as ss_ag_
        from scipy.spatial.transform import Rotation as R_ag_

        (fo_ag_, hi_ag_) = SP_ag_.elbow_anatomy_axes(
            e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", e.side
        )
        (fo_ag_, hi_ag_) = (fo_ag_.detach().cpu(), hi_ag_.detach().cpu())
        ax_ag_ = fo_ag_.numpy().astype(np.float64)
        ax_ag_ = ax_ag_ / np.linalg.norm(ax_ag_)
        with torch.no_grad():
            se_ag_ = float(
                ss_ag_(
                    SP_ag_.elbow_anatomy(torch.tensor(0.3 * ax_ag_[None], dtype=torch.float32), fo_ag_, hi_ag_)[2],
                    e.side,
                )[0]
            )
        sg_ag_ = 1.0 if se_ag_ > 0 else -1.0
        for s_ in starts:
            bp_ag_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["body_pose"], np.float64).reshape(21, 3) for p_ in range(Pg)]
            )
            kn_ag_ = np.degrees(R_ag_.from_rotvec(bp_ag_[:, 3:5].reshape(-1, 3)).as_euler("XYZ"))[:, 0]
            tw_ag_ = np.degrees(AT_ag_.twist(bp_ag_[:, wj - 3], ax_ag_))
            s_["knee_back_deg"] = round(float(max(-kn_ag_.min(), 0.0)), 1)
            s_["elbow_over_deg"] = round(float(max((sg_ag_ * tw_ag_ - AT_ag_.ELBOW_TWIST_DEG[1]).max(), 0.0)), 1)
            ta_ag_ = select_data["anat"].get("t_arm")
            if ta_ag_ is not None:
                T_ag_ = AT_ag_._wrap(
                    AT_ag_.twist(bp_ag_[:, ta_ag_["ei"]], ta_ag_["a"])
                    + AT_ag_.twist(bp_ag_[:, ta_ag_["wi"]], ta_ag_["a"])
                )
                ov_ag_ = np.min(
                    [
                        np.maximum(
                            np.maximum(
                                T_ag_ + 2.0 * np.pi * k_ag_ - ta_ag_["hi"], ta_ag_["lo"] - T_ag_ - 2.0 * np.pi * k_ag_
                            ),
                            0.0,
                        )
                        for k_ag_ in (-1, 0, 1)
                    ],
                    axis=0,
                )
                s_["twist_over_deg"] = round(float(np.degrees(ov_ag_.max())), 1)
            s_["balance_max_cm"] = round(float(max((r_["balance_cm"] for r_ in s_["poses"][:Pg]))), 2)
        ok_ag_ = lambda s: (
            s["knee_back_deg"] <= float(select_data["anat"]["knee_back_deg"])
            and s["elbow_over_deg"] <= float(select_data["anat"]["elbow_over_deg"])
            and (s.get("twist_over_deg", 0.0) <= float(select_data["anat"].get("twist_over_deg", 1e9)))
            and (s["balance_max_cm"] <= float(select_data["anat"].get("balance_cm", 1e9)))
        )
        if select_data["anat"].get("gate"):
            pool_a_ = [s for s in pool if ok_ag_(s)] or [s for s in starts if ok_ag_(s)]
            pool = pool_a_ or pool
    if arm_branch_deg > 0 and Pg > 1:
        import fulldexart.body_motion.arm_twist as AT_
        import fulldexart.body_motion.arm_anatomy as SP_

        a_ab_ = (
            SP_.elbow_anatomy_axes(e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", e.side)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        a_ab_ = a_ab_ / np.linalg.norm(a_ab_)
        ord_ab_ = order_c
        wRn_ = wR_t.detach().cpu().numpy().astype(np.float64)
        for s_ in starts:
            bp_ab_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["body_pose"], np.float64).reshape(21, 3) for p_ in ord_ab_]
            )
            T_ab_ = AT_._wrap(AT_.twist(bp_ab_[:, wj - 3], a_ab_) + AT_.twist(bp_ab_[:, wj - 1], a_ab_))
            ex_ = 0.0
            for i_, (pa_, pb_) in enumerate(zip(ord_ab_[:-1], ord_ab_[1:])):
                (Ra_, Rb_) = (wRn_[pa_ * B + s_["start"]], wRn_[pb_ * B + s_["start"]])
                turn_ = float(np.arccos(np.clip((np.trace(Ra_.T @ Rb_) - 1.0) / 2.0, -1.0, 1.0)))
                ex_ = max(ex_, abs(float(AT_._wrap(T_ab_[i_ + 1] - T_ab_[i_]))) - turn_)
            s_["arm_branch_deg"] = round(float(np.degrees(ex_)), 1)
        pool = (
            [s for s in pool if s["arm_branch_deg"] <= arm_branch_deg]
            or [s for s in starts if s["arm_branch_deg"] <= arm_branch_deg]
            or pool
        )
    if select_data is not None and select_data.get("veto") is not None:
        wv_ = lambda s: max((r_["prior_nll"] for r_ in s["poses"][:Pg]))
        pool_v_ = [s for s in pool if wv_(s) <= float(select_data["veto"])]
        pool = pool_v_ or pool
    if select_data is not None and select_data.get("gate") is not None and pool:
        import fulldexart.body_motion.stance_clearance as BG_

        pool_g_ = [s for s in pool if s.get("gate_mm", 0.0) <= BG_.GATE_MM]
        pool = pool_g_ or [min(pool, key=lambda s: s.get("gate_mm", 0.0))]
    if select_data is not None and select_data.get("name") == "census":
        pool_l_ = [s for s in pool if s.get("lean_ok")]
        pool = pool_l_ or pool
        if select_data.get("lean_tight"):
            pool_t_ = [s for s in pool if s.get("lean_core", 1e9) <= 5.989]
            pool = pool_t_ or pool
    sel_ = "objective" if select == "objective" else "score"
    key_ = (
        (lambda s: s[sel_] + float(select_prior) * s["prior_sum"])
        if sel_ == "objective" and select_prior > 0
        else lambda s: s[sel_]
    )
    if select_data is not None:
        (lam_d_, key_d_) = (float(w_prior) + float(select_prior) if sel_ == "objective" else 1.0, key_)
        key_ = lambda s: key_d_(s) + lam_d_ * s["data_minus_prior"]
    best = min(
        pool,
        key=key_
        if pool[0]["clean"] or fallback == "objective"
        else lambda s: (max(s["depth_max_cm"], s.get("sweep_depth_cm", 0.0)), key_(s)),
    )
    out = {groups[p]["name"]: per[p * B + best["start"]][0] for p in range(P_)}
    info = dict(
        chosen_start=best["start"],
        clean_starts=[s["start"] for s in starts if s["clean"]],
        margin_m=margin,
        best_iterations=best_it if keep_best else None,
        poses=[g["name"] for g in groups],
        weights=dict(
            w_wrist=w_wrist,
            w_wrist_rot=w_wrist_rot,
            w_scene=w_scene,
            w_prior=w_prior,
            w_floor=w_floor,
            w_balance=w_balance,
            w_hyper=w_hyper,
            w_init=w_init,
            w_feet=w_feet,
            steps=steps,
            lr=lr,
            w_wrist_rom=w_wrist_rom,
            w_wpeople=w_wpeople,
            w_apeople=w_apeople,
            feet_groups=feet_groups,
            w_self=w_self,
            w_hang=w_hang,
            w_lean=w_lean,
            w_centre=w_centre,
            w_reach=w_reach,
            reach_max=reach_max,
            w_step=w_step,
            step_free_cm=step_free_cm,
            keep_best=keep_best,
            feet_relative_balance=feet_relative_balance,
            w_ext=w_ext,
            ext_max=ext_max,
            w_wrist_comfort=w_wrist_comfort,
            select=select,
            select_prior=select_prior,
            w_effort=w_effort,
            w_cont=w_cont,
            fallback=fallback,
            **{"w_twist": w_twist, "twist_free_deg": twist_free_deg} if w_twist > 0 else {},
            w_roll=w_roll if has_roll else None,
            roll_step_deg=roll_step_deg if has_roll else None,
            centre={k_: np.asarray(v_).tolist() if hasattr(v_, "__len__") else v_ for (k_, v_) in centre.items()}
            if centre
            else None,
        ),
        grids=[dict(shape=list(s.shape), occupied_cells=int(s.occupied)) for s in sdfs],
        starts=starts,
    )
    if has_roll:
        info["roll_deg"] = {groups[p]["name"]: per[p * B + best["start"]][1].get("roll_deg", 0.0) for p in range(Pg)}
        info["roll_spec"] = {
            groups[p]["name"]: dict(lo=float(rolls[p]["lo"]), hi=float(rolls[p]["hi"]), idx=int(rolls[p]["idx"]))
            if rolls[p]
            else None
            for p in range(Pg)
        }
    return (out, info)
