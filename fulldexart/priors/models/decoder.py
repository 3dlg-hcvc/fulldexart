"""Motion prior decoder (EEBridgePrior): the body poses of the frames of a window, in any order, given the plan and the
other conditions (supplementary "Motion prior details").

For an ordering o of the frames, the decoder factors a window X as

    p(X | C) = prod_{i,j} p(x_{o_i,j} | x_{o_i,<j}, X_{o_<i}, C):

the body blocks of each frame one after another, given the earlier blocks of the frame, all earlier frames and the
conditions C (the plan, wrist and key poses, body proportions, and optionally a sentence embedding and pelvis budgets).
The temporal network is motion_bridge's (content / query / observation tokens, any-order ranks, per-query observation
residuals); each block is predicted as a residual from the linear interpolation of the nearest generated frames before
and after the frame (angles wrapped, rotations along the geodesic), by a mixture of Gaussians per block (motion.MotionAR's
per-frame decoder, model.MoGHead).

Limbs are in end-effector coordinates: each three-joint chain parent -> base -> mid -> end (arms: collar, shoulder,
elbow, wrist; legs: pelvis, hip, knee, ankle; torso: spine2, spine3, neck, head) is in the bijective chart of
limb_chart.LimbChart, as four blocks:
    reach_<limb>   (4)  the reach z: direction of base -> end in the parent frame (2), and the bend w: direction of the
                        second bone relative to the first (2, tangent coordinates: its norm is the angle between the bones)
    twist_<limb>   (1)  the twist tau of the mid joint about the second bone
    swivel_<limb>  (1)  the swivel psi: azimuth of the mid joint's hinge axis about base -> end
    endrot_<limb>  (3)  end joint (hand / foot / head) orientation in the parent frame
(the paper's reach d, bend h, twist tau and swivel phi; phi_<limb> in COORD is the bend's direction atan2(w_2, w_1)).
Per-frame block order: root (height, tilt, planar move), legs, spine (spine1, spine2), torso chain, collars, arms (reach,
twist, swivel), hand orientations - every chain's parent frame is drawn before its targets are converted into it.  The
legs are anchored in the world: a leg's reach is a residual from the reach that puts the ankle where the neighbouring
frames' ankles interpolate to in the world, from the frame's own hip.

What can be prescribed (per frame, any subset; the fields of normalize_obs; all exact by construction):
    pelvis position + heading   (pelvis_xy, pelvis_h, pelvis_head, pelvis_on)    -> root_h, root_move
    pelvis tilt                 (pelvis_tilt, pelvis_tilt_on)                    -> root_tilt
    hand / foot position        (end (…,4,3) in LIMB_KEYS order, end_on)          -> reach (direction and the angle
                                                                                    between the bones exact; where on
                                                                                    that circle the second bone lies
                                                                                    is sampled from the model's density)
    hand / foot orientation     (end_rot (…,4,3,3), end_rot_on)                   -> endrot
    elbow / knee position       (mid (…,4,3), mid_on; with the end position)     -> swivel (the elbow lands on the
                                                                                    target's half-plane)
    head orientation            (head_rot (…,3,3), head_rot_on)                  -> endrot_torso
    head position               (head_pos (…,3), head_pos_on)                    -> reach_torso
    any joint's local rotation  (rot (…,21,3), rot_on (…,21))                    -> its coordinates; a prescribed
                                                                                    subset of a block is sampled from
                                                                                    the block's exact conditional
                                                                                    (MoGHead.sample_given).  Limbs:
                                                                                    any of base + mid, mid alone, end;
                                                                                    not the base alone
    pelvis position / heading / height separately (pelvis_{xy,head,h}_on)   -> the corresponding root dims (the
                                                                                    block's exact conditional;
                                                                                    pelvis_on = all three)
    whole frames                (`known`, or every joint rotation with the full pelvis and its tilt)
The other frames see every prescribed quantity through the observation tokens.  Window-level conditions, added to the
prefix token: pelvis budgets (budget_travel / budget_turn: the most the pelvis may travel / turn over the window) and a
sentence embedding (text).  wrist / wrist_on / wrist_rot (motion_bridge's observation fields) map to the arms.
The likelihood is exact in these coordinates (not comparable in nats with the joint-rotation models).
"""
from __future__ import annotations

import math

import numpy as np

import torch
import torch.nn as nn

from fulldexart.priors.models.limb_chart import LIMBS, LimbChart
from fulldexart.priors.models.fk import orient
from fulldexart.priors.models.ik import _rotmat, _rotvec
from fulldexart.priors.models.motion import LAGS, M_MOVE, M_NAMES, MAX_DIM, DecHiddenInc, DecHiddenKV, MotionAR, apply_move, lag_interp, planar_move
from fulldexart.priors.models.motion_bridge import BridgePrior, _time_feat, dyadic_ranks
from fulldexart.priors.models.fastgraph import Graphed, dix
from fulldexart.priors.models.fastsample import cat_logits, cat_probs, check as fs_check
from fulldexart.priors.models.state import BLOCK_NAMES

_WRAP = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731
LIMB_KEYS = ("arm_l", "arm_r", "leg_l", "leg_r")          # observation order (wrists first)
SPINE3, NECK, HEAD = 9, 12, 15                            # 22-joint indices

# coordinates: kind (lin: Euclidean; ang: angle; rot: rotation matrix, 3 dims as a relative rotation vector), dims
COORD = {}
for _L in LIMB_KEYS:
    COORD.update({f"z_{_L}": ("lin", 2), f"w_{_L}": ("lin", 2), f"tau_{_L}": ("ang", 1), f"psi_{_L}": ("ang", 1),
                  f"q_{_L}": ("rot", 3)})
COORD.update({"q_head": ("rot", 3), "q_neck": ("rot", 3), "z_torso": ("lin", 2), "w_torso": ("lin", 2), "tau_torso": ("ang", 1),
              "psi_torso": ("ang", 1), "q_torso": ("rot", 3)})
# layout(contacts=True): per-foot contact (the ankle slower than 0.15 m/s and below 10 cm), dequantised (c + u, u ~ U[0,1))
COORD.update({"c_leg_l": ("lin", 1), "c_leg_r": ("lin", 1)})
CONTACT_KEYS = ("c_leg_l", "c_leg_r")
# layout(feet_first=True): each ankle's world position (3) is drawn first in the frame, before the root; the leg's
# direction and bend angle then follow from it and the hip (exact), and only the bend's direction in the thigh's tangent
# plane, phi, is a leg coordinate of its own
COORD.update({"A_leg_l": ("lin", 3), "A_leg_r": ("lin", 3), "phi_leg_l": ("ang", 1), "phi_leg_r": ("ang", 1)})
# blocks taken from the motion layout: name -> (motion block, dims used)
MOTION_SRC = {"root_h": ("root_h", 1), "root_tilt": ("root_tilt", 2), "root_move": ("root_move", 3), "spine": ("spine", 9),
              "collar_l": ("girdle_l", 3), "collar_r": ("girdle_r", 3)}


def _limb_blocks(L, rot=True, feet_first=False):
    first = [(f"knee_{L}", (f"phi_{L}",))] if feet_first else [(f"reach_{L}", (f"z_{L}", f"w_{L}"))]
    b = first + [(f"twist_{L}", (f"tau_{L}",)), (f"swivel_{L}", (f"psi_{L}",))]
    return b + ([(f"endrot_{L}", (f"q_{L}",))] if rot else [])


def layout(torso=False, contacts=False, feet_first=False):
    """-> blocks [(name, coordinate keys, or None for a block of the motion layout)], the dims of every block, and the
    motion-layout sources {name: (motion block, dims used)}.
    torso: the chain spine3 -> neck -> head as a limb (the spine block keeps spine1, spine2); otherwise the head
    orientation in the spine3 frame (headrot) and the neck rotation (neck) as two blocks.
    contacts: the feet's contact variables right after the root, before the legs they condition.
    feet_first: the ankles' world positions first, then the root (which so sees where the feet are), then the legs with a
    1-dof knee block in place of the 4-dof reach."""
    head = _limb_blocks("torso") if torso else [("headrot", ("q_head",)), ("neck", ("q_neck",))]
    feet = [("contact_leg_l", ("c_leg_l",)), ("contact_leg_r", ("c_leg_r",))] if contacts else []
    feet0 = [("foot_leg_l", ("A_leg_l",)), ("foot_leg_r", ("A_leg_r",))] if feet_first else []
    blocks = feet0 + [("root_h", None), ("root_tilt", None), ("root_move", None)] + feet + \
        _limb_blocks("leg_l", feet_first=feet_first) + _limb_blocks("leg_r", feet_first=feet_first) + \
        [("spine", None)] + head + [("collar_l", None), ("collar_r", None)] + _limb_blocks("arm_l", False) + \
        _limb_blocks("arm_r", False) + [("endrot_arm_l", ("q_arm_l",)), ("endrot_arm_r", ("q_arm_r",))]
    msrc = dict(MOTION_SRC, spine=("spine", 6 if torso else 9))                  # torso: spine3 belongs to the chain
    dims = [msrc[n][1] if k is None else sum(COORD[c][1] for c in k) for n, k in blocks]
    return blocks, dims, msrc


EE_BLOCKS, EE_DIMS, _ = layout(False)
EE_NAMES = [b[0] for b in EE_BLOCKS]
NE = len(EE_BLOCKS)
E_WRISTS = [EE_NAMES.index("endrot_arm_l"), EE_NAMES.index("endrot_arm_r")]   # masked on clips with untrusted wrists
OBS_EE = 4 * 4 + 4 * 4 + 4 * 7 + 7 + 6 + 3        # end, mid positions (+flags), end rotations 6D (+flags), head, pelvis, tilt
QRES_EE = 4 * 4 + 4 * 4 + 4 * 4 + 4 + 6 + 3        # their residuals; the head position (3 + flag) adds 4 to both
OBS_EXTRA = 21 * 7 + 3                               # joint rotations (6D + flag each), flags of the pelvis parts given alone
QRES_EXTRA = 21 * 4 + 3 + 4                         # their residuals, + the remaining pelvis budgets (query_budget)
WINDOW_KEYS = ("budget_travel", "budget_travel_on", "budget_turn", "budget_turn_on", "text", "text_on", "boxes")


def task_ranks(mode, obs_frames, valid, K=None, gen=None, first=None):
    """The generation order of a conditional task, one function for training and sampling.
    mode (B,): 0 in-between, 1 open-ended, 2 forward, 3 random; obs_frames (B,N) frames with any prescribed quantity;
    valid (B,N); K (B,) keyframe spacing of the open-ended mode (default 4); gen: generator of the random order; first
    (B,N) frames given whole (known keyframes).  -> rank (B,N) (lower = earlier; 10**6 on padding), in tiers:
        frame 0 first; then the frames in `first` and, in-between, the last frame (the target keyframe B)
        then the frames with prescribed quantities (they condition everything else; not in the forward mode)
        then the rest; within a tier by mode: in-between coarse to fine (recursive midpoints of the window); open-ended
        keyframes every K frames left to right (and the last frame), then the rest coarse to fine; forward left to
        right; random a random order."""
    B, N = valid.shape
    dev = valid.device
    ar = torch.arange(N, device=dev)[None].expand(B, -1)
    n = valid.sum(1)
    last = (n - 1)[:, None]
    dyad = torch.full((B, N), N, dtype=torch.long, device=dev)
    for m in torch.unique(n).tolist():                                          # coarse-to-fine ranks per window length
        sel = n == m
        dyad[sel, :m] = dyadic_ranks(int(m), dev)[None]
    K = torch.full((B,), 4, dtype=torch.long, device=dev) if K is None else K
    kf = ((ar % K[:, None]) == 0) | (ar == last)
    rnd = torch.rand(B, N, device=dev, generator=gen) if gen is not None else torch.rand(B, N, device=dev)
    base = torch.where((mode == 1)[:, None], torch.where(kf, ar, N + dyad),
                       torch.where((mode == 2)[:, None], ar, torch.where((mode == 3)[:, None], (rnd * N).long() + N, dyad)))
    pri = torch.full((B, N), 3, dtype=torch.long, device=dev)
    early = (mode != 2)
    pri = torch.where(obs_frames & early[:, None], torch.full_like(pri, 2), pri)
    pri = torch.where((mode == 0)[:, None] & (ar == last), torch.ones_like(pri), pri)
    if first is not None:
        pri = torch.where(first, torch.ones_like(pri), pri)
    pri[:, 0] = 0
    key = torch.where(valid, pri * (4 * N + 4) + base, torch.full_like(pri, 10 ** 7))
    rank = torch.argsort(torch.argsort(key, dim=1, stable=True), dim=1)
    return torch.where(valid, rank, torch.full_like(rank, 10 ** 6))


# the real bend directions of bent elbows / knees in the limb chart (phi = atan2(w_2, w_1), deg; the 0.1 / 99.9 % quantiles of
# the validation split with |w| > 0.3 rad): with the attribute `hinge_arc` set, the prefill's circle draws stay inside them
HINGE_ARC = {"arm_l": (-110.1, 18.8), "arm_r": (-22.2, 98.6), "leg_l": (-161.5, 24.7), "leg_r": (-27.5, 158.7)}
_H0_FEET = (0.0665, 0.0648, 0.0318, 0.0271)          # planted heights (m): ankle l / r, toe l / r (validation split)
# The wrists' range of motion: the local rotation (hand relative to forearm) per axis, degrees (0.1 / 99.9 percentiles
# over the training frames of clips with trusted wrists): twist about the rest forearm axis (elbow -> wrist: pronation /
# supination), swing about the rest pose's vertical perpendicular to it (T-pose palm plane: radial / ulnar deviation) and
# about the horizontal one (flexion / extension).  Read by wrist_excess (inbetween's rom["wrist_axes"]).
WRIST_ROM = {"left": ((-79.8, 58.8), (-47.2, 84.3), (-50.3, 53.1)), "right": ((-77.4, 72.5), (-90.3, 53.8), (-48.5, 52.1))}
_WRIST_AXES = {}


def wrist_axes(fk, dev):
    """Per side: the rest forearm axis (elbow -> wrist) and the two swing axes perpendicular to it, in the elbow's frame (the
    rest pose's world frame) - (3,3) rows a, b1 (towards the rest vertical), b2."""
    key = str(dev)
    if key not in _WRIST_AXES:
        J = fk(orient(torch.zeros(1, device=dev), torch.zeros(1, 2, device=dev)), torch.zeros(1, 21, 3, device=dev))[0]
        up = (J[15] - J[0]) / (J[15] - J[0]).norm()
        out = {}
        for side, (e, w) in (("left", (18, 20)), ("right", (19, 21))):
            a = (J[w] - J[e]) / (J[w] - J[e]).norm()
            b1 = up - (up @ a) * a
            b1 = b1 / b1.norm()
            out[side] = torch.stack([a, b1, torch.linalg.cross(a, b1)])
        _WRIST_AXES[key] = out
    return _WRIST_AXES[key]


def wrist_excess(rv, side, axes, margin):
    """Local wrist rotvecs (...,3) -> (...) radians outside WRIST_ROM (+ margin, radians) on the three axes, summed."""
    from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat
    ax = axes[side]
    q = rotvec_to_quat(rv)                                                  # x, y, z, w
    p = (q[..., :3] * ax[0]).sum(-1)
    tw = 2 * torch.atan2(p, q[..., 3])
    tw = torch.atan2(torch.sin(tw), torch.cos(tw))
    qt = torch.cat([p[..., None] * ax[0], q[..., 3:4]], -1)
    qt = qt / qt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sw = quat_to_rotvec(quat_mul(q, quat_conj(qt)))
    exc = torch.zeros_like(tw)
    for v, (lo, hi) in zip((tw, (sw * ax[1]).sum(-1), (sw * ax[2]).sum(-1)), WRIST_ROM[side]):
        exc = exc + (math.radians(lo) - margin - v).clamp_min(0) + (v - math.radians(hi) - margin).clamp_min(0)
    return exc


def normalize_obs(obs, P, n, dev):
    """Fill every observation field (zeros / False where absent); map motion_bridge's wrist fields (wrist, wrist_on,
    wrist_rot) to the arms."""
    if obs is None:
        return None
    if obs.get("_ee") and "rot_on" in obs and "head_pos_on" in obs and "pelvis_h_on" in obs and "text_on" in obs:
        return obs
    f = torch.zeros
    o = {"_ee": True,
         "end": f(P, n, 4, 3, device=dev), "end_on": f(P, n, 4, dtype=torch.bool, device=dev),
         "end_rot": torch.eye(3, device=dev).expand(P, n, 4, 3, 3).clone(), "end_rot_on": f(P, n, 4, dtype=torch.bool, device=dev),
         "mid": f(P, n, 4, 3, device=dev), "mid_on": f(P, n, 4, dtype=torch.bool, device=dev),
         "head_rot": torch.eye(3, device=dev).expand(P, n, 3, 3).clone(), "head_rot_on": f(P, n, dtype=torch.bool, device=dev),
         "head_pos": f(P, n, 3, device=dev), "head_pos_on": f(P, n, dtype=torch.bool, device=dev),
         "pelvis_xy": f(P, n, 2, device=dev), "pelvis_h": f(P, n, device=dev), "pelvis_head": f(P, n, device=dev),
         "pelvis_on": f(P, n, dtype=torch.bool, device=dev),
         "pelvis_tilt": f(P, n, 2, device=dev), "pelvis_tilt_on": f(P, n, dtype=torch.bool, device=dev),
         "pelvis_xy_on": f(P, n, dtype=torch.bool, device=dev), "pelvis_head_on": f(P, n, dtype=torch.bool, device=dev),
         "pelvis_h_on": f(P, n, dtype=torch.bool, device=dev),
         "rot": f(P, n, 21, 3, device=dev), "rot_on": f(P, n, 21, dtype=torch.bool, device=dev),
         "budget_travel": f(P, device=dev), "budget_travel_on": f(P, dtype=torch.bool, device=dev),
         "budget_turn": f(P, device=dev), "budget_turn_on": f(P, dtype=torch.bool, device=dev),
         "text": f(P, 4096, device=dev), "text_on": f(P, dtype=torch.bool, device=dev),
         "boxes": f(P, 1, 8, device=dev)}                                    # box colliders (P,M,8) world (scene.boxes_sdf)
    for k in o:
        if k in obs and obs[k] is not None:
            o[k] = obs[k]
    if obs.get("wrist") is not None and not obs.get("_ee"):
        o["end"][:, :, :2] = obs["wrist"]
        o["end_on"][:, :, :2] = obs["wrist_on"]
        if obs.get("wrist_rot") is not None:
            o["end_rot"][:, :, :2] = obs["wrist_rot"]
            o["end_rot_on"][:, :, :2] = obs.get("wrist_rot_on", obs["wrist_on"])
    for k in ("end_on", "end_rot_on", "mid_on", "head_rot_on", "head_pos_on", "pelvis_on", "pelvis_tilt_on", "pelvis_xy_on",
              "pelvis_head_on", "pelvis_h_on", "rot_on", "budget_travel_on", "budget_turn_on", "text_on"):
        o[k] = o[k].bool()
    return o


def _interp(kind, xl, xr, a):
    if kind == "lin":
        return xl + a[..., None] * (xr - xl)
    if kind == "ang":
        return xl + a[..., None] * _WRAP(xr - xl)
    return xl @ _rotmat(_rotvec(xl.transpose(-1, -2) @ xr) * a[..., None])


def _interp_w(kind, xs, w):
    """Weighted interpolation of (second-left, left, right, second-right) values; weights (…,4) sum to 1."""
    if kind == "lin":
        return sum(w[..., i, None] * xs[i] for i in range(4))
    if kind == "ang":
        return xs[1] + sum(w[..., i, None] * _WRAP(xs[i] - xs[1]) for i in range(4))
    return xs[1] @ _rotmat(sum(w[..., i, None] * _rotvec(xs[1].transpose(-1, -2) @ xs[i]) for i in range(4)))


def _diff(kind, x, base):
    if kind == "lin":
        return x - base
    if kind == "ang":
        return _WRAP(x - base)
    return _rotvec(base.transpose(-1, -2) @ x)


def _add(kind, base, v):
    if kind == "lin":
        return base + v
    if kind == "ang":
        return _WRAP(base + v)
    return base @ _rotmat(v)


def _host_masks(o):
    """Host copies of the boolean tensors of a frame's observation dict, in one device -> host transfer: the draw's control
    flow branches on reductions of these masks (bool(on.any()), on.nonzero()) for every block, and each such reduction on
    the device is a GPU sync that makes the sampler wait for all queued kernels.  None when a mask is not boolean or the
    masks are on different devices (the decisions are then taken on the device)."""
    if any(k.endswith("_on") and not (torch.is_tensor(v) and v.dtype == torch.bool) for k, v in o.items()):
        return None                                                          # (a non-bool mask: the device decisions)
    keys = [k for k, v in o.items() if torch.is_tensor(v) and v.dtype == torch.bool]
    if not keys:
        return {}
    if len({o[k].device for k in keys}) > 1:                                 # (mixed devices: the device decisions)
        return None
    flat = torch.cat([o[k].reshape(-1) for k in keys]).cpu().numpy()
    out, i = {}, 0
    for k in keys:
        n = o[k].numel()
        out[k] = flat[i:i + n].reshape(tuple(o[k].shape))
        i += n
    return out


def _rows_dev(idx, dev):
    """Host row indices (int64) -> a device LongTensor without a stream sync (pinned, non-blocking)."""
    return torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).pin_memory().to(dev, non_blocking=True)


def _six(R):
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


class EEBridgePrior(BridgePrior):
    def __init__(self, meta, **kw):
        kw = dict(kw, obs_dim=OBS_EE + 4 + OBS_EXTRA, qres_dim=QRES_EE + 4 + QRES_EXTRA)
        super().__init__(meta, **kw)
        self._copy_aug = {}
        from fulldexart.priors.models.motion import _mlp
        W = kw.get("width", 256)
        self.budget_mlp = _mlp(4, W)
        self.text_proj = nn.Linear(4096, W)
        self.no_text = nn.Parameter(torch.zeros(W))
        self.blocks, self.dims_e, msrc = layout(True, False, False)
        self.names = [b[0] for b in self.blocks]
        self.ne = len(self.blocks)
        self.net.frame_dec = MotionAR(len(meta["ctx_mu"]), width=kw.get("width", 256), depth=1, dec_depth=kw.get("dec_depth", 4),
                                      heads=kw.get("heads", 8), K=kw.get("K", 8), dropout=kw.get("dropout", 0.1), N=1, dims=self.dims_e)
        self.net.register_buffer("order", self.net.frame_dec.order.clone(), persistent=False)
        self.limb_keys = LIMB_KEYS + ("torso",)
        self.limbs = nn.ModuleDict({L: LimbChart(self.fk, L) for L in self.limb_keys})
        self.register_buffer("toe_off", torch.stack([self.fk.J[10] - self.fk.J[7], self.fk.J[11] - self.fk.J[8]]).float(),
                             persistent=False)                                     # rest ankle -> toe offsets (not in the saved weights)
        self.register_buffer("ee_inc", torch.ones(len(LAGS), self.ne, MAX_DIM))  # increment spread per lag (chart blocks)
        self.nm_layout = self.ne
        self.wrist_idx = [self.names.index("endrot_arm_l"), self.names.index("endrot_arm_r")]
        self.m_src = {n: (M_NAMES.index(m), d) for n, (m, d) in msrc.items()}

    @staticmethod
    def obs_frames(o):
        """(B,n) frames with any prescribed frame-level quantity (the prescribed tier of the task order, task_ranks)."""
        f = o["end_on"].any(-1) | o["end_rot_on"].any(-1) | o["mid_on"].any(-1) | o["head_rot_on"] | o["head_pos_on"] | \
            o["pelvis_on"] | o["pelvis_tilt_on"]
        for k in ("rot_on", "pelvis_xy_on", "pelvis_head_on", "pelvis_h_on"):
            if k in o:
                f = f | (o[k].any(-1) if o[k].dim() == 3 else o[k])
        return f

    @staticmethod
    def whole_frames(o):
        """(B,n) frames whose observations determine the whole state (every joint rotation, the full pelvis, its tilt: a
        full-body keyframe).  They are known frames: the task order gives them right after frame 0 (task_ranks `first`)."""
        if "rot_on" not in o:
            return torch.zeros_like(o["pelvis_on"])
        pel = o["pelvis_on"]
        if "pelvis_xy_on" in o:
            pel = pel | (o["pelvis_xy_on"] & o["pelvis_head_on"] & o["pelvis_h_on"])
        return o["rot_on"].all(-1) & pel & o["pelvis_tilt_on"]

    @staticmethod
    def anchor_frames(o):
        """(B,n) frames whose prescribed quantities say where the body is: hand / foot / elbow / knee / head positions, the
        pelvis (full, or its parts given alone), its tilt, joint rotations - the prescribed tier of order="anchor_first".
        Orientation-only references (head and hand / foot orientation) do not move a frame forward: dense gaze rotations
        would put every frame in that tier, and the window would follow its mode's base order (open-ended: keyframes
        every 4 frames, left to right)."""
        f = o["end_on"].any(-1) | o["mid_on"].any(-1) | o["head_pos_on"] | o["pelvis_on"] | o["pelvis_tilt_on"]
        for k in ("rot_on", "pelvis_xy_on", "pelvis_head_on", "pelvis_h_on"):
            if k in o:
                f = f | (o[k].any(-1) if o[k].dim() == 3 else o[k])
        return f

    @staticmethod
    def _limb_on_h(hm, L):
        """_limb_obs's masks (end on, end rotation on, mid on) from the host copies (_host_masks)."""
        if L == "torso":
            return hm["head_pos_on"], hm["head_rot_on"], np.zeros_like(hm["head_pos_on"])
        li = LIMB_KEYS.index(L)
        return hm["end_on"][:, li], hm["end_rot_on"][:, li], hm["mid_on"][:, li]

    def _limb_obs(self, o, L):
        """-> end position, on, end rotation, on, mid position, on for limb L (torso: the head; no mid targets)."""
        if L == "torso":
            z = torch.zeros_like(o["head_pos_on"])
            return o["head_pos"], o["head_pos_on"], o["head_rot"], o["head_rot_on"], o["head_pos"], z
        li = LIMB_KEYS.index(L)
        return o["end"][:, li], o["end_on"][:, li], o["end_rot"][:, li], o["end_rot_on"][:, li], o["mid"][:, li], o["mid_on"][:, li]

    # ------------------------------------------------------------------ inputs_ee's per-coordinate loop (eager / graphed)
    def _ee_key_loop_eager(self, D, P, S, d, prev, scale, sc, left, ri, alpha, has_r, C, iw, B, n):
        g = lambda x, i: torch.gather(x, 1, i.view(B, n, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))  # noqa: E731
        base = {}
        for j, (name, keys) in enumerate(self.blocks):
            if keys is None:
                mi, dim = self.m_src[name]
                D[..., j, :dim], P[..., j, :dim], S[..., j, :dim] = d[..., mi, :dim], prev[..., mi, :dim], scale[..., mi, :dim]
                continue
            o = 0
            for k in keys:
                kind, dim = COORD[k]
                x = C[k]
                xl = g(x, left)
                if k in CONTACT_KEYS:                                              # base 0, unit scale, raw value
                    base[k] = torch.zeros_like(x)
                    D[..., j, o:o + dim] = x
                    P[..., j, o:o + dim] = xl
                    sc[..., j, o:o + dim] = 1.0
                    o += dim
                    continue
                if iw is not None:
                    b = _interp_w(kind, [g(x, iw[0][..., i]) for i in range(4)], iw[1])
                else:
                    b = _interp(kind, xl, g(x, ri), alpha * has_r)
                base[k] = b
                D[..., j, o:o + dim] = _diff(kind, x, b) / sc[..., j, o:o + dim]
                P[..., j, o:o + dim] = _rotvec(xl) if kind == "rot" else xl
                o += dim
            S[..., j, :o] = sc[..., j, :o]
        return D, P, S, sc, base

    def _ee_key_loop(self, D, P, S, d, prev, scale, sc, left, ri, alpha, has_r, C, B, n):
        iw = self._iw
        ckeys = tuple(sorted(C))
        cache = self.__dict__.setdefault("_graph_cache_d", {})
        gkey = ("ee_key_loop", iw is None, ckeys, B, n)
        if gkey not in cache:
            bkeys = []

            def f(D_, P_, S_, d_, prev_, scale_, sc_, left_, ri_, alpha_, has_r_, iw0, iw1, *cv):
                out = self._ee_key_loop_eager(D_, P_, S_, d_, prev_, scale_, sc_, left_, ri_, alpha_, has_r_,
                                              dict(zip(ckeys, cv)), None if iw is None else (iw0, iw1), B, n)
                if not bkeys:
                    bkeys.extend(sorted(out[4]))
                return out[:4] + tuple(out[4][k] for k in bkeys)
            cache[gkey] = (Graphed(f, "ee_key_loop"), bkeys)
        gf, bkeys = cache[gkey]
        dummy = D.new_zeros(1)
        out = gf(D, P, S, d, prev, scale, sc, left, ri, alpha, has_r,
                 dummy if iw is None else iw[0], dummy if iw is None else iw[1], *(C[k] for k in ckeys))
        return out[0], out[1], out[2], out[3], dict(zip(bkeys, out[4:]))

    # ------------------------------------------------------------------ coordinates
    def _ee_coords_g(self, rot):
        """ee_coords as a CUDA-graph replay (the same kernels; keys in a fixed order)."""
        c = self.__dict__.setdefault("_graph_cache_d", {})
        if "ee_coords" not in c:
            keys = []

            def f(r):
                out = self.ee_coords(r)
                if not keys:
                    keys.extend(sorted(out))
                return tuple(out[k] for k in keys)
            c["ee_coords"] = (Graphed(f, "ee_coords"), keys)
        g, keys = c["ee_coords"]
        out = g(rot)
        out = out if isinstance(out, tuple) else (out,)
        return dict(zip(keys, out))

    def ee_coords(self, rot):
        """rot (…,21,3) local rotation vectors -> dict of chart coordinates (…,dim), rotations as (…,3,3)."""
        sh = rot.shape[:-2]
        R = _rotmat(rot.reshape(-1, 21, 3))
        out = {}
        for L, ch in self.limbs.items():
            _, b, m, e = LIMBS[L][0]
            c = ch.coords(R[:, b - 1], R[:, m - 1], R[:, e - 1])
            out.update({f"z_{L}": c["z"], f"w_{L}": c["w"], f"tau_{L}": c["tau"][:, None], f"psi_{L}": c["psi"][:, None],
                        f"q_{L}": c["q"], f"phi_{L}": torch.atan2(c["w"][:, 1], c["w"][:, 0])[:, None]})
        return {k: v.reshape(*sh, *v.shape[1:]) for k, v in out.items()}

    @torch.no_grad()
    def fit_ee_scales(self, D):
        """Per-lag spread of the chart-block increments from a motion split D
        (fulldexart.priors.training.windows.load_split)."""
        g = torch.Generator(device=D["rot"].device); g.manual_seed(0)
        for li, lag in enumerate(LAGS):
            r = torch.multinomial(D["run_mass"].float(), 100000, replacement=True, generator=g)
            r = r[D["run_len"][r] > lag]
            i = D["run_start"][r] + (torch.rand(len(r), device=r.device, generator=g) * (D["run_len"][r] - lag).float()).long()
            C0, C1 = self.ee_coords(D["rot"][i]), self.ee_coords(D["rot"][i + lag])
            for j, (name, keys) in enumerate(self.blocks):
                if keys is None or keys[0] in CONTACT_KEYS:                       # contacts: unit scale
                    continue
                o = 0
                for k in keys:
                    kind, dim = COORD[k]
                    self.ee_inc[li, j, o:o + dim] = _diff(kind, C1[k], C0[k]).std(0).clamp_min(1e-4)
                    o += dim

    # ------------------------------------------------------------------ observations
    def obs_features(self, obs, pos0, head0, n, dt):
        """-> (B,n,OBS_EE+4+OBS_EXTRA+8) features of the observations in the window frame (time features last), has (B,n)."""
        B, dev = pos0.shape[0], pos0.device
        c, s_ = torch.cos(head0), torch.sin(head0)

        def rel(p):                                                                # world -> window frame (lat, fwd, z)
            sh = (B,) + (1,) * (p.dim() - 2)
            cc, ss = c.view(sh), s_.view(sh)
            d = p[..., :2] - pos0.view(*sh, 2)
            return torch.stack([cc * d[..., 0] + ss * d[..., 1], ss * d[..., 0] - cc * d[..., 1]] + ([p[..., 2]] if p.shape[-1] == 3 else []), -1)

        def relR(R):
            sh = (B,) + (1,) * (R.dim() - 3)
            z0 = torch.zeros_like(c)
            Rz = torch.stack([c, s_, z0, s_, -c, z0, z0, z0, torch.ones_like(c)], -1).view(*sh, 3, 3)    # rel()'s linear part
            return Rz @ R
        on_e, on_m, on_r = obs["end_on"].float(), obs["mid_on"].float(), obs["end_rot_on"].float()
        on_h, on_p, on_t = obs["head_rot_on"].float(), obs["pelvis_on"].float(), obs["pelvis_tilt_on"].float()
        dh = obs["pelvis_head"] - head0[:, None]
        extra = []
        on_hp = obs["head_pos_on"].float()
        extra = [rel(obs["head_pos"]) * on_hp[..., None], on_hp[..., None]]
        f = torch.cat([(rel(obs["end"]) * on_e[..., None]).reshape(B, n, 12), on_e,
                       (rel(obs["mid"]) * on_m[..., None]).reshape(B, n, 12), on_m,
                       (_six(relR(obs["end_rot"])) * on_r[..., None]).reshape(B, n, 24), on_r,
                       _six(relR(obs["head_rot"])) * on_h[..., None], on_h[..., None],
                       rel(obs["pelvis_xy"]) * on_p[..., None] / 2.0, torch.stack([torch.sin(dh), torch.cos(dh)], -1) * on_p[..., None],
                       (obs["pelvis_h"] * on_p)[..., None], on_p[..., None],
                       obs["pelvis_tilt"] * on_t[..., None], on_t[..., None]] + extra, -1)
        has = obs["end_on"].any(-1) | obs["mid_on"].any(-1) | obs["end_rot_on"].any(-1) | obs["head_rot_on"] | obs["pelvis_on"] | \
            obs["pelvis_tilt_on"] | (obs["head_pos_on"])
        # local joint rotations (6D, the joint's own frame: no window-frame change) and the pelvis parts given alone
        on_j = obs["rot_on"].float()
        on_xy, on_hd, on_ht = [(obs[k] & ~obs["pelvis_on"]).float() for k in ("pelvis_xy_on", "pelvis_head_on", "pelvis_h_on")]
        f = torch.cat([f, (_six(_rotmat(obs["rot"])) * on_j[..., None]).reshape(B, n, 126), on_j,
                       on_xy[..., None], on_hd[..., None], on_ht[..., None]], -1)
        # the partial pelvis values reuse the pelvis slots of the base features
        i0 = 12 + 4 + 12 + 4 + 24 + 4 + 7
        f[..., i0:i0 + 2] += rel(obs["pelvis_xy"]) * on_xy[..., None] / 2.0
        f[..., i0 + 2:i0 + 4] += torch.stack([torch.sin(dh), torch.cos(dh)], -1) * on_hd[..., None]
        f[..., i0 + 4] += obs["pelvis_h"] * on_ht
        has = has | obs["rot_on"].any(-1) | obs["pelvis_xy_on"] | obs["pelvis_head_on"] | obs["pelvis_h_on"]
        t = torch.arange(n, device=dev)[None].float() * dt[:, None]
        return torch.cat([f, _time_feat(t).expand(B, -1, -1)], -1), has

    def obs_residual(self, obs, base_tok, base_mv, pos_l, head_l):
        """Observations minus where the base pose (interpolation of the known neighbours) puts them, in the base's heading
        frame -> (B,n,152): QRES_EE, the head position, _residual_extra."""
        B, n = base_tok.shape[:2]
        if obs is None:
            return base_tok.new_zeros(B, n, QRES_EE + 4 + QRES_EXTRA)
        hb, tb, rb = self.charts.from_tokens(base_tok.reshape(B * n, *base_tok.shape[2:]))
        pb, headb = apply_move(pos_l, head_l, base_mv)
        J, G = self.fk(orient(headb.reshape(-1), tb), rb, rotations=True)
        J = J.view(B, n, 22, 3) + torch.cat([pb, hb.view(B, n, 1)], -1)[:, :, None]
        G = G.view(B, n, 22, 3, 3)
        c, s_ = torch.cos(headb), torch.sin(headb)

        def rot(d):                                                                # world offset -> base heading frame
            sh = d.shape[:2] + (1,) * (d.dim() - 3)
            cc, ss = c.view(sh), s_.view(sh)
            return torch.stack([cc * d[..., 0] + ss * d[..., 1], ss * d[..., 0] - cc * d[..., 1], d[..., 2]], -1)
        ends = [LIMBS[L][0][3] for L in LIMB_KEYS]
        mids = [LIMBS[L][0][2] for L in LIMB_KEYS]
        on_e, on_m, on_r = obs["end_on"].float(), obs["mid_on"].float(), obs["end_rot_on"].float()
        on_h, on_p, on_t = obs["head_rot_on"].float(), obs["pelvis_on"].float(), obs["pelvis_tilt_on"].float()
        ends_i, mids_i = dix(ends, J.device), dix(mids, J.device)          # device index tensors, built once
        re = (rot(obs["end"] - J[:, :, ends_i]) * 5.0).clamp(-10, 10) * on_e[..., None]
        rm = (rot(obs["mid"] - J[:, :, mids_i]) * 5.0).clamp(-10, 10) * on_m[..., None]
        rr = _rotvec(G[:, :, ends_i].transpose(-1, -2) @ obs["end_rot"]) * on_r[..., None]
        rh = _rotvec(G[:, :, HEAD].transpose(-1, -2) @ obs["head_rot"]) * on_h[..., None]
        dxy = obs["pelvis_xy"] - pb
        rp = torch.stack([c * dxy[..., 0] + s_ * dxy[..., 1], s_ * dxy[..., 0] - c * dxy[..., 1]], -1)
        dh = obs["pelvis_head"] - headb
        extra = []
        on_hp = obs["head_pos_on"].float()
        extra = [(rot(obs["head_pos"] - J[:, :, HEAD]) * 5.0).clamp(-10, 10) * on_hp[..., None], on_hp[..., None]]
        return torch.cat([re.reshape(B, n, 12), on_e, rm.reshape(B, n, 12), on_m, rr.reshape(B, n, 12), on_r, rh, on_h[..., None],
                          (rp * 5.0).clamp(-10, 10) * on_p[..., None], torch.stack([torch.sin(dh), 1 - torch.cos(dh)], -1) * on_p[..., None],
                          (((obs["pelvis_h"] - hb.view(B, n)) * 5.0).clamp(-10, 10) * on_p)[..., None], on_p[..., None],
                          (obs["pelvis_tilt"] - tb.view(B, n, 2)) * on_t[..., None], on_t[..., None]] + extra + self._residual_extra(obs, rb, B, n), -1)

    def _residual_extra(self, obs, rb, B, n):
        """Prescribed joint rotations minus the base pose's (rotation vector in the joint frame) with their flags, and the
        flags of the pelvis parts given alone."""
        on_j = obs["rot_on"].float()
        rr = _rotvec(_rotmat(rb.view(B, n, 21, 3)).transpose(-1, -2) @ _rotmat(obs["rot"])) * on_j[..., None]
        flags = [(obs[k] & ~obs["pelvis_on"]).float()[..., None] for k in ("pelvis_xy_on", "pelvis_head_on", "pelvis_h_on")]
        return [rr.reshape(B, n, 63), on_j] + flags

    def query_extra(self, obs, base_tok, base_mv, pos_l, head_l, pos0, head0):
        """Per-query conditions added to the query tokens: none for this decoder (scene collisions are rejected by the
        sampler: inbetween's collide)."""
        return None

    def window_prefix(self, obs, B):
        """Window-level conditions added to the prefix token: the pelvis budgets (travel, turn) and the sentence embedding
        (text; a learned token where no text is given)."""
        if obs is None:
            return None
        ot, oh = obs["budget_travel_on"].float(), obs["budget_turn_on"].float()
        b = torch.stack([ot, torch.log(obs["budget_travel"].clamp_min(0) + 0.05) * ot, oh, obs["budget_turn"] * oh], -1)
        txt = torch.where(obs["text_on"][:, None], self.text_proj(obs["text"]), self.no_text[None])
        return self.budget_mlp(b) + txt

    # ------------------------------------------------------------------ targets of the per-frame density
    def inputs_ee(self, tok, pos, head, stride, ctx, rank, valid, obs=None, *, neighbours=None):
        """-> query hidden h (B,n,W), increments D (B,n,self.ne,MAX_DIM), previous values P, scales S, left (B,n).
        Stores the per-coordinate interpolation bases in self._ee_base (for sampling)."""
        B, n = tok.shape[:2]
        obs = normalize_obs(obs, B, n, tok.device)
        if neighbours is None:
            neighbours = self.neighbours(rank, valid)
        h, d, prev, scale, left = self.inputs(tok, pos, head, stride, ctx, rank, valid, obs, neighbours=neighbours)
        right = neighbours[1]
        has_r = right >= 0
        ri = right.clamp_min(0)
        ar = torch.arange(n, device=tok.device)[None]
        dl = (ar - left).clamp_min(1)
        alpha = torch.where(has_r, dl.float() / (ri - left).clamp_min(1).float(), torch.zeros_like(dl, dtype=torch.float))
        eff = torch.where(has_r, torch.minimum(dl, (ri - ar).clamp_min(1)), dl)
        hh, tt, rr = self._from_tokens_g()(tok.reshape(B * n, *tok.shape[2:]))
        C = self._ee_coords_g(rr.view(B, n, 21, 3))
        g = lambda x, i: torch.gather(x, 1, i.view(B, n, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))  # noqa: E731
        sc = lag_interp(self.ee_inc, (eff * stride[:, None]).reshape(-1)).view(B, n, self.ne, MAX_DIM)
        D = tok.new_zeros(B, n, self.ne, MAX_DIM); P = torch.zeros_like(D); S = torch.ones_like(D)
        base = {}
        Jw, Gw = self._fk_full_g()(self._orient_g()(head.reshape(-1), tt), rr)
        Jw = Jw.view(B, n, 22, 3) + torch.cat([pos, hh.view(B, n, 1)], -1)[:, :, None]
        Gw = Gw.view(B, n, 22, 3, 3)
        # each coordinate's interpolation base and standardised residual, as one CUDA-graph replay (_ee_key_loop)
        D, P, S, sc, base = self._ee_key_loop(D, P, S, d, prev, scale, sc, left, ri, alpha, has_r, C, B, n)
        # the neighbours' ankle positions interpolated in the world, expressed in this frame's hip frame (its own root:
        # the root blocks precede the legs in the frame's order, so the likelihood stays exact)
        self._ee_world = {}
        self._copy_aug, self._copy_world = {}, {}
        for L in ("leg_l", "leg_r"):
            par, b_, _, e_ = LIMBS[L][0]
            A = Jw[:, :, e_]
            if self._iw is not None:
                Ab = _interp_w("lin", [g(A, self._iw[0][..., i]) for i in range(4)], self._iw[1])
            else:
                Ab = _interp("lin", g(A, left), g(A, ri), alpha * has_r)
            self._ee_world[L] = (Ab, base[f"w_{L}"].clone())
            wstd = base[f"w_{L}"]
            zb, wb = self._leg_world_base(L, Ab, wstd, Jw[:, :, b_], Gw[:, :, par])
            j = self.names.index(f"reach_{L}")
            base[f"z_{L}"], base[f"w_{L}"] = zb, wb
            D[..., j, 0:2] = (C[f"z_{L}"] - zb) / sc[..., j, 0:2]
            D[..., j, 2:4] = (C[f"w_{L}"] - wb) / sc[..., j, 2:4]
        self._ee_base = base
        return h, D, P, S, left

    def _leg_world_base(self, L, A, w_std, H, Gp):
        """World ankle point A (…,3) -> the leg's reach coordinates reaching it from hip H (…,3) with parent (pelvis)
        rotation Gp (…,3,3): z exact, the bones' angle |w| from the distance (clamped to the reachable range), the
        knee bend's direction on that circle from w_std (the interpolated coordinate)."""
        ch = self.limbs[L]
        sh = A.shape[:-1]
        p = (Gp.reshape(-1, 3, 3).transpose(-1, -2) @ (A - H).reshape(-1, 3, 1))[..., 0]
        zb = ch.dir_coords(p)
        ang, _ = ch.bend_from_dist(p.norm(dim=-1))
        ws = w_std.reshape(-1, 2)
        wn = ws.norm(dim=-1, keepdim=True)
        from fulldexart.priors.models.motion import _const                                        # a constant built once per device
        e0 = _const(("leg_e0", str(ws.device)), lambda: torch.tensor([1.0, 0.0], device=ws.device))
        dirw = torch.where(wn > 1e-4, ws / wn.clamp_min(1e-9), e0.expand_as(ws))
        return zb.view(*sh, 2), (dirw * ang[:, None]).view(*sh, 2)

    def _update_leg_base(self, d, fr):
        """Sampling: after the frame's root blocks are drawn, the world-anchored leg bases from the drawn root (as inputs_ee
        computes them from the frame's own root)."""
        keys = ("sc", "base_tok", "pos_l", "head_l", "base_mv", "wlA_leg_l", "wlW_leg_l", "wlA_leg_r", "wlW_leg_r")
        cache = self._graph_cache()
        if "leg_base" not in cache:
            def bases(delta, *inputs):
                frame = dict(zip(keys, inputs))
                joints, rotations = self._geometry_sub(delta, frame, need_j=(LIMBS["leg_l"][0][1], LIMBS["leg_r"][0][1]),
                                                       need_g=(0, LIMBS["leg_l"][0][0], LIMBS["leg_r"][0][0]))
                result = []
                for L in ("leg_l", "leg_r"):
                    par, hip, _, _ = LIMBS[L][0]
                    result.extend(self._leg_world_base(L, frame["wlA_" + L], frame["wlW_" + L], joints[hip], rotations[par]))
                return tuple(result)
            cache["leg_base"] = Graphed(bases, "leg_base")
        eb = fr["eb"]
        eb["z_leg_l"], eb["w_leg_l"], eb["z_leg_r"], eb["w_leg_r"] = cache["leg_base"](d, *(fr[k] for k in keys))

    def _snap_feet(self, d, fr, st, q, rk, valid, snap_cm, floor, oq, touched):
        """inbetween(snap_cm > 0): a foot flat on the floor in the drawn frame q and in a known neighbour (left or right), within
        snap_cm horizontally of where it stands there, is put exactly there (the nearer such neighbour): the leg's reach
        coordinates from the target ankle and this frame's own hip (as _leg_world_base), its foot orientation from the
        neighbour's (in this frame's pelvis frame).  Returns the frame's blocks d with those legs replaced."""
        P = d.shape[0]
        dev = d.device
        pr = torch.arange(P, device=dev)
        left, right = self.neighbours(rk, valid)
        l, r = left[pr, q], right[pr, q]
        J, G = self._geometry(d, fr)
        H0F = torch.tensor(_H0_FEET, device=dev)

        def nb(i):
            Jn, Gn = self.fk(orient(st["head"][pr, i], st["tilt"][pr, i]), st["rot"][pr, i], rotations=True)
            return Jn + torch.cat([st["pos"][pr, i], st["h"][pr, i]], -1)[:, None], Gn
        cands = [(nb(l), torch.ones_like(l, dtype=torch.bool))]
        if bool((r >= 0).any()):
            cands.append((nb(r.clamp_min(0)), r >= 0))
        d = d.clone()
        for li_, (L, an, to) in enumerate((("leg_l", 7, 10), ("leg_r", 8, 11))):
            flat = lambda J_: (torch.maximum(J_[:, an, 2] - H0F[li_], J_[:, to, 2] - H0F[2 + li_]) - floor) < 0.03  # noqa: E731
            free = ~oq["end_on"][:, 2 + li_] if oq is not None else torch.ones(P, dtype=torch.bool, device=dev)
            best = torch.full((P,), float("inf"), device=dev)
            tA, tR = J[:, an].clone(), G[:, an].clone()
            for (Jn, Gn), ok in cands:
                dist = (J[:, an, :2] - Jn[:, an, :2]).norm(dim=-1)
                use = ok & free & flat(J) & flat(Jn) & (dist < snap_cm / 100.0) & (dist < best)
                best = torch.where(use, dist, best)
                tA = torch.where(use[:, None], Jn[:, an], tA)
                tR = torch.where(use[:, None, None], Gn[:, an], tR)
            rows = torch.isfinite(best)
            if not bool(rows.any()):
                continue
            par, b_, _, _ = LIMBS[L][0]
            j, je = self.names.index(f"reach_{L}"), self.names.index(f"endrot_{L}")
            sc = fr["sc"]
            zb, wb = fr["eb"][f"z_{L}"], fr["eb"][f"w_{L}"]
            zc, wc = self._leg_world_base(L, tA, fr["wlW_" + L], J[:, b_], G[:, par])
            reach = torch.cat([(zc - zb) / sc[:, j, 0:2], (wc - wb) / sc[:, j, 2:4]], -1)
            rot = _diff("rot", G[:, 0].transpose(-1, -2) @ tR, fr["eb"][f"q_{L}"]) / sc[:, je, 0:3]
            d[rows, j, :4] = reach[rows]
            d[rows, je, :3] = rot[rows]
            touched[pr[rows], q[rows], j] = True
            touched[pr[rows], q[rows], je] = True
            self._snap_count = getattr(self, "_snap_count", 0) + int(rows.sum())
        return d

    def sequence_nll(self, tok, lj, pos, head, stride, ctx, rank, valid, obs=None, temperature=1.0):
        B, n = tok.shape[:2]
        h, D, P, S, _ = self.inputs_ee(tok, pos, head, stride, ctx, rank, valid, obs)
        M = B * n
        nll = self.net.frame_dec.block_nll(h.reshape(M, -1), D.reshape(M, self.ne, MAX_DIM), P.reshape(M, self.ne, MAX_DIM),
                                           temperature=temperature.reshape(M) if torch.is_tensor(temperature) else temperature,
                                           aug=None)
        Sf = S.reshape(M, self.ne, MAX_DIM)
        logs = torch.stack([torch.log(Sf[:, k, :self.dims_e[k]]).sum(-1) for k in range(self.ne)], -1)
        add = torch.zeros(M, self.ne, device=tok.device)
        ljf = lj.reshape(M, -1)
        for j, (name, keys) in enumerate(self.blocks):
            if name in ("root_h", "root_tilt", "spine"):
                sj = BLOCK_NAMES.index(name)
                add[:, j] = torch.log(self.charts.sd[sj, :self.dims_e[j]]).sum() + ljf[:, sj]
            elif name.startswith("collar"):
                add[:, j] = torch.log(self.charts.sd[BLOCK_NAMES.index("girdle_" + name[-1]), :3]).sum()
        out = (nll + logs + add).view(B, n, self.ne)
        return out * (valid & (rank > 0))[..., None].float()

    # ------------------------------------------------------------------ decoding one frame from its blocks
    def _values(self, d, fr):
        x = {}
        for j, (name, keys) in enumerate(self.blocks):
            if keys is None:
                continue
            o = 0
            for k in keys:
                kind, dim = COORD[k]
                x[k] = _add(kind, fr["eb"][k], d[:, j, o:o + dim] * fr["sc"][:, j, o:o + dim])
                o += dim
        return x

    def _decode(self, d, fr):
        """Replay the complete frame reconstruction, including all four limb solves."""
        if not d.is_cuda or torch.is_grad_enabled():
            return self._decode_frame(d, fr)
        keys = tuple(fr["eb"])
        cache = self._graph_cache()
        key = ("decode_frame", keys)
        if key not in cache:
            def decode(delta, sc, base_tok, pos_l, head_l, base_mv, *bases):
                return self._decode_frame(delta, dict(sc=sc, base_tok=base_tok, pos_l=pos_l,
                                                      head_l=head_l, base_mv=base_mv, eb=dict(zip(keys, bases))))
            cache[key] = Graphed(decode, "decode_frame")
        return cache[key](d, fr["sc"], fr["base_tok"], fr["pos_l"], fr["head_l"], fr["base_mv"], *fr["eb"].values())

    def _decode_frame(self, d, fr):
        """Standardised block increments d (P,self.ne,MAX_DIM) of one frame per row -> h (P,1), tilt, rot (P,21,3), pos, head."""
        P = d.shape[0]
        inc_m = d.new_zeros(P, len(M_NAMES), MAX_DIM)
        for j, (name, keys) in enumerate(self.blocks):
            if keys is None:
                mi, dim = self.m_src[name]
                inc_m[:, mi, :dim] = d[:, j, :dim] * fr["sc"][:, j, :dim]
        hq, tq, rq = self._from_tokens_g()(fr["base_tok"] + self.motion_to_static(inc_m))
        pq, headq = apply_move(fr["pos_l"], fr["head_l"], fr["base_mv"] + inc_m[:, M_MOVE, :3])
        x = self._values(d, fr)
        rq = rq.clone()
        for L, ch in self.limbs.items():
            _, b, m, e = LIMBS[L][0]
            rq[:, b - 1], rq[:, m - 1], rq[:, e - 1] = self._limb_rv(L)(x[f"z_{L}"], x[f"w_{L}"], x[f"tau_{L}"][:, 0],
                                                                        x[f"psi_{L}"][:, 0], x[f"q_{L}"])
        return hq, tq, rq, pq, headq

    def _geometry(self, d, fr):
        """World joint positions (P,22,3) and rotations (P,22,3,3) of the partially sampled frame (unsampled blocks at
        their interpolation base; a chain's parent frame depends only on blocks sampled before it)."""
        hq, tq, rq, pq, headq = self._decode(d, fr)
        J, G = self._fk_full_g()(self._orient_g()(headq, tq), rq)
        return J + torch.cat([pq, hq], -1)[:, None], G

    def _fk_full_g(self):
        c = self.__dict__.setdefault("_graph_cache_d", {})
        if "fk_full" not in c:
            def f(go, bp):
                return self.fk(go, bp, rotations=True)
            c["fk_full"] = Graphed(f, "fk_full")
        return c["fk_full"]

    # ---- the same geometry for a few joints only: the gates, the prefills and the leg bases read one or two joints (a
    # limb's base joint and parent frame, spine3), which depend on the root, the trunk and at most the torso chart - not on
    # the four arm / leg charts that _decode solves (5 charts and 21 joints per call, about 10 calls per drawn frame). The
    # operations for the joints computed are the ones _geometry performs, so the values are bitwise identical.
    def _limb_rv(self, L):
        """Limb L's chart solve and the three rotation vectors, as one CUDA-graph replay per input signature
        (fastgraph.Graphed: the same kernels as ch.decode_coords + _rotvec x 3)."""
        cache = self.__dict__.setdefault("_limb_rv_cache", {})
        if L not in cache:
            ch = self.limbs[L]

            def f(z, w, tau, psi, q):
                Rb, Rm, Re = ch.decode_coords(z, w, tau, psi, q)
                return _rotvec(Rb), _rotvec(Rm), _rotvec(Re)
            cache[L] = Graphed(f, L)
        return cache[L]

    def _closure(self, joints):
        par, s = self.fk.par, set()
        for j in joints:
            while j >= 0 and j not in s:
                s.add(j); j = par[j]
        return s

    def _values_sub(self, d, fr, want):
        """_values restricted to the coordinate keys in `want` (the same operations per key)."""
        x = {}
        for j, (name, keys) in enumerate(self.blocks):
            if keys is None:
                continue
            o = 0
            for k in keys:
                kind, dim = COORD[k]
                if k in want:
                    x[k] = _add(kind, fr["eb"][k], d[:, j, o:o + dim] * fr["sc"][:, j, o:o + dim])
                o += dim
        return x

    def _decode_sub(self, d, fr, limbs):
        """_decode with only the limb charts in `limbs` solved (the others keep from_tokens' rotations - never read by
        the callers of _geometry_sub); the root and every value it returns for those joints exactly as _decode."""
        P = d.shape[0]
        inc_m = d.new_zeros(P, len(M_NAMES), MAX_DIM)
        for j, (name, keys) in enumerate(self.blocks):
            if keys is None:
                mi, dim = self.m_src[name]
                inc_m[:, mi, :dim] = d[:, j, :dim] * fr["sc"][:, j, :dim]
        hq, tq, rq = self._from_tokens_g()(fr["base_tok"] + self.motion_to_static(inc_m))
        pq, headq = apply_move(fr["pos_l"], fr["head_l"], fr["base_mv"] + inc_m[:, M_MOVE, :3])
        want = {f"{c}_{L}" for L in limbs for c in ("z", "w", "tau", "psi", "q")}
        if not want:
            return hq, tq, rq, pq, headq
        x = self._values_sub(d, fr, want)
        rq = rq.clone()
        for L, ch in self.limbs.items():
            if L not in limbs:
                continue
            _, b, m, e = LIMBS[L][0]
            rq[:, b - 1], rq[:, m - 1], rq[:, e - 1] = self._limb_rv(L)(x[f"z_{L}"], x[f"w_{L}"], x[f"tau_{L}"][:, 0],
                                                                        x[f"psi_{L}"][:, 0], x[f"q_{L}"])
        return hq, tq, rq, pq, headq

    def _geometry_sub(self, d, fr, need_j=(), need_g=()):
        """_geometry for the joints need_j (world positions) and need_g (world rotations) -> two dicts joint -> (P,3) /
        (P,3,3), bitwise equal to _geometry's entries."""
        S = self._closure(set(need_j) | set(need_g))
        # rotations read: the ancestors of the position joints (a joint's position does not depend on its own rotation)
        # and the rotation joints with their ancestors - a limb chart is solved only when it writes one of them (the
        # arms' shoulder position needs the torso chart, not the arm chart; the hips need no chart). The stale rotation
        # of a position-only joint enters only its own G, which is not returned
        RS = self._closure({self.fk.par[j] for j in need_j if j > 0} | set(need_g))
        limbs = [L for L in self.limbs if any(jj in RS for jj in LIMBS[L][0][1:])]
        hq, tq, rq, pq, headq = self._decode_sub(d, fr, limbs)
        Sk = tuple(sorted(S))
        out = self._fk_sub_g(Sk)(self._orient_g()(headq, tq), rq)
        P, G = dict(zip(Sk, out[:len(Sk)])), dict(zip(Sk, out[len(Sk):]))
        root = torch.cat([pq, hq], -1)
        return {j: P[j] + root for j in need_j}, {j: G[j] for j in need_g}

    # CUDA-graph replays of pure pieces of the geometry (fastgraph.Graphed: the same kernels)
    def _graph_cache(self):
        return self.__dict__.setdefault("_graph_cache_d", {})

    def _from_tokens_g(self):
        c = self._graph_cache()
        if "from_tokens" not in c:
            c["from_tokens"] = Graphed(self.charts.from_tokens, "from_tokens")
        return c["from_tokens"]

    def _orient_g(self):
        c = self._graph_cache()
        if "orient" not in c:
            from fulldexart.priors.models.fk import orient_with
            q0s = {}

            def f(head, tilt):
                key = (str(head.device), head.dtype)
                if key not in q0s:                     # orient's constant, built once (on the eager first call)
                    import numpy as _np
                    q0s[key] = torch.tensor([_np.sin(_np.pi / 4), 0.0, 0.0, _np.cos(_np.pi / 4)], device=head.device, dtype=head.dtype)
                return orient_with(head, tilt, q0s[key])
            c["orient"] = Graphed(f, "orient")
        return c["orient"]

    def _fk_sub_g(self, Sk):
        c = self._graph_cache()
        key = ("fk_sub", Sk)
        if key not in c:
            def f(go, bp):
                P, G = self.fk.forward_sub(go, bp, Sk)
                return tuple(P[j] for j in Sk) + tuple(G[j] for j in Sk)
            c[key] = Graphed(f, f"fk_sub{Sk}")
        return c[key]

    def _known(self, j, d, fr, o, hm=None, coordinates=None):
        """Partially prescribed values of block j (standardised increments) -> (x (P,d), known (P,d)) or None: joint
        local rotations (o["rot"], o["rot_on"] per joint), and the pelvis position / heading / height separately
        (pelvis_xy_on, pelvis_head_on, pelvis_h_on).  Sampled with the exact conditional of the block's mixture.  With hm
        (the host copies of the masks, _host_masks) the result has a third element, a host copy of `known`."""
        from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat
        name, dim = self.names[j], self.dims_e[j]
        # With no joint rotations only pelvis and foot positions can supply
        # prescribed increments. Avoid creating empty GPU masks per free block.
        if (hm is not None and name not in ("root_h", "root_move")
                and not name.startswith("foot_") and not hm["rot_on"].any()):
            return None
        P = d.shape[0]
        sc, eb = fr["sc"][:, j, :dim], fr["eb"]
        x = d.new_zeros(P, dim)
        kn = torch.zeros(P, dim, dtype=torch.bool, device=d.device)
        ron = o["rot_on"]
        # hm: host copies of o's masks (_host_masks, one transfer per draw); the decisions read them, not the device masks
        # (no sync), and knh mirrors kn on the host (returned third)
        H = hm is not None
        knh = np.zeros((P, dim), dtype=bool) if H else None
        ronh = hm["rot_on"] if H else None
        if name == "root_h":
            on = o["pelvis_h_on"]
            if (hm["pelvis_h_on"].any() if H else bool(on.any())):
                x[:, 0] = (((o["pelvis_h"] - self.charts.mu[0, 0]) / self.charts.sd[0, 0]) - fr["base_tok"][:, 0, 0]) / sc[:, 0]
                kn[:, 0] = on
                if H:
                    knh[:, 0] = hm["pelvis_h_on"]
        elif name == "root_move":
            on_xy, on_hd = o["pelvis_xy_on"], o["pelvis_head_on"]
            if ((hm["pelvis_xy_on"] | hm["pelvis_head_on"]).any() if H else bool((on_xy | on_hd).any())):
                mv = planar_move(fr["pos_l"], fr["head_l"], o["pelvis_xy"], o["pelvis_head"])   # lat / fwd use xy only
                x = (mv - fr["base_mv"]) / sc
                kn[:, :2], kn[:, 2] = on_xy[:, None], on_hd
                if H:
                    knh[:, :2], knh[:, 2] = hm["pelvis_xy_on"][:, None], hm["pelvis_head_on"]
        elif name in ("spine", "collar_l", "collar_r"):
            joints = {"spine": [3, 6, 9][:dim // 3], "collar_l": [13], "collar_r": [14]}[name]
            sj = BLOCK_NAMES.index("spine" if name == "spine" else "girdle_" + name[-1])
            for i, jt in enumerate(joints):
                on = ron[:, jt - 1]
                if not (ronh[:, jt - 1].any() if H else bool(on.any())):
                    continue
                ch = quat_to_rotvec(quat_mul(quat_conj(self.charts.ref_q[jt - 1]).expand(P, 4), rotvec_to_quat(o["rot"][:, jt - 1])))
                sl = slice(3 * i, 3 * i + 3)
                x[:, sl] = ((ch - self.charts.mu[sj, sl]) / self.charts.sd[sj, sl] - fr["base_tok"][:, sj, sl]) / sc[:, sl]
                kn[:, sl] = on[:, None]
                if H:
                    knh[:, sl] = ronh[:, jt - 1][:, None]
        elif name in ("neck", "headrot"):
            on = ron[:, NECK - 1] if name == "neck" else ron[:, NECK - 1] & ron[:, HEAD - 1]
            onh = (ronh[:, NECK - 1] if name == "neck" else ronh[:, NECK - 1] & ronh[:, HEAD - 1]) if H else None
            if (onh.any() if H else bool(on.any())):
                Rn = _rotmat(o["rot"][:, NECK - 1])
                R = Rn if name == "neck" else Rn @ _rotmat(o["rot"][:, HEAD - 1])
                x = _rotvec(eb["q_neck" if name == "neck" else "q_head"].transpose(-1, -2) @ R) / sc
                kn[:] = on[:, None]
                if H:
                    knh[:] = onh[:, None]
        else:
            kind, L = name.split("_", 1)
            if L not in self.limbs:
                return None
            _, b, m, e = LIMBS[L][0]
            ch = self.limbs[L]
            if kind == "foot":                                                     # feet_first: a prescribed ankle position
                on = o["end_on"][:, LIMB_KEYS.index(L)]
                onh = hm["end_on"][:, LIMB_KEYS.index(L)] if H else None
                if (onh.any() if H else bool(on.any())):
                    x = (o["end"][:, LIMB_KEYS.index(L)] - eb[f"A_{L}"]) / sc
                    kn[:] = on[:, None]
                    if H:
                        knh[:] = onh[:, None]
                return self._kx(x, kn, knh)
            on_b, on_m, on_e = ron[:, b - 1], ron[:, m - 1], ron[:, e - 1]
            if H:
                onbh, onmh, oneh = ronh[:, b - 1], ronh[:, m - 1], ronh[:, e - 1]
            # the prescribed rotations become matrices only in the branch that reads them
            if kind == "endrot":
                if (oneh.any() if H else bool(on_e.any())):
                    Re = _rotmat(o["rot"][:, e - 1])
                    v = self._values_sub(d, fr, {f"{k}_{L}" for k in ("z", "w", "tau", "psi")})
                    Rb_s, Rm_s, _ = ch.decode_coords(v[f"z_{L}"], v[f"w_{L}"], v[f"tau_{L}"][:, 0], v[f"psi_{L}"][:, 0],
                                                     torch.eye(3, device=d.device).expand(P, 3, 3))
                    x = _rotvec(eb[f"q_{L}"].transpose(-1, -2) @ Rb_s @ Rm_s @ Re) / sc
                    kn[:] = on_e[:, None]
                    if H:
                        knh[:] = oneh[:, None]
            elif (onmh.any() if H else bool(on_m.any())):
                # Reach, twist and swivel all read the same observed joint rotations.
                if coordinates is not None and L in coordinates:
                    c = coordinates[L]
                else:
                    c = ch.coords(*(_rotmat(o["rot"][:, i - 1]) for i in (b, m, e)))
                    if coordinates is not None:
                        coordinates[L] = c
                if kind == "reach":
                    x[:, :2] = (c["z"] - eb[f"z_{L}"]) / sc[:, :2]
                    x[:, 2:4] = (c["w"] - eb[f"w_{L}"]) / sc[:, 2:4]
                    kn[:, :2], kn[:, 2:4] = (on_m & on_b)[:, None], on_m[:, None]
                    if H:
                        knh[:, :2], knh[:, 2:4] = (onmh & onbh)[:, None], onmh[:, None]
                elif kind == "twist":
                    x[:, 0] = _WRAP(c["tau"] - eb[f"tau_{L}"][:, 0]) / sc[:, 0]
                    kn[:, 0] = on_m
                    if H:
                        knh[:, 0] = onmh
                elif kind == "knee":                                               # feet_first: the bend's direction
                    x[:, 0] = _WRAP(torch.atan2(c["w"][:, 1], c["w"][:, 0]) - eb[f"phi_{L}"][:, 0]) / sc[:, 0]
                    kn[:, 0] = on_m
                    if H:
                        knh[:, 0] = onmh
                elif kind == "swivel":
                    x[:, 0] = _WRAP(c["psi"] - eb[f"psi_{L}"][:, 0]) / sc[:, 0]
                    kn[:, 0] = on_m & on_b
                    if H:
                        knh[:, 0] = onmh & onbh
        return self._kx(x, kn, knh)

    @staticmethod
    def _kx(x, kn, knh):
        """_known's result: None when nothing is prescribed (decided on the host mirror when given)."""
        if knh is None:
            return (x, kn) if bool(kn.any()) else None
        return (x, kn, knh) if knh.any() else None

    # blocks that move the base joint of a limb (shoulder / hip / spine3): at these, candidates of the block are drawn
    # and one is kept where the limbs' end targets stay within reach.  Exact for the last such block of a limb (collar
    # for an arm, pelvis for a leg, spine for the head chain); a filter with the later blocks at their base otherwise.
    GATES = {"root_h": ("leg_l", "leg_r", "torso", "arm_l", "arm_r"), "root_tilt": ("leg_l", "leg_r", "torso", "arm_l", "arm_r"), "root_move": ("leg_l", "leg_r", "torso", "arm_l", "arm_r"),
             "spine": ("torso", "arm_l", "arm_r"), "collar_l": ("arm_l",), "collar_r": ("arm_r",)}

    def _gate_scorer(self, fr, obs, limbs, budget):
        """Score the 16 alternatives from the frame and targets used by this gate."""
        # Shoulder positions need the torso chart. A limb's own rotations
        # cannot affect its base joint, so gather only its ancestors' charts.
        joints = {LIMBS[L][0][1] for L in limbs}
        parents = self._closure({self.fk.par[j] for j in joints if j > 0})
        bases = tuple(f"{k}_{L}" for L in self.limbs if any(j in parents for j in LIMBS[L][0][1:])
                      for k in ("z", "w", "tau", "psi", "q"))
        frame_keys = ("sc", "pos_l", "head_l", "base_mv") + (("base_tok",) if limbs else ())
        budget_keys = tuple(fr["bud"]) if budget else ()
        limits = ("budget_travel", "budget_travel_on", "budget_turn", "budget_turn_on") if budget else ()
        fraction = getattr(self, "_reach_frac", 1.)
        cache = self._graph_cache()
        key = ("gate_excess", limbs, budget_keys, fraction)
        if key not in cache:
            def score(delta, indices, *args):
                values = iter(args)

                def expand():
                    return next(values)[indices].repeat_interleave(16, 0)

                frame = {k: expand() for k in frame_keys}
                frame["eb"] = {k: expand() for k in bases}
                excess = torch.zeros(len(delta), device=delta.device)
                if budget:
                    frame["bud"] = {k: expand() for k in budget_keys}
                    excess = excess + self._budget_excess(delta, frame, {k: expand() for k in limits})
                if limbs:
                    positions, _ = self._geometry_sub(delta, frame, need_j=joints)
                    for L in limbs:
                        end, on = expand(), expand()
                        dist = (end - positions[LIMBS[L][0][1]]).norm(dim=-1)
                        ln = self.limbs[L].lens
                        reach = ln.sum() * (fraction if L.startswith("arm") else 1.)
                        excess = excess + ((dist - reach).clamp_min(0) + ((ln[0] - ln[1]).abs() - dist).clamp_min(0)) * on.float()
                return excess
            cache[key] = Graphed(score, "gate_excess", min_calls=4)
        args = [fr[k] for k in frame_keys] + [fr["eb"][k] for k in bases]
        args.extend(fr["bud"][k] for k in budget_keys)
        args.extend(obs[k] for k in limits)
        for L in limbs:
            args.extend(self._limb_obs(obs, L)[:2])
        return key, cache[key], args

    def _draw_gate(self, j, rows, hj, val, d, T, stats, scoring):
        """One replay for the 16 proposals, geometry and rejection draw.

        Keep both draws even when the original proposal wins. Passing the
        deferred validation code explicitly also isolates graph warmup.
        """
        from fulldexart.priors.models import fastsample

        signature, scorer, args = scoring
        head = self.net.frame_dec.heads[j]
        validate = bool(torch.distributions.Distribution._validate_args)
        key = ("draw_gate", j, signature, head.t0, head.logit_T, validate)
        cache = self._graph_cache()
        if key not in cache:
            def draw(indices, hidden, original, delta, temp, code, *inputs):
                def expand(x):
                    return x[indices].repeat_interleave(16, 0)

                count = len(indices)
                tc = expand(temp).clamp_min(0.5)
                cand, code = head._draw_cuda(expand(hidden), tc[:, None, None], code, validate)
                cand = cand.view(count, 16, head.d)
                cand[:, 0] = original[indices]
                dc = expand(delta)
                dc[:, j, :head.d] = cand.reshape(-1, head.d)
                exc = scorer(dc, indices, *inputs).view(count, 16)
                feas = exc <= 1e-6
                anyf = feas.any(-1)
                probs = torch.where(anyf[:, None], feas.float(), torch.ones_like(exc))
                prob, code = fastsample._prep_probs(probs, code, validate)
                random_pick = fastsample._draw(prob, (count,))
                pick = torch.where(feas[:, 0], 0, torch.where(anyf, random_pick, exc.argmin(-1)))
                chosen = original.clone()
                chosen[indices] = cand[torch.arange(count, device=delta.device), pick]
                return chosen, torch.log(feas.float().mean(-1).clamp_min(0.5 / 16)), code

            cache[key] = Graphed(draw, "draw_gate", uses_rng=True, min_calls=4)
        code = fastsample._code(d.device)
        chosen, weights, status = cache[key](rows, hj, val, d, T, code, *args)
        code.copy_(status)
        stats["lw"][rows] += weights
        return chosen

    def _gate(self, j, hj, val, d, fr, o, T, stats, kx, hm=None, plan=None):
        name = self.names[j]
        limbs = [L for L in self.GATES.get(name, ()) if L in self.limbs]
        if not limbs and name != "root_move":
            return val
        budget = name == "root_move" and "bud" in fr
        if plan is not None and j in plan:
            limbs, rows = plan[j]
        elif hm is not None:                                   # the rows from the host copies of the masks
            needh = np.zeros_like(hm["pelvis_on"])
            limbs = [L for L in limbs if self._limb_on_h(hm, L)[0].any()]
            for L in limbs:
                needh |= self._limb_on_h(hm, L)[0]
            if budget:
                needh |= hm["budget_travel_on"] | hm["budget_turn_on"]
            if name == "root_move":
                needh &= ~hm["pelvis_on"]
            if name == "root_tilt":
                needh &= ~hm["pelvis_tilt_on"]
            if name == "root_h":
                needh &= ~(hm["pelvis_on"] | hm["pelvis_h_on"])
            if not needh.any():
                return val
            rows_h = np.nonzero(needh)[0]
            rows = _rows_dev(rows_h, d.device)
            if plan is not None:
                plan[j] = limbs, rows
        else:
            need = torch.zeros_like(o["pelvis_on"])
            for L in limbs:
                need |= self._limb_obs(o, L)[1]
            if budget:
                need |= o["budget_travel_on"] | o["budget_turn_on"]
            if name == "root_move":
                need &= ~o["pelvis_on"]                          # a prescribed pelvis leaves nothing to choose
            if name == "root_tilt":
                need &= ~o["pelvis_tilt_on"]
            if name == "root_h":
                need &= ~(o["pelvis_on"] | o["pelvis_h_on"])
            if not bool(need.any()):
                return val
            rows = need.nonzero()[:, 0]
        scoring = self._gate_scorer(fr, o, tuple(limbs), budget)
        if (kx is None and hj.is_cuda and hj.dtype == torch.float32
                and not torch.is_grad_enabled() and not torch.is_autocast_enabled()):
            return self._draw_gate(j, rows, hj, val, d, T, stats, scoring)
        return self._gate_eager(j, rows, hj, val, d, T, stats, scoring, kx)

    def _gate_eager(self, j, rows, hj, val, d, T, stats, scoring, kx=None):
        R, dim = len(rows), self.dims_e[j]
        rep = lambda x: x[rows].repeat_interleave(16, 0) if torch.is_tensor(x) else {k: rep(v) for k, v in x.items()}  # noqa: E731
        hC, TC = rep(hj), rep(T).clamp_min(0.5)             # extra candidates are diverse even at temperature 0
        head = self.net.frame_dec.heads[j]
        cand = head.sample(hC, TC[:, None, None]) if kx is None else head.sample_given(hC, rep(kx[0]), rep(kx[1]), TC[:, None, None])
        cand = cand.view(R, 16, dim)
        cand[:, 0] = val[rows]                                # the block's own draw is one of the candidates
        dC = rep(d)
        dC[:, j, :dim] = cand.reshape(R * 16, dim)
        _, scorer, args = scoring
        exc = scorer(dC, rows, *args).view(R, 16)
        feas = exc <= 1e-6
        anyf = feas.any(-1)
        # keep the block's own draw when it is attainable (rejection sampling in candidate order); else a random attainable
        # candidate; else the least excess
        pick = torch.where(feas[:, 0], torch.zeros_like(exc[:, 0], dtype=torch.long),
                           torch.where(anyf, cat_probs(torch.where(anyf[:, None], feas.float(), torch.ones_like(exc))),
                                       exc.argmin(-1)))
        # the draw's weight carries the probability that this block leaves the targets attainable
        stats["lw"][rows] += torch.log(feas.float().mean(-1).clamp_min(0.5 / 16))
        val = val.clone()
        val[rows] = cand[torch.arange(R, device=d.device), pick]
        return val

    @staticmethod
    def known_path(pos, head, known):
        """Horizontal pelvis path and accumulated heading change through the frames marked known (…,n), in time order.
        pos (B,n,2), head (B,n); known (B,n) or (B,Q,n) -> (B,) or (B,Q)."""
        n = pos.shape[1]
        ar = torch.arange(n, device=pos.device)
        ki = torch.where(known, ar, torch.full_like(ar, -1).expand_as(known))
        prevk = torch.cat([torch.full_like(ki[..., :1], -1), torch.cummax(ki, -1).values[..., :-1]], -1)
        ok = known & (prevk >= 0)
        pk = prevk.clamp_min(0)
        extra = known.dim() - 2
        P = pos.view(pos.shape[0], *([1] * extra), n, 2).expand(*known.shape, 2)
        Hd = head.view(head.shape[0], *([1] * extra), n).expand(*known.shape)
        seg = (P - P.gather(-2, pk[..., None].expand(*pk.shape, 2))).norm(dim=-1)
        dh = Hd - Hd.gather(-1, pk)
        return (seg * ok).sum(-1), (torch.atan2(torch.sin(dh), torch.cos(dh)).abs() * ok).sum(-1)

    def query_budget(self, obs, rank, valid, pos, head, pos_l, head_l, base_mv, left, right):
        """What would be left of the pelvis budgets with each frame inserted at its interpolation base between its known
        neighbours (travel m, turn rad; fraction and signed log) -> (B,n,4)."""
        B, n = pos.shape[:2]
        enabled = obs.get("_has_budget") if obs is not None else False
        if enabled is None:
            enabled = bool((obs["budget_travel_on"] | obs["budget_turn_on"]).any())
        if not enabled:
            return pos.new_zeros(B, n, 4)
        rj = torch.where(valid, rank, torch.full_like(rank, 10 ** 6))
        known = rj[:, None, :] < rj[:, :, None]                                    # (B, query, frame)
        path, turn = self.known_path(pos, head, known)
        pb, hb = apply_move(pos_l, head_l, base_mv)
        g = lambda x, i: torch.gather(x, 1, i.view(B, n, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))  # noqa: E731
        hr_ = (right >= 0).float()
        ri = right.clamp_min(0)
        pr_, hr2 = g(pos, ri), g(head, ri)
        wrap = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731
        lt = obs["budget_travel"][:, None] - (path - hr_ * (pr_ - pos_l).norm(dim=-1) + (pb - pos_l).norm(dim=-1) + hr_ * (pr_ - pb).norm(dim=-1))
        lh = obs["budget_turn"][:, None] - (turn - hr_ * wrap(hr2 - head_l).abs() + wrap(hb - head_l).abs() + hr_ * wrap(hr2 - hb).abs())
        ot, oh = obs["budget_travel_on"].float()[:, None], obs["budget_turn_on"].float()[:, None]
        bt, bh = obs["budget_travel"].clamp_min(1e-3)[:, None], obs["budget_turn"].clamp_min(1e-3)[:, None]
        return torch.stack([ot * lt / bt, ot * torch.sign(lt) * torch.log1p(lt.abs() / 0.05),
                            oh * lh / bh, oh * torch.sign(lh) * torch.log1p(lh.abs() / 0.1)], -1).clamp(-10, 10)

    def _budget_excess(self, d, fr, o):
        """Sampling-time backstop: how far the pelvis path / turning through the frames sampled so far would exceed the
        budgets with this frame inserted between its known neighbours (m + rad; 0 = within)."""
        j = self.names.index("root_move")
        move = d[:, j, :3] * fr["sc"][:, j, :3]
        pq, headq = apply_move(fr["pos_l"], fr["head_l"], fr["base_mv"] + move)
        b = fr["bud"]
        wrap = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731
        hr_ = b["has_r"].float()
        path = b["path"] - hr_ * (b["pr"] - b["pl"]).norm(dim=-1) + (pq - b["pl"]).norm(dim=-1) + hr_ * (b["pr"] - pq).norm(dim=-1)
        turn = b["turn"] - hr_ * wrap(b["hr"] - b["hl"]).abs() + wrap(headq - b["hl"]).abs() + hr_ * wrap(b["hr"] - headq).abs()
        return (path - o["budget_travel"]).clamp_min(0) * o["budget_travel_on"].float() + \
            (turn - o["budget_turn"]).clamp_min(0) * o["budget_turn_on"].float()

    def _candidate_excess(self, J, Gm, d, frame, obs, rom, reach_frac):
        """Score joint limits, pelvis budgets and reach in the original order."""
        if obs is None:
            return torch.zeros(len(d), device=d.device)
        limits = ("budget_travel", "budget_travel_on", "budget_turn", "budget_turn_on")
        budget = tuple(frame["bud"]) if "bud" in frame else ()
        keys = ("sc", "pos_l", "head_l", "base_mv") if budget else ()
        opts = tuple(rom.get(k) for k in ("wrist", "ankle", "wrist_axes")) if rom is not None else None
        key = ("candidate_excess", opts, budget, reach_frac)
        cache = self._graph_cache()
        if key not in cache:
            def score(joints, rotations, delta, end_rot_on, end, end_on, head_pos, head_on, *args):
                exc = torch.zeros(len(delta), device=delta.device)
                if opts is not None:
                    wrist, ankle, margin = opts
                    for i, L in enumerate(LIMB_KEYS):
                        _, _, mid, tip = LIMBS[L][0]
                        rv = _rotvec(rotations[:, mid].transpose(-1, -2) @ rotations[:, tip])
                        lim = wrist if L.startswith("arm") else ankle
                        on = end_rot_on[:, i].float()
                        if lim is not None:
                            exc = exc + (rv.norm(dim=-1) - lim).clamp_min(0) * on
                        if margin is not None and L.startswith("arm"):
                            axes = wrist_axes(self.fk, delta.device)
                            exc = exc + wrist_excess(rv, "left" if L == "arm_l" else "right", axes, float(margin)) * on
                if budget:
                    values = iter(args)
                    fr = {k: next(values) for k in keys}
                    fr["bud"] = {k: next(values) for k in budget}
                    exc = exc + self._budget_excess(delta, fr, {k: next(values) for k in limits})
                for L in self.limb_keys:
                    if L == "torso":
                        target, on = head_pos, head_on
                    else:
                        i = LIMB_KEYS.index(L)
                        target, on = end[:, i], end_on[:, i]
                    dist = (target - joints[:, LIMBS[L][0][1]]).norm(dim=-1)
                    ln = self.limbs[L].lens
                    reach = ln.sum() * (reach_frac if L.startswith("arm") else 1.0)
                    exc = exc + ((dist - reach).clamp_min(0) + ((ln[0] - ln[1]).abs() - dist).clamp_min(0)) * on.float()
                return exc
            cache[key] = Graphed(score, "candidate_excess", min_calls=4)
        args = [frame[k] for k in keys]
        if budget:
            args.extend(frame["bud"][k] for k in budget)
            args.extend(obs[k] for k in limits)
        return cache[key](J, Gm, d, obs["end_rot_on"], obs["end"], obs["end_on"],
                          obs["head_pos"], obs["head_pos_on"], *args)

    def _free_blocks(self, order, hm, gate):
        """Return runs with no known increment, gate or prefill, indexed by start position."""
        if hm is None or hm["rot_on"].any():
            return {}
        blocked = {"root_h", "root_tilt", "root_move", "headrot"}
        if gate:
            blocked.update(self.GATES)
        for limb in self.limbs:
            end, rot, mid = self._limb_on_h(hm, limb)
            if end.any():
                blocked.update(("reach_" + limb, "foot_" + limb))
                if mid.any():
                    blocked.add("swivel_" + limb)
            if rot.any():
                blocked.add("endrot_" + limb)
        runs = {}
        start = 0
        for t, j in enumerate(order):
            name = self.names[j]
            # Leg coordinates must be updated after drawing the root.
            if name in blocked or name == "reach_leg_l" or name.startswith("foot_"):
                if start < t:
                    runs[start] = t
                start = t + 1
        if start < len(order):
            runs[start] = len(order)
        return runs

    def _limb_base(self, d, fr, limb):
        """Joint position and parent rotation depend only on the ancestor chain."""
        par, joint, _, _ = LIMBS[limb][0]
        cache = self._graph_cache()
        key = ("limb_base", limb)
        if key not in cache:
            ancestors = self._closure([par])
            bases = tuple(f"{k}_{L}" for L in self.limbs if any(j in ancestors for j in LIMBS[L][0][1:])
                          for k in ("z", "w", "tau", "psi", "q"))
            keys = ("sc", "pos_l", "head_l", "base_mv", "base_tok")

            def base(delta, *inputs):
                frame = dict(zip(keys, inputs))
                frame["eb"] = dict(zip(bases, inputs[len(keys):]))
                J, G = self._geometry_sub(delta, frame, need_j=(joint,), need_g=(par,))
                return J[joint], G[par]

            cache[key] = Graphed(base, "limb_base"), keys, bases
        fn, keys, bases = cache[key]
        return fn(d, *(fr[k] for k in keys), *(fr["eb"][k] for k in bases))

    def _prefill(self, j, val, d, fr, o, hj, temperature, stats, hm=None, bases=None):
        """Replace the sampled block j by its target value where one is prescribed."""
        name = self.names[j]
        sc = fr["sc"][:, j, :self.dims_e[j]]
        eb = fr["eb"]
        head = self.net.frame_dec.heads[j]

        def put(on, v):                     # prescribed value where on; its density under the draw enters the weight
            stats["lw"] += torch.where(on, -head._nll_fast(hj, v), torch.zeros_like(stats["lw"]))
            return torch.where(on[:, None], v, val)
        H = hm is not None                                  # decisions from the host copies of the masks
        anyh = (lambda k: bool(hm[k].any())) if H else (lambda k: bool(o[k].any()))   # noqa: E731
        if name == "root_h" and anyh("pelvis_on"):
            tgt = (o["pelvis_h"][:, None] - self.charts.mu[0, :1]) / self.charts.sd[0, :1]
            return put(o["pelvis_on"], (tgt - fr["base_tok"][:, 0, :1]) / sc)
        if name == "root_tilt" and anyh("pelvis_tilt_on"):
            tgt = (o["pelvis_tilt"] - self.charts.mu[1, :2]) / self.charts.sd[1, :2]
            return put(o["pelvis_tilt_on"], (tgt - fr["base_tok"][:, 1, :2]) / sc)
        if name == "root_move" and anyh("pelvis_on"):
            mv = planar_move(fr["pos_l"], fr["head_l"], o["pelvis_xy"], o["pelvis_head"])
            return put(o["pelvis_on"], (mv - fr["base_mv"]) / sc)
        if name == "headrot" and anyh("head_rot_on"):
            _, G = self._geometry_sub(d, fr, need_g=(SPINE3,))
            v = _rotvec(eb["q_head"].transpose(-1, -2) @ G[SPINE3].transpose(-1, -2) @ o["head_rot"]) / sc
            return put(o["head_rot_on"], v)
        kind = name.split("_", 1)[0]
        if kind not in ("reach", "swivel", "endrot"):
            return val
        L = name.split("_", 1)[1]
        par, b, _, _ = LIMBS[L][0]
        ch = self.limbs[L]
        if H:
            oneh, onrh, onmh = self._limb_on_h(hm, L)
            onh = {"reach": oneh, "swivel": onmh & oneh, "endrot": onrh}[kind]
            if not onh.any():
                return val
        end, on_e, end_rot, on_r, mid, on_m = self._limb_obs(o, L)
        on_m = on_m & on_e
        on = {"reach": on_e, "swivel": on_m, "endrot": on_r}[kind]
        if not H and not bool(on.any()):
            return val
        if bases is None:
            J, G = self._geometry_sub(d, fr, need_j=(b,), need_g=(par,))
            origin, parent = J[b], G[par]
        else:
            if L not in bases:
                bases[L] = self._limb_base(d, fr, L)
            origin, parent = bases[L]
        Gp = parent.transpose(-1, -2)
        if kind == "endrot":
            v = _rotvec(eb[f"q_{L}"].transpose(-1, -2) @ Gp @ end_rot) / sc
        elif kind == "swivel":
            x = self._values_sub(d, fr, {f"{k}_{L}" for k in ("z", "w", "tau")})
            # the elbow / knee half-plane is undefined on a straight limb (and meaningless for an unreachable target)
            on = on & (x[f"w_{L}"].norm(dim=-1) > 0.17)
            if not bool(on.any()):
                return val
            e_t = (Gp @ (mid - origin)[..., None])[..., 0]
            psi_t = ch.swivel_for_mid(x[f"z_{L}"], x[f"w_{L}"], x[f"tau_{L}"][:, 0], e_t)
            v = _WRAP(psi_t - eb[f"psi_{L}"][:, 0])[:, None] / sc
        else:
            # direction exact; the bones' angle |w| from the distance; the forearm's place on that circle is drawn from
            # the model's density restricted to the circle (uniform arc-length measure; a fine grid with a random phase)
            p_t = (Gp @ (end - origin)[..., None])[..., 0]
            P = p_t.shape[0]
            g, ok = ch.bend_from_dist(p_t.norm(dim=-1))
            vz = (ch.dir_coords(p_t) - eb[f"z_{L}"]) / sc[:, :2]
            a = (torch.arange(256, device=p_t.device)[None] + torch.rand(P, 1, device=p_t.device)) * (2 * torch.pi / 256)
            w_c = g[:, None, None] * torch.stack([torch.cos(a), torch.sin(a)], -1)                     # (P,K,2)
            vw = (w_c - eb[f"w_{L}"][:, None]) / sc[:, None, 2:4]
            cand = torch.cat([vz[:, None].expand(-1, 256, -1), vw], -1)                             # (P,K,4)
            if hj.is_cuda and not torch.is_grad_enabled() and hj.dtype == torch.float32 and not torch.is_autocast_enabled():
                nll = head.candidate_nll(hj, cand)
            else:
                nll = head._nll_fast(hj.repeat_interleave(256, 0), cand.reshape(P * 256, 4)).view(P, 256)
            if getattr(self, "hinge_arc", 0) and L in HINGE_ARC:
                # hinge_arc: the elbow / knee bends only within the real data's range of directions (HINGE_ARC widened
                # by this margin in degrees, True = 10; the full circle includes hyperextension)
                lo, hi = (math.radians(x) for x in HINGE_ARC[L])
                mg = math.radians(float(self.hinge_arc) if not isinstance(self.hinge_arc, bool) else 10.0)
                ang = torch.atan2(torch.sin(a), torch.cos(a))
                out = ((ang < lo - mg) | (ang > hi + mg)) & (g[:, None] > 0.3)
                out = out & ~out.all(-1, keepdim=True)                     # no valid direction: leave it to the model
                nll = torch.where(out, torch.full_like(nll, 1e9), nll)
            k = torch.where(temperature > 0, cat_logits(-nll / temperature.clamp_min(1e-4)[:, None]),
                            nll.argmin(-1))
            v = cand[torch.arange(P, device=p_t.device), k]
            if getattr(self.net.frame_dec.heads[j], "t0", "sample") == "mean":
                # t0 "mean" (MoGHead.t0): at temperature 0 the bend's place on its circle is the circular mean of the
                # restricted density, not its grid mode, which can switch between modes from frame to frame (elbows / knees
                # jumping)
                pw = torch.softmax(-nll, -1)
                am = torch.atan2((pw * torch.sin(a)).sum(-1), (pw * torch.cos(a)).sum(-1))
                w_m = g[:, None] * torch.stack([torch.cos(am), torch.sin(am)], -1)
                vm = torch.cat([vz, (w_m - eb[f"w_{L}"]) / sc[:, 2:4]], -1)
                v = torch.where((temperature <= 0)[:, None], vm, v)
            # device counts, read once per frame (int() here would sync on every block)
            stats["unreachable"] += (on & ~ok).sum()
            stats["reach"] += on.sum()
            # weight: density of the prescribed direction and bone angle, marginalised over the circle
            stats["lw"] += torch.where(on, torch.logsumexp(-nll, -1) - math.log(256), torch.zeros_like(stats["lw"]))
            return torch.where(on[:, None], v, val)
        return put(on, v)

    # ------------------------------------------------------------------ generation with prefilled constraints
    @torch.no_grad()
    def inbetween(self, A, B_, n, stride, ctx, temperature=1.0, known=None, order="obs_first", obs=None, project=False,
                  n_try=8, temp_fine=None, fine_gap=2, gate=True, refine=0, temp_refine=None, leg_temp=1.0, trunk_temp=1.0,
                  skate_lambda=0.0, skate_K=16, skate_h=0.10, contact_lambda=0.0, skate_gap=1, n_try_max=None, rom=None,
                  refine_last=None, isir_lambda=0.0, isir_K=32, plant_lambda=0.0, plant_K=8, plant_gap=4, reach_frac=1.0,
                  text_cfg=1.0, prefix=None, snap_cm=0.0, snap_sweeps_only=False, snap_first_only=False, collide=None):
        """Draw the frames of windows between given frames, as BridgePrior.inbetween (A, B_, n, stride, ctx, temperature,
        known; B_ None: open-ended, no end frame); every prescribed quantity in `obs` (module docstring) is prefilled into
        its frame's own blocks (exact by design).  `project` is ignored.  -> dict of (P,n,…) h, tilt, rot, pos, head.
        order: "obs_first" (default) or "fwdK": the task order the decoder is trained with (task_ranks: frame 0, the given
        frames and B, the frames with prescribed quantities, then the rest coarse to fine; open-ended: keyframes every 4,
        or K, frames left to right first); "anchor_first": the same with only the frames that say where the body is in
        the prescribed tier (anchor_frames); "kfK": the open-ended order (keyframes every K frames) with B known;
        "forward": left to right; "dyadic": the given frames, then recursive midpoints; other values: the given frames,
        then left to right.
        n_try: a frame with prescribed quantities (or with collide) is drawn as n_try candidates in parallel (only the
        per-frame decoder runs again).  Among the candidates whose targets are all attainable, one is drawn by the density
        of the prescribed values given the rest of the draw (importance resampling, with the tilts below); none
        attainable: the least total excess.  A candidate's targets are attainable when every hand / foot / head position
        target is within the limb's reach of the drawn base joint (shoulder / hip / spine3: the triangle inequality of the
        limb's two bones; for an arm within reach_frac of its length), the pelvis path stays within the budgets, and, with
        rom, the prescribed orientations stay within the joints' range of motion.  n_try_max: a frame whose candidates all
        miss a target gets fresh rounds of n_try, up to n_try_max draws in all (default: one round).  self.last_stats
        counts the position targets and those left out of reach (collide_left: the frames left inside the scene).
        gate: at the blocks that move a limb's base joint (GATES), 16 candidates of the block are drawn (the block's own
        draw among them); the draw is kept if the limbs' end targets stay within reach (and, at root_move, the pelvis
        within its budgets), else a random candidate that keeps them, else the one with the least excess.
        rom: {"wrist": rad, "ankle": rad}: a prescribed hand / foot orientation that needs the wrist / ankle to turn further
        than this from its rest (local rotation angle) is unattainable; "wrist_axes": margin (rad) - so is a wrist whose
        twist or two swings leave WRIST_ROM by more than the margin.
        collide: {"scene": callable (points (...,3), segment frames) -> signed distance (m) (optional, e.g. scene.Scene),
        "margin": 0.01, "w": 0.1, "exclude": ("hands",), "t0": the segment frame of the window's frame 0}; with
        obs["boxes"] the box colliders too.  Every frame (first pass and refinement sweeps) is drawn as n_try candidates
        and one whose body spheres (scene.body_spheres) are at most `margin` inside the scene is kept: rejection sampling
        of the frame given that it is collision-free; none free: the least total excess, w x the summed penetration (m)
        added to the targets' excess.
        temp_fine: the temperature of the first-pass frames whose known neighbours are both within fine_gap frames (the
        finest levels: high-frequency content), `temperature` elsewhere.
        leg_temp: factor on the temperature of the leg blocks (reach / twist / swivel / foot orientation); trunk_temp: the
        same for the trunk blocks (spine and the torso chain).
        refine: Gibbs sweeps after the first pass - every generated frame again, in the generation order, from the model's
        conditional with all other frames known (the frame moved to the end of the order); prescribed quantities are
        prefilled again, so constraints stay exact, and frames drawn before their neighbours are redrawn consistent with
        them.  temp_refine: their temperature (default temp_fine if given, else temperature).  refine_last:
        {"temperature", "n_try" (default 1), "gate" (default False)} for the last sweep; the state before it is kept in
        self.last_pre_sweep.
        skate_lambda: anti-skating tilt - every frame (and every refinement redraw) is drawn as skate_K candidates from the
        model's conditional, resampled with weights exp(-skate_lambda * phi), phi = the horizontal speed (m/s) of the feet
        joints (ankles, toe bases) that are low (below skate_h) in both the candidate and a known neighbour frame, summed
        over the joints and the left and right known neighbours; contact_lambda: + contact_lambda * c, c the number of
        feet joints in contact (slower than 0.15 m/s and low in both frames).  skate_gap: only known neighbours at most
        this many frames away score (default 1: each pair of consecutive frames is scored once in the first pass, and every
        refinement redraw scores both of its pairs - the sequential / Gibbs form of the tilted target
        p(x) exp(sum_t (contact_lambda * c_t - skate_lambda * phi_t))).
        isir_lambda > 0 (per cm): in every refinement redraw the frame's current value is one of isir_K candidates (the
        others fresh draws from the conditional), resampled with weights exp(-isir_lambda * cost), cost = how far the
        candidate moves the feet planted in both adjacent frames (3D distance of ankle and toe to their midpoint, cm;
        heights from the sequence's floor, its lowest feet): an i-SIR kernel for p(x_q | rest) exp(-lam cost), which for
        this local cost is the full conditional of p(x) exp(-lam sum_t cost_t).
        plant_lambda > 0 (per cm): the first pass's coarse frames (nearest known frame at least plant_gap frames away) are
        drawn as plant_K candidates, resampled with weights exp(-plant_lambda * cost): for each foot low in both the
        candidate and a known neighbour (within 2 cm of the given frames' lowest feet), its horizontal distance d to the
        neighbour's foot scores d for d < 3 cm, falling to 0 at 8 cm (a still-planted foot stays where it is, a step may
        land anywhere).
        snap_cm > 0: a drawn foot that is flat on the floor (heel and toe within 3 cm of their planted heights, the floor
        from the given frames) in it and in one of its known neighbours, within snap_cm horizontally of where it stands
        there, is put exactly there (_snap_feet; a foot with a prescribed position is left alone), in the first pass and
        the sweeps; snap_sweeps_only: only in the sweeps; snap_first_only: only in the first pass.
        text_cfg: classifier-free-guidance-style text scale (1: off); otherwise every frame is also encoded with the text
        dropped and each freely drawn block samples from MoGHead.sample_cfg (prescribed dimensions from the conditional),
        at the cost of a second backbone pass per step.
        prefix: {"st": states (P,n,...), "upto": (P,) long} - branching: in the first pass the frames at order positions
        below upto[p] (the fixed frames included) are copied from prefix["st"], so that windows sharing a prefix continue
        it independently from the same point (with refine 0: the sweeps redraw the prefix)."""
        P = A["h"].shape[0]
        dev = A["h"].device
        self._snap_count = 0
        obs = normalize_obs(obs, P, n, dev)
        st = {k: torch.zeros(P, n, *A[k].shape[1:], device=dev) for k in A}
        fixed = {0: A} if B_ is None else {0: A, n - 1: B_}                        # B_ None: open-ended (no end frame)
        if known:
            fixed.update(known)
        for i, s_ in fixed.items():
            for k in st:
                st[k][:, i] = s_[k]
        # the orders of task_ranks: "forward" (mode 2: left to right, prescribed frames in place, seen through the
        # observations), "anchor_first" (the prescribed tier: anchor_frames), "kfK" (K 2..8, as trained: the open mode's
        # order with the end frame B known - keyframes every K frames left to right, then the rest coarse to fine),
        # "obs_first" / "fwdK" (in-between with B, open-ended without)
        forward = order == "forward"
        if forward:
            order = "task"
        anchor = order == "anchor_first"
        if anchor:
            order = "task"
        kfo = order.startswith("kf")
        if kfo:
            order = "task" + order[2:]
        if (order == "obs_first" or order.startswith("fwd")):
            order = "task" + (order[3:] if order.startswith("fwd") else "")
        if order.startswith("task"):
            # the task order (task_ranks), the same function the model is trained with
            mode = torch.full((P,), 2 if forward else (0 if (B_ is not None and not kfo) else 1), dtype=torch.long, device=dev)
            Kk = torch.full((P,), int(order[4:]) if order[4:] else 4, dtype=torch.long, device=dev)
            seen = ((self.anchor_frames(obs) if anchor else self.obs_frames(obs)) if obs is not None
                    else torch.zeros(P, n, dtype=torch.bool, device=dev))
            first = torch.zeros(P, n, dtype=torch.bool, device=dev)
            first[:, torch.tensor(sorted(fixed), device=dev)] = True
            if obs is not None:
                first = first | self.whole_frames(obs)                            # full-body keyframes are known frames
            rank = task_ranks(mode, seen, torch.ones(P, n, dtype=torch.bool, device=dev), Kk, first=first)
            order_rows = rank.argsort(1)
            base_rank = None
        elif order.startswith("fwd"):
            # "fwdK": the endpoints, then keyframes every K frames left to right (each with the frames before it and the
            # end B known), then the frames in between, coarse to fine
            k = int(order[3:])
            dy = dyadic_ranks(n, dev)
            kf = torch.zeros(n, dtype=torch.bool, device=dev)
            kf[k:n - 1:k] = True
            if B_ is None:
                kf[n - 1] = True                                                  # open-ended: the last frame is a keyframe too
            base_rank = torch.where(kf, torch.arange(n, device=dev), n + dy)
            base_rank[0] = -2
            if B_ is not None:
                base_rank[n - 1] = -1
        else:
            base_rank = dyadic_ranks(n, dev) if order in ("dyadic", "obs_first") else torch.arange(n, device=dev)
        if base_rank is not None:
            pri = torch.full((P, n), 2, dtype=torch.long, device=dev)
            if order == "obs_first" and obs is not None:
                # every frame with any prescribed channel first (joint rotations and the pelvis parts included)
                seen = self.obs_frames(obs)
                pri = torch.where(seen, torch.ones_like(pri), pri)
                pri = torch.where(self.whole_frames(obs), torch.zeros_like(pri), pri)   # full-body keyframes: known frames
            pri[:, torch.tensor(sorted(fixed), device=dev)] = 0
            order_rows = (pri * (3 * n + 3) + base_rank[None]).argsort(1)
            rank = order_rows.argsort(1)
        # the fixed frames (A, B, a rolling window's known frames) strictly first, since the schedule below skips the first
        # len(fixed) ranks: full-body keyframes share their tier, which the open mode orders by time
        fixed_mask = torch.zeros(P, n, dtype=torch.bool, device=dev)
        fixed_mask[:, torch.tensor(sorted(fixed), device=dev)] = True
        order_rows = (rank + (~fixed_mask).long() * (4 * n + 4)).argsort(1)
        rank = order_rows.argsort(1)
        valid = torch.ones(P, n, dtype=torch.bool, device=dev)
        pr = torch.arange(P, device=dev)
        dec = self.net.frame_dec
        stats = {"unreachable": 0, "reach": 0, "draw_batches": 0, "retry_batches": 0, "candidate_draws": 0}
        col = None
        if collide is not None:                                                  # per-frame collision rejection
            from fulldexart.priors.models.scene import body_spheres, boxes_sdf
            # t0: the segment frame of the window's frame 0 (scene parts posed per segment frame)
            col = {"scene": collide.get("scene"), "margin": float(collide.get("margin", 0.01)), "w": float(collide.get("w", 0.1)),
                   "exclude": tuple(collide.get("exclude", ("hands",))), "t0": int(collide.get("t0", 0))}
            has_bx = obs is not None and obs.get("boxes") is not None and bool((obs["boxes"][..., 7] > 0.5).any())
            if col["scene"] is None and not has_bx:
                col = None
            else:
                stats["collide_left"] = 0
        self._reach_frac = reach_frac                                        # also read by _gate
        t_ref = float(temp_refine if temp_refine is not None else (temp_fine if temp_fine is not None else temperature))

        FEET = [7, 8, 10, 11]
        Jst = torch.zeros(P, n, 22, 3, device=dev)                             # world joints of the known frames (anti-skating)
        touched = torch.zeros(P, n, self.ne, dtype=torch.bool, device=dev)    # blocks not drawn from the model's conditional

        def frame_joints(h_, t_, r_, p_, hd_):
            return self.fk(orient(hd_, t_), r_) + torch.cat([p_, h_], -1)[:, None]

        if skate_lambda > 0 or contact_lambda > 0:
            for i in fixed:
                Jst[:, i] = frame_joints(st["h"][:, i], st["tilt"][:, i], st["rot"][:, i], st["pos"][:, i], st["head"][:, i])

        self.last_pre_sweep = None

        def schedule():
            for kk in range(len(fixed), n):
                yield order_rows[:, kk], rank, None, False
            for si in range(refine):
                last = refine_last is not None and si == refine - 1
                if last:
                    self.last_pre_sweep = {k: v.clone() for k, v in st.items()}
                for kk in range(len(fixed), n):
                    q = order_rows[:, kk]
                    rq = rank.gather(1, q[:, None])
                    rk = torch.where(rank > rq, rank - 1, rank)
                    rk[pr, q] = n - 1
                    yield q, rk, (float(refine_last["temperature"]) if last else t_ref), last

        isir_shift = None
        H0F = torch.tensor(_H0_FEET, device=dev)
        snap_floor = None
        if snap_cm > 0:                                                          # the given frames' lowest feet: the floor
            with torch.no_grad():
                Jf_ = torch.stack([frame_joints(st["h"][:, i], st["tilt"][:, i], st["rot"][:, i], st["pos"][:, i], st["head"][:, i])
                                   for i in sorted(fixed)], 1)
                snap_floor = (Jf_[:, :, [7, 8, 10, 11], 2] - H0F).amin(-1).amin(-1)
        plant_floor = None
        if plant_lambda > 0:                                                     # the known frames' lowest feet: the floor
            with torch.no_grad():
                Jf_ = torch.stack([frame_joints(st["h"][:, i], st["tilt"][:, i], st["rot"][:, i], st["pos"][:, i], st["head"][:, i])
                                   for i in sorted(fixed)], 1)
                plant_floor = (Jf_[:, :, [7, 8, 10, 11], 2] - H0F).amin(-1).amin(-1)
        # The observations and state buffers live for one window. Updates to
        # st are in place, so the graph reads the latest frames on each replay.
        has_budget = obs is not None and bool((obs["budget_travel_on"] | obs["budget_turn_on"]).any())
        conditioning = dict(obs, _has_budget=has_budget) if obs is not None else None
        uncond = None
        if text_cfg != 1.0 and obs is not None and bool(obs["text_on"].any()):
            uncond = dict(conditioning, text_on=torch.zeros_like(obs["text_on"]))

        def encode_frame(rk, q):
            tok, _ = self.tokens(st["h"], st["tilt"], st["rot"])
            neighbours = self.neighbours(rk, valid)
            args = (tok, st["pos"], st["head"], stride, ctx, rk, valid)
            # Encode the conditional last: it provides the interpolation bases.
            if uncond is not None:
                hu = self.inputs_ee(*args, uncond, neighbours=neighbours)[0][pr, q]
            h, D, Pv, S, left = self.inputs_ee(*args, conditioning, neighbours=neighbours)
            base_tok, base_mv = self._base
            l = left[pr, q]
            fr = dict(base_tok=base_tok[pr, q], base_mv=base_mv[pr, q], pos_l=st["pos"][pr, l], head_l=st["head"][pr, l],
                      sc=S[pr, q], eb={k: v[pr, q] for k, v in self._ee_base.items()})
            for L, (Ab, ws) in self._ee_world.items():
                fr["wlA_" + L], fr["wlW_" + L] = Ab[pr, q], ws[pr, q]
            return h[pr, q], hu if uncond is not None else None, Pv[pr, q], D[pr, q], fr, l, neighbours[1]

        encode = encode_frame
        if dev.type == "cuda" and not self.training and (n - len(fixed)) * (refine + 1) >= 16:
            from torch.utils._pytree import tree_flatten, tree_unflatten
            spec = None

            def flat_frame(rk, q):
                nonlocal spec
                result = encode_frame(rk, q)
                # Only tensor leaves go through Graphed.
                if uncond is None:
                    result = (result[0], *result[2:])
                values, spec = tree_flatten(result)
                return tuple(values)

            replay = Graphed(flat_frame, "motion_window")

            def encode(rk, q):
                values = replay(rk, q)
                result = tree_unflatten(list(values), spec)
                return (result[0], None, *result[1:]) if uncond is None else result

        step_ = len(fixed) - 1
        for q, rk, Tr, in_last in schedule():
            step_ += 1                                                            # order position of q in the first pass
            gate_now = refine_last.get("gate", False) if in_last else gate
            n_try_now = refine_last.get("n_try", 1) if in_last else n_try
            isir_on = isir_lambda > 0 and Tr is not None
            if isir_on and isir_shift is None:                                      # the sequence's floor: its lowest feet
                with torch.no_grad():
                    Ja_ = frame_joints(st["h"].reshape(P * n, 1), st["tilt"].reshape(P * n, 2), st["rot"].reshape(P * n, 21, 3),
                                       st["pos"].reshape(P * n, 2), st["head"].reshape(P * n)).view(P, n, 22, 3)
                    rel_ = (Ja_[:, :, [7, 8, 10, 11], 2] - H0F).amin(-1)
                    isir_shift = torch.quantile(rel_, 0.05, dim=1)
            hq_, hqu_, prevq, current, fr, l, right = encode(rk, q.contiguous())
            T = torch.full((P,), float(temperature if Tr is None else Tr), device=dev)
            if temp_fine is not None and Tr is None:
                gap = torch.maximum(q - l, torch.where(right[pr, q] >= 0, right[pr, q] - q, torch.full_like(q, n)))
                T = torch.where(gap <= fine_gap, torch.full_like(T, float(temp_fine)), T)
            oq = {k: (v if k in WINDOW_KEYS else v[pr, q]) for k, v in obs.items() if k != "_ee"} if obs is not None else None
            if has_budget:
                known = rk < rk.gather(1, q[:, None])
                path, turn = self.known_path(st["pos"], st["head"], known)
                r_ = right[pr, q]
                fr["bud"] = {"path": path, "turn": turn, "pl": st["pos"][pr, l], "hl": st["head"][pr, l],
                             "pr": st["pos"][pr, r_.clamp_min(0)], "hr": st["head"][pr, r_.clamp_min(0)], "has_r": r_ >= 0}
            # one sync for all the masks when they share a device (the same answer as any() over them)
            _on = [v for k, v in oq.items() if k.endswith("_on") and k != "text_on"] if oq is not None else []
            if _on and all(torch.is_tensor(v) and v.device == _on[0].device for v in _on):
                anyobs = bool(torch.stack([v.any() for v in _on]).any())
            else:
                anyobs = oq is not None and any(bool(v.any()) for v in _on)
            anyobs = anyobs or False
            plant_rows = None
            if plant_lambda > 0 and Tr is None:                                   # first pass: is q a coarse frame?
                rp_ = right[pr, q]
                gmin = torch.minimum(q - l, torch.where(rp_ >= 0, rp_ - q, torch.full_like(q, 10 ** 6)))
                plant_rows = gmin >= plant_gap
                if not bool(plant_rows.any()):
                    plant_rows = None
            K = max(n_try_now if (anyobs or col is not None) else 1, skate_K if (skate_lambda > 0 or contact_lambda > 0) else 1,
                    isir_K if isir_on else 1, plant_K if plant_rows is not None else 1)
            Dcur = current if isir_on else None
            def rep(x):
                return x.repeat_interleave(K, 0)

            # A retry can only drop rows that became feasible. If its size
            # is unchanged, both the rows and their order are identical.
            repeated = None

            def draw(rows):
                """Draw fresh candidates while retaining this frame's fixed conditioning inputs."""
                nonlocal repeated
                R = len(rows)
                # Count actual sampling work from host sizes, including shrinking retries.
                stats["draw_batches"] += 1
                stats["candidate_draws"] += R * K
                if repeated is None or repeated[0] != R:
                    def expand(x):
                        if torch.is_tensor(x):
                            return rep(x if rows is pr else x[rows])
                        return {k: expand(v) for k, v in x.items()}

                    frK = expand(fr)
                    oK = expand(oq) if oq is not None else None
                    hK, pK, TK = rep(hq_[rows]), rep(prevq[rows]), rep(T[rows])
                    hKu = rep(hqu_[rows]) if hqu_ is not None else None
                    hm = _host_masks(oK) if oK is not None else None
                    plan = {"known": {}, "coordinates": {}, "gates": {}}
                    repeated = R, frK, oK, hK, pK, TK, hKu, hm, plan
                _, frK, oK, hK, pK, TK, hKu, hm, plan = repeated
                # The sampled root replaces four leg bases during a draw.
                if K > 1 and (n_try_max or 0) >= 2 * K:
                    frK = dict(frK, eb=frK["eb"].copy())
                d = hq_.new_zeros(R * K, self.ne, MAX_DIM)
                st_k = {"unreachable": 0, "reach": 0, "lw": hq_.new_zeros(R * K),
                        "touched": torch.zeros(R * K, self.ne, dtype=torch.bool, device=dev), "pen": hq_.new_zeros(R * K)}
                # the block decoder's hidden states, updated block by block (motion.DecHiddenKV / DecHiddenInc)
                inc, inc_u = (DecHiddenKV if hK.is_cuda and not torch.is_grad_enabled() else DecHiddenInc)(dec, hK, d, pK, dec.order), None
                runs = {}
                if (isinstance(inc, DecHiddenKV) and hKu is None and hK.dtype == torch.float32
                        and not torch.is_autocast_enabled() and leg_temp == trunk_temp == 1.0):
                    if "runs" not in plan:
                        plan["runs"] = self._free_blocks(inc.ordl, hm, gate_now)
                    runs = plan["runs"]
                if runs:
                    d = inc.S.values.zero_()
                # A fresh draw has fresh root and torso transforms. Arm and leg
                # increments never move their own or one another's bases.
                bases = {} if hK.is_cuda and not torch.is_grad_enabled() else None
                skip_to = 0
                for t in range(self.ne):
                    if bases and not self.names[inc.ordl[t]].endswith(LIMB_KEYS):
                        bases.clear()
                    if t < skip_to:
                        continue
                    if t in runs:
                        skip_to = runs[t]
                        inc.draw_free(t, skip_to, TK[:, None, None])
                        continue
                    j = inc.ordl[t]                                             # host copy of dec.order
                    if self.names[j] == "reach_leg_l":        # root drawn: world-anchored leg bases
                        self._update_leg_base(d, frK)
                    Tj = TK * leg_temp if (leg_temp != 1.0 and "_leg_" in self.names[j] and not self.names[j].startswith("contact")) else TK
                    if trunk_temp != 1.0 and (self.names[j] == "spine" or self.names[j].endswith("_torso")):
                        Tj = TK * trunk_temp
                    # End rotations depend on the sampled chain and leg reaches
                    # on the new root. Only the other constraints survive retries.
                    if oK is None:
                        kx = None
                    elif j in plan["known"]:
                        kx = plan["known"][j]
                    else:
                        kx = self._known(j, d, frK, oK, hm, plan["coordinates"])
                        if not self.names[j].startswith(("endrot_", "reach_leg_")):
                            plan["known"][j] = kx
                    direct = (kx is None and hKu is None and isinstance(inc, DecHiddenKV)
                              and hK.dtype == torch.float32 and not torch.is_autocast_enabled())
                    if direct:
                        hh, val = inc.draw(t, Tj[:, None, None])
                    else:
                        hh = inc.at(t)
                        if kx is None and hKu is not None:                         # text guidance
                            if inc_u is None:
                                inc_u = DecHiddenInc(dec, hKu, d, pK, dec.order)
                            hhu = inc_u()[:, t]
                            val = dec.heads[j].sample_cfg(hh, hhu, text_cfg, Tj[:, None, None])
                        elif kx is None:
                            val = dec.heads[j].sample(hh, Tj[:, None, None])
                        else:
                            val, marginal = dec.heads[j].sample_given(
                                hh, kx[0], kx[1], Tj[:, None, None], return_log_marginal=True,
                                all_known=len(kx) == 3 and kx[2].all())
                            st_k["lw"] += marginal
                            st_k["touched"][:, j] |= kx[1].any(-1)
                    v0 = val
                    if oK is not None and gate_now:
                        val = self._gate(j, hh, val, d, frK, oK, Tj, st_k, kx, hm=hm, plan=plan["gates"])
                    if oK is not None:
                        val = self._prefill(j, val, d, frK, oK, hh, Tj, st_k, hm=hm, bases=bases)
                    st_k["touched"][:, j] |= (val != v0).any(-1)
                    d[:, j, :self.dims_e[j]] = val
                    if not runs:
                        inc.update(t, d)
                    if inc_u is not None:
                        inc_u.update(t, d)
                if runs:
                    # Preserve the ordinary (val != v0) check for NaNs. Keep
                    # results independent of subsequent draws using this state.
                    st_k["touched"] |= d.isnan().any(-1)
                    d = d.clone()
                if isir_on:                                                       # i-SIR: the current value is candidate 0
                    d.view(R, K, self.ne, MAX_DIM)[:, 0] = Dcur[rows]
                if K == 1:
                    return d, st_k, None, None
                J, Gm = self._geometry(d, frK)
                exc = self._candidate_excess(J, Gm, d, frK, oK, rom, reach_frac)
                if col is not None:                                               # body spheres inside the scene / boxes
                    c_, r_ = body_spheres(J, exclude=col["exclude"])              # (R*K,S,3), (S,)
                    sd_ = torch.full(c_.shape[:-1], 1e3, device=dev)
                    if oK is not None and oK.get("boxes") is not None:
                        sd_ = torch.minimum(sd_, boxes_sdf(c_, oK["boxes"][:, None]).amin(-1))
                    if col["scene"] is not None:
                        fq_ = (rep(q[rows]) + col["t0"])[:, None].expand(c_.shape[:-1])   # each sphere's segment frame
                        sd_ = torch.minimum(sd_, col["scene"](c_.reshape(-1, 3), fq_.reshape(-1)).view(c_.shape[:-1]))
                    st_k["pen"] = (r_ - sd_ - col["margin"]).clamp_min(0).sum(-1)
                    exc = exc + col["w"] * st_k["pen"]
                return d, st_k, exc.view(R, K), J

            d, st_k, exc, J = draw(pr)
            if K > 1:
                # frames whose candidates all miss a target get fresh rounds of K candidates, up to n_try_max draws in all
                # (rejection sampling of the frame given that its targets are reachable); a further round replaces a
                # frame's candidates when it reaches every target or misses by less
                for _ in range(max(0, (n_try_max or 0) // K - 1)):
                    bad = ~(exc <= 1e-6).any(-1)
                    rows = bad.nonzero()[:, 0]
                    if not len(rows):
                        break
                    stats["retry_batches"] += 1
                    d2, st2, exc2, J2 = draw(rows)
                    better = (exc2 <= 1e-6).any(-1) | (exc2.amin(-1) < exc[rows].amin(-1))
                    # Boolean indexing materializes the same variable-length
                    # selection six times, synchronizing CUDA each time. Every
                    # retry row is unique, so select in place at fixed size.
                    def merge(current, trial):
                        old = current.view(P, -1)
                        old[rows] = torch.where(better[:, None], trial.reshape(len(rows), -1), old[rows])

                    merge(d, d2)
                    for field in ("lw", "touched", "pen"):
                        merge(st_k[field], st2[field])
                    merge(J, J2)
                    merge(exc, exc2)
                repeated = None
                # among the draws where every target is attainable, resample by the density of the prescribed values
                # given the rest of the draw (importance resampling: conditions the free blocks on the later prescribed
                # ones, e.g. the arm's twist on the hand orientation); none attainable: the least excess
                feas = exc <= 1e-6
                anyf = feas.any(-1)
                lw = st_k["lw"].view(P, K)
                if skate_lambda > 0 or contact_lambda > 0:                      # anti-skating tilt against the known neighbours
                    r_ = right[pr, q]
                    Fc = J[:, FEET].view(P, K, len(FEET), 3)
                    phi = torch.zeros(P, K, device=dev); ncon = torch.zeros(P, K, device=dev)
                    for nb, ok_ in ((l, torch.ones_like(r_, dtype=torch.bool)), (r_.clamp_min(0), r_ >= 0)):
                        ok_ = ok_ & ((q - nb).abs() <= skate_gap)                 # consecutive frames only (skate_gap)
                        Fn = Jst[pr, nb][:, FEET][:, None]                       # (P,1,F,3)
                        dt = ((q - nb).abs().clamp_min(1).float() * stride.float() / 30.0)[:, None, None]
                        sp = (Fc[..., :2] - Fn[..., :2]).norm(dim=-1) / dt
                        low = (Fc[..., 2] < skate_h) & (Fn[..., 2] < skate_h)
                        phi = phi + (sp * low).sum(-1) * ok_[:, None].float()
                        v3 = (Fc - Fn).norm(dim=-1) / dt
                        ncon = ncon + ((v3 < 0.15) & low).float().sum(-1) * ok_[:, None].float()
                    lw = lw - skate_lambda * phi + contact_lambda * ncon
                if isir_on:                                                       # i-SIR tilt: the planted feet stay put
                    Jc_ = J.view(P, K, 22, 3)
                    qm, qp = (q - 1).clamp_min(0), (q + 1).clamp(max=n - 1)
                    fj = lambda i_: frame_joints(st["h"][pr, i_], st["tilt"][pr, i_], st["rot"][pr, i_], st["pos"][pr, i_], st["head"][pr, i_])  # noqa: E731
                    Jm, Jp = fj(qm), fj(qp)
                    cost_ = torch.zeros(P, K, device=dev)
                    for i_, (an, to) in enumerate(((7, 10), (8, 11))):
                        lowm = torch.minimum(Jm[:, an, 2] - H0F[i_], Jm[:, to, 2] - H0F[2 + i_]) - isir_shift < 0.02
                        lowp = torch.minimum(Jp[:, an, 2] - H0F[i_], Jp[:, to, 2] - H0F[2 + i_]) - isir_shift < 0.02
                        still = (Jp[:, [an, to], :2] - Jm[:, [an, to], :2]).norm(dim=-1).max(-1).values < 0.10
                        pl_ = lowm & lowp & still & (q > 0) & (q < n - 1)
                        mid = 0.5 * (Jm[:, [an, to]] + Jp[:, [an, to]])
                        cost_ = cost_ + (Jc_[:, :, [an, to]] - mid[:, None]).norm(dim=-1).sum(-1) * 100 * pl_[:, None].float()
                    lw = lw - isir_lambda * cost_
                if plant_rows is not None:                                        # plant tilt: no near misses of planted feet
                    Jc_ = J.view(P, K, 22, 3)
                    fj = lambda i_: frame_joints(st["h"][pr, i_], st["tilt"][pr, i_], st["rot"][pr, i_], st["pos"][pr, i_], st["head"][pr, i_])  # noqa: E731
                    cost_ = torch.zeros(P, K, device=dev)
                    for nb, ok_ in ((l, torch.ones_like(rp_, dtype=torch.bool)), (rp_.clamp_min(0), rp_ >= 0)):
                        Jn = fj(nb)
                        for i_, (an, to) in enumerate(((7, 10), (8, 11))):
                            low_n = torch.minimum(Jn[:, an, 2] - H0F[i_], Jn[:, to, 2] - H0F[2 + i_]) - plant_floor < 0.02
                            low_c = torch.minimum(Jc_[:, :, an, 2] - H0F[i_], Jc_[:, :, to, 2] - H0F[2 + i_]) - plant_floor[:, None] < 0.02
                            dpl = (Jc_[:, :, [an, to], :2] - Jn[:, None, [an, to], :2]).norm(dim=-1).mean(-1) * 100
                            phi = torch.where(dpl < 3.0, dpl, ((8.0 - dpl) * 0.6).clamp_min(0))
                            cost_ = cost_ + phi * (low_n & ok_)[:, None].float() * low_c.float()
                    lw = lw - plant_lambda * cost_ * plant_rows[:, None].float()
                lw = lw.masked_fill(~feas, -float("inf"))
                pick = torch.where(anyf, cat_logits(torch.where(anyf[:, None], lw, torch.zeros_like(lw))),
                                   exc.argmin(-1))
                d = d.view(P, K, self.ne, MAX_DIM)[pr, pick]
                touched[pr, q] = st_k["touched"].view(P, K, self.ne)[pr, pick]
                rexc = exc - col["w"] * st_k["pen"].view(P, K) if col is not None else exc   # the targets' own excess
                stats["unreachable"] += int((rexc[pr, pick] > 1e-6).sum())
                if col is not None:
                    stats["collide_left"] += int((st_k["pen"].view(P, K)[pr, pick] > 0).sum())
            else:
                touched[pr, q] = st_k["touched"]
                stats["unreachable"] += int(st_k["unreachable"])
            stats["reach"] += int(oq["end_on"].sum() + (oq["head_pos_on"].sum())) if oq is not None else 0
            fs_check()                                  # the frame's deferred Categorical checks (fastsample)
            self._update_leg_base(d, fr)
            if snap_cm > 0 and (Tr is not None or not snap_sweeps_only) \
                    and (Tr is None or not snap_first_only):
                d = self._snap_feet(d, fr, st, q, rk, valid, snap_cm, snap_floor, oq, touched)
            hq, tq, rq, pq, headq = self._decode(d, fr)
            st["h"][pr, q], st["tilt"][pr, q], st["rot"][pr, q], st["pos"][pr, q], st["head"][pr, q] = hq, tq, rq, pq, headq
            if prefix is not None and Tr is None:                                 # branching: copy the prefix
                cp = step_ < prefix["upto"]
                if bool(cp.any()):
                    pc, qc = pr[cp], q[cp]
                    for k_ in ("h", "tilt", "rot", "pos", "head"):
                        st[k_][pc, qc] = prefix["st"][k_][pc, qc]
                    touched[pc, qc] = True
                    hq, tq, rq, pq, headq = (st[k_][pr, q] for k_ in ("h", "tilt", "rot", "pos", "head"))
            if skate_lambda > 0 or contact_lambda > 0:
                Jst[pr, q] = frame_joints(hq, tq, rq, pq, headq)
        fs_check()
        self.last_stats = stats
        self.last_rank = rank                                                   # the generation order (exact likelihood: sequence_nll)
        self.last_touched = touched     # (P,n,ne) blocks prefilled / conditioned on prescribed values / gated, last draw of each frame
        return st


def load_ee_prior(path=None, device="cuda"):
    """Load the motion prior decoder from `path` (default: motion_prior/decoder.pt in the weights folder of
    configs/paths.yaml)."""
    from fulldexart.priors.models.paths import weights_file
    path = path or weights_file("motion_prior/decoder.pt")
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    p = EEBridgePrior(ck["meta"], width=a["width"], depth=a["depth"], dec_depth=a["dec_depth"],
                      heads=a["heads"], K=a["K"], dropout=0.0, N=a["N"])
    p.load_state_dict(ck["state_dict"])
    p.args, p.meta = a, ck["meta"]
    return p.to(device).eval()
