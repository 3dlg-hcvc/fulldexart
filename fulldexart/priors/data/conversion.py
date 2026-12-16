"""Conversion of one take into its unified SMPL-X clip (30 Hz, Z up, metres, floor at z = 0).

SMPL-X datasets (AMASS, CIRCLE, GRAB, OMOMO, ParaHome): sources.common.canonical_smplx resamples the fit to 30 Hz and
turns the world Z up.
SEED: the BVH poses the actor's SOMA body (MHR identity). Its mesh is carried to SMPL-X topology by the surface map
(soma_body.py), and SOMA-X's analytic pose inversion recovers the SMPL-X rig rotations with the actor's SMPL-X shape
(identity.py). The wrist and finger rotations are then refined on the hand vertices and low-passed at 8 Hz.
Every body is finally placed on the floor by its own mesh: floor = the 15th percentile over the take of the per-frame
lowest vertex (SEED: the SOMA body before the SMPL-X fit, then the SMPL-X result).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from fulldexart import paths
from fulldexart.priors.models.smplx_body import FOOT_LMS, LANDMARK_NAMES, get_smplx

from .geometry import (TARGET_FPS, Y_TO_Z, floor_height, mat_to_aa, resample_linear, resample_mask,
                       resample_rotvec, smooth_rotvec)
from .identity import seed_smplx_betas
from .regions import REGIONS, smplx_regions, smplx_rest_vertices
from .soma_body import SomaBody, landmarks as soma_landmarks, soma_assets, to_smplx_topology
from .sources import SMPLX_SOURCES, get
from .sources.common import canonical_smplx

FLOOR_PCT = 15.0
HAND_JOINTS = [20, 21, *range(25, 55)]          # SMPL-X wrists and fingers
HAND_LOWPASS_HZ = 8.0
INVERSION = dict(body_iters=2, finger_iters=1, full_iters=1, lie_iters=3, lie_lambda=1e-1)


def as_stored(d: dict) -> dict:
    """The clip as format.save_clip writes it and format.load_clip reads it back (no None values, float64 arrays as
    float32, scalars as Python values); each stage of the conversion works on clips in this form."""
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            v = v.astype(np.float32)
        a = np.asanyarray(v)
        if a.shape == () and a.dtype.kind in "US":
            out[k] = str(a)
        elif a.shape == () and a.dtype.kind in "fi":
            out[k] = a.item()
        else:
            out[k] = a if (a.flags.c_contiguous or a.flags.f_contiguous) else np.ascontiguousarray(a)
    return out


# ------------------------------------------------------------------ floor

def clip_mesh(d: dict, frames, device: str) -> np.ndarray:
    """(F, N, 3) vertices of the clip's own body (SMPL-X or SOMA) at the given frames, in the world frame."""
    sel = np.asarray(frames)
    if d["embodiment"] == "smplx":
        b = get_smplx(d.get("gender", "neutral"), device)
        V, _ = b.forward(d["global_orient"][sel], d["body_pose"][sel].reshape(-1, 63), d["transl"][sel],
                         d["betas"], d["left_hand_pose"][sel].reshape(-1, 45),
                         d["right_hand_pose"][sel].reshape(-1, 45), v_template=d.get("v_template"))
        return V.cpu().numpy()
    b = SomaBody(d["identity_model_type"], d.get("gender", "neutral"), device)
    b.prepare(d["identity_coeffs"], d.get("scale_params"))
    V, _ = b.forward(d["poses"][sel], d["transl"][sel])
    return V.cpu().numpy()


def place_on_floor(d: dict, device: str) -> dict:
    """Put the body's soles on z = 0: floor = 15th percentile over the take of the per-frame lowest mesh vertex (every
    second frame for takes over 600 frames); transl and landmarks are shifted, the shift is kept as floor_shift_mm."""
    T = len(d["transl"])
    fr = np.arange(0, T, 2 if T > 600 else 1)
    V = clip_mesh(d, fr, device)
    fz = float(np.percentile(V[..., 2].min(1), FLOOR_PCT))
    d["transl"] = np.asarray(d["transl"], np.float32).copy()
    d["transl"][:, 2] -= fz
    d["landmarks"] = np.asarray(d["landmarks"], np.float32).copy()
    d["landmarks"][..., 2] -= fz
    d["floor_shift_mm"] = np.float32(fz * 1000)
    return d


# ------------------------------------------------------------------ SMPL-X datasets

def smplx_source_clip(row: dict, device: str) -> dict:
    m = get(row["source"]).load(row)
    d = canonical_smplx(m, row["clip_id"], row["source"], device=device)
    if m.get("postprocess"):
        d["route"] = f"{d['route']} + {m['postprocess']}"
    return d


# ------------------------------------------------------------------ SEED: BVH -> SOMA

def seed_soma_clip(row: dict, device: str) -> dict:
    """SEED take -> SOMA clip at 30 Hz, Z up, floor from the foot landmarks."""
    m = get("seed").load(row)
    lr = m["local_rot"]                                  # (T,77,3,3) relative to the T-pose, Y up
    root = m["root"]
    T = lr.shape[0]
    # frames with non-finite values hold the nearest finite frame and are marked invalid
    good = np.isfinite(lr).all(axis=(1, 2, 3)) & np.isfinite(root).all(axis=1)
    if not good.any():
        raise ValueError("no finite frames in the BVH")
    if not good.all():
        gi = np.where(good)[0]
        near = gi[np.clip(np.searchsorted(gi, np.arange(T)), 0, len(gi) - 1)]
        prev = gi[np.clip(np.searchsorted(gi, np.arange(T)) - 1, 0, len(gi) - 1)]
        near = np.where(np.abs(prev - np.arange(T)) < np.abs(near - np.arange(T)), prev, near)
        lr, root = lr[near].copy(), root[near].copy()
    aa = mat_to_aa(lr.reshape(-1, 3, 3)).reshape(T, 77, 3)
    # Y up -> Z up: rotate the Hips (global) rotation and the Hips position
    R0 = np.einsum("ij,tjk->tik", Y_TO_Z, lr[:, 0])
    aa[:, 0] = mat_to_aa(R0)
    root = root @ Y_TO_Z.T
    poses30 = resample_rotvec(aa, m["fps"], TARGET_FPS)
    tr30 = resample_linear(root, m["fps"], TARGET_FPS)
    valid30 = resample_mask(good, m["fps"], TARGET_FPS)
    body = SomaBody("mhr", device=device)
    body.prepare(m["identity_coeffs"], m["scale_params"])
    V, _ = body.forward(poses30, tr30)
    L = soma_landmarks(V)
    del V
    fz = floor_height(L[:, FOOT_LMS, 2])
    tr30[:, 2] -= fz
    L[:, :, 2] -= fz
    return dict(
        clip_id=row["clip_id"], source="seed", embodiment="soma", fps=np.float32(TARGET_FPS),
        gender=row["gender"], transl=tr30, landmarks=L.astype(np.float32), valid=valid30,
        obs_mask=np.ones(len(LANDMARK_NAMES), bool), poses=poses30.astype(np.float32), identity_model_type="mhr",
        identity_coeffs=np.asarray(m["identity_coeffs"], np.float32),
        scale_params=np.asarray(m["scale_params"], np.float32))


# ------------------------------------------------------------------ SEED: SOMA -> SMPL-X

_SMPLX_LAYERS: dict = {}
_INVERSIONS: dict = {}


def _smplx_inversion(gender: str, device: str):
    """SOMA-X's analytic pose inversion on its SMPL-X rig (one per gender and device)."""
    from soma.fitting.pose_inversion import PoseInversion
    from soma.smpl import create_smpl_family_layer
    k = (gender, device)
    if k not in _INVERSIONS:
        _SMPLX_LAYERS[k] = create_smpl_family_layer(
            "smplx", soma_assets(), device=device,
            model_path=os.path.join(paths.get("smplx_models"), f"SMPLX_{gender.upper()}.npz"), num_betas=20)
        _INVERSIONS[k] = PoseInversion(_SMPLX_LAYERS[k], low_lod=False)
    return _INVERSIONS[k]


def refine_hands(aa, tr, betas, gender, Vx, device, iters=60, lr=0.01, chunk=256):
    """Adam refinement of the wrist and finger rotations (body fixed) on the SMPL-X model against the target's palm and
    finger vertices (palm weighted 3x). Each hand is compared after removing its weighted centroid (orientation and
    shape only), so that a wrist-pivot offset between the two bodies cannot be traded for wrist rotation."""
    body = get_smplx(gender, device)
    m = body.model
    T = aa.shape[0]
    lab = smplx_regions()
    vw = np.zeros(len(lab), np.float32)
    vw[lab == REGIONS.index("fingers")] = 1.0
    vw[lab == REGIONS.index("palm")] = 3.0
    sel = np.nonzero(vw > 0)[0]
    vw_t = torch.as_tensor(vw[sel] / vw[vw > 0].mean(), device=device)
    left_t = torch.as_tensor(smplx_rest_vertices()[sel, 0] > 0, device=device)
    sides = [left_t, ~left_t]

    def centred(X):
        X = X.clone()
        for m_ in sides:
            X[:, m_] = X[:, m_] - (X[:, m_] * vw_t[m_, None]).sum(1, keepdim=True) / vw_t[m_].sum()
        return X
    sel_t = torch.as_tensor(sel, device=device)
    fixed = torch.as_tensor(aa, dtype=torch.float32, device=device).clone()
    idx = torch.as_tensor(HAND_JOINTS, device=device)
    delta = torch.zeros(T, len(idx), 3, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    B = torch.as_tensor(np.asarray(betas, np.float32)[:m.num_betas], device=device)
    trt = torch.as_tensor(tr, dtype=torch.float32, device=device)
    tgt = Vx[:, sel_t]
    z3 = torch.zeros(1, 3, device=device)
    for _ in range(iters):
        opt.zero_grad()
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            n = e - s
            P = fixed[s:e].clone()
            P[:, idx] = P[:, idx] + delta[s:e]
            out = m(global_orient=P[:, 0], body_pose=P[:, 1:22].reshape(n, 63), transl=trt[s:e],
                    betas=B[None].expand(n, -1), left_hand_pose=P[:, 25:40].reshape(n, 45),
                    right_hand_pose=P[:, 40:55].reshape(n, 45), jaw_pose=z3.expand(n, 3), leye_pose=z3.expand(n, 3),
                    reye_pose=z3.expand(n, 3), expression=torch.zeros(n, 10, device=device))
            dc = ((centred(out.vertices[:, sel_t]) - centred(tgt[s:e])) ** 2).sum(-1)
            loss = (dc * vw_t).mean() / 0.005 ** 2 * (n / T)
            loss.backward()
        opt.step()
    out = aa.copy()
    out[:, HAND_JOINTS] += delta.detach().cpu().numpy()
    return out


def fit_smplx_to_vertices(Vx, betas, gender, device):
    """SMPL-X-topology vertex trajectory (T,10475,3) -> (axis-angles (T,55,3), transl (T,3), per-frame mean vertex error
    (T,) in m, landmarks (T,L,3)) with fixed betas; the error is measured with the SMPL-X model."""
    inv = _smplx_inversion(gender, device)
    with torch.no_grad():
        inv.prepare_identity(torch.as_tensor(np.asarray(betas, np.float32)[None], device=device))
        rots, roots = [], []
        for s in range(0, Vx.shape[0], 512):
            r = inv.fit(Vx[s:s + 512].contiguous(), batch_size=128, **INVERSION)
            rots.append(r["rotations"].detach())
            roots.append(r["root_translation"].detach())
    aa = mat_to_aa(torch.cat(rots).cpu().numpy())
    root = torch.cat(roots).cpu().numpy()
    T = len(aa)
    body = get_smplx(gender, device)
    tr = (root - body.rest_pelvis(betas)).astype(np.float32)
    with torch.enable_grad():
        aa = refine_hands(aa, tr, betas, gender, Vx, device)
    if T > 12:
        aa[:, HAND_JOINTS] = smooth_rotvec(aa[:, HAND_JOINTS], TARGET_FPS, HAND_LOWPASS_HZ)
    V, _ = body.forward(aa[:, 0], aa[:, 1:22].reshape(T, 63), tr, betas, aa[:, 25:40].reshape(T, 45),
                        aa[:, 40:55].reshape(T, 45))
    fe = (V - Vx).norm(dim=-1).mean(1).cpu().numpy()
    L = body.landmarks(V).cpu().numpy()
    return aa, tr, fe, L


def seed_smplx_clip(d: dict, row: dict, device: str) -> dict:
    """SOMA clip of a SEED take -> SMPL-X clip (rig rotations as local axis-angles, transl = root - rest pelvis)."""
    g = d["gender"] if d["gender"] in ("male", "female") else "neutral"
    betas, id_err = seed_smplx_betas(row["subject"])
    sb = SomaBody(d["identity_model_type"], g, device)
    sb.prepare(d["identity_coeffs"], d.get("scale_params"))
    Vs, _ = sb.forward(d["poses"], d["transl"])
    Vx = to_smplx_topology(Vs)
    aa, tr, fe, L = fit_smplx_to_vertices(Vx, betas, g, device)
    T = len(aa)
    del Vx, Vs
    return dict(
        clip_id=row["clip_id"], source=row["source"], embodiment="smplx", fps=np.float32(d["fps"]), gender=d["gender"],
        transl=tr, landmarks=L.astype(np.float32), valid=d["valid"], fit_err=fe.astype(np.float32),
        route=f"soma({d['identity_model_type']})->smplx(bridge+pose-inversion+hand orientation refit+8Hz hand lowpass)",
        obs_mask=d["obs_mask"],
        global_orient=aa[:, 0].astype(np.float32), body_pose=aa[:, 1:22].astype(np.float32),
        left_hand_pose=aa[:, 25:40].astype(np.float32), right_hand_pose=aa[:, 40:55].astype(np.float32),
        hand_valid=np.full(T, True), hand_quality="tracked", betas=np.asarray(betas, np.float32),
        identity_err_m=np.float32(id_err))


# ------------------------------------------------------------------ one take

def convert(row: dict, device: str = "cuda") -> dict:
    """Manifest row -> unified SMPL-X clip, ready for format.save_clip."""
    if row["source"] in SMPLX_SOURCES:
        d = smplx_source_clip(row, device)
    else:
        soma = as_stored(place_on_floor(as_stored(seed_soma_clip(row, device)), device))
        d = seed_smplx_clip(soma, row, device)
    return place_on_floor(as_stored(d), device)
