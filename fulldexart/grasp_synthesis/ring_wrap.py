"""Wrap grasps as a ring of oppositions: the geometry of a grasp that holds a bar by the cross-section of a cylinder around it.

  bar         positions along the grasped part where its cross-section is the bar's typical one (surface samples; the
              ends, brackets and flanges left out), preferring the middle (`bar_region`, `local_axis`);
  closing     the template's own closing direction: the annotated grasp re-gripped by the configuration-space solver on
              the cylinder of two sizes (`regrip_hand`); per joint the rotation between the two postures, and beyond them
              each joint turning about MANO's main axis for that joint, capped at its anatomical range (`closing_mano`);
  ring        the open template placed so its own grip cylinder (`grip_cylinder`: least squares on the fingers and the
              palm) is coaxial with the bar, at every roll about the bar (ROLLS) and both senses, at positions along the
              bar (POS_FRACS);
  surfaces    the exact signed distance to the grasped part (`PartDistance`) and the object's whole field (`Surfaces`).
"""
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from fulldexart.grasp_synthesis import placement_comfort as SF  # noqa: F401  (the wrist comfort scorer of the ring placements)
from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR  # noqa: F401  (the hand's regions)
from fulldexart.grasp_synthesis.placement import gated_prior  # noqa: F401  (the grasp prior of the ring placements)
from fulldexart.scene import joint_grasp_optimizer as J

FINGER_SLICES = {'index': slice(0, 9), 'middle': slice(9, 18), 'little': slice(18, 27), 'ring': slice(27, 36), 'thumb': slice(36, 45)}
REGIONS = {'thumb': (0, 1, 2), 'index': (3, 4, 5), 'middle': (6, 7, 8), 'ring': (9, 10, 11), 'little': (12, 13, 14), 'palm': (15, 16)}
ROLLS = np.arange(0., 360., 15.)
PEN_TOL_MM, PART_TOL_MM = 0.75, 1.0               # penetration allowed: the object's field (its grid) / the part (exact)
ON_BAR_MM = 0.5                                   # a digit is on the bar when one of its segments is this close to the part
W_CENTRE = 0.5                                    # energy of being at the bar's end (|s| = half span), against the wrist prior


def hand_verts(hand, device):
    with torch.no_grad():
        return K.mano_forward(hand, device)[0].cpu().numpy().astype(float)


def hand_joints(hand, device):
    with torch.no_grad():
        return K.mano_forward(hand, device)[1].cpu().numpy().astype(float).reshape(-1, 3)


def bar_region(part, n=40000):
    """The straight bar of the grasped part: (main axis, positions along it [m], their cross-section centres, the bar's
    typical cross-section extents). A position is on the bar when its cross-section (surface samples within 4 mm along the
    axis) has the median extents within 25 % -- the ends, the standoffs to the door and flanges differ."""
    P = part.sample(n)
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    a = vt[0] / np.linalg.norm(vt[0])
    s = (P - c) @ a
    e1 = np.cross(a, [0., 0., 1.]) if abs(a[2]) < 0.9 else np.cross(a, [1., 0., 0.])
    e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    grid = np.arange(s.min() + 0.004, s.max() - 0.004, 0.004)
    rows = []
    for g in grid:
        m = np.abs(s - g) < 0.004
        if m.sum() < 30:
            continue
        uv = np.stack([(P[m] - c) @ e1, (P[m] - c) @ e2], 1)
        ext = np.ptp(uv, 0)
        rows.append((g, ext[0], ext[1], 0.5 * (uv.min(0) + uv.max(0))))
    if not rows:
        raise RuntimeError('no cross-sections on the part')
    E1 = np.array([r[1] for r in rows]); E2 = np.array([r[2] for r in rows])
    m1, m2 = np.median(E1), np.median(E2)
    ok = (np.abs(E1 - m1) <= 0.25 * m1 + 1e-3) & (np.abs(E2 - m2) <= 0.25 * m2 + 1e-3)
    pos = np.array([r[0] for r in rows])[ok]
    centres = np.array([c + a * r[0] + r[3][0] * e1 + r[3][1] * e2 for r in rows])[ok]
    if len(pos) < 2:
        raise RuntimeError('no straight bar on the part')
    # the longest run of consecutive bar positions (a handle's grip, not a flange that happens to match)
    runs, start = [], 0
    for i in range(1, len(pos) + 1):
        if i == len(pos) or pos[i] - pos[i - 1] > 0.0081:
            runs.append((start, i)); start = i
    i0, i1 = max(runs, key=lambda r: pos[r[1] - 1] - pos[r[0]])
    return a, pos[i0:i1], centres[i0:i1], dict(extent_mm=(round(float(m1) * 1e3, 1), round(float(m2) * 1e3, 1)),
                                                span_mm=round(float(pos[i1 - 1] - pos[i0]) * 1e3, 1), positions=int(i1 - i0))


def local_axis(part_samples, centre, a0, extent=0.03, max_dev_deg=25.):
    """The bar's direction at `centre`: PCA of the surface within a slab along the global bar axis a0 (half-width
    max(30 mm, 1.5 x the cross-section's extent) along it, within 1.5 x the extent of the bar's centre line), kept only
    when it stays within max_dev_deg of a0. A ball of 25 mm round the centre (the first version) is dominated by the
    cross-section on a thick bar (a 22 x 34 mm oven handle reads as vertical, its 'radius' 368 mm)."""
    half = max(0.03, 1.5 * float(extent))
    d = part_samples - centre
    s = d @ a0
    radial = np.linalg.norm(d - np.outer(s, a0), axis=1)
    near = part_samples[(np.abs(s) < half) & (radial < 1.5 * float(extent))]
    if len(near) < 30:
        return a0
    _, sv, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
    a = vt[0] / np.linalg.norm(vt[0])
    if a @ a0 < 0:
        a = -a
    if a @ a0 < np.cos(np.radians(max_dev_deg)) or sv[1] > 0.8 * sv[0]:     # not elongated along the bar: keep a0
        return a0
    return a


def regrip_hand(episode_dir, grasp, side, device, contact, axis, radius, cache):
    """The fitting source re-gripped (the template's configuration space) on its primitive sized to `radius`. The finger
    posture depends only on the size (the cross-section's position just moves the primitive rigidly), so it is cached by
    radius (0.25 mm bins)."""
    key = int(round(radius * 4000))
    if key not in cache:
        with tempfile.TemporaryDirectory() as scratch:     # the placement source's working folder (guide assets)
            cache[key] = J.fitting_source(Path(episode_dir), grasp, Path(scratch), device, hand_side=side,
                                          regrip=dict(contact=np.asarray(contact, float), axis=np.asarray(axis, float),
                                                      thickness=2. * radius))
    return cache[key]


class PartDistance:
    """Exact signed distance (mm) to the grasped part: Open3D's distance to its triangles (scene built once), the sign
    from the generalized winding number where the point is within 3 mm (outside otherwise). deformable_inputs.pair_grid is
    NOT usable for contact tests: it spans the part's box + 2 mm and reads ~2 mm anywhere beyond it."""
    def __init__(self, part, device):
        import open3d as o3d
        self.part, self.device = part, device
        self.c = np.asarray(part.vertices, float).mean(0)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor((np.asarray(part.vertices) - self.c).astype(np.float32)),
                                 o3d.core.Tensor(np.asarray(part.faces).astype(np.uint32)))

    def __call__(self, P):
        import open3d as o3d
        from fulldexart.grasp_synthesis import placement as SC
        P = np.asarray(P, float)
        d = self.scene.compute_distance(o3d.core.Tensor((P - self.c).astype(np.float32))).numpy().astype(float)
        near = d < 3e-3
        if near.any():
            w = np.asarray(SC.part_winding(P[near], self.part.vertices, self.part.faces, self.device), float).reshape(-1)
            d[near] = np.where(w > 0.5, -d[near], d[near])
        return d * 1e3


def synergy(hp_open, hp_close, t, bounds):
    """The template's own closing direction, per joint: the rotation t of the way from its posture on the larger
    cylinder (t = 0) to the one on the smaller (t = 1), extrapolated outside [0, 1], clamped to the anatomical joint
    bounds (hand_joint_bounds: flexion / spread / axial box per joint)."""
    out = np.empty(45)
    for j in range(0, 45, 3):
        ra, rb = Rot.from_rotvec(hp_open[j:j + 3]), Rot.from_rotvec(hp_close[j:j + 3])
        out[j:j + 3] = (ra * Rot.from_rotvec(t * (ra.inv() * rb).as_rotvec())).as_rotvec()
    if bounds is not None:
        with torch.no_grad():
            out = bounds.project(torch.tensor(out, dtype=torch.float32)).numpy().astype(float)
    return out


FLEX_PER_T = np.radians(60.)      # past the template's own range (t > 1): flexion added per unit t at every joint


def closing_mano(hp_open, hp_close, t, bounds):
    """The closing path: every joint opens and closes in MANO's own frames. For t in [0, 1] the template's own postures
    between its two re-grips, unclamped (between them the template is the annotation); beyond, each joint turns only about
    MANO's main axis for that joint (`bounds`: the hand joint bounds in MANO's frame, the principal axis of the joint's
    block of MANO's pose space, knuckles and thumb base included), flexion past t = 1 and extension below t = 0, each capped
    at the joint's anatomical range on that axis. Nothing is added off the axis, so no joint twists."""
    if 0. <= t <= 1.:
        return synergy(hp_open, hp_close, t, None)
    ref = 1. if t > 1. else 0.
    base = synergy(hp_open, hp_close, ref, None).reshape(15, 3)
    B = bounds.basis[:, 0].numpy().astype(float)
    lo, hi = bounds.lower[:, 0].numpy().astype(float), bounds.upper[:, 0].numpy().astype(float)
    out = base.copy()
    for j in range(15):
        now = float(base[j] @ B[j])
        if t > 1.:
            d = min(float((t - 1.) * FLEX_PER_T), max(0., hi[j] - now))
        else:
            d = -min(float(-t * FLEX_PER_T), max(0., now - lo[j]))
        out[j] = base[j] + d * B[j]
    return out.reshape(-1)


def grip_cylinder(V, rov):
    """The hand's own grip axis: a cylinder least-squares fitted to the four fingers' middle and distal segments and the
    palm (the annotated primitive is fitted to the painted contacts, and the fingers need not wrap it)."""
    from scipy.optimize import least_squares
    P = V[np.isin(rov, (4, 5, 7, 8, 10, 11, 13, 14, 15))]
    k_i, k_l = V[rov == 3].mean(0), V[rov == 12].mean(0)
    a0 = k_l - k_i; a0 /= np.linalg.norm(a0)
    e1 = np.cross(a0, [1., 0., 0.] if abs(a0[0]) < 0.9 else [0., 1., 0.]); e1 /= np.linalg.norm(e1); e2 = np.cross(a0, e1)
    c0 = P.mean(0)

    def unpack(x):
        a = a0 + x[0] * e1 + x[1] * e2; a /= np.linalg.norm(a)
        return c0 + x[2] * e1 + x[3] * e2, a, x[4]

    def res(x):
        c, a, R_ = unpack(x)
        d = P - c
        return np.linalg.norm(d - np.outer(d @ a, a), axis=1) - R_
    x = least_squares(res, np.array([0., 0., 0., 0., 0.02]), loss='soft_l1', f_scale=0.005).x
    return unpack(x)


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s_ = np.linalg.norm(v); c_ = float(a @ b)
    if s_ < 1e-9:
        if c_ > 0:
            return np.eye(3)
        p = np.cross(a, [1., 0., 0.] if abs(a[0]) < 0.9 else [0., 1., 0.]); p /= np.linalg.norm(p)
        return Rot.from_rotvec(np.pi * p).as_matrix()
    return Rot.from_rotvec(v / s_ * np.arctan2(s_, c_)).as_matrix()


def apply_rigid(hand, R, T):
    """V -> V R^T + T on the hand's parameters (rotation about the wrist joint at transl)."""
    go = Rot.from_matrix(R @ Rot.from_rotvec(np.asarray(hand['global_orient'], float)).as_matrix()).as_rotvec()
    wrist = np.asarray(hand['transl'], float)
    return dict(hand, global_orient=go.astype(np.float32), transl=(wrist @ R.T + T).astype(np.float32))


def batch_verts(hand, poses, device):
    """Vertices (B, 778, 3) of `hand` at B finger postures (rows of 45) in one forward: native_smplx_hand.forward, which
    takes one posture, batched (the same sparse SMPL-X evaluation); a plain MANO hand loops."""
    poses = np.asarray(poses, np.float32).reshape(-1, 45)
    ctx = hand.get('native_smplx_hand')
    if ctx is None:
        return np.stack([hand_verts(dict(hand, hand_pose=p), device) for p in poses])
    from fulldexart.scene import native_smplx_hand as NH
    from fulldexart.scene.body_model import mano_smplx_vertex_ids
    from fulldexart.scene.native_hand_factorization import select_model
    from fulldexart.scene.pose_refinement import body_geometry
    side = 'right' if bool(hand.get('is_rhand', True)) else 'left'
    model = select_model(ctx, device)
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    B = len(poses)
    betas = t(ctx['body_betas']).reshape(1, -1)
    betas = torch.nn.functional.pad(betas, (0, model.num_betas - betas.shape[1]))
    prepared = dict(model=model, betas=betas, geometry_vertex_ids=t(mano_smplx_vertex_ids(side)).long(),
                    left_hand_pose=torch.zeros(B, 45, device=device), right_hand_pose=torch.zeros(B, 45, device=device))
    prepared[side + '_hand_pose'] = t(poses) - NH.pose_mean(ctx, side, device)
    with torch.no_grad():
        out = body_geometry(torch.zeros(B, 63, device=device), t(hand['global_orient']).reshape(1, 3).expand(B, 3).contiguous(),
                            torch.zeros(B, 3, device=device), prepared, return_verts=True)
        wrist = out.joints[:, 21 if side == 'right' else 20]
        V = out.vertices + (t(hand['transl']).reshape(1, 3) - wrist)[:, None]
    return V.cpu().numpy().astype(float)


class Surfaces:
    """Distances (mm) of points to the grasped part (exact, PartDistance) and to the whole object (the fitter's
    whole-object field: the door, the body and the part on one grid)."""
    def __init__(self, pd, field, device):
        self.pd, self.field, self.device = pd, field, device

    def __call__(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        with torch.no_grad():
            dw = self.field.signed_distance(torch.tensor(P, dtype=torch.float32, device=self.device)).reshape(-1).cpu().numpy() * 1e3
        return self.pd(P), dw
