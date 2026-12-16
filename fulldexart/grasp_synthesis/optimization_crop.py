"""The grasp optimization's target crop at a grasp placement.

The fitting source's crop of the part (fit_vertices / fit_faces) is cut around the template's original placement; the crop of a
grasp placement is rebuilt with the same rule at the placement: the source primitive moved to the placement, the placed hand's
painted pins as contacts, and the fitting source's crop arguments. The grasp optimization has no primitive variables: the
primitive only bounds this crop.
"""
from copy import deepcopy

import numpy as np

CROP_MODES = ('moved', 'midpoint')


def kabsch(A, B):
    """R, t with B ~= A @ R.T + t (proper rotation)."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1., 1., d]) @ U.T
    return R, cb - ca @ R.T


def move_primitive(prim, R, t):
    p = deepcopy(prim)
    for k in ('center', 'anchor', 'origin', 'base', 'centre'):
        if k in p and p[k] is not None and np.asarray(p[k]).shape == (3,):
            p[k] = (np.asarray(p[k], float) @ R.T + t).tolist()
    for k in ('axis', 'direction', 'normal'):
        if k in p and p[k] is not None and np.asarray(p[k]).shape == (3,):
            p[k] = (np.asarray(p[k], float) @ R.T).tolist()
    for k in ('rotation', 'R', 'frame'):
        if k in p and p[k] is not None and np.asarray(p[k]).size == 9:
            p[k] = (R @ np.asarray(p[k], float).reshape(3, 3)).tolist()
    return p


def opposition_midpoint(src, V0, V1, pins, device):
    """The placement's opposition midpoint: the painted pins split into the two sides of the first opposition (each pin to the
    nearer side's pad centroid at the source hand V0), the midpoint of the two sides' centroids at the placed hand V1; the pins'
    centroid when the grasp has no opposition."""
    from fulldexart.grasp_synthesis import placement_comfort as SF
    try:
        _V, _F, cA, cB, _w = SF.hand_opposition(src, device)
        side_a = np.linalg.norm(V0[pins] - cA, axis=1) < np.linalg.norm(V0[pins] - cB, axis=1)
        if side_a.any() and (~side_a).any():
            return 0.5 * (V1[pins][side_a].mean(0) + V1[pins][~side_a].mean(0))
    except Exception:  # noqa: BLE001
        pass
    return V1[pins].mean(0)


def seat_crop(src, seat_hand, device, mode='moved'):
    """(fit_vertices, fit_faces, primitive) for the fitting source `src` with the hand placed at `seat_hand`. mode:
      moved     the source primitive moved rigidly with the palm (Kabsch on the palm regions of the two hands)
      midpoint  the source primitive (part-aligned, not rotated) centred on the placement's opposition midpoint, inside the
                squeezed material"""
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as H
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG
    from fulldexart.scene import joint_grasp_optimizer as J
    rov = np.asarray(H.region_of_vertex())
    with torch.no_grad():
        V0 = K.mano_forward(src['hand'], device)[0].detach().cpu().numpy()
        V1 = K.mano_forward(seat_hand, device)[0].detach().cpu().numpy()
    palm = np.isin(rov, [15, 16])
    pins = np.asarray(src['pins'], int)
    if mode not in CROP_MODES:
        raise ValueError(f'unknown seat crop mode {mode}')
    if mode == 'moved':
        R, t = kabsch(V0[palm], V1[palm])
        prim = move_primitive(src['primitive'], R, t)
    else:
        mid = opposition_midpoint(src, V0, V1, pins, device)
        prim = move_primitive(src['primitive'], np.eye(3), mid - np.asarray(src['primitive']['center'], float))
    scale = float(src.get('scale') or 1.)
    dims = J._scaled_dimension_ranges(((src['grasp'].get('config_space') or {}).get('dim_ranges') or {}), scale)
    PV, PF = np.asarray(src['collision_vertices'], float), np.asarray(src['collision_faces'])
    fv, ff, _ = PG.extract_voi(PV, PF, V1[pins], pad_frac=0.10, min_pad=max(0.01 * scale, 1e-4), prim=prim, dim_ranges=dims)
    if not len(ff):
        raise RuntimeError('no part surface inside the seat crop')
    return np.asarray(fv, np.float32), np.asarray(ff, np.int64), prim
