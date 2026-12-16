"""Geometric contact remapping under a primitive RESHAPE.

When the primitive's shape parameters change (radius, length, half-extents, ...)
but its 6D pose is held fixed, a point attached to the surface should move with
the surface. Every hand contact vertex has its surface-attached coordinates decoded
on the primitive before the reshape (axial / angular / radial-gap, or per-axis box
coords) and re-encoded on the reshaped primitive. The result is a *target world
position* for that contact vertex that preserves where on the object it touches.

These targets drive the IK of contact.solve_config_state. Resizing is therefore
deterministic and reversible: equal shapes give the identity map (targets == inputs),
so restoring the annotated shape returns the hand exactly.

Convention matches primitive_sdf: cylinder/disk/cone use an axis frame
(a, e1, e2); box rotation rows are the principal axes (local = (P-c) @ R^T).
"""
import numpy as np


def _axis_frame(axis):
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(a, z)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(a, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(a, e1)
    return a, e1, e2


def remap_points(P, old, new, to_surface=False):
    """Map contact points P (N,3) from the OLD primitive surface to the NEW one,
    preserving angular position and the (signed) gap to the surface.

    to_surface=True drops the gap, returning the point's projection ONTO the new
    surface (gap 0). Used for pinned contacts that must be 100% in contact."""
    P = np.asarray(P, float).reshape(-1, 3)
    t = old["type"]

    if t == "sphere":
        c = np.asarray(old["center"], float)
        u = P - c
        d = np.linalg.norm(u, axis=1, keepdims=True)
        u = u / np.clip(d, 1e-9, None)
        gap = 0.0 if to_surface else (d[:, 0] - float(old["radius"]))
        return c + u * (float(new["radius"]) + gap)[:, None] if not to_surface \
            else c + u * float(new["radius"])

    if t in ("cylinder", "disk"):
        c = np.asarray(old["center"], float)
        a, e1, e2 = _axis_frame(old["axis"])
        ro, hho = float(old["radius"]), 0.5 * float(old["height"])
        rn, hhn = float(new["radius"]), 0.5 * float(new["height"])
        d = P - c
        z = d @ a
        ex = d @ e1; ey = d @ e2
        rho = np.sqrt(ex * ex + ey * ey)
        # WHICH face the contact belongs to. A capped cylinder has two: the lateral wall
        # and the flat caps; a palm resting on the FACE of a disk stays on that face.
        #
        # Decided by the normalized |coord|/extent ratio, as the box branch does, because
        # that is what makes the rule aspect-ratio aware: on a thin disk everything near a
        # flat face reads "cap", on a long rod everything on the shaft reads "lateral".
        # (The plain distance to each surface ignores the aspect ratio: it calls near-rim
        # palm contacts on a disk lateral and drags them outward with a growing rim.)
        cap = (np.abs(z) / max(hho, 1e-9)) > (rho / max(ro, 1e-9))
        # lateral: the radius is the normal direction, the axial is tangential
        rad_gap = 0.0 if to_surface else (rho - ro)
        rho_lat = rn + rad_gap
        z_lat = np.clip(z, -hhn, hhn)
        # cap: the axial is the normal direction, the radius is tangential
        sgn = np.where(z >= 0, 1.0, -1.0)
        ax_gap = 0.0 if to_surface else (np.abs(z) - hho)
        z_cap = sgn * (hhn + ax_gap)
        rho_cap = np.clip(rho, None, rn)
        rho2 = np.where(cap, rho_cap, rho_lat)
        z2 = np.where(cap, z_cap, z_lat)
        # re-encode (ux,uy carry the preserved angle; ex/rho == cos, ey/rho == sin)
        safe = np.clip(rho, 1e-9, None)
        ux = ex / safe; uy = ey / safe
        return c + np.outer(z2, a) + np.outer(rho2 * ux, e1) + np.outer(rho2 * uy, e2)

    if t == "box":
        c = np.asarray(old["center"], float)
        R = np.asarray(old["rotation"], float)          # rows = axes
        ho = np.asarray(old["half_extents"], float)
        hn = np.asarray(new["half_extents"], float)
        local = (P - c) @ R.T                            # world -> local
        rows = np.arange(local.shape[0])
        k = np.argmax(np.abs(local) / np.clip(ho, 1e-9, None), axis=1)   # nearest face axis
        # tangential axes: preserve absolute local position (growing a face in-plane
        # does NOT move the contact), only clamp into the new extent.
        local2 = np.clip(local, -hn, hn)
        # face-normal axis: follow the face, preserving the contact's gap to it.
        sgn = np.sign(local[rows, k]); sgn[sgn == 0] = 1.0
        gap = 0.0 if to_surface else (np.abs(local[rows, k]) - ho[k])
        local2[rows, k] = sgn * (hn[k] + gap)
        return c + local2 @ R                            # local -> world

    if t == "cone":
        a0 = np.asarray(old["base_center"], float)
        ax, e1, e2 = _axis_frame(old["axis"])
        ho = max(float(old["height"]), 1e-9)
        d = P - a0
        tt = np.clip((d @ ax) / ho, 0.0, 1.0)            # fractional height
        ex = d @ e1; ey = d @ e2
        rho = np.sqrt(ex * ex + ey * ey)
        r_o = float(old["radius_base"]) * (1 - tt) + float(old["radius_top"]) * tt
        r_n = float(new["radius_base"]) * (1 - tt) + float(new["radius_top"]) * tt
        rho2 = r_n + (0.0 if to_surface else (rho - r_o))
        z2 = tt * float(new["height"])
        safe = np.clip(rho, 1e-9, None)
        ux = ex / safe; uy = ey / safe
        return a0 + np.outer(z2, ax) + np.outer(rho2 * ux, e1) + np.outer(rho2 * uy, e2)

    if t == "plane":
        c = np.asarray(old["center"], float)
        n = np.asarray(old["normal"], float); n /= np.linalg.norm(n) + 1e-9
        u = np.asarray(old["u_axis"], float); u = u - (u @ n) * n; u /= np.linalg.norm(u) + 1e-9
        v = np.cross(n, u)
        ho = np.asarray(old["half_sizes"], float)
        hn = np.asarray(new["half_sizes"], float)
        d = P - c
        pu, pv, pn = d @ u, d @ v, d @ n
        # tangential u/v scale with half-size; normal gap preserved (or zeroed)
        su, sv = hn[0] / max(ho[0], 1e-9), hn[1] / max(ho[1], 1e-9)
        pu2, pv2 = pu * su, pv * sv
        pn2 = np.zeros(len(P)) if to_surface else pn       # ride onto / preserve normal gap
        return c + np.outer(pu2, u) + np.outer(pv2, v) + np.outer(pn2, n)

    raise ValueError(f"unknown primitive type {t!r}")
