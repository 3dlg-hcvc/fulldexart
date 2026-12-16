"""Anatomical interior of the deformable hand: phalanges, metacarpals, carpus, nails.

MANO has no interior. The mechanics of a finger pad are set by what lies under
the skin: a ~6.4 mm layer of fibro-fatty pulp between the skin and a ~4 mm tall
distal phalanx (Dallard et al. 2018, MRI of 5 index fingers), a stiff nail
1.5-2 mm above the bone on the dorsal side, and a few millimetres of apical pulp
beyond the bone's tuft.

Every bone is a generalized cylinder (elliptical cross-sections, rounded ends).
Lengths come from MANO's joints. Cross-sections use standard adult phalanx
proportions (BONE_PROFILES), scaled per finger by the finger's own width, and are
positioned a fixed tissue depth under the dorsal skin (nail bed, extensor
apparatus). Dorsal/volar directions come from MANO's dominant pose synergy (the
direction each fingertip moves when the hand closes), which also gives the thumb
its rotated pad without a per-finger constant. A final pass shrinks any
cross-section that comes closer than MIN_SKIN_CLEARANCE to the skin. The height
of each distal phalanx follows the MRI measurements; the carpus is the envelope of
the carpal bones and the transverse carpal ligament. Units are metres.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from fulldexart.hand_simulation.deformable_hand.mano_surface import FINGERS

MM = 1e-3

# Adult phalanx cross-sections (width, height) at base / shaft / head(tuft), mm,
# for an index-sized finger; thumb bones separately. Positions are normalised
# along the bone. Dorsal depth = tissue between dorsal skin and bone surface.
BONE_PROFILES = {
    'distal': dict(t=[0.0, 0.2, 0.5, 0.8, 1.0], w=[9.0, 6.8, 5.0, 6.6, 5.6],
                   h=[5.4, 4.3, 3.5, 3.6, 3.0], depth=[2.6, 2.0, 1.8, 1.7, 1.7]),
    'middle': dict(t=[0.0, 0.25, 0.6, 1.0], w=[9.0, 7.6, 7.0, 7.8],
                   h=[6.2, 5.0, 4.6, 5.2], depth=[2.8, 2.6, 2.5, 2.5]),
    'proximal': dict(t=[0.0, 0.25, 0.6, 1.0], w=[10.5, 8.6, 8.0, 9.2],
                     h=[7.6, 6.0, 5.6, 6.6], depth=[3.4, 3.0, 2.8, 2.8]),
    'metacarpal': dict(t=[0.0, 0.3, 0.7, 1.0], w=[9.0, 7.0, 7.4, 9.6],
                       h=[9.0, 7.2, 7.4, 9.0], depth=[4.2, 3.8, 3.6, 3.6]),
    'thumb_distal': dict(t=[0.0, 0.2, 0.5, 0.8, 1.0], w=[12.0, 9.0, 6.8, 8.8, 7.2],
                         h=[6.4, 5.2, 4.4, 4.5, 3.8], depth=[2.8, 2.2, 2.0, 1.9, 1.9]),
    'thumb_proximal': dict(t=[0.0, 0.25, 0.6, 1.0], w=[14.0, 11.0, 10.0, 12.0],
                           h=[9.0, 7.2, 6.8, 7.8], depth=[3.4, 3.0, 3.0, 3.0]),
    'thumb_metacarpal': dict(t=[0.0, 0.3, 0.7, 1.0], w=[12.0, 9.0, 9.0, 12.5],
                             h=[10.0, 8.0, 8.0, 10.0], depth=[4.0, 3.6, 3.4, 3.4]),
}
REFERENCE_WIDTH = {'finger': 18.8 * MM, 'thumb': 22.0 * MM}   # mid-middle (proximal for thumb) width
JOINT_GAP = 0.9 * MM            # articular cartilage + joint space between bone ends
HEAD_RETREAT = 1.6 * MM         # proximal bone's head stops this far short of the joint centre
MIN_SKIN_CLEARANCE = 1.0 * MM
TIP_PULP_FRACTION = 0.19        # tuft ends this fraction of the DIP->apex distance early
# Anatomical nail outline (nail_vertices). Plate size from Jung et al. 2015 (Arch Plast Surg
# 42:753, 300 Korean adults, Table 1, mean men / women): distal interphalangeal joint width,
# nail width W (greatest distance between the lowest points of the lateral nail grooves) and
# length L (fingertip to the junction of proximal nail fold and eponychium). A finger's W and L
# are interpolated between the two sex means by its own DIP width (linear in DIP width, clipped
# to half a sex-gap of extrapolation), so the nail follows the size of the hand; W/L stays
# within the published ratios (thumb 1.04 / 0.91, others 0.93-0.95 / 0.91).
JUNG_NAIL_TABLE1 = {   # finger: (DIP width, nail width, nail length), each (men, women), mm
    'thumb': ((22.3, 18.8), (15.2, 13.2), (14.7, 14.6)),
    'index': ((18.8, 15.4), (12.3, 11.1), (13.0, 12.1)),
    'middle': ((18.6, 15.1), (12.6, 11.5), (13.4, 12.6)),
    'ring': ((17.3, 14.4), (11.7, 10.7), (12.4, 11.8)),
    'little': ((15.4, 12.0), (9.8, 8.8), (10.5, 9.8)),
}
NAIL_EXTRAPOLATION = 0.5        # allowed extrapolation beyond the sex means, in units of their gap
# Distal phalanx height from MRI: under the dorsal tissue (nail plate + bed, kept), the space down to
# the pad skin splits into bone and pulp as in Dallard et al. 2018 (index, 5 subjects: pulp 6.4 +- 0.8
# mm under the phalanx, phalanx height 4 +- 1 mm), measured at the station of thickest pulp; the
# extra height ramps in over the first 40 % of the bone (the base at the DIP joint keeps its size).
# MANO's surface is untouched.
DISTAL_PULP_FRACTION = 6.4 / (6.4 + 4.0)
# The nail plate is bonded to the bone up to NAIL_FREE_EDGE short of its distal end: the free edge
# distal of the onychodermal band (the 1-1.5 mm band at the nail bed's distal margin) is not attached
# to the tissue beneath (the hyponychium). Jung's L runs to the fingertip (it ignores the trimmed free
# edge).
NAIL_FREE_EDGE = 1.5 * MM
NAIL_FOLD_RISE = 0.12           # proximal fold: corners lie this fraction of L distal of the midline
NAIL_TIP_ROUND = 0.35           # free-edge rounding radius as a fraction of the nail width
NAIL_DORSAL_COS = 0.2           # skin facing at least this much dorsally (lateral nail grooves)
NAIL_DISTAL_COS = 0.75          # skin facing the fingertip more than this is the tip, not the nail
# Carpus: envelope of the carpal bones and the transverse carpal ligament (TCL), built per
# cross-section from the skin inward by soft-tissue depths (mm). Palmar horns: trapezium ridge
# (radial) and hook of the hamate (ulnar), depths from axial MRI, sex-averaged (men / women:
# trapezium-to-skin 11.9 / 9.3, hamate hook-to-skin 15.8 / 12.8; Sgardelis & Giddins 2025, J Hand
# Surg Eur 50:826, 78 adults). Over the TCL between the horns: 12 mm, calibrated on a flat-plate palm press;
# at the sides and on the dorsum: estimates (snuffbox / ulnar border; skin + extensor tendons).
# The TCL and the tunnel contents are taken as rigid with the bones (the ligament is far stiffer
# than the palmar fat pad).
CARPUS_DEPTH = dict(palmar_radial=10.6, palmar_ulnar=14.3, palmar_centre=12.0, dorsal=4.0, side=5.0)
BONE_CAP_RINGS = 4              # rings of each rounded bone end


@dataclass
class Bone:
    name: str
    joint: int            # MANO joint whose transform moves this bone
    kind: str
    vertices: np.ndarray
    faces: np.ndarray
    inside_point: np.ndarray
    axis: tuple


class SkinProbe:
    """Ray-cast radii of the skin around interior points (first hit)."""

    def __init__(self, vertices, faces):
        self.mesh = trimesh.Trimesh(vertices, faces, process=False)

    def radii(self, origins, directions):
        origins = np.asarray(origins, float)
        directions = np.asarray(directions, float)
        locs, idx, _ = self.mesh.ray.intersects_location(origins, directions, multiple_hits=True)
        out = np.full(len(origins), np.inf)
        if len(idx):
            d = np.einsum('ij,ij->i', locs - origins[idx], directions[idx])
            d[d < 1e-7] = np.inf
            np.minimum.at(out, idx, d)
        return out

    def clearance(self, points):
        """Signed distance to the skin, positive inside (robust inside test)."""
        _, dist, _ = trimesh.proximity.closest_point(self.mesh, points)
        inside = self.mesh.contains(points)
        return np.where(inside, dist, -dist)


def unit(x):
    return x / np.linalg.norm(x)


def frame(axis, dorsal_hint):
    a = unit(axis)
    d = unit(dorsal_hint - a * (dorsal_hint @ a))
    return a, d, np.cross(a, d)


def flexion_volar_directions(joints, tip_points, hands_components):
    """Volar direction of each distal segment from MANO's first pose synergy.

    The first PCA component of MANO's pose space (`hands_components[0]`) opens/closes
    the whole hand. We take the rotation it applies at the finger's PIP joint (the
    thumb's IP joint), the cleanest hinge in the chain, and see which way that
    rotation moves the fingertip: that is the pad side. (The DIP components of the
    synergy carry enough twist to tilt the nail.) The sign is fixed so index..little
    close toward the palm (-y in MANO's rest frame). Returns finger -> unit volar vector.
    """
    pc = np.asarray(hands_components)[0]
    out = {}
    for finger, (js, _) in FINGERS.items():
        j = js[2] if finger == 'thumb' else js[1]
        k = pc[3 * (j - 1):3 * j]
        r = tip_points[finger] - joints[js[2]]
        mot = np.cross(k, tip_points[finger] - joints[j])
        mot -= unit(r) * (mot @ unit(r))
        out[finger] = unit(mot)
    s = np.sign(np.mean([out[f][1] for f in ('index', 'middle', 'ring', 'little')]))
    return {f: -s * v for f, v in out.items()}


def tube(centres, dorsal, lateral, half_w, half_h, n_theta=24, cap_rings=BONE_CAP_RINGS, cap_scale=1.0):
    """Closed generalized cylinder with ellipsoidal end caps (outward winding).

    Returns vertices, faces and the station id of each vertex.
    """
    K = len(centres)
    axis0 = unit(centres[1] - centres[0])
    axis1 = unit(centres[-1] - centres[-2])
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rings, ring_station = [], []
    cap0 = cap_scale * min(half_w[0], half_h[0])
    cap1 = cap_scale * min(half_w[-1], half_h[-1])

    def ring(c, k, s):
        return c + s * (np.cos(th)[:, None] * half_w[k] * lateral[k] + np.sin(th)[:, None] * half_h[k] * dorsal[k])
    for i in range(cap_rings, 0, -1):
        phi = (np.pi / 2) * i / (cap_rings + 1)
        rings.append(ring(centres[0] - axis0 * cap0 * np.sin(phi), 0, np.cos(phi)))
        ring_station.append(0)
    for k in range(K):
        rings.append(ring(centres[k], k, 1.0))
        ring_station.append(k)
    for i in range(1, cap_rings + 1):
        phi = (np.pi / 2) * i / (cap_rings + 1)
        rings.append(ring(centres[-1] + axis1 * cap1 * np.sin(phi), K - 1, np.cos(phi)))
        ring_station.append(K - 1)
    R = len(rings)
    verts = np.vstack(rings + [centres[0] - axis0 * cap0, centres[-1] + axis1 * cap1])
    station = np.r_[np.repeat(ring_station, n_theta), 0, K - 1]
    faces = []
    for r in range(R - 1):
        for i in range(n_theta):
            a = r * n_theta + i
            b = r * n_theta + (i + 1) % n_theta
            c = (r + 1) * n_theta + i
            d = (r + 1) * n_theta + (i + 1) % n_theta
            faces += [[a, c, b], [b, c, d]]
    p0, p1 = R * n_theta, R * n_theta + 1
    for i in range(n_theta):
        faces.append([p0, i, (i + 1) % n_theta])
        a = (R - 1) * n_theta + i
        b = (R - 1) * n_theta + (i + 1) % n_theta
        faces.append([p1, b, a])
    faces = np.asarray(faces)
    if trimesh.Trimesh(verts, faces, process=False).volume < 0:
        faces = faces[:, ::-1]
    return verts, faces, station


def build_bone(probe, name, joint, profile, start, end, dorsal_hint, t_range, scale,
               spacing=1.0 * MM, n_theta=24, centre_laterally=True, h_mult=None):
    """Bone along start->end, covering normalised t_range of that segment.

    Cross-section sizes follow `profile` (index-sized, mm) times `scale`. The
    extents in t_range include the rounded caps, so neighbouring bones keep their
    joint gap. Returns the bone, its per-station tissue depth on the volar side and
    its per-station height.
    """
    p = BONE_PROFILES[profile]
    a, d_ax, l_ax = frame(end - start, dorsal_hint)
    L = np.linalg.norm(end - start)
    # Provisional cap length from the end widths; shrink the station range by it.
    w0 = np.interp(0.0, p['t'], p['w']) * scale * MM / 2
    h0 = np.interp(0.0, p['t'], p['h']) * scale * MM / 2
    w1 = np.interp(1.0, p['t'], p['w']) * scale * MM / 2
    h1 = np.interp(1.0, p['t'], p['h']) * scale * MM / 2
    c0, c1 = min(w0, h0), min(w1, h1)
    ta = t_range[0] + c0 / L
    tb = t_range[1] - c1 / L
    if tb - ta < 0.1:
        raise ValueError(f'{name}: segment too short for its bone')
    K = max(6, int(np.ceil((tb - ta) * L / spacing)) + 1)
    ts = np.linspace(ta, tb, K)
    tn = (ts - ta) / (tb - ta)
    origins = start[None] + ts[:, None] * (end - start)[None]
    rd = probe.radii(origins, np.repeat(d_ax[None], K, 0))
    rv = probe.radii(origins, np.repeat(-d_ax[None], K, 0))
    rl = probe.radii(origins, np.repeat(l_ax[None], K, 0))
    rm = probe.radii(origins, np.repeat(-l_ax[None], K, 0))
    if not np.all(np.isfinite([rd, rv, rl, rm])):
        raise ValueError(f'{name}: axis leaves the skin')
    w = np.interp(tn, p['t'], p['w']) * scale * MM
    h = np.interp(tn, p['t'], p['h']) * scale * MM
    if h_mult is not None:      # (knots in normalised t, multipliers): taller bone, dorsal surface kept
        h = h * np.interp(tn, *h_mult)
    depth = np.interp(tn, p['t'], p['depth']) * MM
    top = rd - depth
    centre_d = top - h / 2
    centre_l = np.clip((rl - rm) / 2, -2 * MM, 2 * MM) if centre_laterally else np.zeros(K)
    centres = origins + centre_d[:, None] * d_ax + centre_l[:, None] * l_ax
    dors = np.repeat(d_ax[None], K, 0)
    lat = np.repeat(l_ax[None], K, 0)
    # Shrink-to-fit: any station whose ring comes closer than the clearance to the
    # skin is narrowed (about its own centre) until it fits.
    for _ in range(12):
        verts, faces, station = tube(centres, dors, lat, w / 2, h / 2, n_theta=n_theta)
        clr = probe.clearance(verts)
        worst = np.full(K, np.inf)
        np.minimum.at(worst, station, clr)
        bad = worst < MIN_SKIN_CLEARANCE
        if not bad.any():
            break
        deficit = np.clip(MIN_SKIN_CLEARANCE - worst, 0, None)
        # Spread the shrink to neighbouring stations for a smooth bone.
        kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
        spread = np.convolve(np.pad(deficit, 3, mode='edge'), kern / kern.max(), 'valid')
        f = np.clip(1 - 1.3 * spread / np.maximum(np.minimum(w, h) / 2, 1e-4), 0.35, 1)
        w = w * f
        h = h * f
    else:
        raise ValueError(f'{name}: bone does not fit inside the skin')
    bone = Bone(name=name, joint=joint, kind=profile, vertices=verts, faces=faces,
                inside_point=centres[K // 2], axis=(centres[0], centres[-1]))
    return bone, rv + centre_d - h / 2, h


def finger_width(probe, s, e, dorsal):
    """Width of the finger across the middle of the segment s->e."""
    a, d, l = frame(e - s, dorsal)
    o = (s + e) / 2
    return probe.radii(o[None], l[None])[0] + probe.radii(o[None], -l[None])[0]


def build_bones(vertices, faces, joints, tip_rows, hands_components):
    """The 20 bones of the hand (14 finger bones, 5 metacarpals, the carpus) for the closed skin in its rest pose.

    Returns the bones and the dorsal direction of each finger's distal segment.
    """
    probe = SkinProbe(vertices, faces)
    tips = {f: vertices[r] for f, r in tip_rows.items()}
    volar = flexion_volar_directions(joints, tips, hands_components)
    bones, scales = [], {}
    for finger, (js, _) in FINGERS.items():
        dorsal = -volar[finger]
        thumb = finger == 'thumb'
        if thumb:
            segs = [('thumb_metacarpal', js[0], joints[js[0]], joints[js[1]]),
                    ('thumb_proximal', js[1], joints[js[1]], joints[js[2]])]
        else:
            segs = [('proximal', js[0], joints[js[0]], joints[js[1]]),
                    ('middle', js[1], joints[js[1]], joints[js[2]])]
        ref_seg = segs[1]
        width = finger_width(probe, ref_seg[2], ref_seg[3], dorsal)
        scale = width / REFERENCE_WIDTH['thumb' if thumb else 'finger']
        scales[finger] = scale
        for profile, joint, s, e in segs:
            L = np.linalg.norm(e - s)
            t0 = (JOINT_GAP + 0.5 * MM) / L if profile != 'thumb_metacarpal' else 0.0
            t1 = 1.0 - HEAD_RETREAT / L
            b, _, _ = build_bone(probe, f'{finger}_{profile.replace("thumb_", "")}', joint, profile, s, e,
                                 dorsal, (t0, t1), scale)
            bones.append(b)
        s, e = joints[js[2]], tips[finger]
        L = np.linalg.norm(e - s)
        args = (probe, f'{finger}_distal', js[2], 'thumb_distal' if thumb else 'distal', s, e,
                dorsal, ((JOINT_GAP + 0.5 * MM) / L, 1.0 - TIP_PULP_FRACTION), scale)
        # Distal phalanx height from MRI: grow the bone palmarward until bone : pulp = 4 : 6.4 at the
        # station of thickest pulp (DISTAL_PULP_FRACTION).
        _, volar_depth, height = build_bone(*args, spacing=0.6 * MM, n_theta=28)
        k = int(np.argmax(volar_depth))
        p0, h0 = float(volar_depth[k]), float(height[k])
        f = max(1.0, (1.0 - DISTAL_PULP_FRACTION) * (p0 + h0) / h0)
        b, _, _ = build_bone(*args, spacing=0.6 * MM, n_theta=28, h_mult=([0.0, 0.4, 1.0], [1.0, f, f]))
        bones.append(b)
    # Metacarpals II-V ride on MANO's root joint.
    wrist = joints[0]
    palm_dorsal = np.array([0.0, 1.0, 0.0])
    for finger in ('index', 'middle', 'ring', 'little'):
        mcp = joints[FINGERS[finger][0][0]]
        base = mcp + 0.62 * (wrist - mcp)
        L = np.linalg.norm(mcp - base)
        b, _, _ = build_bone(probe, f'{finger}_metacarpal', 0, 'metacarpal', base, mcp, palm_dorsal,
                             (0.0, 1.0 - HEAD_RETREAT / L), scales[finger], spacing=2.0 * MM,
                             n_theta=20, centre_laterally=False)
        bones.append(b)
    bones.append(carpal_arch(probe, joints, bones))
    return bones, {f: -v for f, v in volar.items()}


def ring_tube(rings, axis0, axis1, cap_len0, cap_len1, cap_rings=4):
    """Closed tube through rings (K, n, 3) of corresponding points, with rounded end caps that shrink
    the end rings toward their centroids over cap_len along the axis (outward winding)."""
    K, n, _ = rings.shape
    c0, c1 = rings[0].mean(0), rings[-1].mean(0)
    all_rings = []
    for i in range(cap_rings, 0, -1):
        phi = (np.pi / 2) * i / (cap_rings + 1)
        all_rings.append(c0 + np.cos(phi) * (rings[0] - c0) - axis0 * cap_len0 * np.sin(phi))
    all_rings += list(rings)
    for i in range(1, cap_rings + 1):
        phi = (np.pi / 2) * i / (cap_rings + 1)
        all_rings.append(c1 + np.cos(phi) * (rings[-1] - c1) + axis1 * cap_len1 * np.sin(phi))
    R = len(all_rings)
    verts = np.vstack(all_rings + [c0 - axis0 * cap_len0, c1 + axis1 * cap_len1])
    faces = []
    for r in range(R - 1):
        for i in range(n):
            a, b = r * n + i, r * n + (i + 1) % n
            c, d = (r + 1) * n + i, (r + 1) * n + (i + 1) % n
            faces += [[a, c, b], [b, c, d]]
    p0, p1 = R * n, R * n + 1
    for i in range(n):
        faces.append([p0, i, (i + 1) % n])
        faces.append([p1, (R - 1) * n + (i + 1) % n, (R - 1) * n + i])
    faces = np.asarray(faces)
    if trimesh.Trimesh(verts, faces, process=False).volume < 0:
        faces = faces[:, ::-1]
    return verts, faces


def carpal_arch(probe, joints, bones, n_theta=32, spacing=2.0 * MM, smooth=3):
    """Carpus as the envelope of the carpal bones and the TCL (CARPUS_DEPTH, mm).

    Frame: a from the wrist joint to the mean metacarpal base (distal), d dorsal, r radial. The
    envelope runs from the wrist joint to a joint gap short of the most proximal metacarpal base;
    across, from the ulnar edge of the fifth metacarpal base to a joint gap short of the thumb's
    carpometacarpal joint (the trapezium). In each cross-section the dorsal outline is the dorsal
    skin moved in by `dorsal`, the palmar outline is the palmar skin moved in by a depth that
    runs from `palmar_ulnar` (hook of the hamate) through `palmar_centre` (over the TCL) to
    `palmar_radial` (trapezium ridge); the outline is closed at the sides, smoothed and resampled
    at fixed angles. Vertices closer than a joint gap to another bone are pulled in."""
    D = {k: v * MM for k, v in CARPUS_DEPTH.items()}
    wrist = joints[0]
    fingers = ('index', 'middle', 'ring', 'little')
    mcp = np.array([joints[FINGERS[f][0][0]] for f in fingers])
    bases = mcp + 0.62 * (wrist - mcp)
    a, d, r = frame(bases.mean(0) - wrist, np.array([0.0, 1.0, 0.0]))
    if (bases[0] - bases[3]) @ r < 0:
        r = -r
    s_end = float(((bases - wrist) @ a).min()) - JOINT_GAP - 2.0 * MM
    s_beg = 1.0 * MM
    thumb_cmc = joints[FINGERS['thumb'][0][0]]
    u_rad = float((thumb_cmc - wrist) @ r) - JOINT_GAP - 3.0 * MM
    # ulnar border of the fifth metacarpal base (the hamate's ulnar border lines up with it)
    mc5 = next(b for b in bones if b.name == 'little_metacarpal')
    near_base = np.linalg.norm(mc5.vertices - mc5.axis[0], axis=1) < 8.0 * MM
    u_uln = float(((mc5.vertices[near_base] - wrist) @ r).min())
    K = max(5, int(np.ceil((s_end - s_beg) / spacing)) + 1)
    stations = np.linspace(s_beg, s_end, K)
    us = np.linspace(u_uln, u_rad, 17)
    uc, half = 0.5 * (u_uln + u_rad), 0.5 * (u_rad - u_uln)
    t = (us - uc) / half
    # horn depths hold over the outer 40 % of each half (the trapezium ridge / hamate hook), the
    # ligament depth over the middle 20 %, joined by a smoothstep
    w = np.clip((np.abs(t) - 0.2) / 0.4, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    depth_palm = D['palmar_centre'] + np.where(t > 0, D['palmar_radial'] - D['palmar_centre'],
                                               D['palmar_ulnar'] - D['palmar_centre']) * w
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    rings = []
    for s in stations:
        base = wrist + s * a
        # dorsal / palmar skin above and below each lateral sample (rays from the hand's mid-plane)
        mid = base + uc * r
        top_c, bot_c = probe.radii(mid[None], d[None])[0], probe.radii(mid[None], -d[None])[0]
        y_mid = 0.5 * (top_c - bot_c)
        o = base[None] + us[:, None] * r[None] + y_mid * d[None]
        top = y_mid + probe.radii(o, np.repeat(d[None], len(us), 0))
        bot = y_mid - probe.radii(o, np.repeat(-d[None], len(us), 0))
        ok = np.isfinite(top) & np.isfinite(bot)
        top, bot = np.interp(us, us[ok], top[ok]), np.interp(us, us[ok], bot[ok])
        y_top = top - D['dorsal']
        y_bot = bot + depth_palm
        # side margins: keep `side` from the radial / ulnar skin at mid-height, and drop columns
        # too thin to hold bone under both depths
        hgt = 0.5 * (y_top + y_bot)
        rad_skin = probe.radii((base + uc * r + hgt[8] * d)[None], r[None])[0] + uc
        uln_skin = uc - probe.radii((base + uc * r + hgt[8] * d)[None], -r[None])[0]
        lo, hi = max(us[0], uln_skin + D['side']), min(us[-1], rad_skin - D['side'])
        thick = np.flatnonzero(y_top - y_bot > 4.0 * MM)
        lo, hi = max(lo, us[thick[0]]), min(hi, us[thick[-1]])
        uu = np.clip(us, lo, hi)
        y_top, y_bot = np.interp(uu, us, y_top), np.interp(uu, us, y_bot)
        poly = np.r_[np.c_[uu, y_bot], np.c_[uu[::-1], y_top[::-1]]]
        for _ in range(smooth):                     # round the corners
            poly = 0.25 * np.roll(poly, 1, 0) + 0.5 * poly + 0.25 * np.roll(poly, -1, 0)
        c = poly.mean(0)
        # resample at fixed angles around the centroid (ray-polygon intersection)
        ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
        rad = np.linalg.norm(poly - c, axis=1)
        order = np.argsort(ang)
        ang_s, rad_s = np.r_[ang[order] - 2 * np.pi, ang[order], ang[order] + 2 * np.pi], np.tile(rad[order], 3)
        rr = np.interp(np.where(th > np.pi, th - 2 * np.pi, th), ang_s, rad_s)
        pts2 = c[None] + rr[:, None] * np.c_[np.cos(th), np.sin(th)]
        rings.append(base[None] + pts2[:, :1] * r[None] + pts2[:, 1:] * d[None])
    rings = np.asarray(rings)
    # keep a joint gap from the other bones: pull offending ring points toward their ring centre
    others = trimesh.Trimesh(np.vstack([b.vertices for b in bones]),
                             np.vstack([b.faces + o for b, o in zip(bones, np.cumsum([0] + [len(b.vertices) for b in bones[:-1]]))]),
                             process=False)
    for _ in range(10):
        flat = rings.reshape(-1, 3)
        _, dist, _ = trimesh.proximity.closest_point(others, flat)
        bad = dist < JOINT_GAP + 0.5 * MM
        if not bad.any():
            break
        cen = np.repeat(rings.mean(1), n_theta, 0)
        flat[bad] = cen[bad] + 0.85 * (flat[bad] - cen[bad])
        rings = flat.reshape(rings.shape)
    verts, faces = ring_tube(rings, a, a, 3.0 * MM, 2.0 * MM)
    return Bone(name='carpus', joint=0, kind='carpus', vertices=verts, faces=faces,
                inside_point=rings[K // 2].mean(0), axis=(rings[0].mean(0), rings[-1].mean(0)))


def dip_width(vertices, dip, a, l, slab=1.0 * MM, reach=15 * MM):
    """Skin width across the distal interphalangeal joint (Jung 2015's 'width of the DIPJ'):
    lateral extent of the skin within +-slab of the joint plane, normal to the distal axis."""
    rel = vertices - dip
    sel = (np.abs(rel @ a) < slab) & (np.linalg.norm(rel, axis=1) < reach)
    return float(np.ptp(rel[sel] @ l)) if sel.sum() > 3 else 16 * MM


def nail_size(finger, dip):
    """Nail width and length (m) for a finger with DIP width `dip` (m), interpolated between the
    Jung 2015 sex means by DIP width; returns (W, L, t) with t = 0 women's mean, 1 men's."""
    (dm, dw), (wm, ww), (lm, lw) = JUNG_NAIL_TABLE1[finger]
    t = float(np.clip((dip / MM - dw) / (dm - dw), -NAIL_EXTRAPOLATION, 1 + NAIL_EXTRAPOLATION))
    return (ww + t * (wm - ww)) * MM, (lw + t * (lm - lw)) * MM, t


def nail_vertices(vertices, normals, labels, joints, tip_rows, dorsal_dirs):
    """Skin vertices bonded to each nail plate (made rigid with the distal bone).

    Shield-shaped plate on the dorsal distal segment. In the finger frame (s =
    distance proximal of the fingertip apex along the distal axis, lat = across),
    width W and length L (proximal nail fold to fingertip) follow the finger's DIP
    width through Jung 2015 Table 1 (nail_size); the fold is an arc whose corners sit
    NAIL_FOLD_RISE x L distal of the midline; the free edge is rounded (radius
    NAIL_TIP_ROUND x W) and runs to the dorsal margin of the tip (skin facing the tip
    more than NAIL_DISTAL_COS stays soft). The last NAIL_FREE_EDGE of the plate is its
    free edge and stays unbonded.
    """
    out = {}
    for finger, (js, _) in FINGERS.items():
        tip = vertices[tip_rows[finger]]
        a, d, l = frame(tip - joints[js[2]], dorsal_dirs[finger])
        rel = vertices - tip
        s = -(rel @ a)                       # >= 0 proximal of the apex
        lat = rel @ l
        own = labels == js[2]
        dorsal = (normals @ d > NAIL_DORSAL_COS) & (normals @ a < NAIL_DISTAL_COS)
        W, L, _ = nail_size(finger, dip_width(vertices, joints[js[2]], a, l))
        half = 0.5 * W
        u = np.clip(lat / half, -1.5, 1.5)
        s_fold = L * (1.0 - NAIL_FOLD_RISE * u ** 2)            # proximal nail fold (cuticle arc)
        r = NAIL_TIP_ROUND * W
        # free-edge rounding: half-width shrinks within r of the apex (quarter ellipse)
        hw = np.where(s < r, half * np.sqrt(np.clip(1.0 - ((r - s) / r) ** 2, 0.0, 1.0)), half)
        inside = own & dorsal & (s >= 0) & (s <= s_fold) & (np.abs(lat) <= hw)
        if inside.any():
            inside &= s >= s[inside].min() + NAIL_FREE_EDGE
        out[finger] = np.flatnonzero(inside)
    return out
