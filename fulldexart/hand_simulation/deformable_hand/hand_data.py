"""Training contacts of the learned contact law: random hand poses, sites, rigid objects and motions, solved with
the finite element model.

Each contact draws a hand pose, a site on the skin (by segment and side), an object touching it from outside (plane, sphere,
capsule, rounded box, torus or a procedural mesh) and a motion: press, then slides, rolls or twists, sometimes a release.
run_case solves it step by step on the hand region the object reaches and records every step's contact and force.
"""

from __future__ import annotations

import gc
import os
import time

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand import obstacles
from fulldexart.hand_simulation.deformable_hand.fem import State
from fulldexart.hand_simulation.deformable_hand.hand_region import JOINT_NAMES, SIDES
from fulldexart.hand_simulation.deformable_hand.pose_track import pose_predictor

FINGERS4 = ('index', 'middle', 'ring', 'little')
GENERATOR = 'hand_data'
FLEX_RANGE = {'finger': [(-15, 60), (0, 70), (0, 50)], 'thumb': [(-30, 25), (-10, 45), (-10, 55)]}
JOINT_WEIGHT = {0: 3.0, 13: 1.5, 14: 1.5, 15: 1.5}
SIDE_WEIGHT = {'palmar': 0.35, 'radial': 0.15, 'ulnar': 0.15, 'dorsal': 0.2, 'tip': 0.15}
OBJECT_WEIGHT = {'plane': 0.15, 'sphere': 0.22, 'capsule': 0.23, 'box': 0.25, 'torus': 0.15}
MU_RANGE = (0.3, 1.5)
FORCE_RANGE = {'finger': (0.2, 8.0), 'palm': (0.5, 25.0)}
PRESS_STEP = 0.0002
SLIDE_STEP = 0.00025
ROLL_STEP = 2.0
TWIST_STEP = 2.5
RELEASE_STEP = 0.00025
MAX_STEPS = 70
WRIST_CUT = 0.012
MIN_J = 0.25
J_BROKEN = 0.05
MAX_TETS = 260000
NAIL_CLEARANCE = 0.002


def unit(v):
    return v / np.linalg.norm(v)


def tangent_basis(n):
    """Two unit vectors spanning the plane across n."""
    a = unit(np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]))
    return (a, np.cross(n, a))


def random_rotation(rng):
    return Rotation.random(random_state=rng).as_matrix()


def sample_pose(rng):
    """A random hand pose within the joint ranges, without self contact."""
    flex = {f: tuple((float(rng.uniform(*r)) for r in FLEX_RANGE['finger'])) for f in FINGERS4}
    flex['thumb'] = tuple((float(rng.uniform(*r)) for r in FLEX_RANGE['thumb']))
    return flex


def site_candidates(hr, pose):
    """Skin vertices a contact site may be drawn from (free skin away from the nail and the cut)."""
    m = hr.model
    a, _, _ = hr.segment_frame(0)
    s = (m.skin_vertices - m.joints[0]) @ a
    nail = m.skin_vertices[hr.skin_kind == 3]
    d_nail, _ = cKDTree(nail).query(m.skin_vertices)
    return (hr.skin_kind == 1) & (s > s.min() + WRIST_CUT) & (d_nail > NAIL_CLEARANCE)


def sample_category(hr, rng, ok):
    joints = np.arange(16)
    wj = np.array([JOINT_WEIGHT.get(j, 1.0) for j in joints])
    j = int(rng.choice(joints, p=wj / wj.sum()))
    sides = [k for k, nm in enumerate(SIDES) if np.any(ok & (hr.skin_label == j) & (hr.skin_side == k))]
    ws = np.array([SIDE_WEIGHT[SIDES[k]] for k in sides])
    return (j, int(rng.choice(sides, p=ws / ws.sum())))


def sample_vertex(hr, rng, ok, j, k):
    """A contact site: its segment and side drawn first, then a vertex by area."""
    cand = np.flatnonzero(ok & (hr.skin_label == j) & (hr.skin_side == k))
    w = hr.skin_area[cand]
    return int(rng.choice(cand, p=w / w.sum()))


def make_object(kind, rng, site, m):
    """An object of a kind touching the site from outside along the approach direction."""
    if kind == 'plane':
        return (obstacles.Plane(site, -m), dict(kind='plane', point=site.tolist(), normal=(-m).tolist()))
    if kind == 'sphere':
        r = float(np.exp(rng.uniform(np.log(0.0015), np.log(0.04))))
        c = site + r * m
        return (obstacles.Sphere(c, r), dict(kind='sphere', center=c.tolist(), radius=r))
    if kind == 'capsule':
        r = float(np.exp(rng.uniform(np.log(0.0005), np.log(0.015))))
        half = max(0.015, 3 * r)
        e1, e2 = tangent_basis(m)
        phi = rng.uniform(0, np.pi)
        ax = np.cos(phi) * e1 + np.sin(phi) * e2
        c = site + r * m
        return (
            obstacles.Capsule(c - half * ax, c + half * ax, r),
            dict(kind='capsule', a=(c - half * ax).tolist(), b=(c + half * ax).tolist(), radius=r),
        )
    if kind == 'box':
        half = np.exp(rng.uniform(np.log(0.002), np.log(0.025), 3))
        rr = float(min(np.exp(rng.uniform(np.log(0.0002), np.log(0.003))), 0.9 * half.min()))
        mode = rng.choice(['face', 'edge', 'corner'])
        e1, e2 = tangent_basis(-m)
        Rf = np.stack([e1, e2, -m], 1)
        if mode == 'edge':
            Rf = Rf @ Rotation.from_rotvec([rng.uniform(np.pi / 8, 3 * np.pi / 8), 0, 0]).as_matrix()
        elif mode == 'corner':
            Rf = Rf @ Rotation.from_rotvec(rng.uniform(-1, 1, 3) * np.pi).as_matrix()
        Rf = Rf @ Rotation.from_rotvec([0, 0, rng.uniform(0, 2 * np.pi)]).as_matrix() if mode == 'face' else Rf
        u = Rf.T @ -m
        flat = np.abs(u) < 1e-09
        loc = np.where(flat, rng.uniform(-0.5, 0.5, 3) * (half - rr), np.sign(u) * (half - rr))
        c = site - (Rf @ loc + rr * -m)
        return (
            obstacles.RoundedBox(c, half, Rf, rr),
            dict(kind='box', center=c.tolist(), half=half.tolist(), R=Rf.tolist(), round_r=rr, mode=str(mode)),
        )
    if kind == 'torus':
        r = float(np.exp(rng.uniform(np.log(0.0015), np.log(0.008))))
        Rt = float(r + np.exp(rng.uniform(np.log(0.003), np.log(0.025))))
        mode = rng.choice(['outer', 'top', 'inner'])
        e1, e2 = tangent_basis(m)
        phi = rng.uniform(0, 2 * np.pi)
        t1 = np.cos(phi) * e1 + np.sin(phi) * e2
        if mode == 'top':
            axis, c = (m, site + r * m - Rt * t1)
        elif mode == 'outer':
            axis = np.cross(m, t1)
            c = site + (Rt + r) * m
        else:
            axis = np.cross(m, t1)
            c = site - (Rt - r) * m
        tor = Torus(c, axis, Rt, r)
        return (tor, dict(kind='torus', center=c.tolist(), axis=axis.tolist(), R=Rt, r=r, mode=str(mode)))
    if kind == 'mesh':
        v, f, family = mesh_object(rng)
        if family == 'blob':
            Rm = random_rotation(rng)
        else:
            e1, e2 = tangent_basis(-m)
            Rm = np.stack([e1, e2, -m], 1) @ Rotation.from_rotvec([0, 0, rng.uniform(0, 2 * np.pi)]).as_matrix()
            if family == 'knurl':
                Rm = Rm @ Rotation.from_rotvec([np.pi / 2, 0, 0]).as_matrix()
        v = v @ Rm.T
        v = v + (site - v[np.argmax(v @ -m)])
        sdf = obstacles.GridSDF.from_mesh(v, f, spacing=MESH_SPACING, pad=MESH_PAD)
        return (
            sdf,
            dict(
                kind='mesh',
                family=family,
                spacing=MESH_SPACING,
                pad=MESH_PAD,
                n_vertices=int(len(v)),
                _mesh=(v.astype(np.float32), f.astype(np.int32)),
            ),
        )
    raise ValueError(kind)


MESH_SPACING = 0.0002
MESH_PAD = 0.006


def mesh_object(rng):
    """A procedural object: a smoothly deformed sphere, a knurled cylinder or a bumpy plate."""
    family = str(rng.choice(['blob', 'knurl', 'bumps']))
    if family == 'blob':
        m = trimesh.creation.icosphere(subdivisions=5)
        u = m.vertices
        R = rng.uniform(0.005, 0.012)
        r = np.ones(len(u))
        for _ in range(6):
            fvec = rng.normal(size=3)
            fvec *= rng.uniform(1.5, 4.5) / np.linalg.norm(fvec)
            r += rng.uniform(0.01, 0.035) * np.cos(u @ fvec * 2 * np.pi / 2 + rng.uniform(0, 2 * np.pi))
        return (u * (R * r)[:, None], m.faces, family)
    if family == 'knurl':
        R = rng.uniform(0.004, 0.01)
        L = rng.uniform(0.016, 0.03)
        m = trimesh.creation.capsule(height=L, radius=R, count=[256, 128])
        v = m.vertices.copy()
        th = np.arctan2(v[:, 1], v[:, 0])
        side = np.abs(v[:, 2]) <= 0.5 * L
        n = int(rng.integers(12, 41))
        h = rng.uniform(0.00015, 0.0006)
        rho = np.linalg.norm(v[:, :2], axis=1)
        scale = np.where(side, (rho + h * np.cos(n * th)) / np.maximum(rho, 1e-12), 1.0)
        v[:, 0] *= scale
        v[:, 1] *= scale
        return (v, m.faces, family)
    W, T, res = (0.03, 0.004, 0.00025)
    k = int(W / res) + 1
    g = np.linspace(-W / 2, W / 2, k)
    X, Y = np.meshgrid(g, g, indexing='ij')
    Z = np.zeros_like(X)
    pitch = rng.uniform(0.0025, 0.006)
    cs = np.arange(-W / 2 + pitch / 2, W / 2, pitch)
    for cx in cs:
        for cy in cs:
            jx, jy = rng.uniform(-0.3, 0.3, 2) * pitch
            h, sg = (rng.uniform(0.0002, 0.0012), rng.uniform(0.0008, 0.0025))
            Z += h * np.exp(-((X - cx - jx) ** 2 + (Y - cy - jy) ** 2) / (2 * sg**2))
    Z[[0, -1], :] = 0.0
    Z[:, [0, -1]] = 0.0
    top = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    bot = np.stack([X.ravel(), Y.ravel(), np.full(k * k, -T)], 1)
    idx = np.arange(k * k).reshape(k, k)
    a, b, c, d = (idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel())
    ft = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    fb = ft[:, ::-1] + k * k
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    rn = np.roll(ring, -1)
    fs = np.concatenate([np.stack([ring, rn + k * k, rn], 1), np.stack([ring, ring + k * k, rn + k * k], 1)])
    mesh = trimesh.Trimesh(np.vstack([top, bot]), np.concatenate([ft, fb, fs]), process=True)
    trimesh.repair.fix_normals(mesh)
    return (np.asarray(mesh.vertices), np.asarray(mesh.faces), family)


class Torus:
    """A solid torus: a tube of radius r around a circle of radius R."""

    def __init__(self, center, axis, R, r):
        self.center = np.asarray(center, float)
        self.axis = unit(np.asarray(axis, float))
        self.R, self.r = (float(R), float(r))

    def query(self, x):
        p = np.asarray(x) - self.center
        h = p @ self.axis
        q = p - h[:, None] * self.axis
        rho = np.linalg.norm(q, axis=1)
        e = q / np.maximum(rho, 1e-300)[:, None]
        w = p - self.R * e
        dist = np.linalg.norm(w, axis=1)
        return (dist - self.r, w / np.maximum(dist, 1e-300)[:, None])

    def query_t(self, x):
        c = obstacles._t(self.center, x)
        a = obstacles._t(self.axis, x)
        p = x - c
        h = p @ a
        q = p - h[:, None] * a
        rho = torch.linalg.norm(q, dim=1)
        e = q / torch.clamp(rho, min=1e-300)[:, None]
        w = p - self.R * e
        dist = torch.linalg.norm(w, dim=1)
        return (dist - self.r, w / torch.clamp(dist, min=1e-300)[:, None])

    def mesh(self, sections=64, tube=24):
        m = trimesh.creation.torus(self.R, self.r, major_sections=sections, minor_sections=tube)
        z = np.array([0, 0, 1.0])
        v = np.cross(z, self.axis)
        s, cth = (np.linalg.norm(v), z @ self.axis)
        Rm = np.eye(3) if s < 1e-12 else Rotation.from_rotvec(v / s * np.arctan2(s, cth)).as_matrix()
        return (m.vertices @ Rm.T + self.center, m.faces)


def back_off(obj, x_skin, m, start_gap):
    """The least shift of the object away from the hand that leaves start_gap to the nearest skin."""

    def gap(s):
        return obj.query(x_skin - s * m)[0]

    lo, hi = (-0.002, 0.0)
    while gap(hi).min() < start_gap:
        hi = 2 * hi + 0.001
        if hi > 0.2:
            raise RuntimeError('object cannot be placed')
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if gap(mid).min() < start_gap:
            lo = mid
        else:
            hi = mid
    return (hi, int(np.argmin(gap(hi))))


class ShiftedObstacle:
    """An obstacle translated by shift."""

    def __init__(self, base, shift):
        self.base, self.shift = (base, np.asarray(shift, float))

    def query(self, x):
        return self.base.query(np.asarray(x) - self.shift)

    def query_t(self, x):
        return self.base.query_t(x - obstacles._t(self.shift, x))

    def mesh(self, *a, **k):
        v, f = self.base.mesh(*a, **k)
        return (v + self.shift, f)


def object_from_spec(spec, arrays=None):
    """The obstacle of a recorded contact from its specification (and arrays, for procedural meshes)."""
    k = spec['kind']
    if k == 'mesh':
        base = obstacles.GridSDF.from_mesh(
            np.asarray(arrays['object_vertices'], float),
            np.asarray(arrays['object_faces']),
            spacing=spec['spacing'],
            pad=spec['pad'],
            bounds=np.asarray(spec['bounds']) if spec.get('bounds') is not None else None,
            nsamples=spec.get('nsamples', 1),
        )
    elif k == 'plane':
        base = obstacles.Plane(spec['point'], spec['normal'])
    elif k == 'sphere':
        base = obstacles.Sphere(spec['center'], spec['radius'])
    elif k == 'capsule':
        base = obstacles.Capsule(spec['a'], spec['b'], spec['radius'])
    elif k == 'box':
        base = obstacles.RoundedBox(spec['center'], spec['half'], np.asarray(spec['R']), spec['round_r'])
    elif k == 'torus':
        base = Torus(spec['center'], spec['axis'], spec['R'], spec['r'])
    elif k == 'grid':
        from fulldexart.hand_simulation.deformable_hand.settle import _Mirrored, _Scaled

        base = obstacles.GridSDF(
            np.asarray(spec['origin'], float), float(spec['spacing']), np.asarray(arrays['object_grid'], float)
        )
        if spec.get('mirror'):
            base = _Mirrored(base)
        if float(spec.get('scale', 1.0)) != 1.0:
            base = _Scaled(base, np.asarray(spec['center'], float), float(spec['scale']))
    else:
        raise ValueError(k)
    return ShiftedObstacle(base, spec.get('shift', [0.0, 0.0, 0.0]))


def tissue_thickness(hr, pose, site_x):
    """The tissue depth under a site, down to the bone."""
    bone = hr.model.node_kind == 2
    d, _ = cKDTree(pose.x[bone]).query(site_x)
    return float(d)


def plan_motion(rng, m, depth_max):
    """The phases of a contact after the press: slides, rolls, twists and a release."""
    e1, e2 = tangent_basis(m)
    phases = []
    pool = ['slide', 'roll', 'twist']
    first = rng.choice(pool + ['none'], p=[0.4, 0.3, 0.2, 0.1])
    seq = [] if first == 'none' else [str(first)]
    if seq and rng.random() < 0.4:
        rest = [p for p in pool if p != seq[0]]
        seq.append(str(rng.choice(rest)))
    for name in seq:
        ang = rng.uniform(0, 2 * np.pi)
        tdir = np.cos(ang) * e1 + np.sin(ang) * e2
        if name == 'slide':
            phases.append(('slide', dict(dir=tdir, dist=float(rng.uniform(0.001, 0.005)))))
        elif name == 'roll':
            phases.append(('roll', dict(axis=tdir, deg=float(rng.uniform(5, 20) * rng.choice([-1, 1])))))
        else:
            phases.append(('twist', dict(axis=m, deg=float(rng.uniform(5, 25) * rng.choice([-1, 1])))))
    if rng.random() < 0.3:
        phases.append(('release', {}))
    return phases


def planned_poses(m, depth, phases, centre, pivot):
    """The object's poses along the planned motion at a press depth."""
    out = [(np.eye(3), d * m) for d in np.linspace(0, depth, 6)]
    R, t = (np.eye(3), depth * m)
    for name, p in phases:
        if name == 'slide':
            for s in np.linspace(0, p['dist'], 6)[1:]:
                out.append((R, t + s * p['dir']))
            t = t + p['dist'] * p['dir']
        elif name in ('roll', 'twist'):
            for a in np.linspace(0, p['deg'], 6)[1:]:
                Ra = Rotation.from_rotvec(np.radians(a) * p['axis']).as_matrix() @ R
                out.append((Ra, rot_t(Ra, R, t, centre, pivot)))
            Rn = Rotation.from_rotvec(np.radians(p['deg']) * p['axis']).as_matrix() @ R
            t = rot_t(Rn, R, t, centre, pivot)
            R = Rn
    return out


def rot_t(R_new, R_old, t_old, centre, pivot):
    X_c = R_old.T @ (centre - pivot - t_old) + pivot
    return centre - R_new @ (X_c - pivot) - pivot


def recovered_pressure(x, f, A, radius=0.0005):
    """The contact pressure at nodes from their forces and areas, averaged over a small radius."""
    out = np.zeros(len(x))
    on = np.flatnonzero(f > 0)
    if not len(on):
        return out
    tree = cKDTree(x)
    D = cKDTree(x[on]).sparse_distance_matrix(tree, 3 * radius, output_type='coo_matrix')
    w = np.exp(-0.5 * (D.data / radius) ** 2)
    num = np.bincount(D.row, weights=w * f[D.col], minlength=len(on))
    den = np.bincount(D.row, weights=w * A[D.col], minlength=len(on))
    out[on] = num / np.maximum(den, 1e-30)
    return out


def run_case(hr, case, seed, objects=None):
    """One training contact: drawn, posed, pressed and moved with the finite element model; its record."""
    rng = np.random.default_rng([seed, case])
    tic0 = time.perf_counter()
    m_ = hr.model
    flex = sample_pose(rng)
    pose = hr.pose(flex)
    ok = site_candidates(hr, pose)
    x_skin = pose.x[: m_.n_skin]
    meta = dict(case=case, seed=seed, generator=GENERATOR, flex={k: list(v) for k, v in flex.items()})
    for attempt in range(24):
        if attempt % 12 == 0:
            joint, side_k = sample_category(hr, rng, ok)
            side = SIDES[side_k]
        sv = sample_vertex(hr, rng, ok, joint, side_k)
        site = x_skin[sv]
        n_s = pose.skin_normals[sv]
        tilt = np.radians(rng.uniform(0, 35))
        e1, e2 = tangent_basis(n_s)
        az = rng.uniform(0, 2 * np.pi)
        m = unit(np.cos(tilt) * n_s + np.sin(tilt) * (np.cos(az) * e1 + np.sin(az) * e2))
        weights = OBJECT_WEIGHT if objects is None else {k: 1.0 for k in objects}
        kinds = list(weights)
        kind = str(rng.choice(kinds, p=np.array([weights[k] for k in kinds]) / sum(weights.values())))
        obj0, spec = make_object(kind, rng, site, m)
        dhat = hr.contact['dhat']
        try:
            shift, first = back_off(obj0, x_skin, m, 0.5 * dhat)
        except RuntimeError:
            continue
        if not ok[first] or (kind != 'plane' and np.linalg.norm(x_skin[first] - site) > 0.004):
            continue
        break
    else:
        raise RuntimeError('no reachable site in 24 draws')
    obj = ShiftedObstacle(obj0, shift * m)
    spec['shift'] = (shift * m).tolist()
    obj_mesh = spec.pop('_mesh', None)
    mu = float(rng.uniform(*MU_RANGE))
    part = 'palm' if joint in (0, 13) else 'finger'
    f_target = float(np.exp(rng.uniform(*np.log(FORCE_RANGE[part]))))
    thick = tissue_thickness(hr, pose, x_skin[first])
    depth_max = float(min(0.75 * thick, 0.006))
    phases = plan_motion(rng, m, depth_max)
    pivot = x_skin[first].copy()
    for _ in range(4):
        zone = np.zeros(m_.n_skin, bool)
        for R, t in planned_poses(m, depth_max, phases, pivot, pivot):
            xs = (x_skin - pivot) @ R.T + pivot + t
            zone |= obj.query(xs)[0] < 0.0003
        el, segs = hr.segments(pose, x_skin[zone])
        if el.sum() <= MAX_TETS:
            break
        depth_max *= 0.6
    vol = hr.volume(pose, el)
    t_region = time.perf_counter() - tic0
    solver = hr.solver(vol, obj, mu=mu, pivot=pivot)
    _LIVE.append(solver)
    t_setup = time.perf_counter() - tic0
    gid = vol.meta['global_ids']
    free = np.flatnonzero(~vol.rigid)
    cid = solver.contact.ids
    free_glob = np.zeros(len(m_.nodes), bool)
    free_glob[gid[free]] = True
    rigid_skin = np.flatnonzero(~free_glob[: m_.n_skin])
    nk = vol.meta['node_kind']
    cut = np.flatnonzero(vol.rigid & (nk != 2) & (nk != 3))
    cut_tree = cKDTree(vol.X[cut]) if len(cut) else None
    meta.update(
        site=dict(
            drawn_vertex=sv,
            joint=joint,
            joint_name=JOINT_NAMES[joint],
            side=side,
            contact_vertex=first,
            contact_joint=int(hr.skin_label[first]),
            contact_side=SIDES[int(hr.skin_side[first])],
            approach=m.tolist(),
            tilt_deg=float(np.degrees(tilt)),
            tissue_mm=thick * 1000.0,
        ),
        object=spec,
        mu=mu,
        force_target=f_target,
        depth_max=depth_max,
        phases=[(n, {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in p.items()}) for n, p in phases],
        pivot=pivot.tolist(),
        region=dict(
            mode='segments',
            segments=segs,
            nodes=int(len(gid)),
            tets=int(len(vol.tets)),
            free=int(len(free)),
            contact=int(len(cid)),
            zone_vertices=int(zone.sum()),
            dropped_inverted=vol.meta['dropped_inverted_elements'],
        ),
    )
    print(
        f"case {case}: {JOINT_NAMES[joint]}/{side} -> {JOINT_NAMES[int(hr.skin_label[first])]}/{SIDES[int(hr.skin_side[first])]}, {kind} {spec.get('mode', '')}, mu {mu:.2f}, target {f_target:.2f} N, depth max {depth_max * 1000.0:.2f} mm, phases {[p[0] for p in phases]}; region {len(vol.tets)} tets, {len(cid)} candidates (setup {t_setup:.1f} s)",
        flush=True,
    )
    st = State(x=vol.X.copy(), t=np.zeros(3), R=np.eye(3))
    hist = [(np.eye(3), np.zeros(3), st)]
    rec = dict(R=[], t=[], u=[], fn=[], ft=[], slip=[])
    steps = []
    A = solver.contact.area
    stop = None

    def solve(R, t, phase, extra):
        nonlocal st, hist, stop
        tic = time.perf_counter()
        guess = pose_predictor(solver, hist, R, t)
        try:
            new = solver.solve_step(
                st,
                R,
                load=np.zeros(3),
                fixed_t_mask=np.array([True, True, True]),
                t_target=t,
                guess=guess,
                max_iter=hr.contact['max_iter'],
                tol=1e-08,
                lagging=0,
            )
        except RuntimeError as e:
            stop = f'{phase}: solver error {e}'
            return False
        sec = time.perf_counter() - tic
        if not new.info['converged']:
            stop = f'{phase}: not converged'
            return False
        xr = (x_skin[rigid_skin] - pivot) @ R.T + pivot + t
        pen = obj.query(xr)[0].min() if len(rigid_skin) else np.inf
        if pen < 0:
            stop = f'{phase}: rigid skin {pen * 1000000.0:.0f} um inside the object'
            return False
        st = new
        hist = hist[-1:] + [(np.asarray(R, float).copy(), np.asarray(t, float).copy(), st)]
        fv = solver.contact_force_vectors(st)
        ft = st.ft if st.ft is not None else np.zeros_like(fv)
        if ft.shape[1] == 2:
            ft = np.c_[ft, np.zeros(len(ft))]
        xc = st.x[cid]
        pn = np.linalg.norm(fv, axis=1)
        p_rec = recovered_pressure(xc, pn, A)
        on = p_rec > max(0.01 * p_rec.max(), 20.0) if p_rec.max() > 0 else np.zeros(len(A), bool)
        f_tot = (fv + ft).sum(0)
        torque = np.cross(xc - (pivot + t), fv + ft).sum(0)
        J = solver.element_J(st.x)
        if J.min() < J_BROKEN:
            stop = f'{phase}: element J {J.min():.2f}'
            return False
        near_cut = False
        if cut_tree is not None and on.any():
            dcut, _ = cut_tree.query(vol.X[cid[on]])
            near_cut = bool(dcut.min() < 0.002)
        Rt = np.asarray(R, float).T
        rec['R'].append(np.asarray(R, float))
        rec['t'].append(np.asarray(t, float))
        rec['u'].append(((st.x[free] - pivot - t) @ Rt.T + pivot - vol.X[free]).astype(np.float32))
        rec['fn'].append((fv @ Rt.T).astype(np.float32))
        rec['ft'].append((ft @ Rt.T).astype(np.float32))
        rec['slip'].append((st.slip if st.slip is not None else np.zeros(len(cid))).astype(np.int8))
        steps.append(
            dict(
                phase=phase,
                **extra,
                force=(Rt @ f_tot).tolist(),
                normal_force=float(pn.sum()),
                torque=(Rt @ torque).tolist(),
                area_mm2=float(A[on].sum() * 1000000.0),
                peak_kpa=float(p_rec.max() / 1000.0),
                min_J=float(J.min()),
                near_cut=near_cut,
                iterations=int(st.info['iterations']),
                seconds=round(sec, 3),
            )
        )
        return True

    d = 0.0
    while d < depth_max - 1e-09 and len(steps) < MAX_STEPS:
        d = min(d + PRESS_STEP, depth_max)
        if not solve(np.eye(3), d * m, 'press', dict(depth=d)):
            break
        s = steps[-1]
        if np.asarray(s['force']) @ m <= -f_target or s['min_J'] < MIN_J:
            break
    if steps and stop is None:
        fn_last = np.linalg.norm(rec['fn'][-1], axis=1)
        centre_X = (vol.X[cid] * fn_last[:, None]).sum(0) / max(fn_last.sum(), 1e-30) if fn_last.sum() > 0 else pivot
        R, t = (np.eye(3), d * m)
        centre = centre_X + t
        for name, p in phases:
            if stop is not None or len(steps) >= MAX_STEPS:
                break
            if name == 'slide':
                n = max(1, int(np.ceil(p['dist'] / SLIDE_STEP)))
                t0 = t
                for k in range(1, n + 1):
                    t = t0 + p['dist'] * k / n * p['dir']
                    if not solve(R, t, 'slide', dict(slide_mm=p['dist'] * k / n * 1000.0)) or len(steps) >= MAX_STEPS:
                        break
                centre = centre + (t - t0)
            elif name in ('roll', 'twist'):
                step = ROLL_STEP if name == 'roll' else TWIST_STEP
                n = max(1, int(np.ceil(abs(p['deg']) / step)))
                R0, t0 = (R, t)
                for k in range(1, n + 1):
                    a = p['deg'] * k / n
                    Rk = Rotation.from_rotvec(np.radians(a) * np.asarray(p['axis'])).as_matrix() @ R0
                    tk = rot_t(Rk, R0, t0, centre, pivot)
                    if not solve(Rk, tk, name, dict(deg=a)):
                        break
                    R, t = (Rk, tk)
                    if len(steps) >= MAX_STEPS:
                        break
            elif name == 'release':
                depth_now = float(t @ m)
                n = max(1, int(np.ceil(depth_now / RELEASE_STEP)))
                t0 = t
                for k in range(1, n + 1):
                    t = t0 - depth_now * k / n * m
                    if not solve(R, t, 'release', dict(depth=depth_now * (1 - k / n))) or len(steps) >= MAX_STEPS:
                        break
    solver.release()
    meta.update(
        stop=stop,
        n_steps=len(steps),
        seconds=round(time.perf_counter() - tic0, 2),
        region_seconds=round(t_region, 2),
        setup_seconds=round(t_setup, 2),
        max_force=float(max([abs(np.asarray(s['force']) @ m) for s in steps], default=0.0)),
        near_cut_steps=int(sum((s['near_cut'] for s in steps))),
    )
    arrays = dict(
        global_ids=gid.astype(np.int32),
        global_elems=vol.meta['global_elems'].astype(np.int32),
        **{} if obj_mesh is None else dict(object_vertices=obj_mesh[0], object_faces=obj_mesh[1]),
        rigid=vol.rigid,
        contact_ids=cid.astype(np.int32),
        free_ids=free.astype(np.int32),
        X=vol.X.astype(np.float32),
        contact_area=A.astype(np.float32),
    )
    if steps:
        arrays.update(
            R=np.stack(rec['R']),
            t=np.stack(rec['t']),
            u=np.stack(rec['u']),
            fn=np.stack(rec['fn']),
            ft=np.stack(rec['ft']),
            slip=np.stack(rec['slip']),
        )
    return (meta, steps, arrays)


_LIVE = []


def release_gpu():
    """Frees the solvers of finished contacts and the GPU memory they hold."""
    while _LIVE:
        _LIVE.pop().release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def claim(out, case, stale=1200.0):
    """Claims a contact for this worker (an exclusive file); a claim older than stale seconds is taken over."""
    c = out / f'case{case:06d}.claim'
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{os.getpid()} {time.time():.0f}\n'.encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - c.stat().st_mtime < stale:
                    return False
                c.unlink()
            except FileNotFoundError:
                pass
    return False
