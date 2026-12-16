"""Part-split episodes: the geometry of an object whose grasp spans a held base and an actuated part, and the scene steps of such an episode.

A part-split grasp holds the base with some digits and drives the actuated part's joint with others. The plan's steps share what is here:
signed-distance fields of the base and of the actuated part at rest, the hand's forward model and pad regions, the drive patch (the surface
a pad moves the joint from), the reaction surface, the touch, penetration and opposition terms of the template refit, and the measures of
a placed hand (contact report, carrying capacity, the drive over the joint's travel). The scene steps place the template on the episode
(stage-3 placement), write the stage-2 body seed and rank the stances.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF
import trimesh
from scipy.spatial.transform import Rotation as R

from fulldexart import paths
from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
from fulldexart.grasp_synthesis.grasp_taxonomy import mano_prior as MP

FINGER_REGIONS = dict(thumb=(0, 1, 2), index=(3, 4, 5), middle=(6, 7, 8), ring=(9, 10, 11), little=(12, 13, 14), palm=(15, 16))
# MANO hand_pose joint order: index(0-2) middle(3-5) little(6-8) ring(9-11) thumb(12-14)
POSE_JOINTS = dict(index=(0, 1, 2), middle=(3, 4, 5), little=(6, 7, 8), ring=(9, 10, 11), thumb=(12, 13, 14))
TIP = dict(thumb=744, index=320, middle=444, ring=555, little=672)
SEGNAME = {0: 'thumb proximal', 1: 'thumb middle', 2: 'thumb distal', 3: 'index proximal', 4: 'index middle', 5: 'index distal', 6: 'middle proximal',
           7: 'middle middle', 8: 'middle distal', 9: 'ring proximal', 10: 'ring middle', 11: 'ring distal', 12: 'little proximal', 13: 'little middle',
           14: 'little distal', 15: 'palm', 16: 'palm heel'}
_HAND = {}


def mano_faces():
    """The right MANO hand's triangles."""
    if 'faces' not in _HAND:
        _HAND['faces'] = K.mano_faces(dict(is_rhand=True))
    return _HAND['faces']


def region_of_vertex():
    """The hand region (0-16) of each MANO vertex."""
    if 'rov' not in _HAND:
        _HAND['rov'] = np.asarray(HR.region_of_vertex())
    return _HAND['rov']


def meshes_root():
    """The processed Artiverse meshes."""
    return Path(paths.get('artiverse')) / 'meshes_processed'


# ---- signed-distance fields

def field_from_mesh(V, F, lo, hi, spacing, device='cpu', thin_mm=0.):
    """Signed distance grid of a triangle soup: unsigned distance, the sign by a 6-connected flood fill from the box faces through the cells
    farther than 0.6 spacing from the surface (no ray parity, so open shells read as surfaces). thin_mm > 0 gives cells of a thin shell that
    lie outside every inside region a signed distance thin_mm below their unsigned one."""
    import open3d as o3d
    from scipy import ndimage
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    c = 0.5 * (lo + hi)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((V - c).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    ax = [lo[i] + spacing * np.arange(n[i]) for i in range(3)]
    udf = np.empty(n, np.float32)
    for i in range(n[0]):
        P = np.stack(np.meshgrid([ax[0][i]], ax[1], ax[2], indexing='ij'), -1).reshape(-1, 3)
        udf[i] = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().reshape(n[1], n[2])
    band = udf < 0.6 * spacing
    lab, nl = ndimage.label(~band)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    outside = np.isin(lab, edge[edge > 0])
    inside = (~band) & (~outside)
    _, idx = ndimage.distance_transform_edt(band, return_indices=True)
    side_in = inside[idx[0], idx[1], idx[2]]
    vals = np.where(side_in, -udf, udf).astype(np.float32)
    if thin_mm > 0:
        k_ = int(np.ceil(thin_mm * 1e-3 / spacing)) + 1
        near_in = ndimage.binary_dilation(inside, iterations=k_) if inside.any() else np.zeros_like(inside)
        thin_cell = band & ~near_in
        if thin_cell.any():
            ib = ndimage.distance_transform_edt(~band, return_distances=False, return_indices=True)
            tn = thin_cell[ib[0], ib[1], ib[2]] & (vals >= 0)
            vals = np.where(tn, udf - thin_mm * 1e-3, vals).astype(np.float32)
    return Field(lo, spacing, vals, device)


class Field:
    """Trilinear signed-distance grid, differentiable in the query points; outside the box the distance to the box is added."""

    def __init__(self, origin, spacing, values, device='cpu'):
        self.o = torch.as_tensor(np.asarray(origin, np.float32), device=device)
        self.h = float(spacing)
        self.v = torch.as_tensor(np.asarray(values, np.float32), device=device)
        self.n = torch.tensor(self.v.shape, device=device, dtype=torch.float32)
        self.vol = self.v.permute(2, 1, 0)[None, None].contiguous()       # (1, 1, D=z, H=y, W=x)
        self.np = (np.asarray(origin, float), float(spacing), np.asarray(values, np.float32))

    def __call__(self, x):
        u = (x - self.o) / self.h                                        # cell coordinates
        uc = torch.minimum(torch.maximum(u, torch.zeros_like(u)), self.n - 1)
        over = ((u - uc) * self.h).norm(dim=-1)
        g = 2 * uc / (self.n - 1) - 1
        d = TF.grid_sample(self.vol, g.reshape(1, -1, 1, 1, 3), mode='bilinear', padding_mode='border', align_corners=True).reshape(-1)
        return d + over

    def grad(self, x, h=None):
        h = 1.0 * self.h if h is None else h
        E = torch.eye(3, device=x.device, dtype=x.dtype) * h
        gs = [(self(x + E[i]) - self(x - E[i])) / (2 * h) for i in range(3)]
        g = torch.stack(gs, -1)
        return g / g.norm(dim=-1, keepdim=True).clamp_min(1e-9)


class Union:
    """The union of fields: the smallest distance."""

    def __init__(self, *fs):
        self.fs = fs

    def __call__(self, x):
        d = self.fs[0](x)
        for f in self.fs[1:]:
            d = torch.minimum(d, f(x))
        return d


class Shifted:
    """A field read at x + off: the object as seen by a hand that has moved by off."""

    def __init__(self, f, off, device='cpu'):
        self.f, self.off = f, torch.tensor(np.asarray(off), dtype=torch.float32, device=device)

    def __call__(self, x):
        return self.f(x + self.off)


# ---- the hand

def rest_normals(device='cpu'):
    """Vertex normals of the flat right hand, and the palmar direction (from the palm region: the side the fingers curl to)."""
    p = dict(betas=np.zeros(10, np.float32), global_orient=np.zeros(3, np.float32), hand_pose=np.zeros(45, np.float32),
             transl=np.zeros(3, np.float32), scale=1., is_rhand=True)
    with torch.no_grad():
        V, J = K.mano_forward(p, device)
    V = V.detach().cpu().numpy().reshape(-1, 3); J = J.detach().cpu().numpy().reshape(-1, 3)
    m = trimesh.Trimesh(V, K.mano_faces(p), process=False)
    N = np.asarray(m.vertex_normals)
    # the fingers flex toward the palm: bend the index MCP about its flexion axis and see where the tip goes
    p2 = dict(p); hp = np.zeros(45, np.float32); ax = K.default_flex_axis('Index')
    hp[0:3] = np.asarray(ax, np.float32) * 0.6
    p2['hand_pose'] = hp
    with torch.no_grad():
        V2, _ = K.mano_forward(p2, device)
    V2 = V2.detach().cpu().numpy().reshape(-1, 3)
    rov = np.asarray(HR.region_of_vertex())
    tip = np.flatnonzero(rov == 5)
    d = (V2[tip] - V[tip]).mean(0)
    finger = (J[3] - J[1]) / np.linalg.norm(J[3] - J[1])       # along the index
    d = d - (d @ finger) * finger
    pal = d / np.linalg.norm(d)
    return V, N, pal, rov


_PAD = {}


def pad_vertices(side_cos=0.25):
    """Per hand region the palmar vertices (flat-hand normal within the palmar half space)."""
    if 'r' not in _PAD:
        V, N, pal, rov = rest_normals()
        _PAD['r'] = {int(r): np.flatnonzero((rov == r) & ((N @ pal) > side_cos)) for r in range(17)}
        _PAD['pal'] = pal
    return _PAD['r']


def pad_core(r, frac=.4):
    """The middle of a pad: the palmar vertices of region r nearest their centroid (rest hand)."""
    Vr, _ = mano(np.zeros(10, np.float32), np.zeros(3, np.float32), np.zeros(45, np.float32))
    idx = pad_vertices()[int(r)]
    d = np.linalg.norm(Vr[idx] - Vr[idx].mean(0), axis=1)
    return idx[np.argsort(d)[:max(3, int(frac * len(idx)))]]


def mano(betas, go, hp, tr=None, is_r=True):
    """MANO vertices and joints of a hand (no gradient)."""
    with torch.no_grad():
        V, J = K.mano_forward(dict(betas=np.asarray(betas, np.float32), global_orient=np.asarray(go, np.float32), hand_pose=np.asarray(hp, np.float32),
                                   transl=np.zeros(3, np.float32) if tr is None else np.asarray(tr, np.float32), scale=1., is_rhand=is_r), 'cpu')
    return V.numpy().reshape(-1, 3).astype(float), J.numpy().reshape(-1, 3).astype(float)


def forward_for(betas):
    """The differentiable forward model of a right hand of shape betas: (go, hp, tr) -> (vertices, joints)."""
    def fwd(go, hp, tr):
        V, J = K.mano_forward(dict(betas=betas, global_orient=go, hand_pose=hp, transl=tr, scale=1., is_rhand=True), 'cpu')
        return V.reshape(-1, 3), J.reshape(-1, 3)
    return fwd


def softmin_sq(d, tau):
    """Soft minimum of squared distances."""
    q = (d * d) / tau
    return -tau * torch.logsumexp(-q, 0)


def opposition_cos(field, V, a_idx, b_idx, tau=1e-3):
    """Cosine between the contact normals of the closest vertices of two vertex sets (weighted by closeness)."""
    def n_of(idx):
        x = V[idx]
        d = field(x).detach()
        w = torch.softmax(-(d * d) / (tau ** 2), 0)
        return (field.grad(x) * w[:, None]).sum(0)
    a, b = n_of(a_idx), n_of(b_idx)
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-9)


def fit(forward, go0, tr0, hp0, touches, pen_field, steps=500, lr=8e-3, w_pen=4e3, pen_eps=4e-4, w_prior=2e-5, w_keep=1e-3, keep_weights=None,
        oppositions=(), device='cpu', freeze_root=False, extra=None, root_lr=None, pen_faces=None):
    """Minimise the touch terms (dict(field, idx (LongTensor), w, tau_mm)), the hand's penetration of pen_field, the MANO pose prior and the
    distance to the start pose. Returns (go, tr, hp, last terms) of the lowest total."""
    go = torch.tensor(np.asarray(go0, np.float32), device=device, requires_grad=not freeze_root)
    tr = torch.tensor(np.asarray(tr0, np.float32), device=device, requires_grad=not freeze_root)
    hp = torch.tensor(np.asarray(hp0, np.float32), device=device, requires_grad=True)
    hpr = torch.tensor(np.asarray(hp0, np.float32), device=device)
    kw = torch.ones(45, device=device) if keep_weights is None else torch.as_tensor(np.asarray(keep_weights, np.float32), device=device)
    groups = [dict(params=[hp], lr=lr)]
    if not freeze_root:
        groups += [dict(params=[go], lr=(root_lr or lr) * 1.0), dict(params=[tr], lr=(root_lr or lr) * 0.15)]
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    best = None
    for it in range(steps):
        opt.zero_grad()
        V, J = forward(go, hp, tr)
        L = {}
        tl = 0.
        for t in touches:
            d = t['field'](V[t['idx']])
            tau = (t.get('tau_mm', 2.0) * 1e-3) ** 2
            s = softmin_sq(d, tau)
            tl = tl + t['w'] * s
        L['touch'] = tl * 1e6
        dp = pen_field(V)
        L['pen'] = w_pen * (torch.relu(-dp - pen_eps) ** 2).sum() * 1e3
        if pen_faces is not None:                    # the skin between the vertices too: sharp object edges otherwise slip into the hand between them
            Fc = V[pen_faces].mean(1)
            L['pen'] = L['pen'] + w_pen * (torch.relu(-pen_field(Fc) - pen_eps) ** 2).sum() * 1e3
        L['prior'] = w_prior * MP.pose_prior(hp) * 1e6
        L['keep'] = w_keep * (kw * (hp - hpr) ** 2).sum() * 1e3
        for o in oppositions:
            c = opposition_cos(o['field'], V, o['a'], o['b'])
            L['opp'] = L.get('opp', 0.) + o['w'] * (1. + c) * 1e3
        if extra is not None:
            L['extra'] = extra(V, J, go, hp, tr)
        tot = sum(L.values())
        tot.backward()
        opt.step(); sched.step()
        v = float(tot.detach())
        if best is None or v < best[0]:
            best = (v, go.detach().clone(), tr.detach().clone(), hp.detach().clone(), {k: float(x.detach()) if torch.is_tensor(x) else float(x) for k, x in L.items()})
    return best[1].cpu().numpy(), best[2].cpu().numpy(), best[3].cpu().numpy(), best[4]


ACTUATED = dict(spray_bottle='handle', aerosol_can='head')      # the actuated part's label per category


def hand_params(z):
    """The last hand of a grasp optimization (joint_grasp_trace.npz arrays) as forward-model parameters: (params, global orient, hand pose, translation)."""
    go = np.asarray(z['hand_global_orient'][-1], np.float32); hp0 = np.asarray(z['hand_pose'][-1], np.float32); tr = np.asarray(z['hand_transl'][-1], np.float32)
    nat = json.loads(str(z['native_smplx_hand_json'])); is_r = bool(z['hand_is_rhand'])
    prm = dict(betas=np.asarray(z['hand_betas'], np.float32), global_orient=go, hand_pose=hp0, transl=tr, scale=float(z.get('hand_scale', 1.)), is_rhand=is_r)
    if nat:
        prm['native_smplx_hand'] = nat
    return prm, go, hp0, tr


def held_parts(episode_dir, fit_dir):
    """An optimized held grasp and the asset around it: the optimization's arrays, the object's world matrix, the parts' fields at rest in a box around
    the hand (1 mm cells) and the drive patch."""
    from fulldexart.scene import episode_object as EO
    E_ = Path(episode_dir)
    idn = json.loads((E_ / 'episode_identity.json').read_text(encoding='utf-8'))
    cat, src, model = idn['category'], idn.get('asset_source'), idn['model_id']
    spec = json.loads((E_ / 'stage3/hold_spec.json').read_text(encoding='utf-8'))
    drive = spec['drive_groups']
    z = dict(np.load(Path(fit_dir) / 'joint_grasp_trace.npz', allow_pickle=True))
    Vw0 = np.asarray(z['hand_vertices'][-1], float)
    Mo = np.asarray(EO.object_world_matrix(E_)[0], float); Moi = np.linalg.inv(Mo)
    A = asset(cat, src, model[:8])
    Vl0 = Vw0 @ Moi[:3, :3].T + Moi[:3, 3]
    box = (Vl0.min(0) - .06, Vl0.max(0) + .06)
    P = bind_parts(A, ACTUATED[cat], spacing=.001, hand_box=box)
    D = drive_patch(P, n_fingers=len(drive))
    return dict(E=E_, cat=cat, src=src, model=model, spec=spec, drive=drive, z=z, Mo=Mo, Moi=Moi, A=A, P=P, D=D)


# ---- the asset

def load_asset(category, source, model):
    """Parts of an Artiverse asset in its own frame (Y up, metres): {pid: (V, F)}, labels, articulations."""
    from fulldexart.scene import interaction_heuristics as H
    from fulldexart.scene import segmented_glb
    d = meshes_root() / category / source / model
    labels, _ = H.semantic_parts(d, model)
    g = segmented_glb.load(d / f'{model}.segmented.glb')
    V = np.asarray(g.vertices, float); F = np.asarray(g.faces, int); seg = np.asarray(g.segmentation_map, int)
    parts = {}
    for pid in np.unique(seg):
        if pid >= 10000:
            continue
        f = F[seg == pid]
        u, inv = np.unique(f, return_inverse=True)
        parts[int(pid)] = (V[u], inv.reshape(-1, 3))
    arts = json.loads((d / f'{model}.verified.articulations.json').read_text(encoding='utf-8')).get('articulations') or []
    return parts, {int(k): v for k, v in labels.items()}, arts


def asset(cat, source, prefix):
    """The asset whose model id starts with prefix: its parts, labels, articulations and the label -> pid map."""
    model = next(p.name for p in (meshes_root() / cat / source).iterdir() if p.name.startswith(prefix))
    parts, labels, arts = load_asset(cat, source, model)
    return dict(cat=cat, source=source, model=model, parts=parts, labels=labels, arts=arts, inv={v: k for k, v in labels.items() if k in parts})


def merge(parts, pids):
    """One mesh of the parts pids."""
    V, F, n = [], [], 0
    for p in pids:
        v, f = parts[p]
        V.append(v); F.append(f + n); n += len(v)
    return np.concatenate(V), np.concatenate(F)


def rot_about(axis, point, ang):
    """The rotation by ang about the axis through point, as (R, t): x -> R x + t."""
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    Rm = R.from_rotvec(ang * a).as_matrix()
    p = np.asarray(point, float)
    return Rm, p - Rm @ p


def bind_parts(A, act_label, spacing=.001, device='cpu', hand_box=None):
    """Fields of the asset at the task's rest state (asset frame): the actuated part (its children with it) at range_min, and the base."""
    from fulldexart.scene.part_tree import articulation_tree
    parts, inv, arts = A['parts'], A['inv'], A['arts']
    act = inv[act_label]
    moving = {act}
    pa = articulation_tree(meshes_root() / A['cat'] / A['source'] / A['model'], A['model']) or {}
    for k, v in (pa.items() if isinstance(pa, dict) else []):
        if v is not None and int(v) == act and int(k) in parts:
            moving.add(int(k))
    a = next(x for x in arts if x['pid'] == act and x['type'] in ('revolute', 'prismatic', 'cylindrical'))
    ax = np.asarray(a.get('axis') or [0, -1, 0], float); ax /= np.linalg.norm(ax)
    org = np.asarray(a.get('origin') or [0, 0, 0], float)
    if a['type'] == 'cylindrical':
        kind, lo, hi = 'prismatic', float(a.get('transRangeMin') or 0.), float(a.get('transRangeMax') or 0.)
    else:
        kind, lo, hi = a['type'], float(a.get('rangeMin') or 0.), float(a.get('rangeMax') or 0.)
    base = [p for p in parts if p not in moving]
    Vb, Fb = merge(parts, base); Va, Fa = merge(parts, sorted(moving))
    if kind == 'revolute':
        Rm, t = rot_about(ax, org, lo)
    else:
        Rm, t = np.eye(3), lo * ax
    Va = Va @ Rm.T + t
    lo3 = np.minimum(Vb.min(0), Va.min(0)) - .12; hi3 = np.maximum(Vb.max(0), Va.max(0)) + .12
    if hand_box is not None:
        lo3 = np.maximum(lo3, hand_box[0]); hi3 = np.minimum(hi3, hand_box[1])
    fb = field_from_mesh(Vb, Fb, lo3, hi3, spacing, device, thin_mm=2.); fa = field_from_mesh(Va, Fa, lo3, hi3, spacing, device, thin_mm=1.5)
    return dict(base=base, moving=sorted(moving), Vb=Vb, Fb=Fb, Va=Va, Fa=Fa, fb=fb, fa=fa, kind=kind, lo=lo, hi=hi, axis=ax, origin=org, box=(lo3, hi3), h=spacing, joint=a)


def drive_patch(P, cos=.5, device='cpu', spacing=None, lever_cap=.045, n_fingers=1):
    """The surface of the actuated part a pad drives it from: outward normal against the joint's motion at q increasing, oriented by the
    field. On a lever the pad sits across the middle of the lever's width (a pad wider than the trigger still centres on it) where the lever
    arm is long, not by the pivot: lever within 14 mm (22 mm for two pads) of min(lever_cap, 0.8 x the patch's largest lever); lever_cap =
    the 40-45 mm the trigger force data is measured at. On a press, the surface near the axis of what is pressed."""
    Va, Fa = P['Va'], P['Fa']
    Vs, Fs = trimesh.remesh.subdivide_to_size(Va, Fa, max_edge=.004, max_iter=8)
    m = trimesh.Trimesh(Vs, Fs, process=False)
    fn, fc, area = m.face_normals, m.triangles_center, m.area_faces
    x = torch.tensor(fc, dtype=torch.float32, device=device)
    g = P['fa'].grad(x, h=.003).cpu().numpy()
    fn = np.where(((fn * g).sum(1) < -.3)[:, None], -fn, fn)
    if P['kind'] == 'revolute':
        vel = np.cross(P['axis'], fc - P['origin']); lever = np.linalg.norm(vel, axis=1)
        vel = vel / np.maximum(lever[:, None], 1e-9)
    else:
        vel = np.tile(P['axis'], (len(fc), 1)); lever = np.ones(len(fc))
    sel = (fn * vel).sum(1) < -cos
    Lstar = None
    if P['kind'] == 'revolute' and sel.any():
        s_ = fc @ P['axis']
        w_ = float(np.ptp(s_[sel]))
        mid = float(np.median(s_[sel]))
        k = sel & (np.abs(s_ - mid) < max(.3 * w_, .002))
        if k.sum() >= 6:
            sel = k
        Lmax = float(lever[sel].max())
        Lstar = min(lever_cap, .8 * Lmax)
        k = sel & (np.abs(lever - Lstar) < (.014 if n_fingers == 1 else .022)) & (lever < Lmax - .011)     # a whole pad on the lever: its centre stays half a pad from the end
        if k.sum() >= 8:
            sel = k
    elif sel.any():
        # a press: near the axis of what is pressed, so the push line stays central (and inside the footprint)
        cxy = (fc[sel] * area[sel, None]).sum(0) / area[sel].sum()
        rr = np.linalg.norm(np.cross(fc - cxy, P['axis']), axis=1)
        k = sel & (rr < max(.45 * float(rr[sel].max()), .004))
        if k.sum() >= 6:
            sel = k
    lo3, hi3 = P['box']
    f = field_from_mesh(Vs, Fs[sel], lo3, hi3, spacing or P['h'], device)
    return dict(sel=sel, fn=fn, fc=fc, area=area, vel=vel, lever=lever, field=f, lever_target=Lstar)


def reaction_patch(P, D, lo=-.033, hi=.009, reach=.11, cos=.5, device='cpu', spacing=None, up=np.array([0, 1., 0])):
    """Where the hold pushes back: the base surface facing along the pull, in the band of heights real hands use. Real spray grasps (50,
    frame toward the pad) all touch a rear-facing surface, by the palm in 33 and the thumb's middle segment in 31; its median height is
    18 mm below the index pad (middle half -33 to -6) and its top level with the pad (middle half -8 to +9); lo, hi = those outer quartiles.
    None when nothing faces that way in reach."""
    sel = D['sel']; w = D['area'][sel]
    p = (D['fc'][sel] * w[:, None]).sum(0) / w.sum()
    v = (D['vel'][sel] * w[:, None]).sum(0); v = v - (v @ up) * up; v = v / np.linalg.norm(v)
    Vs, Fs = trimesh.remesh.subdivide_to_size(P['Vb'], P['Fb'], max_edge=.004, max_iter=8)
    m = trimesh.Trimesh(Vs, Fs, process=False)
    fn, fc = m.face_normals, m.triangles_center
    g = P['fb'].grad(torch.tensor(fc, dtype=torch.float32, device=device), h=.003).cpu().numpy()
    fn = np.where(((fn * g).sum(1) < -.3)[:, None], -fn, fn)
    r = fc - p
    along, h = r @ v, r @ up
    k = ((fn @ v) > cos) & (along > 0) & (along < reach) & (h > lo) & (h < hi)
    if k.sum() < 6:
        return None
    lo3, hi3 = P['box']
    return dict(field=field_from_mesh(Vs, Fs[k], lo3, hi3, spacing or P['h'], device), n=int(k.sum()), p=p, v=v, along=float(np.median(along[k])))


def asset_frame(P, D, up=np.array([0, 1., 0])):
    """The asset's frame for a template placement (columns forward, left, up): forward from the base's axis (at the drive point's height)
    toward the drive point. Returns (frame, axis point, drive point)."""
    sel = D['sel']
    w = D['area'][sel]
    p = (D['fc'][sel] * w[:, None]).sum(0) / w.sum()
    Bs = trimesh.sample.sample_surface(trimesh.Trimesh(P['Vb'], P['Fb'], process=False), 50000, seed=0)[0]
    sl = Bs[np.abs(Bs[:, 1] - (p[1] - .02)) < .006]
    c = .5 * (sl.min(0) + sl.max(0)) if len(sl) > 10 else Bs.mean(0)
    f = p - c; f = f - (f @ up) * up
    n = np.linalg.norm(f)
    if n < .004:
        f = np.array([0, 0, 1.]); n = 1.
    f = f / n
    return np.stack([f, np.cross(up, f), up], 1), c, p


# ---- terms of the template refit

def pen_field(P):
    """What the hand stays out of: the base and the actuated part."""
    return Union(P['fb'], P['fa'])


def skin_guard(V0, surf, w=2e3, eps=.0012, reach=.03, n_max=16000, device='cpu'):
    """Object points inside the hand, an `extra` term of fit: the field test sees hand vertices in the object, not a sharp object edge
    between hand vertices. Each object point near the hand is tested against its nearest hand vertex's skin normal; skin takes eps of soft
    contact."""
    faces = torch.as_tensor(np.asarray(mano_faces(), np.int64), device=device)
    d = np.sqrt(((surf[:, None, :] - V0[None, ::4, :]) ** 2).sum(-1).min(1)) if len(surf) < 60000 else None
    if d is None:
        keep = []
        for i in range(0, len(surf), 40000):
            keep.append(np.sqrt(((surf[i:i + 40000, None, :] - V0[None, ::4, :]) ** 2).sum(-1).min(1)))
        d = np.concatenate(keep)
    pts = surf[d < reach]
    if len(pts) > n_max:
        pts = pts[np.random.default_rng(0).choice(len(pts), n_max, replace=False)]
    Pt = torch.tensor(pts, dtype=torch.float32, device=device)

    def term(V, J, go, hp, tr):
        with torch.no_grad():
            dd = torch.cdist(Pt, V)
            dmin, k = dd.min(1)
            near = dmin < .012
        fnrm = torch.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]], dim=1)
        vn = torch.zeros_like(V).index_add(0, faces.reshape(-1), fnrm.repeat_interleave(3, dim=0))
        vn = vn / vn.norm(dim=1, keepdim=True).clamp_min(1e-12)
        kk = k[near]
        depth = -((Pt[near] - V[kk]) * vn[kk].detach()).sum(1)
        return w * 1e3 * (torch.relu(depth - eps) ** 2).sum()
    return term


def pad_facing(drive_fingers, D, w=60., device='cpu'):
    """A drive pad presses with its pad, not its side: the distal phalanx's palmar direction against the drive surface's mean normal. An
    `extra` term of fit."""
    sel = D['sel']
    nbar = (D['fn'][sel] * D['area'][sel, None]).sum(0)
    nbar = torch.tensor(nbar / np.linalg.norm(nbar), dtype=torch.float32, device=device)
    pv = pad_vertices()
    rov = region_of_vertex()
    pairs = []
    for f_ in drive_fingers:
        r = FINGER_REGIONS[f_][2]
        pal = pv[r]
        dor = np.setdiff1d(np.flatnonzero(rov == r), pal)
        pairs.append((torch.as_tensor(pal, device=device), torch.as_tensor(dor, device=device)))

    def term(V, J, go, hp, tr):
        e = 0.
        for pal, dor in pairs:
            n = V[pal].mean(0) - V[dor].mean(0)
            n = n / n.norm().clamp_min(1e-9)
            e = e + w * (1. + (n * nbar).sum())
        return e
    return term


def touches(spec, fields, device='cpu'):
    """spec: list of (region id, field name, weight). A 'drive' touch places the middle of the pad, not its edge; a field that is None (no
    reaction surface on this object) is left out."""
    pv = pad_vertices()
    return [dict(field=fields[fn], idx=torch.as_tensor(pad_core(r) if fn == 'drive' else pv[int(r)], device=device), w=float(w), tau_mm=2.0, name=SEGNAME[int(r)])
            for r, fn, w in spec if fields.get(fn) is not None]


# ---- measures of a placed hand

def closed_hand(V):
    """The MANO hand as a closed surface (a fan over its wrist opening), for inside tests."""
    faces = mano_faces()
    m = trimesh.Trimesh(V, faces, process=False)
    edges = m.edges_sorted
    u, c = np.unique(edges, axis=0, return_counts=True)
    b = u[c == 1]
    nb = np.unique(b)
    cen = V[nb].mean(0)
    Vc = np.vstack([V, cen])
    Fc = np.vstack([faces, np.c_[b, np.full(len(b), len(V))]])
    return Vc, Fc


def object_in_hand(V, surf_pts):
    """Object surface points inside the closed hand: depth (mm) per digit, by ray parity on the closed hand."""
    import open3d as o3d
    Vc, Fc = closed_hand(V)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(Vc.astype(np.float32)), o3d.core.Tensor(Fc.astype(np.uint32)))
    sd = sc.compute_signed_distance(o3d.core.Tensor(surf_pts.astype(np.float32)), nsamples=5).numpy()
    ins = sd < 0
    res = {}
    if ins.any():
        p = surf_pts[ins]; dep = -sd[ins]
        k = np.argmin(((p[:, None] - V[None]) ** 2).sum(-1), 1)
        rg = region_of_vertex()[k]
        for g, rs in FINGER_REGIONS.items():
            s = np.isin(rg, rs)
            if s.any():
                res[g] = round(float(dep[s].max()) * 1e3, 2)
    return res


def contact_report(V, P, gap=.0015):
    """Per digit: hand vertices within gap of each body; the deepest hand vertex in the object (field, mm); the gaps (mm)."""
    rov = region_of_vertex()
    x = torch.tensor(V, dtype=torch.float32)
    with torch.no_grad():
        db = P['fb'](x).numpy(); da = P['fa'](x).numpy()
    out = {}
    for g, rs in FINGER_REGIONS.items():
        vv = np.flatnonzero(np.isin(rov, rs))
        out[g] = dict(hand_in_base_mm=round(float(max(0., -db[vv].min())) * 1e3, 2), hand_in_act_mm=round(float(max(0., -da[vv].min())) * 1e3, 2),
                      gap_base_mm=round(float(np.abs(db[vv]).min()) * 1e3, 2), gap_act_mm=round(float(np.abs(da[vv]).min()) * 1e3, 2),
                      n_base=int((np.abs(db[vv]) < gap).sum()), n_act=int((np.abs(da[vv]) < gap).sum()),
                      segs=[SEGNAME[r] for r in rs if (np.minimum(np.abs(db), np.abs(da))[np.flatnonzero(rov == r)] < gap).any()])
    return out, db, da


def capacity(V, P, hold_fingers, drive_fingers, mass_kg, F_drive, up, mu=.5, caps=None, com=None):
    """Friction-cone LP: the largest alpha such that the hold contacts (each digit's nodes within 2 mm, friction mu, per-digit normal force
    within caps) carry alpha x (the object's weight along -up + the drive reaction)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    rov = region_of_vertex()
    caps = caps or dict(thumb=25., index=15., middle=15., ring=15., little=15., palm=40.)
    x = torch.tensor(V, dtype=torch.float32)
    with torch.no_grad():
        d = P['fb'](x)
    pts, nrm, dig = [], [], []
    for g in hold_fingers:
        for r in FINGER_REGIONS[g]:
            idx = np.flatnonzero(rov == r)
            dd = d[idx].abs().numpy()
            if dd.min() < .0025:
                near = idx[dd < .003]
                # the contact is a patch, not a point: up to 5 nodes spread over it (farthest point)
                pick = [int(near[int(np.argmin(np.abs(d[near].numpy())))])]
                while len(pick) < min(5, len(near)):
                    dist = np.min(np.linalg.norm(V[near][:, None] - V[pick][None], axis=2), 1)
                    if dist.max() < .002:
                        break
                    pick.append(int(near[int(np.argmax(dist))]))
                with torch.no_grad():
                    ns = P['fb'].grad(x[pick]).numpy()
                for q, n_ in zip(pick, ns):
                    pts.append(V[q]); nrm.append(n_ / np.linalg.norm(n_)); dig.append(g)
    if len(pts) < 2:
        return dict(alpha=0., contacts=len(pts))
    X = np.array(pts); Nn = np.array(nrm); n = len(X); Kc = 8
    a = -Nn
    t1 = np.cross(a, [1., 0, 0]); bad = np.linalg.norm(t1, axis=1) < 1e-6; t1[bad] = np.cross(a[bad], [0, 1., 0]); t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(a, t1)
    th = 2 * np.pi * np.arange(Kc) / Kc
    E = a[:, None] + mu * (np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None])
    c = X.mean(0)
    Ef = E.reshape(-1, 3); Et = np.cross(np.repeat(X - c, Kc, 0), Ef)
    # the load on the object: its weight and the drive pad's force on the actuated part (carried by the object through the joint)
    W = -mass_kg * 9.81 * np.asarray(up, float)
    Tq = np.cross(np.asarray(com, float) - c, W) if com is not None else np.zeros(3)
    if F_drive > 0 and drive_fingers:
        pvv = pad_vertices()
        for g in drive_fingers:
            idx = pvv[FINGER_REGIONS[g][2]]
            with torch.no_grad():
                da = P['fa'](x[idx])
            q_ = V[idx[int(torch.argmin(da.abs()))]]
            if P['kind'] == 'revolute':
                v_ = np.cross(P['axis'], q_ - P['origin']); v_ = v_ / np.linalg.norm(v_)
            else:
                v_ = np.asarray(P['axis'], float)
            fd = v_ * (F_drive / len(drive_fingers))    # the pad pushes the part along its motion
            W = W + fd
            Tq = Tq + np.cross(q_ - c, fd)
    nv = n * Kc + 1
    cost = np.zeros(nv); cost[-1] = -1
    Aeq = np.zeros((6, nv)); Aeq[:3, :-1] = Ef.T; Aeq[3:, :-1] = Et.T; Aeq[:3, -1] = W; Aeq[3:, -1] = Tq
    # one normal-force budget per digit
    dset = sorted(set(dig))
    rows = np.repeat(np.array([dset.index(g) for g in dig]), Kc)
    Aub = csr_matrix((np.ones(n * Kc), (rows, np.arange(n * Kc))), shape=(len(dset), nv))
    res = linprog(cost, A_ub=Aub, b_ub=np.array([caps[g] for g in dset]), A_eq=Aeq, b_eq=np.zeros(6), bounds=[(0, None)] * (n * Kc) + [(0, 50)], method='highs')
    return dict(alpha=round(float(res.x[-1]), 2) if res.status == 0 else 0., contacts=n, digits=dset, status=int(res.status))


class _Moved:
    """A field of a part moved x -> R x + t."""

    def __init__(self, f, Rm, t):
        self.f, self.R, self.t = f, torch.tensor(Rm, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)

    def __call__(self, x):
        return self.f((x - self.t) @ self.R)


def stroke(fwd, go, tr, hp, drive_fingers, P, D, n=4, steps=150, w_stay=.1):
    """The drive digits alone follow the joint over its whole travel, wrist and other digits fixed. Each step moves the actuated part; the
    pad is placed again on the moved drive surface. Returns the rows (fraction, pad gap, penetration) and the excursion."""
    idx = sorted(i for f_ in drive_fingers for j in POSE_JOINTS[f_] for i in range(3 * j, 3 * j + 3))
    mask = torch.zeros(45); mask[idx] = 1.
    cur = torch.tensor(np.asarray(hp, np.float32))
    go_t = torch.tensor(np.asarray(go, np.float32)); tr_t = torch.tensor(np.asarray(tr, np.float32))
    pads = [torch.as_tensor(pad_core(FINGER_REGIONS[f_][2])) for f_ in drive_fingers]
    rows = []
    for k in range(1, n + 1):
        dq = (P['hi'] - P['lo']) * k / n
        if P['kind'] == 'revolute':
            Rm, t = rot_about(P['axis'], P['origin'], dq)
        else:
            Rm, t = np.eye(3), dq * P['axis']
        mv, mf = _Moved(D['field'], Rm, t), _Moved(P['fa'], Rm, t)
        pen = Union(P['fb'], mf)
        delta = torch.zeros(45, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=8e-3)
        for it in range(steps):
            opt.zero_grad()
            V, _ = fwd(go_t, cur + delta * mask, tr_t)
            L = sum(softmin_sq(mv(V[p]), (2e-3) ** 2) for p in pads) * 1e6
            L = L + 4e6 * (torch.relu(-pen(V) - 4e-4) ** 2).sum() + w_stay * (delta * mask).pow(2).sum()
            L.backward(); opt.step()
        with torch.no_grad():
            cur = cur + delta.detach() * mask
            V, _ = fwd(go_t, cur, tr_t)
            gap = max(float(mv(V[p]).abs().min()) for p in pads) * 1e3
            pm = float(torch.relu(-pen(V)).max()) * 1e3
        rows.append(dict(frac=round(k / n, 2), reach_mm=round(gap, 2), pen_mm=round(pm, 2)))
    exc = np.degrees(np.linalg.norm((cur.numpy() - np.asarray(hp)).reshape(15, 3), axis=1))
    return rows, dict(excursion_deg=round(float(exc.max()), 1), end_hp=cur.numpy())


# ---- scene steps of a part-split episode

def place(episode_dir, device='cuda:0', at_once='auto'):
    """Stage-3 placement of a part-split episode: the template placement of every grasp of the episode's pool (stage3/grounded_grasp,
    stage3/grasp_retargeting.json), `at_once` of them at the same time (runtime.at_once). Returns dict(status, placement)."""
    from fulldexart.scene.grasp_placement import place_grasps
    ep = Path(episode_dir).resolve()
    place_grasps(ep, device=device, at_once=at_once)
    return dict(status='ok', placement=ep / 'stage3' / 'grasp_retargeting.json')


def stage2_seed(episode_dir, device='cuda:0'):
    """The stage-2 seed of a part-split episode: the neutral standing body and the stage-3 target files from the placed template. The
    camera looks along the object's recorded front (the side turned toward the person) when the episode has none. Returns dict(status,
    seed_motion (stage2/manipulation_seed_motion.npz), seed_record (stage2/manipulation_seed.json), camera)."""
    from fulldexart.scene import episode_object as EO
    from fulldexart.scene import body_seed as PMS
    ep = Path(episode_dir).resolve()
    cam = ep / 'stage3/manipulation_matching_camera.npz'
    if not cam.exists():
        data = EO.load_object(ep / 'stage3')
        V = np.concatenate([np.asarray(v[0], float) for k, v in data['part_world'].items() if int(k) < 10000])
        c = 0.5 * (V.min(0) + V.max(0))
        fr = EO.object_front(ep)['front_zup']
        np.savez(cam, eye=c + .65 * fr + np.array([0, 0, .04]), target=c, up=np.array([0, 0, 1.]), fov_deg=np.float64(60.), camera_mode=np.array('full_task_object_front'),
                 feature_target_world=c, source=np.array('object front, no approach'))
    PMS.prepare(ep, device=device)
    return dict(status='ok', seed_motion=ep / 'stage2/manipulation_seed_motion.npz', seed_record=ep / 'stage2/manipulation_seed.json', camera=cam)


def stance_ranking(episode_dir, device='cuda:0'):
    """Stance planning of a part-split episode: the circular seed atlas (at the scene configuration's stance_atlas_path), then every
    accepted stance ranked (stage3/on_demand/stance_ranking.json), with no stance search run. Returns dict(status, ranking, atlas)."""
    from fulldexart.scene.stance_places import build
    from fulldexart.scene.config import stance_atlas_path
    from fulldexart.scene.stance_search import rank
    ep = Path(episode_dir).resolve()
    build(ep, device=device)
    rank(ep, device=device, widen=False)
    return dict(status='ok', ranking=ep / 'stage3/on_demand/stance_ranking.json', atlas=stance_atlas_path(ep))
