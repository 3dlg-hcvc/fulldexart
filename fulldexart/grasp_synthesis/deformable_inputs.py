"""The deformable hand's inputs of an optimized grasp: the grasp transferred to the deformable hand, the part's signed
distance grid and the force targets, the inputs from which the deformable hand settles the grasp on the part (every
annotated finger closes until its contact force reaches its target, by the learned contact network or the full FEM).

The two hands differ: the optimized grasp moves the body's own hand (SMPL-X, with its body shape and pose correctives, the
wrist joint about 19 mm from MANO's root joint on the same mesh); the deformable hand is MANO's mean shape without pose
correctives. With the same parameters the two lie about 19 mm apart, and a rigid alignment leaves about 4.7 mm RMSE. So each
grasp is first transferred (`to_mano`): MANO parameters whose deformable-hand skin best matches the grasp's final hand, the
annotated pins weighted. The hand pose is absolute (MANO's flat hand mean; add_mean=False in the settle).

The part's signed distance is a grid (`part_grid`) over the window of the grasp's hand: magnitude by the exact
point-to-triangle distance, sign by the part's generalized winding number, since parts are often open or double-sided
shells.

    python -m fulldexart.grasp_synthesis.deformable_inputs <episode> <candidate id> --fit DIR --grasp NAME --side left|right
        --out DIR [--target-n N] [--device X] [--config section.key=value ...]

writes <out>/<episode>__<grasp>__<side>.grid.npz (the part, its grid and the pins; shared by the pair's candidates),
<out>/<episode>__<grasp>__<side>.object.npz (the whole object) and <out>/<episode>__<candidate id>.npz (the transferred
hand, the settle arguments and the transfer's report).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
GROUP_OF = (('thumb', 'thumb'), ('index', 'index'), ('mid', 'middle'), ('ring', 'ring'), ('pinky', 'little'), ('palm', 'palm'))
WINDOW = 0.025                 # grid window: the hand's box + 25 mm (the settle's 10 mm + the deformable hand's up-to-13 mm deviation)
SPACING = 0.4e-3               # grid spacing (m)
PIN_WEIGHT = 10.               # the pins' weight in the transfer
CONTACT_NETWORK = 'grasp'      # the learned contact network the settle uses (the deformable hand's role name)
CONTACT_REGIONS = {'thumb': (1, 2), 'index': (4, 5), 'middle': (7, 8), 'ring': (10, 11), 'little': (13, 14), 'palm': (15, 16)}


def pin_groups(src):
    """{group: [MANO vertex ids]} of the grasp's painted pins, by hand region."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    rov = np.asarray(HR.region_of_vertex())
    meta = {int(m['id']): str(m.get('name') or '') for m in HR.regions()}
    out = {}
    for p in np.asarray(src['pins'], int):
        name = meta.get(int(rov[p]), '')
        g = next((gg for key, gg in GROUP_OF if name.startswith(key)), None)
        if g is not None:
            out.setdefault(g, []).append(int(p))
    return out


def rodrigues_t(v):
    """(N, 3) axis-angles -> (N, 3, 3) rotation matrices (torch, differentiable at zero too)."""
    th = torch.sqrt((v ** 2).sum(1, keepdim=True) + 1e-16)
    k = v / th
    z = torch.zeros_like(k[:, 0])
    K = torch.stack([torch.stack([z, -k[:, 2], k[:, 1]], -1), torch.stack([k[:, 2], z, -k[:, 0]], -1),
                     torch.stack([-k[:, 1], k[:, 0], z], -1)], 1)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=v.dtype, device=v.device) + s * K + (1 - c) * (K @ K)


class SettleHand:
    """The deformable hand's own skin (MANO's mean anatomy with its own surface, no pose correctives) posed by MANO
    parameters in the caller's frame, differentiably: the rig's global transforms and linear blend skinning (the root joint
    at J0 + transl), the settle's left-hand mirror, a scale about the wrist joint. Its skin differs from MANO's by 1.3 mm
    RMSE and up to 5.9 mm at the thumb, so the transfer matches this skin, not MANO's."""
    def __init__(self, is_rhand, device=None):
        from fulldexart.hand_simulation.deformable_hand import settle as ST
        hr = ST.hand_regions()
        m = hr.model
        f32 = dict(dtype=torch.float32, device=device or DEV)
        self.X = torch.tensor(np.asarray(m.skin_vertices, float), **f32)
        self.W = torch.tensor(np.asarray(m.node_weights[:m.n_skin], float), **f32)
        self.J = torch.tensor(np.asarray(m.joints, float), **f32)
        self.parents = [int(p) for p in m.parents]
        self.rows = torch.as_tensor(np.asarray(m.mano_rows[:778], np.int64), device=device or DEV)
        self.usable = torch.as_tensor(np.flatnonzero(hr.skin_kind == 1), device=device or DEV)
        self.is_r = bool(is_rhand)
        self.M = torch.tensor([-1., 1., 1.], **f32)

    def __call__(self, go, hp, t, scale=1.):
        """go (3,), hp (45,), t (3,): MANO parameters of the caller's side -> every skin node (n_skin, 3), caller frame."""
        go, hp, t = go.reshape(3), hp.reshape(15, 3), t.reshape(3)
        if not self.is_r:                                    # lefts are posed in the right model, mirrored (as the settle)
            sg = torch.tensor([1., -1., -1.], dtype=go.dtype, device=go.device)
            go, hp, t = go * sg, hp * sg, t * self.M
        rel = rodrigues_t(torch.cat([go[None], hp]))
        Rw, Tw = [None] * 16, [None] * 16
        for j in range(16):
            p = self.parents[j]
            if p < 0:
                Rw[j], Tw[j] = rel[j], self.J[j] + t
            else:
                Rw[j], Tw[j] = Rw[p] @ rel[j], Rw[p] @ (self.J[j] - self.J[p]) + Tw[p]
        Rw, Tw = torch.stack(Rw), torch.stack(Tw)
        x = torch.einsum('pj,pja->pa', self.W, torch.einsum('jab,pjb->pja', Rw, self.X[:, None, :] - self.J[None]) + Tw[None])
        x = Tw[0] + scale * (x - Tw[0])
        return x * self.M if not self.is_r else x


_SH = {}


def settle_hand(is_rhand, device=None):
    key = (bool(is_rhand), str(device or DEV))
    if key not in _SH:
        _SH[key] = SettleHand(is_rhand, device=device)
    return _SH[key]


def settle_rows(is_rhand, go, hp, t, scale=1., device=None):
    """The deformable hand's skin at its 778 MANO rows (as the settle reports the hand), numpy."""
    H = settle_hand(is_rhand, device)
    f32 = dict(dtype=torch.float32, device=device or DEV)
    with torch.no_grad():
        x = H(torch.tensor(np.asarray(go, float), **f32), torch.tensor(np.asarray(hp, float), **f32), torch.tensor(np.asarray(t, float), **f32), scale)
    return x[H.rows].cpu().numpy().astype(float)


def to_mano(V_nat, go, hp, pins, is_rhand, pin_weight=PIN_WEIGHT, steps=(60, 120), lr=(0.02, 0.008), fit_scale=False, scale=1.,
            sdf=None, allow_mm=1.5, pen_weight=0., device=None):
    """MANO parameters whose deformable-hand skin (`SettleHand`) best matches the hand's vertices at its MANO rows, the pins
    weighted: first the rigid placement on every vertex, then rigid + fingers with the pins weighted and the fingers kept
    near the grasp; the hand scaled by `scale` about its wrist joint, or with fit_scale a uniform scale fitted in both
    stages. With `sdf` (the part's, `grid_torch`) the report gives the deepest skin node in the part, and pen_weight > 0
    also keeps every usable skin node at most `allow_mm` inside it. Returns (go, hp, transl, scale, report)."""
    H = settle_hand(is_rhand, device)
    f32 = dict(dtype=torch.float32, device=device or DEV)
    T = torch.tensor(np.asarray(V_nat, float), **f32)
    P = torch.as_tensor(np.asarray(pins, np.int64), device=device or DEV)
    hp0 = torch.tensor(np.asarray(hp, float), **f32)
    g = torch.tensor(np.asarray(go, float), **f32).requires_grad_(True)
    h = hp0.clone().requires_grad_(True)
    ls = torch.full((1,), float(np.log(scale)), **f32).requires_grad_(True)
    with torch.no_grad():
        V0 = H(g, h, torch.zeros(3, **f32), float(scale))[H.rows]
    t = (T.mean(0) - V0.mean(0)).clone().requires_grad_(True)

    def nodes():
        return H(g, h, t, torch.exp(ls))
    opt = torch.optim.Adam([g, t] + ([ls] if fit_scale else []), lr=lr[0])
    for _ in range(steps[0]):
        opt.zero_grad()
        loss = ((nodes()[H.rows] - T) ** 2).sum(1).mean() * 1e6
        loss.backward()
        opt.step()
    opt = torch.optim.Adam([g, t, h] + ([ls] if fit_scale else []), lr=lr[1])
    for _ in range(steps[1]):
        opt.zero_grad()
        x = nodes()
        d2 = ((x[H.rows] - T) ** 2).sum(1) * 1e6                    # mm^2
        loss = d2.mean() + pin_weight * d2[P].mean() + 20. * ((h - hp0) ** 2).sum()
        if sdf is not None and pen_weight > 0:
            loss = loss + pen_weight * (torch.relu(-sdf(x[H.usable]) * 1e3 - allow_mm) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x = nodes()
        V = x[H.rows]
        e = (V - T).norm(dim=1).cpu().numpy() * 1e3
        depth = float((-sdf(x[H.usable])).max() * 1e3) if sdf is not None else None
        depth0 = float((-sdf(T)).max() * 1e3) if sdf is not None else None
    s_ = float(torch.exp(ls))
    rep = dict(rmse_mm=round(float(np.sqrt((e ** 2).mean())), 2), pin_rmse_mm=round(float(np.sqrt((e[np.asarray(pins)] ** 2).mean())), 2),
               pin_max_mm=round(float(e[np.asarray(pins)].max()), 2), max_mm=round(float(e.max()), 2),
               pose_change_rad=round(float((h - hp0).norm()), 3), scale=round(s_, 4),
               max_depth_mm=None if depth is None else round(depth, 2), fit_max_depth_mm=None if depth0 is None else round(depth0, 2))
    return (g.detach().cpu().numpy().astype(float), h.detach().cpu().numpy().astype(float), t.detach().cpu().numpy().astype(float), s_, rep)


def part_grid(part, lo, hi, spacing, device=None):
    """(origin, spacing, values): the part's signed distance on a grid over [lo, hi], metres, negative inside; magnitude
    exact (relative to the box centre for float32), sign by the generalized winding number. An open mesh's winding number
    closes its holes with virtual caps (w = 0.5 away from any triangle): there the sign flips while the distance to the real
    triangles does not, a jump of up to 31 mm across one voxel. Where the inside's own boundary (a Euclidean distance
    transform of the w > 0.5 voxels) is closer than the real triangles by more than a voxel, the distance is to that
    boundary, so the field stays continuous across the caps; near real surfaces it stays exact."""
    import open3d as o3d
    from scipy import ndimage
    from fulldexart.grasp_synthesis import placement as SC
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    G = np.stack(np.meshgrid(*[lo[i] + spacing * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    c = 0.5 * (lo + hi)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((np.asarray(part.vertices) - c).astype(np.float32)), o3d.core.Tensor(np.asarray(part.faces).astype(np.uint32)))
    d = scene.compute_distance(o3d.core.Tensor((G - c).astype(np.float32))).numpy().astype(float).reshape(n)
    inside = (SC.part_winding(G, part.vertices, part.faces, device or DEV) > 0.5).reshape(n)
    d_occ = np.where(inside, ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside))
    d_occ = np.maximum(d_occ - 0.5, 0.) * spacing                  # the occupancy boundary lies half a voxel out
    mag = np.where(d_occ < d - spacing, d_occ, d)                   # caps only: real surfaces keep the exact distance
    return lo, float(spacing), np.where(inside, -mag, mag)


def exact_sd(part, P, device=None):
    """Signed distances (mm, + outside) of points to the part: exact distance, winding-number sign."""
    import open3d as o3d
    from fulldexart.grasp_synthesis import placement as SC
    P = np.asarray(P, float)
    c = P.mean(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((np.asarray(part.vertices) - c).astype(np.float32)), o3d.core.Tensor(np.asarray(part.faces).astype(np.uint32)))
    d = scene.compute_distance(o3d.core.Tensor((P - c).astype(np.float32))).numpy().astype(float)
    w = SC.part_winding(P, part.vertices, part.faces, device or DEV)
    return np.where(w > 0.5, -d, d) * 1e3


_BODY_SCALE = {}


def body_scale(z, device=None):
    """The hand's size in MANO mean hands: the similarity scale between the body's own hand (its betas and gender, from the
    optimization trace) and the deformable hand (MANO mean anatomy), both flat at the origin. 1 for a plain MANO hand."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    if 'native_smplx_hand_json' not in z.files:
        return 1.
    ctx = json.loads(str(np.asarray(z['native_smplx_hand_json']).reshape(())))
    is_r = bool(z['hand_is_rhand'])
    key = (ctx.get('gender'), tuple(np.round(ctx.get('body_betas') or [], 4)), is_r)
    if key not in _BODY_SCALE:
        p = dict(native_smplx_hand=ctx, is_rhand=is_r, scale=1., global_orient=np.zeros(3, np.float32), hand_pose=np.zeros(45, np.float32),
                 transl=np.zeros(3, np.float32), betas=np.zeros(10, np.float32))
        with torch.no_grad():
            Vn = K.mano_forward(p, device or DEV)[0].cpu().numpy().astype(float)
        Vm = settle_rows(is_r, np.zeros(3), np.zeros(45), np.zeros(3), device=device)
        a, b = Vm - Vm.mean(0), Vn - Vn.mean(0)
        U, S, Vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(U @ Vt))
        _BODY_SCALE[key] = float((S * np.array([1., 1., d])).sum() / (a ** 2).sum())
    return _BODY_SCALE[key]


def prepare(fd, pins, pin_weight=PIN_WEIGHT, fit_scale=False, use_body_scale=False, sdf=None, keep_out=(1.5, 0.), device=None):
    """An optimized grasp's final hand (<fd>/joint_grasp_trace.npz) and its transfer to the deformable hand. keep_out =
    (allow_mm, pen_weight) of `to_mano`."""
    z = np.load(Path(fd) / 'joint_grasp_trace.npz', allow_pickle=True)
    go, hp = np.asarray(z['hand_global_orient'][-1], float), np.asarray(z['hand_pose'][-1], float)
    V_fit, F_hand, is_r = np.asarray(z['hand_vertices'][-1], float), np.asarray(z['hand_faces'], np.int64), bool(z['hand_is_rhand'])
    pin_ids = np.asarray(sorted(p for v in pins.values() for p in v), int)
    t0 = time.perf_counter()
    s0 = body_scale(z, device) if use_body_scale else 1.
    go_m, hp_m, tr_m, s, conv = to_mano(V_fit, go, hp, pin_ids, is_r, pin_weight=pin_weight, fit_scale=fit_scale, scale=s0, sdf=sdf,
                                        allow_mm=keep_out[0], pen_weight=keep_out[1], device=device)
    conv['conv_pins'] = int(len(pin_ids))
    t_conv = time.perf_counter() - t0
    return dict(V_fit=V_fit, F=F_hand, is_r=is_r, pin_ids=pin_ids, go=go_m, hp=hp_m, tr=tr_m, scale=s, conv=conv, t_conv=t_conv,
                V_conv=settle_rows(is_r, go_m, hp_m, tr_m, s, device=device))


def pair_grid(part, hands, spacing, device=None):
    """One grid for a pair's grasps: the union of the hands' boxes (+WINDOW), within the part's box (+2 mm); None when the
    two do not overlap."""
    PV = np.asarray(part.vertices, float)
    H = np.concatenate(hands)
    lo = np.maximum(PV.min(0) - 2e-3, H.min(0) - WINDOW)
    hi = np.minimum(PV.max(0) + 2e-3, H.max(0) + WINDOW)
    if np.any(hi - lo < 4 * spacing):
        return None
    return part_grid(part, lo, hi, spacing, device)


def rest_grid(other_field, hands, spacing=1e-3, device=None):
    """The settle's keep-out: the signed distance of everything but the grasped part (other_contact.OtherField) on a
    lattice over the hands' boxes (+WINDOW), (origin, spacing, values) in metres as the settle's sdf."""
    H = np.concatenate(hands)
    lo, hi = H.min(0) - WINDOW, H.max(0) + WINDOW
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    G = np.stack(np.meshgrid(*[lo[i] + spacing * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    vals = np.concatenate([other_field.signed_distance(torch.tensor(G[s_:s_ + 400000], dtype=torch.float32, device=device or DEV)).cpu().numpy()
                           for s_ in range(0, len(G), 400000)]).astype(float).reshape(n)
    return lo, float(spacing), vals


def grid_torch(grid, device=None):
    """The grid's trilinear signed distance as a differentiable torch function of (N, 3) points (metres)."""
    import torch.nn.functional as Fn
    origin, spacing, values = grid
    vol = torch.tensor(np.asarray(values), dtype=torch.float32, device=device or DEV).permute(2, 1, 0)[None, None]   # (1, 1, nz, ny, nx)
    n = torch.tensor(np.asarray(values).shape, dtype=torch.float32, device=device or DEV)
    o = torch.tensor(np.asarray(origin, float), dtype=torch.float32, device=device or DEV)

    def sd(P):
        u = (P - o) / spacing / (n - 1) * 2 - 1                                  # x -> W, y -> H, z -> D
        return Fn.grid_sample(vol, u[None, None, None], mode='bilinear', padding_mode='border', align_corners=True).reshape(-1)
    return sd


def settle_kwargs(prep, start_clear, targets=None):
    """The settle's arguments beyond the base call: the force targets (N per group), the contact network, the hand's
    scale when it is not 1 and start_clear when given."""
    kw = dict(targets=targets) if targets else {}
    kw['contact_network'] = CONTACT_NETWORK
    if abs(prep['scale'] - 1.) > 1e-4:
        kw['scale'] = prep['scale']
    if start_clear is not None:
        kw['start_clear'] = start_clear
    return kw


def export_pair(part, grid, pins, path):
    """A pair's part, its grid and its pins, shared by the pair's candidates' inputs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pins_json=json.dumps(pins), part_vertices=np.asarray(part.vertices, float),
                        part_faces=np.asarray(part.faces, np.int64), grid_origin=grid[0], grid_spacing=grid[1],
                        grid_values=grid[2].astype(np.float32))


def export_fit(prep, grid_file, path, start_clear=None, targets=None):
    """The settle inputs of one prepared grasp (its pair's grid file by name)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    kw = settle_kwargs(prep, start_clear, targets)
    np.savez_compressed(path, global_orient=prep['go'], hand_pose=prep['hp'], transl=prep['tr'], is_rhand=prep['is_r'],
                        settle_kwargs=json.dumps(kw), scale=prep['scale'], grid_file=Path(grid_file).name,
                        fit_vertices=prep['V_fit'].astype(np.float32), conv_vertices=prep['V_conv'].astype(np.float32),
                        pin_ids=prep['pin_ids'], conversion=json.dumps(prep['conv']))


def export(episode_dir, cid, fit=None, grasp=None, side=None, round=None, variant=None, out=None, mode='learned', target_n=4.,
           device=None):
    """The deformable hand's inputs of candidate `cid`: its optimized grasp (folder `fit`, by default
    <episode>/stage3/grasp_joint_optimization_round_<round>_<variant>/<cid>) transferred to the deformable hand, the pair's
    part grid, the whole object and every annotated finger's force target `target_n` (N; the palm keeps the settle's own
    target), written to `out`. `mode` names the settle the inputs feed (the learned contact network or the FEM: the inputs
    are the same). -> {status, fem_inputs (out), fit_inputs, grid, object} or {status 'failed', reason, fem_inputs None}."""
    import trimesh
    from fulldexart.scene import joint_grasp_optimizer as J
    if mode not in ('learned', 'fem'):
        raise ValueError(f'mode {mode!r}: learned or fem')
    episode_dir, out, device = Path(episode_dir), Path(out), device or DEV
    ep = episode_dir.name
    fd = Path(fit) if fit is not None else episode_dir / 'stage3' / f'grasp_joint_optimization_round_{round}_{variant}' / cid
    if not (fd / 'joint_grasp_trace.npz').exists():
        return dict(status='failed', reason=f'{cid}: no optimization trace in {fd.name}', fem_inputs=None)
    with tempfile.TemporaryDirectory() as scratch:         # the placement source's working folder (guide assets)
        src = J.fitting_source(episode_dir, grasp, Path(scratch), device, hand_side=side)
    part = trimesh.Trimesh(np.asarray(src['collision_vertices'], float), np.asarray(src['collision_faces']), process=False)
    field = src['whole_collision']
    pins = pin_groups(src)
    targets = {g: float(target_n) for g in pins if g != 'palm'}
    V_fit = np.asarray(np.load(fd / 'joint_grasp_trace.npz', allow_pickle=True)['hand_vertices'][-1], float)
    grid = pair_grid(part, [V_fit], SPACING, device)
    if grid is None:
        return dict(status='failed', reason=f'{cid}: no grid (the hand box is outside the part box)', fem_inputs=None)
    prep = prepare(fd, pins, pin_weight=PIN_WEIGHT, sdf=grid_torch(grid, device), keep_out=(1.5, 0.), device=device)
    gf = out / f'{ep}__{grasp}__{side}.grid.npz'
    if not gf.exists():
        export_pair(part, grid, pins, gf)
    of = out / f'{ep}__{grasp}__{side}.object.npz'
    if not of.exists():
        np.savez_compressed(of, vertices=np.asarray(field.vertices, float), faces=np.asarray(field.faces, np.int64))
    ff = out / f'{ep}__{cid}.npz'
    export_fit(prep, gf, ff, start_clear=None, targets=targets)
    return dict(status='ok', fem_inputs=str(out), fit_inputs=str(ff), grid=str(gf), object=str(of))


def main(argv=None):
    from fulldexart import config
    from fulldexart.grasp_synthesis import determinism
    ap = argparse.ArgumentParser(description='The deformable hand inputs of one grasp candidate.')
    ap.add_argument('episode', help='the episode folder')
    ap.add_argument('cid', help='the candidate id (the optimized grasp folder name)')
    ap.add_argument('--fit', required=True, help='the optimized grasp folder')
    ap.add_argument('--grasp', required=True, help='the grasp template')
    ap.add_argument('--side', required=True, choices=('left', 'right'))
    ap.add_argument('--out', required=True, help='the output folder')
    ap.add_argument('--target-n', type=float, default=4., help='force target of each annotated finger (N)')
    ap.add_argument('--device', default=None, help='torch device (default: runtime.device)')
    ap.add_argument('--config', nargs='*', default=[], help='configuration overrides section.key=value')
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    determinism.apply(cfg)
    r = export(a.episode, a.cid, fit=a.fit, grasp=a.grasp, side=a.side, out=a.out, target_n=a.target_n,
               device=a.device or cfg.runtime.device)
    print(json.dumps(r))
    if r['status'] != 'ok':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
