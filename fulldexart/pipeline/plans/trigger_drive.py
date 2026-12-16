"""Lever drives of a held tool (a spray trigger): where the drive pad sits on the lever, and the drive digit placed there.

The simulated pad sinks into the face it presses: under F newtons its rigid core lies sink(F) past the face while the skin stays on it. The
contact reads the part through the nearest-face field, so a pad deeper than half the part's thickness along the push reads the back face.
The lever rule therefore puts the pad where the drive face is at least twice the sink thick along the motion, at the need force F = the
joint's peak torque / the pad's lever, over the pad core's length along the lever, centred across the face. Of the passing levers the
largest one not beyond the force-data lever (where a human finger presses) is used; when none passes, the levers are ranked (need force
inside the sink law's calibrated range first, then the largest worst margin, ties to the larger lever) and the best one is used.

The drive step keeps the wrist and the holding digits of the fitted grasp, first bends the holding digits clear of the actuated part's
swept volume, then moves the drive digit's joints onto the patch around the chosen lever.
"""
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from fulldexart import paths
from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
from fulldexart.pipeline.plans import split_episode as S

# the simulated pad's sink (calibrated on hold-frame replays of the index pressing real triggers): deepest loaded node past the face
SINK_TABLE_F_N = [1.4, 4.09, 6.34, 11.68, 18.84, 22.42, 26.36, 32.62]
SINK_TABLE_MM = [2.355, 2.988, 3.356, 3.502, 3.565, 3.57, 3.57, 3.57]
# the sink across the pad: distance from the pad's centre (mm) and the sink there at saturation (mm)
SINK_FALLOFF_R_MM = [0.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5]
SINK_FALLOFF_MM = [3.57, 3.35, 3.35, 3.35, 3.35, 3.35, 3.349, 3.135, 3.037, 2.844, 2.742, 2.742]
COS = .5                  # the drive face: outward normal against the motion, cos > 0.5
STRIP_HALF = .002         # the centre strip across the face (+-) the thickness is read on
END_MARGIN = .011         # the pad's centre stays half a pad from the lever's end


def sink_mm(F):
    """The simulated pad's sink under F newtons (mm), piecewise linear in the calibrated table, clamped (it saturates near 3.6 mm from 10 N)."""
    return float(np.interp(float(F), SINK_TABLE_F_N, SINK_TABLE_MM))


def sink_at_mm(r_mm, F):
    """The pad's sink at r mm from its centre under F newtons (the calibrated falloff scaled by the force law); 0 beyond the loaded patch."""
    r_mm = np.asarray(r_mm, float)
    s = np.interp(r_mm, SINK_FALLOFF_R_MM, SINK_FALLOFF_MM) * (sink_mm(F) / float(max(SINK_TABLE_MM)))
    return np.where(r_mm > SINK_FALLOFF_R_MM[-1] + .5, 0., s)


def drive_setup(episode_dir, fit_dir):
    """The optimized grasp's last hand, the asset's parts at rest around it, the drive patch at the force-data lever and the joint's peak torque."""
    r = S.held_parts(episode_dir, fit_dir)
    load = json.loads((Path(episode_dir) / 'stage3/joint_load.json').read_text(encoding='utf-8'))
    r.update(load=load, tau_max=float(np.max(np.abs(np.asarray(load['tau'], float)))))
    return r


def _faces(P):
    """The actuated part's surface as the drive patch reads it: subdivided faces, outward normals by the field, motion direction and lever."""
    Vs, Fs = trimesh.remesh.subdivide_to_size(P['Va'], P['Fa'], max_edge=.004, max_iter=8)
    m = trimesh.Trimesh(Vs, Fs, process=False)
    fn, fc = m.face_normals, m.triangles_center
    g = P['fa'].grad(torch.tensor(fc, dtype=torch.float32), h=.003).cpu().numpy()
    fn = np.where(((fn * g).sum(1) < -.3)[:, None], -fn, fn)
    if P['kind'] == 'revolute':
        vel = np.cross(P['axis'], fc - P['origin']); lever = np.linalg.norm(vel, axis=1)
        vel = vel / np.maximum(lever[:, None], 1e-9)
    else:
        vel = np.tile(P['axis'], (len(fc), 1)); lever = np.ones(len(fc))
    return fc, fn, vel, lever


def thickness_along(P, x, v, t_max=.025, dt=1e-4):
    """The part's extent along v from surface points x (m): march from 0.2 mm in; the first step that leaves the part after being in it. 0
    where the march does not enter the part within the first mm."""
    ts = np.arange(2e-4, t_max + 1e-12, dt)
    out = np.zeros(len(x))
    for i0 in range(0, len(x), 512):
        xb, vb = x[i0:i0 + 512], v[i0:i0 + 512]
        Q = xb[:, None, :] + ts[None, :, None] * vb[:, None, :]
        d = P['fa'](torch.tensor(Q.reshape(-1, 3), dtype=torch.float32)).detach().cpu().numpy().reshape(len(xb), len(ts))
        ins = d < 0
        for k in range(len(xb)):
            w = np.flatnonzero(ins[k])
            if not len(w) or w[0] > 10:
                continue
            gaps = np.flatnonzero(np.diff(w) > 1)
            last = w[gaps[0]] if len(gaps) else w[-1]
            out[i0 + k] = ts[last]
    return out


def face_profile(P, band=.001):
    """Per lever band (1 mm): the drive face's extent across (along the hinge axis), its centre and the thickness along the motion on the
    centre strip."""
    fc, fn, vel, lever = _faces(P)
    sel = (fn * vel).sum(1) < -COS
    th = np.zeros(len(fc)); th[sel] = thickness_along(P, fc[sel], vel[sel])
    s = fc @ P['axis']
    rows = []
    if P['kind'] != 'revolute' or not sel.any():
        return dict(fc=fc, vel=vel, lever=lever, s=s, sel=sel, th=th, bands=rows, Lmax=None)
    Lmax = float(lever[sel].max())
    for L in np.arange(np.floor(lever[sel].min() / band) * band, Lmax + 1e-9, band):
        k = sel & (np.abs(lever - L) < band)
        if k.sum() < 3:
            continue
        s_lo, s_hi = float(s[k].min()), float(s[k].max()); s_c = .5 * (s_lo + s_hi)
        strip = k & (np.abs(s - s_c) <= STRIP_HALF)
        if not strip.any():
            strip = k
        rows.append(dict(L=float(L), s_lo=s_lo, s_hi=s_hi, w=s_hi - s_lo, s_c=s_c, t_min=float(th[strip].min()), t_med=float(np.median(th[strip])), n=int(k.sum())))
    return dict(fc=fc, vel=vel, lever=lever, s=s, sel=sel, th=th, bands=rows, Lmax=Lmax)


def under_pad(prof, L, s_c, F, reach):
    """The face under a pad centred at lever L, across position s_c, pressing with F newtons: every face point of the centre strip within the
    pad core's reach along the lever, its thickness against 2 sink(r, F). Returns the worst margin (mm), its lever offset (mm) and the count."""
    k = prof['sel'] & (np.abs(prof['lever'] - L) <= reach) & (np.abs(prof['s'] - s_c) <= STRIP_HALF)
    if not k.any():
        return -99., None, 0
    r_mm = np.abs(prof['lever'][k] - L) * 1e3
    need = 2. * sink_at_mm(r_mm, F)
    marg = prof['th'][k] * 1e3 - need
    j = int(np.argmin(marg))
    return float(marg[j]), float((prof['lever'][k][j] - L) * 1e3), int(k.sum())


def centre_at(prof, L, band=.001):
    """The drive face's centre across (along the hinge axis) at lever L, and its width."""
    k = prof['sel'] & (np.abs(prof['lever'] - L) < band)
    if k.sum() < 3:
        return None, None
    s_lo, s_hi = float(prof['s'][k].min()), float(prof['s'][k].max())
    return .5 * (s_lo + s_hi), s_hi - s_lo


def pad_reach(V_local, pad_idx, P):
    """The pad core's half length along the lever (m): half the spread of its vertices' levers about the hinge (object frame)."""
    x = np.asarray(V_local, float)[np.asarray(pad_idx)]
    rr = x - P['origin']; lev = np.linalg.norm(rr - (rr @ P['axis'])[:, None] * P['axis'][None], axis=1)
    return .5 * float(lev.max() - lev.min())


def _passing_lever(prof, L_old, tau_max, reach):
    """The largest lever <= the force-data lever L_old (and half a pad from the lever's end) at which the face under the pad core, centred
    across, is at least twice the pad's sink thick everywhere at F_need = tau_max / L. Returns (choice or None, the table)."""
    table = []
    if not prof['bands']:
        return None, table
    Lcap = min(L_old, prof['Lmax'] - END_MARGIN)
    for b in sorted(prof['bands'], key=lambda r: -r['L']):
        if b['L'] > Lcap + 1e-9:
            continue
        F = tau_max / max(b['L'], 1e-3)
        m, at, n = under_pad(prof, b['L'], b['s_c'], F, reach)
        row = dict(L_mm=round(b['L'] * 1e3, 1), F_need_n=round(F, 1), sink_centre_mm=round(sink_mm(F), 2), t_centre_mm=round(b['t_min'] * 1e3, 2),
                   worst_margin_mm=round(m, 2), worst_at_mm=None if at is None else round(at, 1), s_c_mm=round(b['s_c'] * 1e3, 2), width_mm=round(b['w'] * 1e3, 1), n=n, ok=bool(n > 0 and m >= 0.))
        table.append(row)
        if row['ok']:
            return dict(L=b['L'], s_c=b['s_c'], w=b['w'], F_need=F, margin_mm=m, reach=reach), table
    return None, table


def choose_lever(prof, L_old, tau_max, reach):
    """The lever the drive pad sits at. A passing lever: the largest one (ranked false). None passes: over the levers scanned with face under
    the pad, those whose need force lies inside the sink law's calibrated range first (all of them when none does), the largest worst
    margin, ties to the larger lever (ranked true). Returns (choice or None, the scan table, the ranking record)."""
    ch, table = _passing_lever(prof, L_old, tau_max, reach)
    if ch is not None:
        return ch, table, dict(ranked=False)
    if not prof['bands']:
        return None, table, dict(ranked=True, reason='no drive face (no lever band)')
    Lcap = min(L_old, prof['Lmax'] - END_MARGIN)
    FMAX = float(max(SINK_TABLE_F_N))
    cands = []
    for b in sorted(prof['bands'], key=lambda r: -r['L']):
        if b['L'] > Lcap + 1e-9:
            continue
        F = tau_max / max(b['L'], 1e-3)
        m, at, n = under_pad(prof, b['L'], b['s_c'], F, reach)
        if n > 0:
            cands.append((m, b, F, at, n))
    pool = [c for c in cands if c[2] <= FMAX + 1e-9] or cands
    best = None
    for c in pool:
        if best is None or c[0] > best[0] + 1e-12:
            best = c
    if best is None:
        return None, table, dict(ranked=True, reason='no admissible lever with face under the pad')
    m, b, F, at, n = best
    ch = dict(L=b['L'], s_c=b['s_c'], w=b['w'], F_need=F, margin_mm=m, reach=reach)
    rec = dict(ranked=True, in_force_range=bool(F <= FMAX + 1e-9), law_force_max_n=round(FMAX, 2), lever_mm=round(b['L'] * 1e3, 1), F_need_n=round(F, 1), worst_margin_mm=round(m, 2),
               worst_at_mm=None if at is None else round(at, 1), n=int(n), across_centre_mm=round(b['s_c'] * 1e3, 2), width_mm=round(b['w'] * 1e3, 1), pad_reach_mm=round(reach * 1e3, 2),
               rule='no lever passes: levers whose need is inside the sink law\'s calibrated force range first, then the largest worst margin, ties to the larger lever')
    return ch, table, rec


def centred_patch(P, D_old, L, s_c, n_fingers=1, device='cpu'):
    """The drive patch (the face against the motion, a pad-wide band of levers round L, half a pad from the lever's end) with its strip across
    centred on the face's centre s_c at that lever (on a curved or unevenly meshed face the median of the face points sits off centre)."""
    fc, fn, vel, lever = _faces(P)
    sel = (fn * vel).sum(1) < -COS
    s = fc @ P['axis']
    w_ = float(np.ptp(s[sel & (np.abs(lever - L) < .001)])) if (sel & (np.abs(lever - L) < .001)).sum() >= 3 else float(np.ptp(s[sel]))
    k = sel & (np.abs(s - s_c) < max(.3 * w_, .002))
    if k.sum() >= 6:
        sel = k
    Lmax = float(lever[sel].max())
    k = sel & (np.abs(lever - L) < (.014 if n_fingers == 1 else .022)) & (lever < Lmax - END_MARGIN)
    if k.sum() >= 8:
        sel = k
    Vs, Fs = trimesh.remesh.subdivide_to_size(P['Va'], P['Fa'], max_edge=.004, max_iter=8)
    area = trimesh.Trimesh(Vs, Fs, process=False).area_faces
    lo3, hi3 = P['box']
    f = S.field_from_mesh(Vs, Fs[sel], lo3, hi3, P['h'], device)
    return dict(sel=sel, fn=fn, fc=fc, area=area, vel=vel, lever=lever, field=f, lever_target=L, across_centre=s_c)


# ---- the actuated part's swept volume

class Turned:
    """A field of the part as it stands after turning by ang (rad) about (axis, origin): read at the point turned back."""

    def __init__(self, f, axis, origin, ang):
        self.f = f
        Rm = S.R.from_rotvec(-float(ang) * np.asarray(axis, float)).as_matrix()
        self.R = torch.tensor(Rm, dtype=torch.float32); self.o = torch.tensor(np.asarray(origin, float), dtype=torch.float32)

    def __call__(self, x):
        return self.f((x - self.o) @ self.R.T + self.o)


def swept_fields(P, n=8):
    """The actuated part at n states of its stroke after rest (lo -> hi), as (fields, values)."""
    vals = np.linspace(P['lo'], P['hi'], n + 1)[1:]
    if P['kind'] == 'revolute':
        return [Turned(P['fa'], P['axis'], P['origin'], v - P['lo']) for v in vals], vals
    return [S.Shifted(P['fa'], -np.asarray(P['axis']) * (v - P['lo'])) for v in vals], vals


def hold_vertices(drive):
    """MANO vertices of every finger that does not drive, and the palm."""
    regs = [r for f_ in S.FINGER_REGIONS if f_ not in drive for r in S.FINGER_REGIONS[f_]]
    return np.flatnonzero(np.isin(S.region_of_vertex(), regs))


def sweep_report(V, P, drive):
    """The holding digits' deepest vertex in the swept part (mm), the stroke state where it is, and the count of vertices ever inside."""
    sf, vals = swept_fields(P)
    hv = torch.tensor(np.asarray(V, np.float32)[hold_vertices(drive)])
    with torch.no_grad():
        d = torch.stack([f_(hv) for f_ in sf])
    k = int(torch.argmin(d.min(1).values))
    return dict(deepest_mm=round(float(-d.min()) * 1e3, 2), at_state=float(vals[k]), n_inside=int((d < 0).any(0).sum()), unit='rad' if P['kind'] == 'revolute' else 'm')


# ---- inter-finger overlap

_FINGER_JOINTS = dict(index=(1, 2, 3), middle=(4, 5, 6), little=(7, 8, 9), ring=(10, 11, 12), thumb=(13, 14, 15))


def _dominant_joint():
    """Each MANO vertex's dominant skinning joint (right hand)."""
    import pickle
    with open(Path(paths.get('mano_models')) / 'MANO_RIGHT.pkl', 'rb') as f:
        return np.asarray(pickle.load(f, encoding='latin1')['weights']).argmax(1)


class SignedInterFinger:
    """Finger A's middle and distal phalanx vertices against finger B's faces, the signed distance along B's face normal at the closest point
    (closest face and barycentric coordinates re-assigned by assign(), the distance differentiable in the vertices)."""

    def __init__(self, faces):
        dom = _dominant_joint()
        F_ = np.asarray(faces, np.int64); self.pairs = []
        for a_, ja in _FINGER_JOINTS.items():
            selA = np.flatnonzero(np.isin(dom, ja[1:]))
            for b_, jb in _FINGER_JOINTS.items():
                if a_ != b_:
                    self.pairs.append((f'{a_}->{b_}', selA, F_[np.isin(dom[F_], jb).all(1)]))
        self.asg = None

    def measure(self, V):
        """{pair: (count, depth mm)} of the vertices more than 1 mm behind the other finger's surface (within 15 mm of it)."""
        V = np.asarray(V, np.float64); out = {}
        for nm, selA, fb in self.pairs:
            m_ = trimesh.Trimesh(V, fb, process=False)
            q, dist, tri = trimesh.proximity.closest_point(m_, V[selA])
            sd = ((V[selA] - q) * m_.face_normals[tri]).sum(1)
            ins = (sd < -0.001) & (dist < 0.015)
            if ins.any():
                out[nm] = (int(ins.sum()), round(float(-sd[ins].min()) * 1e3, 2))
        return out

    def assign(self, V):
        V = np.asarray(V, np.float64); self.asg = []
        for nm, selA, fb in self.pairs:
            m_ = trimesh.Trimesh(V, fb, process=False)
            q, dist, tri = trimesh.proximity.closest_point(m_, V[selA])
            k_ = dist < 0.015
            if k_.any():
                tf = fb[tri[k_]]
                bc = trimesh.triangles.points_to_barycentric(V[tf], q[k_])
                self.asg.append((torch.as_tensor(selA[k_]), torch.as_tensor(tf), torch.as_tensor(bc, dtype=torch.float32)))

    def loss(self, V):
        """Sum over the assigned pairs of relu(-signed distance)^2 (m^2)."""
        tot = V.sum() * 0.
        for ia, tf, bc in (self.asg or []):
            T_ = V[tf]; q_ = (bc[:, :, None] * T_).sum(1)
            n_ = torch.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0], dim=1); n_ = n_ / n_.norm(dim=1, keepdim=True).clamp_min(1e-12)
            tot = tot + (torch.relu(-((V[ia] - q_) * n_).sum(1)) ** 2).sum()
        return tot


# ---- the lever drive step

STEPS = 400               # drive phase steps
CLEAR_STEPS = 300         # hold-clear phase steps
CLEAR_MARGIN_MM = 1.5     # holding digits kept this far outside the swept part
SELF_W, SELF_TOL_MM = 30., .5        # inter-finger clearance (calibrated on the input grasp): weight x mm^2, tolerance
IF_W, IF_TOL_MM = 30., 1.            # signed inter-finger overlap: weight x mm^2, tolerance
SWEEP_TOL_MM = 1.         # holding digits' deepest vertex in the swept part
ACROSS_TOL_MM = 1.        # the pad's centring across the face (recorded, not required)
LEVER_W = CENTRE_W = 1.


def lever_drive(episode_dir, fit_dir, out_dir):
    """The drive digit of a lever grasp onto the patch at the chosen lever. The optimized grasp's wrist and holding digits stay; the holding
    digits first bend out of the actuated part's swept volume (keeping their contacts with the base), then the drive digit's joints move its pad onto the
    patch, at the lever and centred across the face, with no penetration and no finger overlap. Writes out_dir/joint_grasp_trace.npz and
    .json (the grasp optimization's format, record 'drive_step'); with no usable lever the input grasp is copied unchanged (ok false).
    Returns dict(status, fit: out_dir, drive_ok, drive_step)."""
    r = drive_setup(episode_dir, fit_dir)
    z, P, D, drive, Moi, tau_max = r['z'], r['P'], r['D'], r['drive'], r['Moi'], r['tau_max']
    prm, go, hp0, tr = S.hand_params(z)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    js = json.loads((Path(fit_dir) / 'joint_grasp_trace.json').read_text(encoding='utf-8'))
    L_old = D.get('lever_target')
    prof = face_profile(P)
    pad_idx = {g_: S.pad_core(S.FINGER_REGIONS[g_][2]) for g_ in drive}
    Vl0 = np.asarray(z['hand_vertices'][-1], float) @ Moi[:3, :3].T + Moi[:3, 3]
    reach0 = max(pad_reach(Vl0, pad_idx[g_], P) for g_ in drive) if P['kind'] == 'revolute' else 0.
    ch, table, ranking = choose_lever(prof, L_old or 0., tau_max, reach0) if P['kind'] == 'revolute' else (None, [], {})
    rule = dict(name='the face under the pad at least twice the pad sink thick along the motion, centred across', tau_max_nm=tau_max, pad_reach_mm=round(reach0 * 1e3, 2),
                force_data_lever_mm=None if L_old is None else round(L_old * 1e3, 1), table=table)
    if ch is None:
        np.savez(out / 'joint_grasp_trace.npz', **z)
        js['drive_step'] = dict(ok=False, lever_rule=rule, reason=('no lever on the drive face is thick enough under the pad for the simulated pad'
                                                                   if P['kind'] == 'revolute' else 'the lever rule is for a revolute drive'), source_fit=str(fit_dir), lever_ranking=ranking)
        (out / 'joint_grasp_trace.json').write_text(json.dumps(js, indent=1, default=float), encoding='utf-8')
        return dict(status='ok', fit=out, drive_ok=False, drive_step=js['drive_step'])
    Lt, s_t = float(ch['L']), float(ch['s_c'])
    D3 = centred_patch(P, D, Lt, s_t, n_fingers=len(drive))
    t_ = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    Rl, tl = t_(Moi[:3, :3]), t_(Moi[:3, 3])
    idx = [j for g_ in drive for j in S.POSE_JOINTS[g_]]
    mask = torch.zeros(15, 3); mask[idx] = 1.
    delta = torch.zeros(15, 3, requires_grad=True)
    pads = {g_: torch.as_tensor(S.pad_core(S.FINGER_REGIONS[g_][2])) for g_ in drive}
    regs = torch.as_tensor(np.flatnonzero(np.isin(S.region_of_vertex(), [rr for g_ in drive for rr in S.FINGER_REGIONS[g_]])))
    term = S.pad_facing(drive, D3)
    opt = torch.optim.Adam([delta], lr=.01)
    SC = K._SelfCollisionTerm(torch.as_tensor(np.asarray(z['hand_vertices'][-1], np.float32)), 'cpu')
    IFT = SignedInterFinger(np.asarray(z['hand_faces']))
    if_before = IFT.measure(np.asarray(z['hand_vertices'][-1], float))
    hp_t = t_(hp0).reshape(15, 3)
    ax_t, org_t = t_(P['axis']), t_(P['origin'])

    def pad_lever(xp):
        rr = xp - org_t
        return torch.linalg.norm(rr - (rr @ ax_t)[:, None] * ax_t[None], dim=1).mean()

    def pad_across(xp):
        return (xp @ ax_t).mean()

    def fwd(dl):
        p = dict(prm, hand_pose=(hp_t + dl * mask).reshape(45))
        V, Jt = K.mano_forward(p, 'cpu')
        return V.reshape(-1, 3), Jt.reshape(-1, 3)

    # hold-clear phase: the holding digits' own joints bend them out of the part's swept volume, each keeping its base contact
    sw_f, _ = swept_fields(P)
    hold_f = [g_ for g_ in ('thumb', 'middle', 'ring', 'little', 'index') if g_ not in drive]
    hv_i = torch.as_tensor(np.flatnonzero(np.isin(S.region_of_vertex(), [r_ for g_ in hold_f for r_ in S.FINGER_REGIONS[g_]])))
    idx_h = [j for g_ in hold_f for j in S.POSE_JOINTS[g_]]
    mask_h = torch.zeros(15, 3); mask_h[idx_h] = 1.
    dh = torch.zeros(15, 3, requires_grad=True)
    with torch.no_grad():
        V0_, _ = fwd(torch.zeros(15, 3)); x0_ = V0_ @ Rl.T + tl
        d0_ = P['fb'](x0_[hv_i]); touch_i = hv_i[(d0_ < 2e-3)]
        sw0 = float(-min(f_(x0_[hv_i]).min() for f_ in sw_f)) * 1e3
    opt_h = torch.optim.Adam([dh], lr=.01)
    if0_ = IFT.measure(V0_.numpy())
    for st in range(CLEAR_STEPS if (sw0 > -CLEAR_MARGIN_MM or if0_) else 0):
        if st % 20 == 0:
            with torch.no_grad():
                IFT.assign(K.mano_forward(dict(prm, hand_pose=(hp_t + dh * mask_h).reshape(45)), 'cpu')[0].reshape(-1, 3).numpy())
        p_h = dict(prm, hand_pose=(hp_t + dh * mask_h).reshape(45))
        Vh, _ = K.mano_forward(p_h, 'cpu'); Vh = Vh.reshape(-1, 3); xh = Vh @ Rl.T + tl
        sw_l = sum((torch.relu(CLEAR_MARGIN_MM * 1e-3 - f_(xh[hv_i])) ** 2).sum() for f_ in sw_f) / len(sw_f) * 1e6
        keep_l = (torch.relu(P['fb'](xh[touch_i])) ** 2).sum() * 1e6 if len(touch_i) else xh.sum() * 0.
        pen_l = (torch.relu(-P['fb'](xh[hv_i]) - 2e-4) ** 2).sum() * 1e6 + (torch.relu(-P['fa'](xh[hv_i]) - 2e-4) ** 2).sum() * 1e6
        loss_h = 100. * sw_l + 10. * keep_l + 30. * pen_l + SELF_W * SC.loss(Vh) * 1e6 + 3. * ((dh * mask_h) ** 2).sum() + IF_W * IFT.loss(Vh) * 1e6
        opt_h.zero_grad(); loss_h.backward(); opt_h.step()
    with torch.no_grad():
        hp_t = hp_t + dh.detach() * mask_h
        V1_, _ = fwd(torch.zeros(15, 3)); x1_ = V1_ @ Rl.T + tl
        sw1 = float(-min(f_(x1_[hv_i]).min() for f_ in sw_f)) * 1e3
        lost = int((P['fb'](x1_[touch_i]) > 2e-3).sum()) if len(touch_i) else 0
    hold_clear = dict(before_deepest_mm=round(sw0, 2), after_deepest_mm=round(sw1, 2), joints_moved_deg=round(float(torch.rad2deg((dh.detach() * mask_h).norm(dim=-1).max())), 1),
                      contacts=int(len(touch_i)), contacts_lost=lost, ran=bool(sw0 > -CLEAR_MARGIN_MM or if0_), inter_finger_in=if0_, inter_finger_out=IFT.measure(V1_.numpy()))

    # drive phase: the drive digit's joints put its pad on the patch at the lever, centred across
    for st in range(STEPS):
        if st % 20 == 0:
            with torch.no_grad():
                IFT.assign(fwd(delta)[0].numpy())
        V, Jt = fwd(delta)
        x = V @ Rl.T + tl
        pad_e = sum((D3['field'](x[i]) ** 2).mean() for i in pads.values()) * 1e6
        pa = torch.relu(-P['fa'](x[regs])).max() * 1e3; pb = torch.relu(-P['fb'](x[regs])).max() * 1e3
        pen = (torch.relu(-P['fa'](x[regs]) - 2e-4) ** 2).sum() * 1e6 + (torch.relu(-P['fb'](x[regs]) - 2e-4) ** 2).sum() * 1e6
        loss = pad_e + 30. * pen + .02 * term(x, None, None, None, None) + 3. * ((delta * mask) ** 2).sum()
        loss = loss + LEVER_W * sum((pad_lever(x[i]) - Lt) ** 2 for i in pads.values()) * 1e6
        loss = loss + CENTRE_W * sum((pad_across(x[i]) - s_t) ** 2 for i in pads.values()) * 1e6
        loss = loss + SELF_W * SC.loss(V) * 1e6
        loss = loss + IF_W * IFT.loss(V) * 1e6
        opt.zero_grad(); loss.backward(); opt.step()

    def self_rep(V_):
        r_ = SC.report(V_)
        return dict(count=int(r_['self_collision_count']), max_deficit_mm=round(1e3 * float(r_['self_collision_max_deficit']), 2),
                    min_distance_mm=round(1e3 * float(r_['self_collision_min_distance']), 2))

    with torch.no_grad():
        self_before = self_rep(fwd(torch.zeros(15, 3))[0])
        V, Jt = fwd(delta)
        self_after = self_rep(V)
        x = V @ Rl.T + tl
        gap = {g_: round(float(D3['field'](x[i]).abs().mean()) * 1e3, 2) for g_, i in pads.items()}
        pa = float(torch.relu(-P['fa'](x[regs])).max()) * 1e3; pb = float(torch.relu(-P['fb'](x[regs])).max()) * 1e3
        moved = float(torch.rad2deg((delta * mask).norm(dim=-1).max()))
        lev_out = {g_: float(pad_lever(x[i])) for g_, i in pads.items()}
        acr_out = {g_: float(pad_across(x[i])) for g_, i in pads.items()}
    # the lever rule at the achieved pad: the face under it, and its centring across
    chk = {}
    for g_ in drive:
        L_a, s_a = lev_out[g_], acr_out[g_]
        reach_a = pad_reach(x.numpy(), pad_idx[g_], P)
        m_, at_, n_ = under_pad(prof, L_a, s_a, tau_max / max(L_a, 1e-3), reach_a)
        sc_, w_ = centre_at(prof, L_a)
        chk[g_] = dict(lever_mm=round(L_a * 1e3, 1), pad_reach_mm=round(reach_a * 1e3, 2), F_need_n=round(tau_max / max(L_a, 1e-3), 1), worst_margin_mm=round(m_, 2), worst_at_mm=None if at_ is None else round(at_, 1),
                       across_off_mm=None if sc_ is None else round((s_a - sc_) * 1e3, 2), face_width_mm=None if w_ is None else round(w_ * 1e3, 1), n=n_)
    ok_gap = bool(max(gap.values()) <= 3.)
    ok_self = bool(self_after['max_deficit_mm'] <= SELF_TOL_MM)
    if_after = IFT.measure(V.numpy())
    ok_if = bool(max([v_[1] for v_ in if_after.values()] or [0.]) <= IF_TOL_MM)
    sweep = sweep_report(x.numpy(), P, drive)
    ok_sweep = bool(sweep['deepest_mm'] <= SWEEP_TOL_MM)
    ok_thick = all(c_['n'] > 0 and c_['worst_margin_mm'] >= 0. for c_ in chk.values())
    ok_centre = all(c_['across_off_mm'] is not None and abs(c_['across_off_mm']) <= ACROSS_TOL_MM for c_ in chk.values())
    Vn = V.numpy().astype(np.float32)
    hp = (hp_t + delta.detach() * mask).reshape(45).numpy().astype(np.float32)
    z2 = dict(z); z2['hand_vertices'] = Vn[None]; z2['hand_pose'] = hp[None]
    for k in ('hand_global_orient', 'hand_transl'):
        z2[k] = np.asarray(z[k][-1:], np.float32)
    np.savez(out / 'joint_grasp_trace.npz', **z2)
    js['drive_step'] = dict(pad_lever_mm={g_: round(v * 1e3, 1) for g_, v in lev_out.items()}, lever_target_mm=round(Lt * 1e3, 1), across_target_mm=round(s_t * 1e3, 2),
                            pad_gap_mm=gap, in_part_mm=round(pa, 2), in_base_mm=round(pb, 2), joints_moved_deg=round(moved, 1), lever_check=chk,
                            ok=bool(ok_gap and ok_thick and ok_self and ok_sweep and ok_if), ok_parts=dict(gap=ok_gap, thick=ok_thick, self=ok_self, sweep=ok_sweep, inter_finger=ok_if, centred_within_tol=ok_centre),
                            inter_finger=dict(before=if_before, after=if_after, weight=IF_W, tol_mm=IF_TOL_MM, term='signed distance along the other finger\'s face normal'),
                            sweep=dict(sweep, tol_mm=SWEEP_TOL_MM), hold_clear=hold_clear, lever_rule=rule, source_fit=str(fit_dir),
                            self_collision=dict(before=self_before, after=self_after, weight=SELF_W, tol_mm=SELF_TOL_MM, term='inter-finger clearance calibrated on the input fit'),
                            lever_ranking=ranking)
    (out / 'joint_grasp_trace.json').write_text(json.dumps(js, indent=1, default=float), encoding='utf-8')
    return dict(status='ok', fit=out, drive_ok=bool(js['drive_step']['ok']), drive_step=js['drive_step'])
