"""Part model of the hand-part co-simulation (supplement "Simulation details", part model equation).

The part resists the hand with inertia, friction and weight. For a part with joint state q, the moment the hand applies about
the joint axis is

    M_part = I q'' + M_f tanh(q' / q'_0) + c_v q' - M_g(q) + M_cb(q)

with the moment of inertia I = m r_g^2 (mass m, radius of gyration r_g about the axis), the joint's constant friction M_f and
viscous friction c_v, the moment of gravity M_g and a counterbalance M_cb. `PartModel` derives these quantities from the moving
part's mesh and evaluates M_part along a planned motion; its counterbalance is a linear spring (k_s), and callers that hold a
share of gravity at every angle add that share to the result themselves.

build() is the part-model step of a bundle: it writes the bundle's part_model.json (the part's joint, mass, inertia, friction and
counterbalance) and tau_req_world.npz (what the hand applies on every frame of the body motion).
"""
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

from fulldexart.scene import episode_object as EO
from fulldexart.scene import part_mass as PMS

DENSITY = 400.0               # kg / m^3 of a part whose mass comes from its volume
MASS_BOUNDS = (0.05, 15.0)    # kg, the bounds of a mass from the volume
SLAB_T = 0.025                # m, the least leaf thickness of a slab-like part (thinnest box extent < 0.25 x the middle one)
F_FLOOR = 2.0                 # N, the constant friction's floor as a force at the part's radius of gyration (hinge) or along the slide
VISC_OMEGA_REF = 2.0          # rad / s, the joint speed at which the viscous friction equals the constant friction (hinge)
SLIDE_V_REF = 0.2             # m / s, the same for a slide
SLIDE_V0 = 0.002              # m / s, the smoothing speed of a slide's constant friction
COUNTERBALANCE_SHARE = 1.0    # the share of the part's moment of gravity the counterbalance holds at every angle


class PartModel:
    """The moving part about its joint, from its mesh (V, F: world frame, start state) and the joint axis (axis_p, axis_d).

    m           mass: |signed mesh volume| x density, clamped to [0.05, 15] kg; a mesh that encloses no volume (open sheets)
                counts as a 1 cm slab over its two largest bounding-box extents
    com0        centre of mass at the start state: the volume centroid when the mesh encloses volume and it lies within 0.5 m
                of the area centroid, else the area centroid
    rg, I       radius of gyration about the axis (area-weighted over the triangles) and I = m rg^2
    tau_c       constant joint friction M_f = max(tau_c_min, resist m g rg) (N m); visc: viscous friction c_v (N m s / rad)
    horizontal  the axis is horizontal (|a_z| < 0.5)
    k_s         linear counterbalance spring (N m / rad): `counterbalance` x the gravity moment at the planned motion's middle
                angle, per radian, on a horizontal hinge heavier than 1 kg; else 0
    Angles are radians about the unit axis a (right-hand rule) from the start state; theta_plan is the planned motion.
    Callers may set m, I, tau_c, visc and k_s after construction (mass from the asset, friction floors, other counterbalances).
    """

    def __init__(self, V, F, axis_p, axis_d, theta_plan, fps=30., density=400., tau_c_min=0.15, resist=0.05,
                 counterbalance=0.8, visc=0.02):
        tri = V[F]
        vol6 = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        vol = float(vol6.sum() / 6.)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        cen = tri.mean(1)
        com = (cen * area[:, None]).sum(0) / area.sum()
        if abs(vol) > 1e-6:
            c2 = (vol6[:, None] * tri.sum(1)).sum(0) / (24. * vol)
            if np.all(np.isfinite(c2)) and np.linalg.norm(c2 - com) < 0.5:
                com = c2
        else:
            ext = V.max(0) - V.min(0)
            vol = float(np.prod(np.sort(ext)[1:]) * 0.01)
        self.m = float(np.clip(abs(vol) * density, 0.05, 15.))
        a = axis_d / np.linalg.norm(axis_d)
        r = cen - axis_p
        r_perp = r - (r @ a)[:, None] * a
        self.rg = float(np.sqrt((area * (r_perp ** 2).sum(1)).sum() / area.sum()))
        self.I = self.m * self.rg ** 2
        self.a, self.p, self.com0 = a, np.asarray(axis_p, float), com
        self.tau_c = max(tau_c_min, resist * self.m * 9.81 * self.rg)
        self.visc = visc
        self.horizontal = abs(a[2]) < 0.5
        th = np.asarray(theta_plan, float)
        mid = int(np.argmin(np.abs(th - 0.5 * th[-1])))
        tg_mid = self.tau_g(th[mid])
        self.k_s = (counterbalance * tg_mid / th[mid]) if (self.horizontal and self.m > 1.0 and abs(th[mid]) > 1e-3) else 0.
        self.fps = fps

    def com(self, th):
        """Centre of mass at joint angle th."""
        return R.from_rotvec(self.a * th).apply(self.com0 - self.p) + self.p

    def tau_g(self, th):
        """Moment of gravity M_g about +a at joint angle th (N m)."""
        return float(np.cross(self.com(th) - self.p, self.m * np.array([0., 0., -9.81])) @ self.a)

    def required(self, th_plan):
        """(M_part, angular velocity) per planned frame: the moment the hand applies about +a for the planned angles (inertia,
        friction, minus gravity, plus the counterbalance k_s q). The angles are smoothed (Gaussian, 1.5 frames) before
        differentiating at fps; the constant friction is smoothed over q'_0 = 2 deg/s."""
        thf = gaussian_filter1d(np.asarray(th_plan, float), 1.5, mode='nearest')
        om = np.gradient(thf) * self.fps
        al = np.gradient(om) * self.fps
        tg = np.array([self.tau_g(t) for t in th_plan])
        tsp = -self.k_s * np.asarray(th_plan)
        return self.I * al + self.tau_c * np.tanh(om / np.radians(2.)) + self.visc * om - tg - tsp, om


def _counterbalance_spring(PM, th_plan, min_kg, share=0.8):
    """The linear counterbalance spring of PartModel (share x the moment of gravity at the planned motion's middle angle, per
    radian) on a horizontal hinge heavier than min_kg; else 0."""
    th = np.asarray(th_plan, float)
    mid = int(np.argmin(np.abs(th - 0.5 * th[-1])))
    tg_mid = PM.tau_g(th[mid])
    return (share * tg_mid / th[mid]) if (PM.horizontal and PM.m > min_kg and abs(th[mid]) > 1e-3) else 0.


def _set_mass(PM, m, th_plan, tau_c_min, min_kg, resist=0.05):
    """The PartModel quantities from mass m: inertia m r_g^2, constant friction max(tau_c_min, resist m g r_g) and the linear
    counterbalance spring."""
    PM.m = float(m)
    PM.I = PM.m * PM.rg ** 2
    PM.tau_c = max(tau_c_min, resist * PM.m * 9.81 * PM.rg)
    PM.k_s = _counterbalance_spring(PM, th_plan, min_kg)


def _slab_mass(PM, V, F, th_plan, tau_c_min, min_kg, pitch=0.005):
    """Mass from the part's volume: the voxel-filled mesh (5 mm voxels), at least the panel area x SLAB_T for a slab-like part
    (an open panel's voxel fill is a thin shell), x DENSITY within MASS_BOUNDS; then as _set_mass. Returns the volume (m^3)."""
    tm = trimesh.Trimesh(V, F, process=False)
    vol = float(tm.voxelized(pitch).fill().volume)
    obb = tm.bounding_box_oriented
    ext = np.asarray(obb.primitive.extents, float)
    axes = np.asarray(obb.primitive.transform, float)[:3, :3]
    order = np.argsort(ext)
    if ext[order[0]] < 0.25 * ext[order[1]]:
        area = float(ConvexHull(np.asarray(V, float) @ axes[:, order[1:]]).volume)
        vol = max(vol, area * SLAB_T)
    _set_mass(PM, np.clip(vol * DENSITY, *MASS_BOUNDS), th_plan, tau_c_min, min_kg)
    return vol


def build(bundle_dir, episode, spring_from=None, counterbalance_min_kg=0.0):
    """Write part_model.json and tau_req_world.npz into bundle `bundle_dir` of interaction episode `episode` (its folder).

    The moving part is the union of the episode's affected parts (start state, world frame) about the bundle's joint axis; its
    joint follows the bundle's planned motion theta. The mass is the asset's annotated part mass where it is plausible, else
    _slab_mass. The constant friction is F_FLOOR at the radius of gyration or 5 % of the weight there, whichever is larger. A hinge
    (revolute or continuous joint) gets the counterbalance COUNTERBALANCE_SHARE x its moment of gravity at every angle when it is a
    horizontal hinge heavier than `counterbalance_min_kg`; `spring_from`, the first motion's bundle for the bundle of a replanned
    motion of the same part from the same start, keeps that bundle's counterbalance. A slide is a mass with friction along the
    axis. A part carried along a planned path is posed kinematically: its record is the force the hand applies at its centre.
    tau_req_world.npz holds, per frame of the body motion, the moment (N m, about +axis_dir_world) or force (N) the hand applies,
    0 outside the manipulation. Returns the part-model record."""
    bd, E = Path(bundle_dir), Path(episode)
    z = np.load(bd / 'bundle.npz', allow_pickle=True)
    s = json.loads((bd / 'seat.json').read_text(encoding='utf-8'))
    cid = s['cid']
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    aff = set(int(p) for p in (art.get('affected_pids') or [art.get('actuated_pid')]))
    pw = EO.load_object(E / 'stage3')['part_world']
    meshes = [(np.asarray(v, float), np.asarray(f)) for pid, (v, f) in pw.items() if int(pid) in aff]
    Vp = np.concatenate([v for v, f in meshes])
    off = np.cumsum([0] + [len(v) for v, f in meshes])
    Fp = np.concatenate([f + o for (v, f), o in zip(meshes, off)])
    m0, m1 = s['segments']['manipulation']
    th_abs = np.asarray(z['theta'], float)
    th = th_abs - th_abs[0]               # the part mesh is at the episode's start state: angles from the start
    axis_p, axis_d = np.asarray(z['axis_point_world'], float), np.asarray(z['axis_dir_world'], float)
    PM = PartModel(Vp, Fp, axis_p, axis_d, th[m0:m1])
    tc_min = F_FLOOR * PM.rg
    m_signed, vox_l = PM.m, None
    m_as, asset_info = PMS.moving_part_mass(E, aff, V=Vp)
    if m_as is not None:
        _set_mass(PM, m_as, th[m0:m1], tc_min, counterbalance_min_kg)
        asset_info = dict(asset_info, used=True)
    else:
        vox_l = _slab_mass(PM, Vp, Fp, th[m0:m1], tc_min, counterbalance_min_kg) * 1e3
        asset_info = dict(asset_info, used=False, fallback='slab')
    PM.visc = float(PM.tau_c / VISC_OMEGA_REF)
    jt = 'prismatic' if str(art.get('joint_type', 'revolute')) == 'prismatic' else 'revolute'
    if json.loads((Path(s['body_run']) / 'articulation_state.timeline.json').read_text(encoding='utf-8')).get('joint_type') == 'path':
        jt = 'path'
    mesh = dict(pids=sorted(aff), n_vertices=int(len(Vp)), n_faces=int(len(Fp)))
    mesh_src = dict(source='episode_object.load_object(<ep>/stage3)["part_world"], pids in articulation_state affected_pids', **mesh)
    mass_rule = dict(mode='asset', signed_volume_mass_kg=float(m_signed), volume_l=vox_l, density_kg_m3=DENSITY,
                     bounds_kg=list(MASS_BOUNDS))
    if jt == 'path':
        m_ = float(PM.m)
        T_ = np.asarray(z['part_T_world'], float)
        com0 = np.asarray(Vp, float).mean(0)
        com = np.einsum('kij,j->ki', T_[:, :3, :3], com0) + T_[:, :3, 3]
        acc = np.gradient(np.gradient(com, axis=0) * 30.0, axis=0) * 30.0
        F_hand = m_ * (acc - np.array([0., 0., -9.81]))
        pm = dict(joint='path', mass_kg=m_, mass_source=f'asset ({asset_info})', com_rest_world=com0.tolist(),
                  theta_start=float(th_abs[0]), theta_convention="the planned path's progress (m of the part centre's arc length)",
                  axis_point_world=axis_p.tolist(), axis_dir_world=axis_d.tolist(),
                  hand_force_max_N=float(np.linalg.norm(F_hand, axis=1).max()), weight_N=float(m_ * 9.81), mesh=mesh)
        (bd / 'part_model.json').write_text(json.dumps(pm, indent=1), encoding='utf-8')
        np.savez(bd / 'tau_req_world.npz', frames=np.arange(len(th)), theta=th_abs, theta_rel=th, tau_req=np.linalg.norm(F_hand, axis=1),
                 force_req_world=F_hand)
        print(f"{cid}: carried part, mass {m_:.3f} kg; hand force max {pm['hand_force_max_N']:.2f} N", flush=True)
        return pm
    if jt == 'prismatic':
        a_ = axis_d / np.linalg.norm(axis_d)
        m_ = float(PM.m)
        F_c = max(F_FLOOR, 0.05 * m_ * 9.81)
        visc_ = F_c / SLIDE_V_REF
        sp_ = gaussian_filter1d(th[m0:m1], 1.5) if m1 - m0 > 3 else th[m0:m1]
        v_ = np.gradient(sp_) * 30.0
        acc_ = np.gradient(v_) * 30.0
        g_ = np.array([0., 0., -9.81])
        F_req = m_ * acc_ + F_c * np.tanh(v_ / SLIDE_V0) + visc_ * v_ - m_ * float(g_ @ a_)
        tau_full = np.zeros(len(th))
        tau_full[m0:m1] = F_req
        pm = dict(joint='prismatic', mass_kg=m_, F_c_N=F_c, visc_Ns_per_m=visc_, k_s_N_per_m=0.0, v0_m_s=SLIDE_V0, g_world=g_.tolist(),
                  axis_point_world=axis_p.tolist(), axis_dir_world=a_.tolist(), gravity_along_slide_N=float(-m_ * (g_ @ a_)),
                  theta_start=float(th_abs[0]), theta_convention='slide (m) relative to the start state (theta_start)', mesh=mesh_src,
                  sign='tau_req = the force the HAND applies along +axis_dir_world (N); theta = the slide along it (m)',
                  mass_rule=dict(mass_rule, asset=asset_info))
        (bd / 'part_model.json').write_text(json.dumps(pm, indent=1), encoding='utf-8')
        np.savez(bd / 'tau_req_world.npz', frames=np.arange(len(th)), theta=th_abs, theta_rel=th, tau_req=tau_full)
        print(f'{cid}: slide, mass {m_:.2f} kg, F_c {F_c:.2f} N; F_req max {F_req.max():+.2f} min {F_req.min():+.2f} N', flush=True)
        return pm
    spring_ref = ref_cb = None
    if spring_from is not None:
        rp_ = Path(spring_from) / 'part_model.json'
        ref = json.loads(rp_.read_text(encoding='utf-8'))
        if (ref.get('joint') == jt and abs(float(ref.get('mass_kg', -1.)) - float(PM.m)) < 1e-6
                and abs(float(ref.get('theta_start_rad', 1e9)) - float(th_abs[0])) < 1e-4):
            spring_ref = dict(source=str(rp_), k_s_computed=float(PM.k_s), theta_mid_ref_rad=ref.get('theta_mid_rad'))
            PM.k_s = float(ref.get('k_s_Nm_per_rad', PM.k_s))
            ref_cb = ref.get('counterbalance')
            print(f"   spring from {rp_}: k_s {spring_ref['k_s_computed']:.3f} -> {PM.k_s:.3f} N m/rad", flush=True)
        else:
            print(f'   spring from {rp_}: not the same part and start: keeping the computed k_s {PM.k_s:.3f}', flush=True)
    tau, om = PM.required(th[m0:m1])
    cb_info = None
    if float(PM.k_s) != 0.0 or ref_cb is not None:
        # the counterbalance holds COUNTERBALANCE_SHARE of the moment of gravity at every angle: a table over the joint's range
        # (+- 10 deg) added to the hand's required moment, in place of the spring
        CB = COUNTERBALANCE_SHARE
        jr_ = json.loads((E / 'input_state.json').read_text(encoding='utf-8'))['scene']['objects']['target']['joints'][art.get('bound_joint_id')]
        lo_ = min(float(jr_['range_min']), float(th_abs.min())) - np.radians(10.)
        hi_ = max(float(jr_['range_max']), float(th_abs.max())) + np.radians(10.)
        qa_ = np.linspace(lo_, hi_, int(np.ceil((hi_ - lo_) / np.radians(1.))) + 1)
        tab_ = [CB * PM.tau_g(q_ - th_abs[0]) for q_ in qa_]
        cb_info = dict(rule=f'tau_table = {CB:g} tau_g(theta) (gravity-tracking), k_s 0', c=CB,
                       k_s_linear=float(PM.k_s) if float(PM.k_s) != 0.0 else (ref_cb or {}).get('k_s_linear'),
                       from_first_pass=bool(ref_cb is not None and float(PM.k_s) == 0.0))
        PM.k_s = 0.0
        tau, om = PM.required(th[m0:m1])
        tau = tau + np.interp(th_abs[m0:m1], qa_, tab_)
    tau_full = np.zeros(len(th))
    tau_full[m0:m1] = tau
    mid = int(np.argmin(np.abs(th[m0:m1] - 0.5 * th[m1 - 1])))
    pm = dict(joint=jt, mass_kg=PM.m, com_rest_world=PM.com0.tolist(), r_g_m=PM.rg, I_kgm2=PM.I, tau_c_Nm=PM.tau_c, visc=PM.visc,
              k_s_Nm_per_rad=PM.k_s, theta_mid_rad=float(th[m0 + mid]), theta_start_rad=float(th_abs[0]),
              theta_convention='relative to the start state (theta_start_rad)', g_world=[0., 0., -9.81], horizontal=bool(PM.horizontal),
              axis_point_world=axis_p.tolist(), axis_dir_world=axis_d.tolist(),
              mesh=mesh_src,
              visc_rule=dict(mode='tauc', omega_ref_rad_s=VISC_OMEGA_REF),
              tau_c_floor=dict(mode='rg', f_floor_N=F_FLOOR, floor_Nm=float(tc_min)), coulomb_smoothing='tanh(omega / 2 deg/s)',
              theta_smoothing='gaussian 1.5 frames before differentiating',
              sign='tau_req = the moment the HAND applies about +axis_dir_world; theta + about axis_dir_world (right-hand rule)')
    if spring_ref is not None:
        pm['spring_from'] = spring_ref
    if cb_info is not None:
        pm['tau_table'] = dict(theta=qa_.tolist(), tau=[float(x) for x in tab_])
        pm['counterbalance'] = cb_info
    pm['mass_rule'] = dict(mass_rule, slab_t_m=SLAB_T, asset=asset_info)
    (bd / 'part_model.json').write_text(json.dumps(pm, indent=1), encoding='utf-8')
    np.savez(bd / 'tau_req_world.npz', frames=np.arange(len(th)), theta=th_abs, theta_rel=th, tau_req=tau_full)
    print(f'{cid[:30]:30s} mass {PM.m:.3f} kg r_g {PM.rg:.3f} tau_c {PM.tau_c:.3f} k_s {PM.k_s:.3f} horizontal {PM.horizontal} | '
          f'tau_req world max {tau.max():+.3f} min {tau.min():+.3f} theta end {np.degrees(th[m1 - 1]):.1f}', flush=True)
    return pm
