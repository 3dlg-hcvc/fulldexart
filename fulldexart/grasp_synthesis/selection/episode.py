"""The interaction episode as the grasp selection sees it: the part's motion, the object's moving and fixed parts, the still scene
solids around the part, the part's quasi-static load model, and the subject's arm proportions."""
import json
from pathlib import Path

import numpy as np

from .mesh_distance import MeshDistance

SCENE_REACH_M = 0.30          # scene nodes whose box comes within a hand's length of the part's swept box
MASS_DENSITY = 400.           # kg / m^3, the part mass where the asset has none
PART_FRAMES = 9               # frames of the motion the wrist check and the body-aware ranking use


def slab_mass(V, F, density=MASS_DENSITY, pitch=0.005, slab_t=0.025):
    """Fallback part mass: the voxel-filled volume, or the panel area x 2.5 cm for slab-like parts, x density, clamped to
    0.05-15 kg."""
    import trimesh
    from scipy.spatial import ConvexHull
    tm = trimesh.Trimesh(V, F, process=False)
    vol = float(tm.voxelized(pitch).fill().volume)
    obb = tm.bounding_box_oriented
    ext = np.asarray(obb.primitive.extents, float)
    axes = np.asarray(obb.primitive.transform, float)[:3, :3]
    order = np.argsort(ext)
    if ext[order[0]] < 0.25 * ext[order[1]]:
        vol = max(vol, float(ConvexHull(np.asarray(V, float) @ axes[:, order[1:]]).volume) * slab_t)
    return float(np.clip(vol * density, 0.05, 15.))


def closed_surface(v, f):
    """Whether a surface has no boundary: with vertices identified by position, every edge is traversed as often in one
    direction as in the other. The winding number of a closed surface is exact (an integer off the surface), so its inside is
    defined whatever its thickness."""
    _, vid = np.unique(np.asarray(v, np.float64), axis=0, return_inverse=True)
    F = vid.reshape(-1)[np.asarray(f, np.int64)]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    if not len(e):
        return False
    _, k = np.unique(e.min(1) * (int(F.max()) + 1) + e.max(1), return_inverse=True)
    return not np.any(np.bincount(k.reshape(-1), weights=np.where(e[:, 0] < e[:, 1], 1., -1.)))


class SelectionEpisode:
    """Episode context of the selection checks (world z-up episode frame)."""

    def __init__(self, E, device, scene_check=True):
        from fulldexart.body_motion import hand_path as CGP
        from fulldexart.scene import episode_object as EO
        from fulldexart.scene import hand_comfort_gate as HC
        self.E, self.device = Path(E), device
        self.hc = HC.HandComfort(self.E)
        self.floor_z = self.hc.floor_z
        self.M, self.art = CGP.part_motion(self.E, 1)
        self.moving = set(int(p) for p in (self.art.get('affected_pids') or [self.art.get('actuated_pid')]))
        pw = EO.load_object(self.E / 'stage3')['part_world']
        self.mov = [MeshDistance(v, f, device) for pid, (v, f) in pw.items() if int(pid) in self.moving and int(pid) < 10000]
        self.fix = [MeshDistance(v, f, device) for pid, (v, f) in pw.items() if int(pid) not in self.moving and int(pid) < 10000]
        self.frames = np.unique(np.round(np.linspace(0, len(self.M) - 1, PART_FRAMES)).astype(int))
        self.scene_check = bool(scene_check)
        self.scene_open = []
        self.scene = self._scene_solids() if scene_check else []
        self.part_model = self._part_model()
        self.body = self._body()

    def _scene_solids(self, reach=SCENE_REACH_M):
        """The still scene around the object: every node of the episode's room except the task object (the table under a laptop,
        the counter beside an oven), as whole nodes in the episode world (room file and frame of the body motion's scene field).
        Only nodes whose box comes within `reach` of the moving part's swept box, and only solids: closed surfaces
        (closed_surface). An open surface (a wall, a single panel) has no inside and is skipped (scene_open)."""
        import trimesh
        from fulldexart.body_motion import solver_case as FS
        from fulldexart.body_motion import stance_atlas as SFG
        from fulldexart.scene import scene_environment_collision as SEC
        room = SEC.room_preview_path(self.E)
        identity = json.loads((self.E / 'episode_identity.json').read_text(encoding='utf-8'))
        centroid, floor_z = SEC.room_frame(self.E)
        _, case, _ = FS._episode_case_bundle(self.E)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for b in self.mov:
            c = np.array([[x, y, z] for x in (b.lo[0], b.hi[0]) for y in (b.lo[1], b.hi[1]) for z in (b.lo[2], b.hi[2])])
            for Mt in self.M:
                w = c @ Mt[:3, :3].T + Mt[:3, 3]
                lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        sc = trimesh.load(room, force='scene', process=False)
        out = []
        for node in sc.graph.nodes_geometry:
            if SEC._is_task_object_node(sc, str(node), identity):
                continue
            T, gname = sc.graph.get(node)
            g = sc.geometry[gname]
            if not hasattr(g, 'faces') or not len(g.vertices) or not len(g.faces):
                continue
            w = trimesh.transform_points(np.asarray(g.vertices, np.float64), T)
            v = np.asarray(SFG._from_solver(case, SEC.gltf_to_solver(w, centroid, floor_z)), np.float64)
            if np.any(v.max(0) < lo - reach) or np.any(v.min(0) > hi + reach):
                continue
            f = np.asarray(g.faces, np.int64)
            if not closed_surface(v, f):
                self.scene_open.append(str(node))
                continue
            b = MeshDistance(v, f, self.device)
            b.name = str(node)
            out.append(b)
        return out

    def _part_model(self):
        """The part's load model for the grip check (the hand simulation's part model rules): the moving parts' mesh about the
        motion's screw axis, the asset's part masses (slab rule where unannotated or implausible), a Coulomb floor of 2 N at the
        radius of gyration, an 80 % counterbalance spring on a horizontal hinge heavier than 1 kg; a slide: F_c = max(2 N, 0.05 m g)."""
        from scipy.spatial.transform import Rotation as Rot
        from fulldexart.body_motion import hand_path as CGP
        from fulldexart.hand_simulation.cosimulation import part_model as PMOD
        from fulldexart.scene import episode_object as EO
        from fulldexart.scene import part_mass as PMS
        pw = EO.load_object(self.E / 'stage3')['part_world']
        meshes = [(np.asarray(v, float), np.asarray(f)) for pid, (v, f) in pw.items() if int(pid) in self.moving]
        Vp = np.concatenate([v for v, f in meshes])
        off = np.cumsum([0] + [len(v) for v, f in meshes])
        Fp = np.concatenate([f + o for (v, f), o in zip(meshes, off)])
        m_as, info = PMS.moving_part_mass(self.E, self.moving, V=Vp)
        if str(self.art.get('joint_type', 'revolute')) == 'prismatic':
            d = self.M[-1][:3, 3]
            a = d / max(np.linalg.norm(d), 1e-9)
            m = m_as if m_as is not None else slab_mass(Vp, Fp)
            pm = dict(joint='prismatic', mass_kg=float(m), F_c_N=max(2.0, 0.05 * m * 9.81), axis_dir_world=a.tolist(), g_world=[0., 0., -9.81])
        else:
            p, a = CGP.screw_axis(self.M[-1])
            th = np.array([float(Rot.from_matrix(Mt[:3, :3]).as_rotvec() @ a) for Mt in self.M])
            rg = PMOD.PartModel(Vp, Fp, p, a, th).rg
            PM = PMOD.PartModel(Vp, Fp, p, a, th, tau_c_min=2.0 * rg)
            PM.m = float(m_as) if m_as is not None else slab_mass(Vp, Fp)
            PM.tau_c = max(2.0 * rg, 0.05 * PM.m * 9.81 * PM.rg)
            mid = int(np.argmin(np.abs(th - 0.5 * th[-1])))
            PM.k_s = (0.8 * PM.tau_g(th[mid]) / th[mid]) if (PM.horizontal and PM.m > 1.0 and abs(th[mid]) > 1e-3) else 0.
            pm = dict(joint='revolute', mass_kg=PM.m, com_rest_world=PM.com0.tolist(), r_g_m=PM.rg, tau_c_Nm=PM.tau_c, k_s_Nm_per_rad=PM.k_s,
                      horizontal=bool(PM.horizontal), axis_point_world=np.asarray(p, float).tolist(), axis_dir_world=np.asarray(a, float).tolist(),
                      g_world=[0., 0., -9.81])
        pm['mass_source'] = 'asset' if m_as is not None else 'slab'
        pm['mass_info'] = info
        return pm

    def _body(self):
        """The subject's arm proportions from the episode's standing seed body (solver y-up; lengths only)."""
        z = np.load(self.E / 'stage2/manipulation_seed_motion.npz', allow_pickle=True)
        J = np.asarray(z['smplx_joints'], float)[0]
        foot = float(np.asarray(z['smplx_vertices'], float)[0][:, 1].min())
        hips = J[1] - J[2]
        lv = np.array([hips[0], hips[2]]) / max(np.linalg.norm([hips[0], hips[2]]), 1e-9)
        out = {}
        for side, (sh, el, wr) in (('left', (16, 18, 20)), ('right', (17, 19, 21))):
            off = J[sh] - J[0]
            out[side] = dict(lu=float(np.linalg.norm(J[el] - J[sh])), lf=float(np.linalg.norm(J[wr] - J[el])),
                             h=float(J[sh, 1] - foot), lat=float(abs(np.array([off[0], off[2]]) @ lv)))
        return out

    def sdf(self, P, Mt=None, fixed_only=False, far=0.1):
        """Signed distance of points P to the object (the moving parts placed by Mt) and the floor."""
        sd = np.full(len(P), np.inf)
        for b in self.fix:
            sd = np.minimum(sd, b.sdist(P, far))
        if not fixed_only and Mt is not None:
            Mi = np.linalg.inv(Mt)
            Pp = P @ Mi[:3, :3].T + Mi[:3, 3]
            for b in self.mov:
                sd = np.minimum(sd, b.sdist(Pp, far))
        return np.minimum(sd, P[:, 2] - self.floor_z)
