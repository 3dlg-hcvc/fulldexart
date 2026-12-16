"""Contact regions of the hand tissue model: the tissue near chosen points of a posed hand, for finite element
contact solves against rigid objects.

    hr = HandRegions()
    pose = hr.pose(flex)                          # the posed hand: nodes, joint transforms, skin normals
    vol = hr.volume(pose, hr.near(pose, points, margin))   # the region's tissue as a posed volume
    solver = hr.solver(vol, obstacle, mu)         # the finite element solver of the region

final_setup() gives the hand model (<hand_model>/hand_model.npz), the fingers' and the palm's tissue and the contact settings
(configs/hand_simulation/hand_tissue.yaml). Nodes on bones, nails and the cut move with the skeleton; contact acts on the free
skin; the region's stress-free shape follows the posed skeleton.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import yaml
from scipy.spatial import cKDTree

from fulldexart import paths
from fulldexart.hand_simulation.deformable_hand.fem import ContactSet, Mesh, Solver
from fulldexart.hand_simulation.deformable_hand.mano_surface import FINGERS
from fulldexart.hand_simulation.deformable_hand.posing import HandModel, unit
from fulldexart.hand_simulation.deformable_hand.volumes import (
    NODE_BONE,
    NODE_NAIL,
    NODE_SKIN,
    Material,
    PosedVolume,
    flat_surface_caps,
    skin_normal_field,
    stress_free_shapes,
    tet_quality,
)


def skin_normal_field_exact(X, skin_faces, tets):
    """The skin's outward normal at the centroids, from the exact closest skin triangles (Open3D)."""
    import open3d as o3d

    c0 = X.mean(0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor((X - c0).astype(np.float32)), o3d.core.Tensor(skin_faces.astype(np.uint32)))
    r = scene.compute_closest_points(o3d.core.Tensor((X[tets].mean(1) - c0).astype(np.float32)))
    tri = r['primitive_ids'].numpy().astype(np.int64)
    f = skin_faces[tri]
    n = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


TISSUE = os.path.join(paths.REPO, 'configs', 'hand_simulation', 'hand_tissue.yaml')
PALM_JOINTS = (0, 13)
SIDES = ('palmar', 'dorsal', 'radial', 'ulnar', 'tip')
JOINT_NAMES = {0: 'palm'}
for _f, (_js, _) in FINGERS.items():
    for _k, _j in enumerate(_js):
        JOINT_NAMES[_j] = (
            f"{_f}_{(('proximal', 'middle', 'distal')[_k] if _f != 'thumb' else ('metacarpal', 'proximal', 'distal')[_k])}"
        )


def final_setup():
    """The hand model file, the fingers' and the palm's tissue and the contact settings of the hand tissue model."""
    with open(TISSUE, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    c = cfg['contact']
    contact = dict(
        mu=c['friction'],
        memory=c['friction_memory'],
        bp_beta=c['pressure_stabilisation'],
        max_iter=c['max_iter'],
        dhat=c['barrier_distance'],
        kappa=c['barrier_stiffness'],
    )
    model = os.path.join(paths.get('hand_model'), 'hand_model.npz')
    return (model, Material(**cfg['fingers']), Material(**dict(cfg['fingers'], **cfg['palm'])), contact)


@dataclass
class Pose:
    flex: dict
    x: np.ndarray
    Rw: np.ndarray
    Tw: np.ndarray
    skin_normals: np.ndarray
    centroids: np.ndarray


class HandRegions:
    """Cuts contact regions from the hand tissue model and sets up their finite element solves."""

    def __init__(
        self, model_path=None, material=None, palm_material=None, drop_slivers=0.06, exact_normals=True, wrist_cap=0.002
    ):
        path, mat, palm, contact = final_setup()
        self.exact_normals = exact_normals
        self.model = HandModel(str(model_path or path))
        self.material = material or mat
        self.palm_material = palm_material or palm
        self.contact = contact
        m = self.model
        self.caps = flat_surface_caps(m)
        self.slivers = tet_quality(m.nodes, m.tets) < drop_slivers if drop_slivers else np.zeros(len(m.tets), bool)
        self.usable = ~self.caps & ~self.slivers
        a0 = self.segment_frame(0)[0]
        s_ax = (m.nodes - m.joints[0]) @ a0
        self.wrist_cap = s_ax < s_ax[: m.n_skin].min() + wrist_cap
        self.skin_label = m.skin_weights.argmax(1)
        self.skin_kind = m.node_kind[: m.n_skin]
        self.skin_side = self._sides()
        f = m.skin_faces
        tri = m.skin_vertices[f]
        ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        self.skin_area = np.zeros(m.n_skin)
        np.add.at(self.skin_area, f.ravel(), np.repeat(ar / 3, 3))

    def _vertex_normals(self, V):
        f = self.model.skin_faces
        fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        n = np.zeros_like(V)
        for k in range(3):
            np.add.at(n, f[:, k], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)

    def segment_frame(self, j):
        """A finger segment's axes at rest: along the bone, dorsal and radial."""
        m = self.model
        J = m.joints
        if j == 0:
            fingers4 = ('index', 'middle', 'ring', 'little')
            mcp = np.array([J[FINGERS[f][0][0]] for f in fingers4])
            a = unit(mcp.mean(0) - J[0])
            d = np.mean([m.dorsal_dir[f] for f in fingers4], 0)
            d = unit(d - a * (d @ a))
            r = np.cross(a, d)
            return (a, d, r if (mcp[0] - mcp[3]) @ r > 0 else -r)
        finger = [f for f, (js, _) in FINGERS.items() if j in js][0]
        js, _ = FINGERS[finger]
        k = js.index(j)
        child = J[js[k + 1]] if k < 2 else m.tips[finger]
        a = unit(child - J[j])
        d = m.dorsal_dir[finger] - a * (m.dorsal_dir[finger] @ a)
        d = unit(d)
        r = np.cross(a, d)
        r_palm = self.segment_frame(0)[2]
        return (a, d, r if r @ r_palm > 0 else -r)

    def _sides(self):
        m = self.model
        n = self._vertex_normals(m.skin_vertices)
        side = np.zeros(m.n_skin, np.int64)
        for j in range(16):
            sel = self.skin_label == j
            a, d, r = self.segment_frame(j)
            nj = n[sel]
            comp = np.stack([-(nj @ d), nj @ d, nj @ r, -(nj @ r)], 1)
            s = comp.argmax(1)
            is_distal = any((j == js[2] for js, _ in FINGERS.values()))
            if is_distal:
                s = np.where(nj @ a > 0.6, 4, s)
            side[sel] = s
        return side

    def pose(self, flex):
        """The posed hand for joint angles (per finger) or a full pose (relative rotations, root translation)."""
        if isinstance(flex, dict):
            x, Rw, Tw = self.model.pose_nodes(flex)
        else:
            rel, root_t = flex
            x, Rw, Tw = self.model.pose_nodes_rel(np.asarray(rel), root_t=np.asarray(root_t, float))
        n_skin = self.model.n_skin
        cen = x[self.model.tets].mean(1)
        return Pose(flex=flex, x=x, Rw=Rw, Tw=Tw, skin_normals=self._vertex_normals(x[:n_skin]), centroids=cen)

    def segments(self, pose, points, reach=0.003, neighbours=1):
        """The elements of the finger segments within reach of the points, and their neighbours."""
        m = self.model
        near = self.near(pose, points, reach)
        seg = set(np.unique(m.elem_joint[near]).tolist())
        for _ in range(neighbours):
            grow = set(seg)
            for j in seg:
                if m.parents[j] >= 0:
                    grow.add(int(m.parents[j]))
                grow.update((int(c) for c in np.flatnonzero(m.parents == j)))
            seg = grow
        return (np.isin(m.elem_joint, sorted(seg)), sorted(seg))

    def near(self, pose, points, margin):
        d, _ = cKDTree(np.atleast_2d(points)).query(pose.centroids, distance_upper_bound=margin)
        return np.isfinite(d)

    def volume(self, pose, el_mask):
        """The tissue of the elements in mask as a posed volume."""
        m = self.model
        in_seg = np.asarray(el_mask, bool)
        act_el = np.flatnonzero(in_seg & self.usable)
        tets_all = m.tets[act_el]
        nodes_act = np.unique(tets_all)
        boundary = np.intersect1d(nodes_act, np.unique(m.tets[~in_seg]))
        kind = m.node_kind[nodes_act]
        rigid = (kind == NODE_BONE) | (kind == NODE_NAIL) | np.isin(nodes_act, boundary) | self.wrist_cap[nodes_act]
        remap = -np.ones(len(m.nodes), np.int64)
        remap[nodes_act] = np.arange(len(nodes_act))
        tets = remap[tets_all]
        X = pose.x[nodes_act]
        sf = m.skin_faces
        in_region = np.zeros(len(m.nodes), bool)
        in_region[nodes_act] = True
        skin_faces = remap[sf[in_region[sf].all(1)]]
        Dm, fallback = stress_free_shapes(m.nodes[nodes_act], X, tets)
        depth = m.elem_depth[act_el]
        ej = m.elem_joint[act_el]
        if fallback.any():
            rigid = rigid.copy()
            rigid[np.unique(tets[fallback])] = True
            keep = ~fallback
            tets, Dm, depth, ej, act_el = (tets[keep], Dm[keep], depth[keep], ej[keep], act_el[keep])
        used = np.zeros(len(X), bool)
        used[tets.ravel()] = True
        rigid = rigid | ~used
        params, kappa = self._materials(X, tets, skin_faces, depth, ej, kind)
        contact = (kind == NODE_SKIN) & ~rigid
        region_skin = np.where(nodes_act < m.n_skin, nodes_act, -1)
        return PosedVolume(
            name='hand_region',
            X=X,
            tets=tets,
            rigid=rigid,
            contact=contact,
            skin_faces=skin_faces,
            params=params,
            kappa=kappa,
            Dm=Dm,
            frame=None,
            context_vertices=pose.x[: m.n_skin],
            context_faces=m.skin_faces,
            region_skin_ids=region_skin,
            meta=dict(
                global_ids=nodes_act,
                global_elems=act_el,
                elem_depth=depth,
                elem_joint=ej,
                dropped_inverted_elements=int(fallback.sum()),
                node_kind=kind,
            ),
        )

    def _materials(self, X, tets, skin_faces, depth, ej, kind):
        mat, pm = (self.material, self.palm_material)
        need_dir = mat.fibers or mat.skin_prestretch > 0
        normal_field = skin_normal_field_exact if self.exact_normals else skin_normal_field
        fiber_dir = normal_field(X, skin_faces, tets) if need_dir else None
        if need_dir and mat.septa_dir == 'bone':
            bone = X[kind == NODE_BONE]
            pulp = depth >= mat.skin_depth
            cen = X[tets[pulp]].mean(1)
            _, nb = cKDTree(bone).query(cen)
            v = bone[nb] - cen
            fiber_dir = fiber_dir.copy()
            fiber_dir[pulp] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        params, kappa = mat.params(depth, fiber_dir if mat.fibers else None)
        palm_el = np.isin(ej, PALM_JOINTS)
        if palm_el.any():
            pp, pk = pm.params(depth, fiber_dir if pm.fibers else None)
            if pp.shape != params.shape:
                raise ValueError('palm material must use the same fibre options as the fingertip material')
            params[palm_el], kappa[palm_el] = (pp[palm_el], pk[palm_el])
        return (params, kappa)

    def rest_at(self, vol, x_region, x_prev=None, Dm_prev=None):
        """A region's stress-free shape and material at another pose."""
        m = self.model
        gid = vol.meta['global_ids']
        Dm, bad = stress_free_shapes(m.nodes[gid], x_region, vol.tets)
        if bad.any() and x_prev is not None and (Dm_prev is not None):

            def edges(P):
                Xe = P[vol.tets[bad]]
                return np.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)

            F = edges(x_region) @ np.linalg.inv(edges(x_prev))
            U, _, Vt = np.linalg.svd(F)
            flip = np.linalg.det(U @ Vt) < 0
            U[flip, :, -1] *= -1
            Dm[bad] = U @ Vt @ Dm_prev[bad]
        params, _ = self._materials(
            x_region, vol.tets, vol.skin_faces, vol.meta['elem_depth'], vol.meta['elem_joint'], vol.meta['node_kind']
        )
        return (Dm, params, bad)

    def solver(self, vol, obstacle, mu=None, pivot=None):
        """The finite element solver of a region against an obstacle."""
        c = self.contact
        tri = vol.X[vol.skin_faces]
        ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        lump = np.zeros(len(vol.X))
        np.add.at(lump, vol.skin_faces.ravel(), np.repeat(ar / 3, 3))
        cand = np.flatnonzero(vol.contact)
        contact = ContactSet(
            ids=cand,
            area=lump[cand],
            dhat=c['dhat'],
            kappa=c['kappa'],
            mu=c['mu'] if mu is None else float(mu),
            law='barrier',
            memory=c['memory'],
            obstacle=obstacle,
        )
        return Solver(
            Mesh(vol.X.copy(), vol.tets, vol.params, kappa=vol.kappa, Dm=vol.Dm),
            np.flatnonzero(vol.rigid),
            contact,
            pivot=pivot,
            bp_beta=c['bp_beta'],
        )
