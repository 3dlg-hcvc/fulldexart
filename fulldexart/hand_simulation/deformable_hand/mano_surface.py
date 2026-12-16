"""The MANO surface under the deformable hand: reading the MANO model, the wrist cap and the skin surface.

The skin of the hand tissue model is MANO's right-hand template refined by graded Loop subdivision: two levels on the whole
hand and a third on the distal finger segments, joined by conforming red-green transitions. Approximating Loop removes the
template's vertex noise but sits slightly inside MANO; a smoothed normal offset restores MANO's local size
(`smooth_size_preserving`). Every operator is a sparse linear map from the capped MANO vertices, so the skinning weights are
carried through the same map as the positions.

The MANO model is read from the official pickle without chumpy (`read_mano`).
"""
import os
import pickle
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import trimesh

from fulldexart import paths

FINGERS = {  # name -> (MANO joints proximal..distal, fingertip vertex on the pad apex)
    'thumb': ([13, 14, 15], 744),
    'index': ([1, 2, 3], 320),
    'middle': ([4, 5, 6], 444),
    'ring': ([10, 11, 12], 555),
    'little': ([7, 8, 9], 672),
}
# MANO joints of each digit and of the palm
GROUPS = {'thumb': (13, 14, 15), 'index': (1, 2, 3), 'middle': (4, 5, 6), 'ring': (10, 11, 12), 'little': (7, 8, 9), 'palm': (0,)}


class _ChumpyArray:
    """A chumpy array of the MANO pickle, kept as its pickled state."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _Ch(_ChumpyArray):
    def value(self):
        return _array(self.x)


class _Select(_ChumpyArray):
    def value(self):
        r = np.asarray(_array(self.a)).ravel()[self.idxs].copy()
        return r.reshape(self.preferred_shape) if hasattr(self, 'preferred_shape') else r


_CHUMPY = {('chumpy.ch', 'Ch'): _Ch, ('chumpy.reordering', 'Select'): _Select}


class _ManoUnpickler(pickle.Unpickler):
    """Unpickles the MANO model without chumpy: its chumpy arrays become stand-ins resolved by `_array`."""

    def find_class(self, module, name):
        if module.split('.')[0] == 'chumpy':
            if (module, name) not in _CHUMPY:
                raise pickle.UnpicklingError(f'unsupported chumpy object {module}.{name} in the MANO model')
            return _CHUMPY[module, name]
        if module.startswith('scipy.sparse.'):
            module = 'scipy.sparse'
        return super().find_class(module, name)


def _array(x):
    """The value of a pickled entry; a chumpy array becomes its float64 array (as chumpy's `.r` gives it)."""
    if not isinstance(x, _ChumpyArray):
        return x
    return np.asarray(np.atleast_1d(x.value()), dtype=np.float64, order='C')


def mano_file(side='right'):
    """The MANO model file of one hand side ('right' or 'left'): <mano_models>/MANO_RIGHT.pkl or MANO_LEFT.pkl."""
    return os.path.join(paths.get('mano_models'), f'MANO_{side.upper()}.pkl')


def read_mano(path):
    """Every entry of the MANO right-hand model file `path` (MANO_RIGHT.pkl), chumpy arrays as numpy arrays."""
    with open(path, 'rb') as fh:
        data = _ManoUnpickler(fh, encoding='latin1').load()
    return {k: _array(v) for k, v in data.items()}


def load_mano(path):
    """MANO template of the model file `path` (MANO_RIGHT.pkl) in its rest (flat) pose, metres.

    Returns template vertices, faces, LBS weights, joint locations, parents,
    pose blend shapes, the joint regressor and the mean hand pose.
    """
    data = read_mano(path)

    def arr(x):
        return np.asarray(x, dtype=float)
    v = arr(data['v_template'])
    regressor = data['J_regressor']
    regressor = regressor.toarray() if sp.issparse(regressor) else np.asarray(regressor)
    joints = regressor @ v
    parents = np.asarray(data['kintree_table'][0], int).copy()
    parents[0] = -1
    return dict(vertices=v, faces=np.asarray(data['f'], int), weights=arr(data['weights']),
                joints=joints, parents=parents, posedirs=arr(data['posedirs']),
                joint_regressor=regressor, hands_mean=arr(data.get('hands_mean', np.zeros(45))))


def boundary_loops(faces):
    """Ordered boundary loops of a triangle mesh (lists of vertex ids)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = edges[counts[inverse] == 1]
    nxt = {int(a): int(b) for a, b in boundary}
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        loops.append(loop)
    return loops


def close_wrist(vertices, faces):
    """Cap the open wrist with a fan around the loop centroid.

    The cap is the forearm cut: in the volume model its nodes are attached to the
    carpal bone, so the fan's triangle quality only matters for meshing.
    """
    loops = boundary_loops(faces)
    if len(loops) != 1:
        raise ValueError(f'Expected one wrist boundary loop, found {len(loops)}')
    loop = loops[0]
    centre = vertices[loop].mean(0)
    c = len(vertices)
    # Boundary edges run a->b in the existing faces; the cap must run b->a.
    cap = np.array([[loop[(i + 1) % len(loop)], loop[i], c] for i in range(len(loop))])
    return np.vstack([vertices, centre]), np.vstack([faces, cap]), np.array(loop + [c])


@dataclass
class LoopLevel:
    """One Loop step: new = S @ old; faces refer to the new vertex list.

    Even (repositioned old) vertices come first, then one odd vertex per old edge.
    `edges` are the old edges (sorted pairs); `face_edges` maps each old face to
    its three edge ids, ordered (v0v1, v1v2, v2v0).
    """
    S: sp.csr_matrix
    faces: np.ndarray
    edges: np.ndarray
    face_edges: np.ndarray
    n_old: int


def loop_step(n_vertices, faces):
    """Classic Loop subdivision operator for a closed or bordered triangle mesh."""
    faces = np.asarray(faces, int)
    e_all = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    opposite = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    key = np.sort(e_all, axis=1)
    edges, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    face_edges = inverse.reshape(3, -1).T
    ne = len(edges)
    rows, cols, vals = [], [], []
    # Odd vertices.
    interior = counts == 2
    for k in range(2):  # endpoints
        rows.append(n_vertices + np.arange(ne))
        cols.append(edges[:, k])
        vals.append(np.where(interior, 3 / 8, 1 / 2))
    rows.append(n_vertices + inverse)
    cols.append(opposite)
    vals.append(np.where(interior[inverse], 1 / 8, 0.0))
    # Even vertices.
    nbr_rows = np.concatenate([edges[:, 0], edges[:, 1]])
    nbr_cols = np.concatenate([edges[:, 1], edges[:, 0]])
    valence = np.bincount(nbr_rows, minlength=n_vertices).astype(float)
    on_border = np.zeros(n_vertices, bool)
    on_border[edges[~interior].ravel()] = True
    n = np.maximum(valence, 3)
    beta = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / n) / 4) ** 2) / n
    # Interior: (1 - n beta) v + beta * sum(neighbours).
    w_nbr = beta[nbr_rows]
    w_self = 1 - valence * beta
    # Border vertices: 3/4 v + 1/8 (two border neighbours).
    border_edge = np.concatenate([~interior, ~interior])
    w_nbr = np.where(on_border[nbr_rows], np.where(border_edge, 1 / 8, 0.0), w_nbr)
    w_self = np.where(on_border, 3 / 4, w_self)
    rows += [nbr_rows, np.arange(n_vertices)]
    cols += [nbr_cols, np.arange(n_vertices)]
    vals += [w_nbr, w_self]
    S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_vertices + ne, n_vertices))
    S.sum_duplicates()
    a, b, c = faces.T
    eab, ebc, eca = (n_vertices + face_edges[:, i] for i in range(3))
    new_faces = np.concatenate([np.stack([a, eab, eca], 1), np.stack([b, ebc, eab], 1),
                                np.stack([c, eca, ebc], 1), np.stack([eab, ebc, eca], 1)])
    return LoopLevel(S=S, faces=new_faces, edges=edges, face_edges=face_edges, n_old=n_vertices)


@dataclass
class SubdividedSurface:
    """Refined surface with its linear map from the (capped) MANO vertices.

    vertices = M @ mano_vertices for any per-vertex attribute (positions, LBS
    weights). `mano_rows[i]` is the refined vertex that MANO vertex i becomes;
    `level` gives each refined face's subdivision level.
    """
    M: sp.csr_matrix
    faces: np.ndarray
    mano_rows: np.ndarray
    level: np.ndarray


def subdivide(vertices, faces, refine_faces, base_level=2):
    """Graded Loop subdivision of a closed triangle mesh.

    The whole mesh reaches `base_level`; refine_faces (a boolean mask over the
    INPUT faces) reaches `base_level + 1`; red-green closure keeps the result
    conforming.
    """
    faces = np.asarray(faces, int)
    n0 = len(vertices)
    levels = []
    n, fcur = n0, faces
    parent = np.arange(len(faces))
    for _ in range(base_level):
        lv = loop_step(n, fcur)
        levels.append(lv)
        n, fcur = lv.S.shape[0], lv.faces
        parent = np.tile(parent, 4)
    graded = np.any(refine_faces)
    if graded:
        lv_extra = loop_step(n, fcur)
    # Composite operator from input vertices to the base-level vertices.
    M = sp.identity(n0, format='csr')
    for lv in levels:
        M = lv.S @ M
    if not graded:
        return SubdividedSurface(M=M, faces=fcur, mano_rows=np.arange(n0), level=np.full(len(fcur), base_level))
    M_fine = (lv_extra.S @ M).tocsr()
    # Faces at the base level inherit the refine flag of their input face.
    mark = np.asarray(refine_faces, bool)[parent]
    fe = lv_extra.face_edges
    # Red-green closure: any face with >= 2 split edges is refined fully.
    while True:
        split_edge = np.zeros(len(lv_extra.edges), bool)
        split_edge[fe[mark].ravel()] = True
        count = split_edge[fe].sum(1)
        grow = (~mark) & (count >= 2)
        if not grow.any():
            break
        mark |= grow
    split_edge = np.zeros(len(lv_extra.edges), bool)
    split_edge[fe[mark].ravel()] = True
    out_level = []
    red = np.flatnonzero(mark)
    # loop_step stacks the four children as [corner a, corner b, corner c, centre].
    out_faces = [lv_extra.faces[k * len(fcur) + red] for k in range(4)]
    out_level += [np.full(4 * len(red), base_level + 1)]
    green = np.flatnonzero((~mark) & (split_edge[fe].sum(1) == 1))
    plain = np.flatnonzero((~mark) & (split_edge[fe].sum(1) == 0))
    out_faces.append(fcur[plain])
    out_level.append(np.full(len(plain), base_level))
    for fi in green:
        a, b, c = fcur[fi]
        k = int(np.flatnonzero(split_edge[fe[fi]])[0])
        mid = n + fe[fi, k]
        # Edge k joins vertex k and k+1; bisect from the opposite vertex.
        v = [a, b, c]
        p, q, r = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
        out_faces.append(np.array([[p, mid, r], [mid, q, r]]))
        out_level.append(np.full(2, base_level))
    faces_all = np.vstack(out_faces)
    used = np.unique(faces_all)
    remap = np.full(M_fine.shape[0], -1)
    remap[used] = np.arange(len(used))
    # Every vertex, coarse or fine, takes its position from the finest operator so
    # vertices shared across the red/green seam agree.
    M_out = M_fine[used]
    if not np.all(np.isin(np.arange(n0), used)):
        raise ValueError('Graded subdivision dropped an input vertex')
    return SubdividedSurface(M=M_out.tocsr(), faces=remap[faces_all], mano_rows=remap[np.arange(n0)],
                             level=np.concatenate(out_level))


def self_intersecting_faces(vertices, faces):
    """Faces pierced by a non-adjacent edge (edge-segment ray test)."""
    m = trimesh.Trimesh(vertices, faces, process=False)
    E = m.edges_unique
    o = vertices[E[:, 0]]
    dvec = vertices[E[:, 1]] - o
    L = np.linalg.norm(dvec, axis=1)
    dn = dvec / L[:, None]
    locs, ri, ti = m.ray.intersects_location(o, dn, multiple_hits=True)
    if not len(ri):
        return np.zeros(0, int)
    dist = np.einsum('ij,ij->i', locs - o[ri], dn[ri])
    inside = (dist > 1e-9) & (dist < L[ri] - 1e-9)
    shares = (faces[ti] == E[ri, 0:1]).any(1) | (faces[ti] == E[ri, 1:2]).any(1)
    hit = inside & ~shares
    return np.unique(ti[hit])


def repair_self_intersections(vertices, faces, rings=2, max_rounds=10):
    """Remove local folds by umbrella smoothing in a growing neighbourhood.

    Subdivision can fold at MANO's sharpest creases; only vertices near a fold
    move. Returns the repaired vertices.
    """
    V = np.array(vertices, float)
    n = len(V)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    for r in range(max_rounds):
        bad = self_intersecting_faces(V, faces)
        if not len(bad):
            return V
        sel = np.zeros(n, bool)
        sel[faces[bad].ravel()] = True
        for _ in range(rings + r):
            sel |= (A @ sel.astype(float)) > 0
        for _ in range(3):
            avg = (A @ V) / deg[:, None]
            V[sel] += 0.5 * (avg[sel] - V[sel])
    raise ValueError('Could not repair surface self-intersections')


def smooth_size_preserving(vertices_mano, faces_mano, surf, iterations=30):
    """Approximating-Loop positions corrected by a smoothed normal offset.

    Approximating Loop is smooth but sits inside MANO, and following MANO's own
    vertices would reproduce their noise as bumps (pressure hot spots at a first
    touch). We keep the smooth surface and restore the local size: per-vertex
    normal offsets to MANO are averaged over the MANO graph (umbrella smoothing),
    pushed through the same subdivision operator and applied along normals.
    """
    V = surf.M @ vertices_mano
    m = trimesh.Trimesh(V, surf.faces, process=False)
    n = np.asarray(m.vertex_normals)
    rows = surf.mano_rows
    off = np.einsum('ij,ij->i', vertices_mano - V[rows], n[rows])
    nv = len(vertices_mano)
    e = np.concatenate([faces_mano[:, [0, 1]], faces_mano[:, [1, 2]], faces_mano[:, [2, 0]]])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    o = off.copy()
    for _ in range(iterations):
        o = 0.5 * o + 0.5 * (A @ o) / deg
    o_ref = surf.M @ o
    return V + o_ref[:, None] * n
