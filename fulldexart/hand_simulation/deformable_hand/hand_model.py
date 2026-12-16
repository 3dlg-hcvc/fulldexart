"""Build the deformable hand model (the geometry of the hand tissue model) from the MANO model.

Output (hand_model.npz):
  skin: the subdivided, closed MANO surface (vertices, faces), the skin vertex of each MANO vertex (mano_rows),
        the subdivision level of each face and the LBS weights
  bones: the 20 closed bone surfaces with their MANO joint
  tets: TetGen mesh of the soft tissue between the skin and the bones
  node_kind: 0 interior, 1 skin, 2 bone surface, 3 nail-bonded skin
  node_bone: bone index for bone/nail nodes (-1 otherwise)
  node_weights: LBS weights for every node (bone/nail nodes one-hot)
  elem_depth: depth of each tet centroid below the skin, used for layering

The volume is meshed in MANO's rest pose. For a posed hand the stress-free
configuration is the LBS image of these nodes; bone and nail nodes move rigidly
with their bone, so the posed rest shape of the finger pads is exact.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import trimesh

from fulldexart.hand_simulation.deformable_hand.anatomy import build_bones, nail_vertices
from fulldexart.hand_simulation.deformable_hand.mano_surface import (
    FINGERS,
    close_wrist,
    load_mano,
    read_mano,
    repair_self_intersections,
    smooth_size_preserving,
    subdivide,
)

NODE_INTERIOR, NODE_SKIN, NODE_BONE, NODE_NAIL = 0, 1, 2, 3
DISTAL_JOINTS = [3, 6, 9, 12, 15]   # MANO joints of the distal segments: their skin gets one more subdivision level
TET_MINRATIO = 1.4                  # TetGen quality bound: radius-edge ratio
TET_MINDIHEDRAL = 16.0              # TetGen quality bound: minimum dihedral angle (deg)
# PARDISO's rounding depends on its number of threads; a fixed count makes the LBS weights reproducible.
SOLVER_THREADS = 10


def harmonic_weights(n_nodes, tets, fixed_ids, fixed_values, threads=SOLVER_THREADS):
    """Interior LBS weights: graph-harmonic extension of the fixed node weights."""
    import pypardiso
    e = np.concatenate([tets[:, [i, j]] for i in range(4) for j in range(4) if i < j])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_nodes, n_nodes))
    A = ((A + A.T) > 0).astype(float)
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.setdiff1d(np.arange(n_nodes), fixed_ids)
    W = np.zeros((n_nodes, fixed_values.shape[1]))
    W[fixed_ids] = fixed_values
    if len(free):
        Lff = L[free][:, free].tocsr()
        rhs = -(L[free][:, fixed_ids] @ fixed_values)
        mkl = pypardiso.ps.libmkl
        dynamic = mkl.MKL_Get_Dynamic()
        mkl.MKL_Set_Dynamic(0)
        previous = mkl.MKL_Set_Num_Threads_Local(threads)
        try:
            W[free] = pypardiso.spsolve(Lff, np.asarray(rhs))
        finally:
            mkl.MKL_Set_Num_Threads_Local(previous)
            mkl.MKL_Set_Dynamic(dynamic)
    W = np.clip(W, 0, None)
    return W / W.sum(1, keepdims=True)


def build(out_dir, mano_path):
    """Build the model from the MANO model file mano_path (MANO_RIGHT.pkl) into out_dir/hand_model.npz.

    Returns a summary (sizes of the skin, bones, tissue mesh and nails).
    """
    import tetgen
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mano = load_mano(mano_path)
    hands_components = read_mano(mano_path)['hands_components']
    # Skin: the capped MANO surface, subdivided twice and the distal segments once more, at MANO's size.
    vc, fc, cap = close_wrist(mano['vertices'], mano['faces'])
    w_cap = np.vstack([mano['weights'], mano['weights'][cap[:-1]].mean(0)])
    labels0 = w_cap.argmax(1)
    refine = np.isin(labels0, DISTAL_JOINTS)[fc].any(1)
    surf = subdivide(vc, fc, refine)
    V = smooth_size_preserving(vc, fc, surf)
    V = repair_self_intersections(V, surf.faces)
    F = surf.faces
    W_skin = np.asarray(surf.M @ w_cap)
    W_skin = np.clip(W_skin, 0, None)
    W_skin /= W_skin.sum(1, keepdims=True)
    tip_rows = {f: int(surf.mano_rows[t]) for f, (js, t) in FINGERS.items()}
    joints = mano['joints']
    bones, dorsal = build_bones(V, F, joints, tip_rows, hands_components)
    skin_mesh = trimesh.Trimesh(V, F, process=False)
    normals = np.asarray(skin_mesh.vertex_normals)
    nails = nail_vertices(V, normals, W_skin.argmax(1), joints, tip_rows, dorsal)

    # PLC: skin + every bone surface (holes).
    pts, faces, owner = [V], [F], [np.full(len(V), -1)]
    off = len(V)
    for i, b in enumerate(bones):
        pts.append(b.vertices)
        faces.append(b.faces + off)
        owner.append(np.full(len(b.vertices), i))
        off += len(b.vertices)
    P = np.vstack(pts)
    tg = tetgen.TetGen(P, np.vstack(faces).astype(np.int32))
    for b in bones:
        tg.add_hole(b.inside_point)
    nodes, tets, _, _ = tg.tetrahedralize(plc=True, quality=True, minratio=TET_MINRATIO, mindihedral=TET_MINDIHEDRAL,
                                          nobisect=True, quiet=True, steinerleft=-1)
    if not np.allclose(nodes[:len(P)], P):
        raise RuntimeError('TetGen reordered input points')
    tets = np.asarray(tets, np.int64)
    x = nodes[tets]
    vol = np.linalg.det(x[:, 1:] - x[:, :1]) / 6
    tets[vol < 0] = tets[vol < 0][:, [1, 0, 2, 3]]
    vol = np.abs(vol)
    n = len(nodes)
    kind = np.zeros(n, np.int8)
    kind[:len(V)] = NODE_SKIN
    kind[len(V):len(P)] = NODE_BONE
    node_bone = np.full(n, -1, np.int32)
    node_bone[:len(P)] = np.concatenate(owner)
    bone_index = {b.name: i for i, b in enumerate(bones)}
    for finger, ids in nails.items():
        kind[ids] = NODE_NAIL
        node_bone[ids] = bone_index[f'{finger}_distal']
    # LBS weights: skin from MANO, bone/nail one-hot, interior harmonic.
    n_j = W_skin.shape[1]
    fixed = np.flatnonzero(kind != NODE_INTERIOR)
    fixed_w = np.zeros((len(fixed), n_j))
    is_skin = kind[fixed] == NODE_SKIN
    fixed_w[is_skin] = W_skin[fixed[is_skin]]
    rigid = ~is_skin
    fixed_w[rigid, np.array([bones[node_bone[i]].joint for i in fixed[rigid]])] = 1.0
    node_w = harmonic_weights(n, tets, fixed, fixed_w)
    # Depth of each element centroid below the skin.
    centroid = nodes[tets].mean(1)
    _, depth, _ = trimesh.proximity.closest_point(skin_mesh, centroid)
    elem_joint = (node_w[tets].mean(1)).argmax(1)

    np.savez_compressed(
        out_dir / 'hand_model.npz',
        skin_vertices=V, skin_faces=F, skin_weights=W_skin, skin_from_mano=np.zeros(0), mano_rows=surf.mano_rows,
        skin_level=surf.level,
        nodes=nodes, tets=tets.astype(np.int32), node_kind=kind, node_bone=node_bone, node_weights=node_w,
        elem_volume=vol, elem_depth=depth, elem_joint=elem_joint, joints=joints, parents=mano['parents'],
        tip_rows=np.array([tip_rows[f] for f in FINGERS]), finger_names=np.array(list(FINGERS)),
        dorsal=np.array([dorsal[f] for f in FINGERS]),
        bone_names=np.array([b.name for b in bones]), bone_joint=np.array([b.joint for b in bones]),
        **{f'bone{i}_vertices': b.vertices for i, b in enumerate(bones)},
        **{f'bone{i}_faces': b.faces for i, b in enumerate(bones)},
        **{f'nail_{f}': ids for f, ids in nails.items()})
    return dict(skin_vertices=int(len(V)), skin_faces=int(len(F)), bones=len(bones), nodes=int(n), tets=int(len(tets)),
                interior_nodes=int((kind == NODE_INTERIOR).sum()),
                nail_vertices={f: int(len(ids)) for f, ids in nails.items()},
                tissue_volume_cm3=float(vol.sum() * 1e6))
