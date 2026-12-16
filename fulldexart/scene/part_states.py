"""The parts of an object at its initial joint values: one triangle mesh per part, facing outward, and the object file of that state."""

import numpy as np


def restore_compiled_part_metadata(path, source_glb):
    """Give the part nodes of an exported object file (named ..._<part>) the part ids and labels of the source object file."""
    from copy import deepcopy
    from pygltflib import GLTF2

    source = GLTF2().load(str(source_glb))
    source_root = source.nodes[source.scenes[0].nodes[0]]
    metadata = {
        int(source.nodes[i].extras["id"]): source.nodes[i].extras
        for i in source_root.children
        if "id" in (source.nodes[i].extras or {})
    }
    target = GLTF2().load(str(path))
    root = target.nodes[target.scenes[0].nodes[0]]
    root.name = "compiled_initial_state_root"
    for i in root.children:
        node = target.nodes[i]
        pid = int(node.name.rsplit("_", 1)[1])
        if pid not in metadata:
            raise ValueError(f"Missing authored metadata for part {pid}")
        node.extras = deepcopy(metadata[pid])
    target.save_binary(str(path))


def outward_face_flips(triangles, coarse):
    """(which faces to flip so that every connected component of every part faces outward, a report per part).

    Some library meshes are wound inside out, which would turn every surface normal into the object. Per component (vertices welded at
    1e-5 m), each face casts one ray along its normal and one against it. A component of at least 20 faces is flipped when at least half
    of its faces see the outside only behind them and three times fewer only in front; loose triangles and open sheets give no clear
    vote and stay. A part is only tested against itself, so that its neighbours cannot hide it.
    """
    import trimesh

    flip = np.zeros(len(triangles), bool)
    report = {}
    for pid in np.unique(coarse):
        idx = np.flatnonzero(coarse == pid)
        mesh = trimesh.Trimesh(triangles[idx].reshape(-1, 3), np.arange(3 * len(idx)).reshape(-1, 3), process=False)
        mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
        comp = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        (c, n) = (mesh.triangles_center, mesh.face_normals)
        valid = np.linalg.norm(n, axis=1) > 0.5
        forward = ~mesh.ray.intersects_any(c + n * 0.0001, n)
        backward = ~mesh.ray.intersects_any(c - n * 0.0001, -n)
        outward = forward & ~backward
        inward = backward & ~forward
        flipped = 0
        for k in np.unique(comp):
            m = (comp == k) & valid
            if m.sum() >= 20 and inward[m].mean() >= 0.5 and (inward[m].mean() > 3 * outward[m].mean()):
                flip[idx[comp == k]] = True
                flipped += 1
        report[str(int(pid))] = dict(
            components=int(comp.max() + 1), flipped_components=flipped, flipped_faces=int(flip[idx].sum()), faces=int(len(idx))
        )
    return (flip, report)


def transformed_parts(vertices, faces, coarse, fine, joints, orient=False, parents=None):
    """The parts of an object moved to the joint values in `joints` -> ([(part id, vertices, faces)], {part id: 4x4 transform}).

    Coarse parts keep their id, fine ones are numbered from 10000. `parents` {part: parent} carries a part with the part it hangs on.
    `orient` turns inside-out components outward first (outward_face_flips; its report is under '_winding').
    """
    from fulldexart.scene.grasp import part_articulation_transform

    triangles = np.asarray(vertices)[faces].copy()
    transforms = {}
    if orient:
        (flip, report) = outward_face_flips(triangles, np.asarray(coarse))
        triangles[flip] = triangles[flip][:, [0, 2, 1]]
        transforms["_winding"] = report

    def own(pid):
        M = np.eye(4)
        for j in sorted((j for j in joints.values() if j["pid"] == int(pid)), key=lambda j: j["index"]):
            M = M @ part_articulation_transform(j["type"], j["axis"], j["origin"], j["value"])
        return M

    def chained(pid):
        if not parents:
            return own(pid)
        (chain, seen) = ([], set())
        while pid is not None and pid not in seen:
            seen.add(pid)
            chain.append(pid)
            pid = parents.get(int(pid))
        M = np.eye(4)
        for p in reversed(chain):
            M = M @ own(p)
        return M

    for pid in np.unique(coarse):
        M = chained(int(pid))
        mask = coarse == pid
        triangles[mask] = triangles[mask] @ M[:3, :3].T + M[:3, 3]
        transforms[str(pid)] = M.tolist()
    parts = []
    for labels, offset in [(coarse, 0)] + ([(fine, 10000)] if fine is not None else []):
        for pid in np.unique(labels):
            v = triangles[labels == pid].reshape(-1, 3)
            f = np.arange(len(v)).reshape(-1, 3)
            parts.append((int(pid) + offset, v, f))
    return (parts, transforms)
