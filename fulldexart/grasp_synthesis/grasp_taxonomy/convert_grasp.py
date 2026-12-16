"""Triangle meshes of the template primitives (sphere, box, plane, cone, cylinder / disk)."""
import numpy as np
import trimesh


# ----------------------------------------------------------------------------- primitives -> mesh
def _axis_transform(axis, origin, z=(0, 0, 1.0)):
    z = np.array(z); axis = np.array(axis) / np.linalg.norm(axis)
    v = np.cross(z, axis); s = np.linalg.norm(v); c = z @ axis
    T = np.eye(4)
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        T[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    elif c < 0:
        T[:3, :3] = np.diag([1, -1, -1])
    T[:3, 3] = origin
    return T


def frustum_mesh(r0, r1, h, sections=48):
    th = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    cs, sn = np.cos(th), np.sin(th)
    bot = np.c_[r0 * cs, r0 * sn, np.zeros(sections)]
    top = np.c_[r1 * cs, r1 * sn, h * np.ones(sections)]
    cen = np.array([[0, 0, 0.0], [0, 0, h]])
    V = np.vstack([bot, top, cen]); n = sections
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]           # side
        F += [[2 * n, j, i]]                               # bottom cap
        F += [[2 * n + 1, n + i, n + j]]                   # top cap
    return trimesh.Trimesh(V, np.array(F), process=False)


def primitive_mesh(p):
    if p["type"] == "sphere":
        m = trimesh.creation.icosphere(radius=p["radius"])
        m.apply_translation(p["center"]); return m
    if p["type"] == "box":
        m = trimesh.creation.box(extents=2 * np.array(p["half_extents"]))
        T = np.eye(4); T[:3, :3] = np.array(p["rotation"]).T; T[:3, 3] = p["center"]
        m.apply_transform(T); return m
    if p["type"] == "plane":
        th = float(p.get("thickness", 0.004))
        m = trimesh.creation.box(extents=[2 * p["half_sizes"][0], 2 * p["half_sizes"][1], 2 * th])
        n = np.asarray(p["normal"], float); n /= np.linalg.norm(n) + 1e-9
        u = np.asarray(p["u_axis"], float); u = u - (u @ n) * n; u /= np.linalg.norm(u) + 1e-9
        v = np.cross(n, u)
        T = np.eye(4); T[:3, :3] = np.column_stack([u, v, n]); T[:3, 3] = p["center"]
        m.apply_transform(T); return m
    if p["type"] == "cone":
        m = frustum_mesh(p["radius_base"], p["radius_top"], p["height"])
        m.apply_transform(_axis_transform(p["axis"], p["base_center"])); return m
    # cylinder / disk
    axis = np.array(p["axis"]); axis /= np.linalg.norm(axis)
    m = trimesh.creation.cylinder(radius=p["radius"], height=p["height"], sections=48)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, axis); s = np.linalg.norm(v); c = z @ axis
    T = np.eye(4)
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        T[:3, :3] = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    elif c < 0:
        T[:3, :3] = np.diag([1, -1, -1])
    T[:3, 3] = p["center"]
    m.apply_transform(T); return m

