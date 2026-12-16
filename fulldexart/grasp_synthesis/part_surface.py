"""The fine surface of a grasped part and the opposition chords through it.

fine_surface(V, F)
    The part's own triangles, finely subdivided: merged vertices, one consistent winding per connected component, each
    component turned outward by the object's signed field, every edge split down to a target length. The surface is
    exactly the part's, only finer, with vertex normals from consistently oriented faces.

chord_field(V, F, N, ...)
    From every vertex, rays inside the friction cone round the inward normal (0, 15 and 30 deg of tilt, 6 azimuths) are
    cast through the surface to the opposite wall. Each chord (p, q) is scored as a PAIR of contacts:
      cone       the larger of the two contact angles to the chord over the friction half-angle (both pads must push
                 along the chord without slipping)
      span       0 for a chord a finger pair spans comfortably, rising to 1 at the span limits
      room       finger room at BOTH ends: the non-target field a pad thickness out along each end's normal
      through    the chord's midpoint inside the part's material
      drive      1 - |chord . motion| at the midpoint: squeezing along the part's motion drives it both ways by normal
                 force; squeezing across it leans on friction
      centring   |(midpoint - COM) . hinge axis| over half the part's span along the axis
    pair  = mean(cone, span, room, through)                         (is this a good opposition at all)
    total = mean(cone, span, room, through, drive, centring)        (and a good one for this manipulation)
    Every vertex keeps its best chord, and every chord also marks its exit vertex, so both ends of a good opposition
    light up. The best chords, spread over the part, are returned for drawing.
"""
import numpy as np


def fine_surface(V, F, field=None, edge_m=None, orient_mm=1.0, device='cpu', max_faces=50000):
    """(vertices, faces, normals, info): the part's own triangles, finely subdivided (the part need not be watertight).

    Merged vertices, duplicate faces dropped, one consistent winding per connected component (trimesh fix_normals),
    each component turned outward by a vote of the object's flood-filled signed field when given (the CAD soups have
    inconsistent winding), then every edge split down to edge_m (trimesh subdivide_to_size): the surface is exactly the
    part's, only finer, and the vertex normals come from consistently oriented faces."""
    import trimesh
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    m = trimesh.Trimesh(V, F, process=True)
    m.update_faces(m.unique_faces()); m.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(m, multibody=True)
    Fc = np.asarray(m.faces).copy()
    flipped = 0
    if field is not None:
        import torch
        labels = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(Fc))
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        e = orient_mm * 1e-3
        with torch.no_grad():
            s_ = (field.signed_distance(T(m.triangles_center + e * m.face_normals))
                  - field.signed_distance(T(m.triangles_center - e * m.face_normals))).cpu().numpy()
        area = np.asarray(m.area_faces)
        for k in range(int(labels.max()) + 1):
            sel = (labels == k) & (np.abs(s_) >= 0.2 * e)
            if sel.any() and float((np.sign(s_[sel]) * area[sel]).sum()) < 0:
                Fc[labels == k] = Fc[labels == k][:, ::-1]; flipped += 1
    diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    edge = float(edge_m or np.clip(diag / 60., 0.0015, 0.004))     # split until <= edge: the mean lands near edge / 2
    while True:                                                      # a finely tessellated part stays light (<= max_faces)
        v, f = trimesh.remesh.subdivide_to_size(np.asarray(m.vertices), Fc, max_edge=edge)
        if len(f) <= max_faces or len(f) <= 2 * len(Fc):
            break
        edge *= 1.5
    fine = trimesh.Trimesh(v, f, process=False)
    lengths = fine.edges_unique_length
    info = dict(method='subdivided_soup', components_flipped=flipped, max_edge_mm=round(edge * 1000, 2),
                edge_mm_mean=round(float(lengths.mean()) * 1000, 2), vertices=int(len(v)), faces=int(len(f)),
                faces_in=int(len(F)))
    return np.asarray(v, np.float64), np.asarray(f, np.int64), np.asarray(fine.vertex_normals, np.float64), info


def _cone_directions(N, tilts_deg=(0., 15., 30.), azimuths=6):
    """[V, K, 3] unit directions inside the cone round -N (the inward normal)."""
    n = -N / np.linalg.norm(N, axis=1, keepdims=True)
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1., 0., 0.]]), np.array([[0., 1., 0.]]))
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    dirs = []
    for tilt in tilts_deg:
        if tilt == 0:
            dirs.append(n); continue
        c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
        for k in range(azimuths):
            phi = 2 * np.pi * (k + (0.5 if tilt > 20 else 0.)) / azimuths
            dirs.append(c * n + s * (np.cos(phi) * t1 + np.sin(phi) * t2))
    return np.stack(dirs, 1)


def chord_field(V, F, N, *, motion=None, com=None, axis=None, half_span=None, room=None, inside=None, friction_deg=40.,
                span_ok_mm=(0.5, 70.), span_bad_mm=(0., 100.), pad_mm=8., draw=300, spacing_m=None, min_chord_mm=0.5):
    """Score opposition chords through a closed surface (see the module docstring).

    motion(points) -> unit motion directions or None; room(points) -> clearance in metres from non-target parts or None;
    inside(points) -> bool, the object's own inside test (the part soups are open; a chord counts only through material).
    Returns per-vertex 'pair' and 'total' energies (0 good .. 1 bad), each vertex's best chord, and `drawn` chords."""
    import open3d as o3d
    from scipy.spatial import cKDTree
    V = np.asarray(V, np.float64); N = np.asarray(N, np.float64)
    nV = len(V)
    D = _cone_directions(N)                                              # [nV, K, 3]
    K = D.shape[1]
    P = np.repeat(V[:, None], K, 1) - 1e-4 * np.repeat(N[:, None], K, 1)  # just inside the wall
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
    rays = np.concatenate([P.reshape(-1, 3), D.reshape(-1, 3)], 1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t = hit['t_hit'].numpy().reshape(nV, K).astype(np.float64)
    prim = hit['primitive_ids'].numpy().reshape(nV, K)
    tri = V[np.asarray(F)]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    ok = np.isfinite(t) & (t > min_chord_mm * 1e-3)
    t_ = np.where(ok, t, 0.)
    Q = P + D * t_[..., None]
    nq = np.where(ok[..., None], fn[np.clip(prim, 0, len(F) - 1)], 0.)
    cone_p = np.degrees(np.arccos(np.clip((D * -N[:, None]).sum(-1), -1, 1)))
    cone_q = np.degrees(np.arccos(np.clip((D * nq).sum(-1), -1, 1)))
    e_cone = np.clip(np.maximum(cone_p, cone_q) / friction_deg, 0., 1.)
    L = t_ * 1000.
    (lo_ok, hi_ok), (lo_bad, hi_bad) = span_ok_mm, span_bad_mm
    e_span = np.clip(np.maximum((lo_ok - L) / (lo_ok - lo_bad), (L - hi_ok) / (hi_bad - hi_ok)), 0., 1.)
    if room is not None:
        cp = room(P.reshape(-1, 3) + pad_mm * 1e-3 * np.repeat(N[:, None], K, 1).reshape(-1, 3)).reshape(nV, K)
        cq = room((Q + pad_mm * 1e-3 * nq).reshape(-1, 3)).reshape(nV, K)
        e_room = np.clip(1. - np.minimum(cp, cq) * 1000. / pad_mm, 0., 1.)
    else:
        e_room = np.zeros_like(L)
    M = 0.5 * (P + Q)
    if motion is not None:
        v = motion(M.reshape(-1, 3)).reshape(nV, K, 3)
        e_drive = np.clip(1. - np.abs((D * v).sum(-1)), 0., 1.)
    else:
        e_drive = np.zeros_like(L)
    if com is not None and axis is not None:
        ax = np.asarray(axis, float) / np.linalg.norm(axis)
        e_centr = np.clip(np.abs((M - np.asarray(com)[None, None]) @ ax) / max(float(half_span or 0.02), 0.02), 0., 1.)
    else:
        e_centr = np.zeros_like(L)
    if inside is not None:
        e_through = np.where(ok, 1. - inside(M.reshape(-1, 3)).reshape(nV, K).astype(float), 1.)
    else:
        e_through = np.zeros_like(L)
    pair = (e_cone + e_span + e_room + e_through) / 4.
    total = (e_cone + e_span + e_room + e_through + e_drive + e_centr) / 6.
    pair[~ok] = 1.; total[~ok] = 1.
    best = total.argmin(1)
    rows = np.arange(nV)
    v_pair, v_total = pair.min(1), total[rows, best]
    # the exit end of each vertex's best chord gets the chord's energy too (an opposition has two ends)
    tree = cKDTree(V)
    good = ok[rows, best]
    qi = tree.query(Q[rows, best][good])[1]
    np.minimum.at(v_total, qi, total[rows, best][good])
    np.minimum.at(v_pair, qi, pair[rows, best][good])
    chords = dict(p=P[rows, best], q=Q[rows, best], energy=total[rows, best], pair=pair[rows, best], length_mm=L[rows, best],
                  n_p=N.copy(), n_q=nq[rows, best],                # outward surface normals at both contacts (wrench physics)
                  ok=good, terms={k: x[rows, best] for k, x in (('cone', e_cone), ('span', e_span), ('room', e_room),
                                                                 ('through', e_through), ('drive', e_drive), ('centring', e_centr))})
    # chords to draw: the best first, at least `spacing` apart at their midpoints
    spacing = float(spacing_m or max(0.004, 2. * float(np.median(np.linalg.norm(V[np.asarray(F)[:, 0]] - V[np.asarray(F)[:, 1]], axis=1)))))
    order = np.argsort(chords['energy'])
    mids = 0.5 * (chords['p'] + chords['q'])
    picked = []
    for i in order:
        if not chords['ok'][i] or chords['energy'][i] > 0.6 or len(picked) >= draw:
            break
        if picked and np.min(np.linalg.norm(mids[picked] - mids[i], axis=1)) < spacing:
            continue
        picked.append(int(i))
    stats = dict(rays=int(nV * K), chords_through=int(ok.sum()), vertices_with_valid_chord=int((ok & (np.maximum(cone_p, cone_q) <= friction_deg)).any(1).sum()),
                 best_chord_energy=round(float(chords['energy'][good].min()) if good.any() else 1., 3),
                 drawn=len(picked), spacing_mm=round(spacing * 1000, 2))
    return dict(pair=v_pair, total=v_total, chords=chords, drawn=np.asarray(picked, int), stats=stats)

