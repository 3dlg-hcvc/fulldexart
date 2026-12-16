"""The shape of small controls and lid handles, from the part's mesh and its joint.

Knobs: the outline seen along the axis, as the outer radius per 5 degrees. The runs above half height are its lobes: one is a
lever (or a pointer on a round knob), two a bar, an oval or a pair of ears, three or more ribs, lobes or arms by the depth of the
valleys. A round outline is checked again on slices of its top, where a raised fin across the face shows as two lobes.

Switches: a lever when slender (length at least 3.5 times the width), when its mass lies well off the pivot or when it stands
clear of the surface, else a rocker; a sliding switch is a pull rod or chain when it moves along its own length, else a push
button (into the surface) or a slide.

Lids: the handle is what stands above the lid. From the top down, a neck or an abrupt step in the outline separates a handle in the
middle; otherwise material above the median surface of the lid is a handle off centre or across it. A round footprint is a knob,
a thin long one a loop, a bail or a tab.
"""

import numpy as np

NB = 72
SAMPLES = 6000


def frame_for(axis):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    return (a, u, np.cross(a, u))


def outline(x, y):
    """The outer radius per 5 degrees (97th percentile of the points; 0 where there is no material)."""
    th = np.arctan2(y, x)
    r = np.hypot(x, y)
    idx = ((th + np.pi) / (2 * np.pi) * NB).astype(int) % NB
    prof = np.zeros(NB)
    for b in range(NB):
        rb = r[idx == b]
        if len(rb) >= 3:
            prof[b] = np.percentile(rb, 97)
    return prof


def lobes(prof):
    """(number of runs, share of the circle they cover, smallest over largest radius) of the runs above half height of the smoothed outline."""
    rho = prof / max(prof.max(), 1e-12)
    rho = (np.roll(rho, 1) + rho + np.roll(rho, -1)) / 3
    lo = float(rho.min())
    above = rho > (lo + rho.max()) / 2
    if above.all():
        return (0, 1.0, lo)
    a = np.roll(above, -int(np.argmin(above)))
    return (int(np.sum(a[1:] & ~a[:-1]) + a[0]), float(above.mean()), lo)


def outline_kind(prof, tops=()):
    (n, cover, lo) = lobes(prof)
    if lo >= 0.8:
        found = [
            lobes(t)[0]
            for t in tops
            if np.count_nonzero(t) and lobes(t)[2] < 0.6 and (lobes(t)[1] < 0.5) and (t.max() > 0.5 * prof.max())
        ]
        return "round_with_grip_ridge" if 2 in found else "round"
    if n == 1:
        if lo < 0.5:
            return "lever_one_side"
        return "round_with_pointer" if cover < 0.3 else "round"
    if n == 2:
        return "bar_two_ears"
    if lo >= 0.6:
        return "ribbed_knurled"
    return "cross_multi_arm" if lo < 0.3 or (lo < 0.5 and cover < 0.3) else "lobed_polygonal"


def area_centroid(tri):
    if not len(tri):
        return None
    ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return (tri.mean(1) * ar[:, None]).sum(0) / max(ar.sum(), 1e-12)


def knob_measure(P, a, origin):
    (a, u, v) = frame_for(a)
    c0 = P.mean(0)
    c = origin + np.dot(c0 - origin, a) * a if origin is not None else c0
    d = P - c
    (x, y, h) = (d @ u, d @ v, d @ a)
    prof = outline(x, y)
    tops = [outline(x[m], y[m]) for f in (0.1, 0.2, 0.3, 0.4) for m in [h >= h.max() - f * np.ptp(h)] if m.sum() >= 40]
    filled = prof[prof > 0]
    (n, cover, lo) = lobes(prof)
    m = dict(
        diameter_mm=round(float(2 * prof.max()) * 1000, 1),
        height_mm=round(float(np.ptp(h)) * 1000, 1),
        roundness=round(float(filled.min() / filled.max()) if len(filled) >= 64 else 0.0, 2),
        lobes=n,
        lobe_cover=round(cover, 2),
        offset=round(float(np.hypot(x.mean(), y.mean()) / max(prof.max(), 1e-09)), 2),
    )
    return (m, prof, tops)


def switch_kind(P, a, out, joint, offset):
    d = P - P.mean(0)
    (w, V) = np.linalg.eigh(np.cov(d.T))
    e1 = V[:, 2]
    (length, width) = (np.ptp(d @ e1), np.ptp(d @ V[:, 1]))
    (_, u, v) = frame_for(out)
    stand = np.ptp(d @ out) / max(np.ptp(d @ u), np.ptp(d @ v), 1e-09)
    slender = length >= 3.5 * width
    m = dict(
        length_mm=round(float(length) * 1000, 1),
        width_mm=round(float(width) * 1000, 1),
        stand_off=round(float(stand), 2),
        offset=offset,
    )
    if joint == "prismatic":
        if slender and abs(np.dot(e1, a)) > 0.7:
            return ("pull_rod_chain", m)
        return ("push_button" if abs(np.dot(a, out)) >= 0.7 else "slide", m)
    if slender or offset >= 0.42 or stand >= 1.3:
        return ("toggle_lever", m)
    return ("rocker", m)


def lid_kind(P, n, normals=None, _depth=0):
    c = P.mean(0)
    (_, u, v) = frame_for(n)
    d = P - c
    h = d @ n
    (x, y) = (d @ u, d @ v)
    rr = np.hypot(x, y)
    R = float(np.percentile(rr, 99))
    min_h = max(0.06 * R, 0.003)
    nb = 50
    edges = h.max() - np.arange(nb + 1) * np.ptp(h) / nb
    band = [(h <= edges[b]) & (h > edges[b + 1]) for b in range(50)]
    valid = [(b, np.percentile(rr[m], 97)) for (b, m) in enumerate(band) if m.sum() >= 5]
    (head, neck, cut) = (0.0, None, None)
    for b, rb in valid:
        if neck is None:
            if rb > head:
                head = rb
            elif rb <= 0.8 * head:
                neck = (b, rb)
        elif rb < neck[1]:
            neck = (b, rb)
        elif rb >= max(1.2 * head, 0.25 * R):
            cut = edges[neck[0]]
            break
    if cut is None:
        cut = next(
            (
                edges[b]
                for (i, (b, rb)) in enumerate(valid)
                if i >= 1 and rb >= 0.25 * R and (rb >= 1.8 * min((q for (_, q) in valid[max(0, i - 2) : i])))
            ),
            None,
        )
    handle = h > cut if cut is not None and h.max() - cut >= min_h else None
    (how, protrusion) = ("outline", float(h.max() - cut)) if handle is not None else (None, None)
    if handle is None:
        th = np.arctan2(y, x)
        ring = np.minimum((rr / R * 10).astype(int), 9)
        ang = ((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        top = np.full((10, 36), np.nan)
        np.fmax.at(top, (ring, ang), h)
        surf = np.nanmedian(top, axis=1)
        raised = h - surf[ring] > max(0.08 * R, 0.004)
        if raised.sum() >= 0.005 * len(h):
            (handle, how, protrusion) = (raised, "above_surface", float((h - surf[ring]).max()))
    if handle is None:
        flat = np.ones(len(h), bool) if normals is None else np.abs(normals @ n) > 0.5
        (handle, protrusion) = _lid_wall(h, x, y, min_h, flat, R)
        how = "wall" if handle is not None else None
    m = dict(lid_diameter_mm=round(2 * R * 1000, 1))
    if handle is None:
        return ("none", m)
    xy = np.c_[x[handle], y[handle]]
    ev = np.sort(np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T)))
    el = float(np.sqrt(ev[0] / max(ev[1], 1e-12)))
    span = float(np.ptp(xy @ np.linalg.eigh(np.cov(xy.T))[1][:, 1]))
    m.update(
        handle_span_mm=round(span * 1000, 1),
        handle_elongation=round(el, 2),
        found_by=how,
        protrusion_mm=round(protrusion * 1000, 1),
    )
    if protrusion < LID_HANDLE_MIN_ASPECT * span * el:
        if _depth == 0 and handle.sum() >= 200:
            (label, sub) = lid_kind(P[handle], n, None if normals is None else normals[handle], _depth=1)
            if label != "none" and sub["protrusion_mm"] >= LID_HANDLE_MIN_ON_PLATEAU_MM:
                return (label, dict(sub, lid_diameter_mm=m["lid_diameter_mm"], on_plateau_mm=m["handle_span_mm"]))
        m["flat_plateau"] = True
        return ("none", m)
    return ("knob" if el >= 0.5 else "loop_bail_tab", m)


LID_HANDLE_MIN_ASPECT = 0.18
LID_HANDLE_MIN_ON_PLATEAU_MM = 6.0


def _lid_wall(h, x, y, min_h, flat, R):
    """The steep wall around the top of a lid, as a step in its height over the radius: the first drop of at least min_h within two of 40
    rings, inside 0.6 of the radius. Each ring takes the 90th percentile of the faces that are not vertical (`flat`).
    """
    top = h > h.max() - 0.02 * np.ptp(h)
    o = np.array([x[top].mean(), y[top].mean()])
    if np.hypot(*o) > 0.35 * R:
        return (None, None)
    ro = np.hypot(x - o[0], y - o[1])
    w = float(np.percentile(ro, 99)) / 40
    rb = np.minimum((ro / w).astype(int), 39)
    T = [(i, float(np.percentile(h[(rb == i) & flat], 90))) for i in range(40) if ((rb == i) & flat).sum() >= 8]
    for k, (i, t) in enumerate(T):
        if i < 1 or i > 24:
            continue
        after = [q for (_, q) in T[k + 1 : k + 3]]
        if after and t - min(after) >= min_h:
            j = k + 1
            while j + 1 < len(T) and T[j][1] - T[j + 1][1] >= 0.25 * min_h:
                j += 1
            level = T[j][1]
            cap = (ro < T[j][0] * w) & (h > level + 0.5 * min_h)
            return (cap, float(h[cap].max() - level)) if cap.any() else (None, None)
    return (None, None)


def _setup(row, parts, normals=False):
    """Samples of the part's surface with their normals, and the triangles of the rest of the object."""
    import trimesh

    by = {p["pid"]: p for p in parts}
    if row.get("pid") not in by:
        raise ValueError("the object has no mesh for the part")
    tris = {p["pid"]: np.asarray(p["vertices"], float)[np.asarray(p["faces"], int)] for p in parts if len(p["faces"])}
    part = by[row["pid"]]
    mesh = trimesh.Trimesh(np.asarray(part["vertices"], float), np.asarray(part["faces"], int), process=False)
    if mesh.area <= 0:
        raise ValueError("the part has no surface")
    (P, face) = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
    others = [t for (pid, t) in tris.items() if pid != row["pid"]]
    other = np.concatenate(others) if others else np.zeros((0, 3, 3))
    return (P, other, mesh.face_normals[face]) if normals else (P, other)


def _outward(P, other, axis):
    pc = P.mean(0)
    size = float(np.linalg.norm(np.ptp(P, 0)))
    near = other[(np.linalg.norm(other - pc, axis=2) < max(2.2 * size, 0.04)).all(1)] if len(other) else other
    ctx = area_centroid(near) if len(near) else pc - axis * 0.01
    out = pc - ctx
    return out / (np.linalg.norm(out) + 1e-12)


def _joint(row):
    js = [j for j in row.get("joints", []) if j["type"] not in ("fixed", "free")]
    return js[0] if js else None


def classify_knob(row, parts):
    """The shape of a knob (dict(label, evidence, confidence)): round, ribbed_knurled, lobed_polygonal, round_with_pointer,
    round_with_grip_ridge, bar_two_ears, cross_multi_arm, lever_one_side, push_slide (it slides), or unknown (it does not move).
    """
    j = _joint(row)
    if j is None:
        return dict(label="unknown", evidence={"reason": "no_actuated_joint"}, confidence="unknown")
    (P, other) = _setup(row, parts)
    axis = np.asarray(j["axis"], float)
    axis /= np.linalg.norm(axis) + 1e-12
    out = _outward(P, other, axis)
    a = axis if np.dot(axis, out) >= 0 else -axis
    (m, prof, tops) = knob_measure(P, a, np.asarray(j["origin"], float) if j["type"] != "prismatic" else None)
    label = "push_slide" if j["type"] == "prismatic" else outline_kind(prof, tops)
    return dict(label=label, evidence=dict(m, joint_id=j["id"], joint_type=j["type"]), confidence="hypothesis")


def classify_switch(row, parts):
    """The shape of a switch: rocker, toggle_lever, pull_rod_chain, push_button, slide, or unknown (it does not move)."""
    j = _joint(row)
    if j is None:
        return dict(label="unknown", evidence={"reason": "no_actuated_joint"}, confidence="unknown")
    (P, other) = _setup(row, parts)
    axis = np.asarray(j["axis"], float)
    axis /= np.linalg.norm(axis) + 1e-12
    out = _outward(P, other, axis)
    a = axis if np.dot(axis, out) >= 0 else -axis
    (m, _, _) = knob_measure(P, a, np.asarray(j["origin"], float) if j["type"] != "prismatic" else None)
    (label, extra) = switch_kind(P, a, out, j["type"], m["offset"])
    return dict(label=label, evidence=dict(extra, joint_id=j["id"], joint_type=j["type"]), confidence="hypothesis")


def classify_lid(row, parts):
    """The handle of a lid: knob, loop_bail_tab or none."""
    (P, other, N) = _setup(row, parts, normals=True)
    pc = P.mean(0)
    (_, V) = np.linalg.eigh(np.cov((P - pc).T))
    up = V[:, 0]
    body = area_centroid(other)
    if body is not None and np.dot(up, pc - body) < 0:
        up = -up
    (label, m) = lid_kind(P, up, N)
    return dict(label=label, evidence=dict(m, up=[round(float(x), 4) for x in up]), confidence="hypothesis")
