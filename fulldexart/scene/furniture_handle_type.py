"""The kind of handle on a door or drawer, which decides how it is grasped.

  cavity_handle       fixed, its grip stands off the panel on posts and leaves an opening for the fingers
  solid_handle        fixed, without such an opening (a tab, an edge pull): pinched
  knob                fixed, compact and symmetric in the plane of the panel
  articulated_circle  on its own joint, a closed loop (a drop ring)
  articulated_cavity  on its own joint, hangs from two pivots and encloses an opening (a bail)
  articulated_stick   on its own joint, hangs from one pivot and encloses nothing (a pendant)
  mixed               handles of different kinds on one door or drawer
  other               a wheel, lever or dial, or a handle that slides
  unknown             no handle, or no panel near it

Everything is measured in the frame of the panel: its normal n is the dominant direction of the faces near the handle, u the
handle's longest direction in the plane, v = n x u. The opening of a fixed handle is an empty region of its side silhouette
enclosed by the panel, the posts and the grip; an undercut that is open to the side is none. A handle on a joint hangs flat
against the panel, so its opening is read in the plane of the panel, as a region its outline encloses once closed by its convex
hull.
"""

import numpy as np
from scipy import ndimage

ROTATIONAL = ("revolute", "continuous")
PIXEL_M = 0.0015
PANEL_BAND_M = 0.003
CONTACT_RADII_M = (0.015, 0.03, 0.06)
OPENING_MIN_M = 0.003
FINGER_WIDTH_M = 0.015
FINGER_OPENING_M = 0.005
TURNING_AXIS_ALIGNMENT = 0.5
RING_COVERAGE = 0.9
RING_RESIDUAL = 0.2
RING_HOLLOW = 0.05
OPENING_FLOOR_FRACTION = 0.25
KNOB_ASPECT = 1.6


def surface_points(vertices, faces, count=6000, seed=0, normals=False):
    """Area-uniform samples of a surface (with their normals when asked)."""
    vertices = np.asarray(vertices, float)
    tri = vertices[np.asarray(faces, int)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    if not len(areas) or areas.sum() <= 0:
        return (vertices, np.zeros_like(vertices)) if normals else vertices
    rng = np.random.default_rng(seed)
    index = rng.choice(len(tri), count, p=areas / areas.sum())
    chosen = tri[index]
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    points = chosen[:, 0] + uv[:, :1] * (chosen[:, 1] - chosen[:, 0]) + uv[:, 1:] * (chosen[:, 2] - chosen[:, 0])
    if not normals:
        return points
    return (points, cross[index] / np.maximum(areas[index, None], 1e-12))


def panel_frame(handle, host, host_normals):
    """The normal of the panel under the handle and the handle's two directions in its plane.

    The panel is the surface within finger distance of the handle (wider when the handle floats above it). Its normal is the dominant
    direction of the faces there; near the edge of a drawer front a fitted plane would tilt over two faces.
    """
    from scipy.spatial import cKDTree

    (distance, _) = cKDTree(handle).query(host, k=1)
    near = None
    for radius in CONTACT_RADII_M:
        mask = distance <= radius
        if np.count_nonzero(mask) >= 30:
            (near, radius_used) = (mask, radius)
            break
    if near is None:
        return None
    normals = host_normals[near]
    normals = normals[np.linalg.norm(normals, axis=1) > 0.5]
    if not len(normals):
        return None
    support = np.abs(normals @ normals.T) >= 0.95
    seed = normals[int(np.argmax(support.sum(1)))]
    aligned = normals[np.abs(normals @ seed) >= 0.95]
    n = (aligned * np.sign(aligned @ seed)[:, None]).mean(0)
    n /= np.linalg.norm(n)
    center = handle.mean(0)
    surface = host[near]
    if (center - surface.mean(0)) @ n < 0:
        n = -n
    flat = handle - np.outer((handle - center) @ n, n)
    (_, _, inplane) = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    u = inplane[0] - n * (inplane[0] @ n)
    u /= np.linalg.norm(u)
    return dict(
        n=n,
        u=u,
        v=np.cross(n, u),
        center=center,
        panel_point=surface.mean(0),
        panel_samples=int(np.count_nonzero(near)),
        contact_radius_m=float(radius_used),
        dominant_face_fraction=float(len(aligned) / len(normals)),
    )


def enclosed_opening(a, h, pixel=PIXEL_M, band=PANEL_BAND_M):
    """(clearance above the panel, length along it) of the largest opening between grip and panel, in metres; zeros when there is none.

    Regions of the silhouette count when they are closed on the sides and above and start in the lowest OPENING_FLOOR_FRACTION of the
    handle's height; a hole through the grip itself does not.
    """
    if len(a) < 20:
        return (0.0, 0.0)
    ia = np.floor((a - a.min()) / pixel).astype(int)
    ih = np.floor(h / pixel).astype(int)
    grid = np.zeros((ia.max() + 3, max(ih.max(), 0) + 3), bool)
    grid[ia + 1, np.clip(ih, 0, None) + 1] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    band_rows = int(np.ceil(band / pixel)) + 1
    grid[:, :band_rows] = True
    height_rows = max(ih.max(), 1)
    (empty, count) = ndimage.label(~grid)
    best = (0.0, 0.0)
    for index in range(1, count + 1):
        cells = np.argwhere(empty == index)
        if cells[:, 0].min() == 0 or cells[:, 0].max() == grid.shape[0] - 1 or cells[:, 1].max() == grid.shape[1] - 1:
            continue
        if cells[:, 1].min() - band_rows > OPENING_FLOOR_FRACTION * height_rows:
            continue
        clearance = (cells[:, 1].max() - cells[:, 1].min() + 1) * pixel
        span = (cells[:, 0].max() - cells[:, 0].min() + 1) * pixel
        if clearance * span > best[0] * best[1]:
            best = (float(clearance), float(span))
    return best


def planar_openings(points, pixel=PIXEL_M):
    """The largest inscribed diameters (m) of the empty regions inside the handle's outline in its own plane: of those that touch its
    convex hull (the mouth of an arch) and of those enclosed by material (the eye of a ring).
    """
    from matplotlib.path import Path as PolyPath
    from scipy.spatial import ConvexHull, QhullError

    if len(points) < 20:
        return dict(hole_m=0.0, mouth_m=0.0)
    c = points - points.mean(0)
    (_, _, basis) = np.linalg.svd(c, full_matrices=False)
    p = c @ basis[:2].T
    ij = np.floor((p - p.min(0)) / pixel).astype(int) + 1
    grid = np.zeros(tuple(ij.max(0) + 2), bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    cells = np.argwhere(grid)
    try:
        hull = ConvexHull(cells)
    except QhullError:
        return dict(hole_m=0.0, mouth_m=0.0)
    (ii, jj) = np.mgrid[: grid.shape[0], : grid.shape[1]]
    inside = PolyPath(cells[hull.vertices]).contains_points(np.c_[ii.ravel(), jj.ravel()], radius=-0.5).reshape(grid.shape)
    (empty, count) = ndimage.label(inside & ~grid)
    hole = mouth = 0.0
    for index in range(1, count + 1):
        component = empty == index
        diameter = 2.0 * float(ndimage.distance_transform_edt(component).max()) * pixel
        touches_edge = bool((ndimage.binary_dilation(component) & ~inside).any())
        if touches_edge:
            mouth = max(mouth, diameter)
        else:
            hole = max(hole, diameter)
    return dict(hole_m=hole, mouth_m=mouth)


def ring_fit(points):
    """A circle fitted in the handle's main plane: its residual and the share of the circle that is covered."""
    c = points - points.mean(0)
    (_, _, basis) = np.linalg.svd(c, full_matrices=False)
    p = c @ basis[:2].T
    (coeff, *_) = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(1), rcond=None)
    center = coeff[:2]
    radius_each = np.linalg.norm(p - center, axis=1)
    radius = float(np.median(radius_each))
    if radius <= 1e-05:
        return dict(radius_m=0.0, residual=1.0, coverage=0.0)
    angles = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
    bins = np.unique(np.floor((angles + np.pi) * 24 / (2 * np.pi)).astype(int) % 24)
    return dict(
        radius_m=radius,
        residual=float(np.median(np.abs(radius_each - radius)) / radius),
        coverage=float(len(bins) / 24),
        inner_fraction=float(np.mean(radius_each < 0.5 * radius)),
    )


def handle_features(handle, host, host_normals, joints):
    """The measurements of one handle on its panel."""
    frame = panel_frame(handle, host, host_normals)
    if frame is None:
        return None
    (n, u, v) = (frame["n"], frame["u"], frame["v"])
    d = handle - frame["center"]
    (a_u, a_v, h) = (d @ u, d @ v, d @ n)
    h = h - np.quantile(h, 0.005)
    centered = handle - handle.mean(0)
    principal = np.sort(np.ptp(centered @ np.linalg.svd(centered, full_matrices=False)[2].T, 0))[::-1]
    opening = max(enclosed_opening(a_u, h), enclosed_opening(a_v, h), key=lambda x: x[0] * x[1])
    moving = [j for j in joints if j.get("type") not in (None, "fixed")]
    raised = handle[h >= PANEL_BAND_M]
    planar = planar_openings(raised if len(raised) >= max(20, 0.3 * len(handle)) else handle)
    axes = [
        np.asarray(j["axis"], float)
        for j in moving
        if j.get("type") in ROTATIONAL and j.get("axis") is not None and (np.linalg.norm(j["axis"]) > 1e-08)
    ]
    axis_alignment = max((abs(float(a / np.linalg.norm(a) @ n)) for a in axes), default=None)
    return dict(
        length_m=float(np.ptp(a_u)),
        width_m=float(np.ptp(a_v)),
        height_m=float(np.ptp(h)),
        inplane_aspect=float(np.ptp(a_u) / max(np.ptp(a_v), 1e-06)),
        principal_extents_m=[float(x) for x in principal],
        principal_aspect=float(principal[0] / max(principal[1], 1e-06)),
        opening_clearance_m=opening[0],
        opening_span_m=opening[1],
        ring=ring_fit(handle),
        planar_hole_m=planar["hole_m"],
        planar_mouth_m=planar["mouth_m"],
        joint_axis_alignment=axis_alignment,
        handle_joint_types=[j.get("type") for j in moving],
        normal=n.tolist(),
        long_axis=u.tolist(),
        center=frame["center"].tolist(),
        panel_samples=frame["panel_samples"],
        contact_radius_m=frame["contact_radius_m"],
        dominant_face_fraction=frame["dominant_face_fraction"],
    )


def label_handle(f):
    """The kind of a handle from its measurements, and why."""
    if f is None:
        return ("unknown", "no mounting surface found near the handle")
    types = f["handle_joint_types"]
    if any((t in ROTATIONAL for t in types)):
        if f["joint_axis_alignment"] is not None and f["joint_axis_alignment"] >= TURNING_AXIS_ALIGNMENT:
            return ("other", "turns about the panel normal (wheel, lever, dial), does not hang")
        ring = f["ring"]
        if ring["coverage"] >= RING_COVERAGE and ring["residual"] <= RING_RESIDUAL and (ring["inner_fraction"] <= RING_HOLLOW):
            return ("articulated_circle", "hangs on its own joint; a (near-)closed circular loop")
        if f["planar_hole_m"] >= FINGER_OPENING_M:
            return ("articulated_circle", "hangs on its own joint; a closed loop with a finger-sized eye")
        if f["planar_mouth_m"] >= FINGER_OPENING_M:
            return ("articulated_cavity", "hangs on its own joint; an arch enclosing a finger opening against its pivots")
        return ("articulated_stick", "hangs on its own joint; a pendant enclosing no opening")
    if types:
        return ("other", f"own {types[0]} joint")
    if f["opening_clearance_m"] >= OPENING_MIN_M and f["opening_span_m"] >= FINGER_WIDTH_M:
        return ("cavity_handle", "enclosed opening between grip, posts and mounting surface")
    if f["inplane_aspect"] < KNOB_ASPECT:
        return ("knob", "compact, in-plane symmetric, no enclosed opening")
    return ("solid_handle", "elongated, no enclosed opening")


def classify_parts(host_part, handle_parts, handle_joints):
    """dict(label, handles) of a door or drawer: the kind of each handle, and the common one (mixed when they differ)."""
    (host, host_normals) = surface_points(host_part["vertices"], host_part["faces"], 16000, seed=1, normals=True)
    handles = []
    for part in handle_parts:
        points = surface_points(part["vertices"], part["faces"], 6000)
        features = handle_features(points, host, host_normals, handle_joints.get(part["pid"], []))
        (label, reason) = label_handle(features)
        handles.append(dict(pid=part["pid"], label=label, reason=reason, features=features))
    labels = sorted({h["label"] for h in handles})
    if not handles:
        label = "unknown"
    elif len(labels) == 1:
        label = labels[0]
    elif "unknown" in labels and len(labels) == 2:
        label = next((x for x in labels if x != "unknown"))
    else:
        label = "mixed"
    return dict(label=label, handles=handles, confidence="hypothesis" if label not in ("unknown", "mixed") else "unknown")
