"""Re-grip a grasp template at the size of the part before it is optimized.

A template is a relation between the fingers and a primitive, annotated for a range of sizes. regrip moves the primitive onto the part's
cross-section at the contact, gives it the part's thickness (within the range) and closes the fingers on it again."""

from __future__ import annotations
import numpy as np

SIZES = ("radius", "height", "half_extents", "half_sizes", "radius_base", "radius_top", "thickness")


def cross_section(part_vertices, contact, axis, half_window_m=0.03, min_points=12):
    """The cross-section of the part at the contact: the vertices within `half_window_m` along the axis (widened until there are
    `min_points`), as the centre of their bounding box in the plane normal to the axis, the principal directions and the extents.
    """
    V = np.asarray(part_vertices, float)
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    c0 = np.asarray(contact, float)
    s = (V - c0) @ a
    window = float(half_window_m)
    sel = np.abs(s) <= window
    while sel.sum() < min_points and window < 0.5:
        window *= 2.0
        sel = np.abs(s) <= window
    P = V[sel] if sel.sum() >= 3 else V
    e1 = np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    C = np.stack([(P - c0) @ e1, (P - c0) @ e2], 1)
    centre2 = 0.5 * (C.min(0) + C.max(0))
    (w, vec) = np.linalg.eigh(np.cov((C - C.mean(0)).T) + 1e-12 * np.eye(2))
    (major2, minor2) = (vec[:, 1], vec[:, 0])
    ext = lambda d: float(np.ptp(C @ d))
    to3 = lambda d: d[0] * e1 + d[1] * e2
    return dict(
        centre=c0 + centre2[0] * e1 + centre2[1] * e2,
        axis=a,
        major=to3(major2),
        minor=to3(minor2),
        extent_major=ext(major2),
        extent_minor=ext(minor2),
        extent_axial=float(np.ptp(s[sel])) if sel.sum() >= 2 else 0.0,
        points=int(len(P)),
        window_m=window,
    )


def _clamped_dims(primitive, dim_ranges, wanted):
    """(sizes for solve_config_state, the clamped ones) from the wanted sizes {name: value or {component: value}}, within the template's
    range.
    """
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG

    (dims, clamped) = ({}, [])
    for key, component, _, bounds in PG._primitive_size_specs(primitive, dim_ranges or {}):
        target = wanted.get(key) if component is None else wanted.get(key, {}).get(component)
        if target is None:
            continue
        if bounds is not None:
            (low, high) = (float(bounds[0]), float(bounds[1]))
            if not low <= target <= high:
                clamped.append(dict(key=key, component=component, wanted=float(target), bounds=[low, high]))
            target = float(np.clip(target, low, high))
        if component is None:
            dims[key] = float(target)
        else:
            dims.setdefault(key, list(np.asarray(primitive[key], float)))[component] = float(target)
    return (dims, clamped)


def regrip(grasp, scale, rotation, translation, part_vertices, device, *, axis, contact, thickness):
    """(params, primitives, report): the template re-gripped for a part of this `thickness` (m) at `contact`, in the template's own frame;
    (scale, rotation, translation) takes that frame to the world, where `axis` is the direction of the part.

    The primitive moves to the centre of the part's cross-section; a cylinder or cone takes half the thickness as its radius, a box the
    thickness and the width of the section as its two smaller sides, a sphere their mean. The wrist may move while the fingers close."""
    from fulldexart.grasp_synthesis.grasp_episode import pins_from_contact_groups
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_grounding as PG

    (rotation, translation, scale) = (np.asarray(rotation, float), np.asarray(translation, float), float(scale))
    section = cross_section(part_vertices, contact, axis)
    placed = PG.transform_primitive(grasp["prims"][0], scale, rotation, translation)
    shift = rotation.T @ (section["centre"] - np.asarray(placed.get("center", [0, 0, 0]), float)) / scale
    params = PG.transform_params(grasp["params"], 1.0, np.eye(3), shift, device)
    primitives = [PG.transform_primitive(p, 1.0, np.eye(3), shift) for p in grasp["prims"]]
    primitive = primitives[0]
    wanted = {}
    if primitive["type"] in ("cylinder", "cone"):
        wanted["radius"] = 0.5 * float(thickness) / scale
    elif "half_extents" in primitive:
        (smallest, middle) = np.argsort(np.asarray(primitive["half_extents"], float))[:2]
        width = max(section["extent_major"], float(thickness))
        wanted["half_extents"] = {int(smallest): 0.5 * float(thickness) / scale, int(middle): 0.5 * width / scale}
    elif primitive["type"] == "sphere":
        wanted["radius"] = 0.25 * (section["extent_major"] + section["extent_minor"]) / scale
    (dims, clamped) = _clamped_dims(primitive, (grasp.get("config_space") or {}).get("dim_ranges"), wanted)
    (params, primitives, solve) = K.solve_config_state(
        params,
        primitives,
        dims=dims or None,
        virtual_fingers=grasp.get("virtual_fingers"),
        oppositions=grasp.get("oppositions"),
        contact_groups=grasp.get("contact_groups"),
        pins=pins_from_contact_groups(grasp.get("contact_groups")),
        free_wrist=True,
        iters=300,
        resolve_iters=60,
        device=device,
    )
    sizes = lambda p: {k: np.asarray(p[k], float).tolist() for k in SIZES if k in p}
    report = dict(
        cross_section_mm=dict(
            major=round(section["extent_major"] * 1000, 1),
            minor=round(section["extent_minor"] * 1000, 1),
            axial=round(section["extent_axial"] * 1000, 1),
            points=section["points"],
            window_mm=round(section["window_m"] * 1000),
        ),
        annotated_size=sizes(grasp["prims"][0]),
        wanted_size=wanted,
        clamped=clamped,
        sized_primitive=sizes(primitives[0]),
        config={k: solve[k] for k in ("anchor_rmse", "pose_delta_deg") if k in solve},
    )
    return (params, primitives, report)
