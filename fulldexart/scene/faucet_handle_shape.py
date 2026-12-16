"""The shape of a faucet's handle: knob, round stem, flat paddle or other.

The mount around the joint's axis is separated from what stands out of it; the label describes that part, which the hand takes.
"""

import numpy as np

LABELS = ["knob", "round_stem_lever", "flat_paddle_lever", "other", "unknown"]


def cross_section_flatness(cross):
    """Smaller over larger extent of the cross-section."""
    best = None
    for angle in np.linspace(0, np.pi / 2, 37):
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        q = cross @ rotation
        extent = np.quantile(q, 0.98, axis=0) - np.quantile(q, 0.02, axis=0)
        area = float(np.prod(extent))
        ratio = float(max(extent) / max(min(extent), 1e-09))
        if best is None or area < best[0]:
            best = (area, ratio)
    return best[1]


def surface_points(part, count=6000):
    """Area-uniform samples of the part."""
    vertices = np.asarray(part["vertices"], float)
    tri = vertices[np.asarray(part["faces"], int)]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not len(areas) or areas.sum() <= 0:
        return vertices
    rng = np.random.default_rng(0)
    chosen = tri[rng.choice(len(tri), count, p=areas / areas.sum())]
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    return chosen[:, 0] + uv[:, 0, None] * (chosen[:, 1] - chosen[:, 0]) + uv[:, 1, None] * (chosen[:, 2] - chosen[:, 0])


def _classify_mount(points, joints):
    """The shape of the part with the mount found as the material around the axis."""
    v = np.asarray(points, float)
    if len(v) < 40 or not np.isfinite(v).all():
        return dict(label="unknown", evidence={"reason": "insufficient_surface_geometry"})
    moving = [j for j in joints if j["type"] != "fixed"]
    axes = [j for j in moving if j["type"] in ("revolute", "continuous") and np.linalg.norm(j.get("axis", [0, 0, 0])) > 1e-08]
    if not axes:
        return dict(label="unknown", evidence={"reason": "no_rotational_mount_axis"})
    candidates = []
    symmetric = []
    for joint in axes:
        axis = np.asarray(joint["axis"], float)
        axis /= np.linalg.norm(axis)
        origin = np.asarray(joint["origin"], float)
        d = v - origin
        radial = d - np.outer(d @ axis, axis)
        r = np.linalg.norm(radial, axis=1)
        basis = np.eye(3)[np.argmin(abs(axis))]
        basis -= axis * (basis @ axis)
        basis /= np.linalg.norm(basis)
        second = np.cross(axis, basis)
        angles = np.arctan2(radial @ second, radial @ basis)
        bins = np.floor((angles + np.pi) * 16 / (2 * np.pi)).astype(int) % 16
        reach = np.array([np.quantile(r[bins == b], 0.9) if np.count_nonzero(bins == b) > 8 else np.nan for b in range(16)])
        if np.count_nonzero(np.isfinite(reach)) < 12:
            continue
        hub = float(np.nanmedian(reach))
        maxreach = float(np.quantile(r, 0.98))
        if hub < 1e-06:
            continue
        symmetry = float(np.nanquantile(reach, 0.9) / max(np.nanquantile(reach, 0.1), 1e-09))
        offset = float(np.linalg.norm(radial.mean(0)) / maxreach)
        common = dict(
            mount_joint=joint["id"],
            radial_symmetry_ratio=symmetry,
            radial_centroid_offset=offset,
            mount_radius=hub,
            region={"kind": "radial_mount", "axis": axis.tolist(), "origin": origin.tolist(), "radius": 1.2 * hub},
        )
        dense_bins = np.floor((angles + np.pi) * 48 / (2 * np.pi)).astype(int) % 48
        profile = np.array(
            [np.quantile(r[dense_bins == b], 0.9) if np.count_nonzero(dense_bins == b) > 2 else np.nan for b in range(48)]
        )
        valid = np.isfinite(profile)
        periodic_order = None
        periodic_error = None
        if valid.sum() >= 24:
            index = np.arange(48)
            profile = np.interp(index, np.r_[index[valid] - 48, index[valid], index[valid] + 48], np.tile(profile[valid], 3))
            errors = {
                n: float(np.mean(abs(profile - np.roll(profile, 48 // n))) / max(profile.mean(), 1e-09)) for n in (2, 3, 4, 6)
            }
            periodic_order = min(errors, key=errors.get)
            periodic_error = errors[periodic_order]
        common.update(symmetry_order=periodic_order, periodic_symmetry_error=periodic_error)
        if symmetry < 1.3 and offset < 0.12 or (periodic_error is not None and periodic_error < 0.18 and (offset < 0.18)):
            symmetric.append(common)
            continue
        mask = r > 1.2 * hub
        fraction = float(mask.mean())
        if maxreach / hub < 1.6 or not 0.07 <= fraction <= 0.75:
            continue
        directions = radial[mask] / r[mask, None]
        coherence = float(np.linalg.norm(directions.mean(0)))
        if coherence < 0.75:
            continue
        points = v[mask]
        center = points.mean(0)
        (_, _, basis3) = np.linalg.svd(points - center, full_matrices=False)
        extent = float(np.ptp(points @ basis3[0]) / max(np.ptp(v @ basis3[0]), 1e-09))
        if extent > 0.85:
            cutoff = max(1.2 * hub, 0.5 * maxreach)
            mask = r > cutoff
            points = v[mask]
            if len(points) < 40:
                continue
            center = points.mean(0)
            (_, _, basis3) = np.linalg.svd(points - center, full_matrices=False)
            fraction = float(mask.mean())
            common["region"]["radius"] = cutoff
            extent = float(np.ptp(points @ basis3[0]) / max(np.ptp(v @ basis3[0]), 1e-09))
            if extent > 0.85 or fraction < 0.07:
                continue
            common["mount_refinement"] = "exclude_mount_fragments_using_distal_reach"
        coords = (points - center) @ basis3.T
        dims = np.quantile(coords, 0.98, axis=0) - np.quantile(coords, 0.02, axis=0)
        (length, width, thickness) = map(float, dims)
        flatness = width / max(thickness, 1e-09)
        cross = coords[:, 1:]
        flatness = cross_section_flatness(cross)
        mat = np.c_[2 * cross, np.ones(len(cross))]
        fit = np.linalg.lstsq(mat, (cross**2).sum(1), rcond=None)[0]
        rr = np.linalg.norm(cross - fit[:2], axis=1)
        radius = float(np.median(rr))
        variation = float(np.median(abs(rr - radius)) / max(radius, 1e-09))
        if flatness >= 1.65 and length / max(thickness, 1e-09) >= 3 and (variation > 0.12):
            label = "flat_paddle_lever"
        elif 0.65 <= flatness <= 1.65 and length / max(width, thickness, 1e-09) >= 2.2 and (variation <= 0.15):
            label = "round_stem_lever"
        else:
            label = "other"
        extent = float(np.ptp(points @ basis3[0]) / max(np.ptp(v @ basis3[0]), 1e-09))
        common.update(
            reason="joint_mount_and_protruding_region",
            handle_surface_fraction=fraction,
            handle_bbox_fraction=extent,
            handle_dimensions=[length, width, thickness],
            flatness=flatness,
            circular_residual=variation,
            protrusion_ratio=maxreach / hub,
            direction_coherence=coherence,
        )
        if label == "round_stem_lever" and common.get("mount_refinement"):
            direction = basis3[0].copy()
            if (center - v.mean(0)) @ direction < 0:
                direction = -direction
            along = (v - center) @ direction
            transverse = v - center - np.outer(along, direction)
            radii = np.linalg.norm(transverse, axis=1)
            edges = np.linspace(float(along.min()), float(along.max()), 41)
            seed = int(np.clip(np.searchsorted(edges, 0) - 1, 0, 39))
            root = seed
            for b in range(seed, -1, -1):
                section = (along >= edges[b]) & (along < edges[b + 1])
                if section.sum() < 8 or np.quantile(radii[section], 0.8) > 1.6 * radius:
                    break
                root = b
            threshold = float(edges[root])
            extended = (along > threshold) & (radii < 1.3 * radius)
            if extended.mean() < 0.75 and extended.sum() > mask.sum():
                common["region"] = dict(
                    kind="plane_mount",
                    axis=direction.tolist(),
                    origin=center.tolist(),
                    threshold=threshold,
                    handle_radius=1.3 * radius,
                )
                common["handle_surface_fraction"] = float(extended.mean())
                common["handle_bbox_fraction"] = float(np.ptp(along[extended]) / max(np.ptp(along), 1e-09))
                common["mount_refinement"] = "grow_distal_cylinder_to_hub_cross_section"
        candidates.append(dict(label=label, evidence=common, confidence="hypothesis"))
    if candidates:
        known = [c for c in candidates if c["label"] != "other"]
        if len({c["label"] for c in known}) > 1:
            return dict(label="unknown", evidence={"reason": "mount_axes_disagree", "candidates": candidates})
        return max(known or candidates, key=lambda c: c["evidence"]["direction_coherence"])
    if symmetric:
        mechanism_ok = len(moving) == 1 and moving[0]["type"] in ("revolute", "continuous")
        return dict(
            label="knob",
            confidence="hypothesis",
            evidence=dict(
                symmetric[0],
                reason="whole_control_radial_symmetry",
                geometry_mechanism_conflict=not mechanism_ok,
                region={"kind": "whole_control"},
            ),
        )
    return dict(label="other", confidence="hypothesis", evidence={"reason": "no_clear_mount_and_single_protrusion"})


def classify(row, parts):
    """The record (label, evidence) of a catalog row, from the meshes of its object."""
    part = next((p for p in parts if p["pid"] == row["pid"]), None)
    if part is None:
        return dict(label="unknown", evidence={"reason": "missing_switch_geometry"})
    return classify_points(surface_points(part), row["joints"])


def small_mount_protrusion(v, joints, mount_evidence=None):
    """A stem or paddle at the far end of a handle whose mount hardly surrounds the axis. Circles are fitted at several places along
    it, so that a slight taper is not taken for a flat paddle.
    """
    center = v.mean(0)
    (_, _, basis) = np.linalg.svd(v - center, full_matrices=False)
    candidates = []
    directions = [basis[0], -basis[0]]
    region = (mount_evidence or {}).get("region", {})
    if region.get("kind") == "radial_mount":
        a = np.asarray(region["axis"])
        d = v - region["origin"]
        r = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
        distal = v[r > region["radius"]]
        if len(distal) > 100:
            (_, _, db) = np.linalg.svd(distal - distal.mean(0), full_matrices=False)
            directions.extend([db[0], -db[0]])
    for direction in directions:
        t = (v - center) @ direction
        (low, high) = np.quantile(t, [0.01, 0.99])
        span = high - low
        for fraction in (0.2, 0.3, 0.4, 0.5, 0.6):
            cutoff = low + fraction * span
            mask = t > cutoff
            points = v[mask]
            if len(points) < 100:
                continue
            c = points.mean(0)
            (_, _, local) = np.linalg.svd(points - c, full_matrices=False)
            if abs(local[0] @ direction) < 0.85:
                continue
            axis = local[0] if local[0] @ direction > 0 else -local[0]
            coords = (points - c) @ np.vstack([axis, local[1:]]).T
            dims = np.quantile(coords, 0.98, axis=0) - np.quantile(coords, 0.02, axis=0)
            (length, width, thickness) = dims
            if length / max(width, thickness, 1e-09) < 1.5:
                continue
            mounts = []
            for j in joints:
                if j["type"] not in ("revolute", "continuous"):
                    continue
                a = np.asarray(j["axis"], float)
                a /= max(np.linalg.norm(a), 1e-09)
                if abs(a @ axis) > 0.75:
                    continue
                origin = np.asarray(j["origin"], float)
                coeff = np.linalg.lstsq(np.c_[axis, -a], origin - c, rcond=None)[0]
                pivot = c + axis * coeff[0]
                gap = np.linalg.norm(pivot - (origin + a * coeff[1]))
                pos = float((pivot - center) @ direction)
                if pos > low + 0.32 * span or gap > max(width, thickness) * 1.5:
                    continue
                mounts.append(j["id"])
            if not mounts:
                continue
            x = coords[:, 0]
            cross = coords[:, 1:]
            radii = []
            errors = []
            centers = []
            for a, b in zip(np.linspace(x.min(), x.max(), 13)[:-1], np.linspace(x.min(), x.max(), 13)[1:]):
                q = cross[(x >= a) & (x < b)]
                if len(q) < 25:
                    continue
                fit = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q * q).sum(1), rcond=None)[0]
                rr = np.linalg.norm(q - fit[:2], axis=1)
                radius = float(np.median(rr))
                angles = np.arctan2(q[:, 1] - fit[1], q[:, 0] - fit[0])
                coverage = len(np.unique(np.floor((angles + np.pi) * 12 / (2 * np.pi)).astype(int) % 12))
                if coverage < 9 or radius <= 0:
                    continue
                radii.append(radius)
                errors.append(float(np.quantile(abs(rr - radius), 0.75) / radius))
                centers.append(fit[:2])
            flatness = cross_section_flatness(cross)
            round_ok = (
                len(radii) >= 9
                and np.quantile(errors, 0.7) < 0.16
                and (np.quantile(radii, 0.9) / np.quantile(radii, 0.1) < 3)
                and (0.7 < flatness < 1.6)
                and (np.max(np.linalg.norm(np.asarray(centers) - np.mean(centers, axis=0), axis=1)) < 0.5 * np.median(radii))
            )
            if round_ok:
                label = "round_stem_lever"
            elif flatness >= 2.3 and length / thickness >= 3:
                label = "flat_paddle_lever"
            else:
                continue
            region = dict(kind="plane_mount", axis=direction.tolist(), origin=center.tolist(), threshold=float(cutoff))
            evidence = dict(
                reason="distal_cross_sections_with_small_mount",
                mount_joint=mounts[0],
                region=region,
                handle_bbox_fraction=float(np.ptp(t[mask]) / np.ptp(t)),
                handle_surface_fraction=float(mask.mean()),
                handle_dimensions=dims.tolist(),
                flatness=flatness,
                slice_circle_errors=errors,
                slice_radii=radii,
                axial_window_fraction=fraction,
            )
            candidates.append(dict(label=label, confidence="hypothesis", evidence=evidence))
    if not candidates:
        return None
    labels = {x["label"] for x in candidates}
    if len(labels) > 1:
        return None
    return max(candidates, key=lambda x: x["evidence"]["handle_bbox_fraction"])


def classify_points(points, joints):
    """The record of a handle from samples of its surface and its joints."""
    result = _classify_mount(points, joints)
    if result["label"] != "other":
        return result
    v = np.asarray(points, float)
    if len(v) < 100:
        return result
    return small_mount_protrusion(v, joints, result.get("evidence")) or result
