"""Which parts of an object must be opened before another part can move.

One geometric rule for every category, measured with all other parts closed (at the lower end of their range):

  sweep   the part, moved over its range, enters the closed volume of another movable part, and opening that part clears it
          (a refrigerator bin sliding out through the door, a toilet seat rising through the closed lid)
  access  no ball the size of a hand reaches the part from outside the object, and opening another part lets one reach it
          (a bin on the inside of a refrigerator door, the keys under a closed laptop)

A blocking part is opened over its whole range (a part that lifts off is removed) to decide; ``clear_percent`` is the smallest
opening, in steps of 10 % of its range, that clears the part. Parts that move with the target never block it, and the parts it
hangs on (the door of a door bin) block it only by access. Small parts (keys, buttons, knobs) do not open anything. The results
are kept in the output root.
"""

from __future__ import annotations
import json
import os
import numpy as np
from fulldexart.scene import config

VERSION = 5
STEPS = 12
SWEEP_ENTER = 0.05
CLEAR_SLACK = 0.005
SWEEP_UNTIL = 80
ENCLOSED = 0.02
REACHED = 0.1
HAND_RADIUS = 0.008
OPENER_SIZE = 0.15
OPENER_TRAVEL = 0.25


def _articulations(directory, model):
    for suffix in (".verified.articulations.json", ".corrected.articulations.json", ".articulations.json"):
        path = directory / f"{model}{suffix}"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _actuated(joints):
    return [j for j in joints if j["type"] not in ("fixed", "free")]


def _travel(joint, percent):
    """The joint value at a percentage of its range."""
    return joint["range_min"] + percent / 100 * (joint["range_max"] - joint["range_min"])


class Asset:
    """Samples of each part's surface, posed by the part's own joints and those of the parts it hangs on."""

    def __init__(self, category, source, model, spacing=None, *, assets):
        from fulldexart.scene import interaction_heuristics as H
        from fulldexart.scene import segmented_glb
        from fulldexart.scene.part_tree import parent_map

        directory = config.asset_dir(assets, category, source, model)
        glb = directory / f"{model}.segmented.glb"
        g = segmented_glb.load(glb)
        vertices = np.asarray(g.vertices, float)
        faces = np.asarray(g.faces, int)
        seg = np.asarray(g.segmentation_map, int)
        self.labels = {pid: label.lower() for (pid, label) in H.semantic_parts(directory, model)[0].items()}
        data = _articulations(directory, model)
        self.joints = H.normalized_joints(data) if data else []
        self.parents = {int(k): int(v) for (k, v) in parent_map(glb).items()}
        (lo, hi) = (vertices.min(0), vertices.max(0))
        self.extent = float(np.linalg.norm(hi - lo))
        self.pitch = float(np.clip(np.max(hi - lo) / 160, 0.002, 0.01))
        self.pitch = max(self.pitch, float(np.prod(hi - lo + 0.1) / 16000000.0) ** 0.3333333333333333)
        spacing = spacing or self.pitch / 2
        tri = vertices[faces]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(0)
        self.points = {}
        for pid in np.unique(seg):
            mask = seg == pid
            a = area[mask]
            if a.sum() <= 0:
                continue
            n = int(np.clip(a.sum() / spacing**2, 500, 400000))
            idx = rng.choice(np.flatnonzero(mask), n, p=a / a.sum())
            (u, v) = rng.random((2, n))
            flip = u + v > 1
            (u[flip], v[flip]) = (1 - u[flip], 1 - v[flip])
            t = tri[idx]
            self.points[int(pid)] = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
        self.own = {pid: [j for j in self.joints if j["pid"] == pid] for pid in self.points}
        size = {pid: float(np.linalg.norm(p.max(0) - p.min(0))) for (pid, p) in self.points.items()}
        self.movable = [pid for pid in self.points if _actuated(self.own[pid])]
        self.openers = [
            pid
            for pid in self.movable
            if size[pid] >= OPENER_SIZE * self.extent
            and _actuated(self.own[pid])[0]["type"] in ("revolute", "prismatic")
            and (self.lift_off(pid) or self.travel(pid) >= OPENER_TRAVEL * size[pid])
        ]

    def chain(self, pid):
        (out, seen) = ([], set())
        while pid is not None and pid not in seen:
            seen.add(pid)
            out.append(pid)
            pid = self.parents.get(pid)
        return out

    def descendants(self, pid):
        return {p for p in self.points if pid in self.chain(p)[1:]}

    def travel(self, pid):
        """How far the farthest point of the part moves over its range."""
        j = self.joint(pid)
        return float(np.linalg.norm(self.posed(pid, {j["id"]: j["range_max"]}) - self.posed(pid, {}), axis=1).max())

    def lift_off(self, pid):
        return any((j["type"] == "free" for j in self.own[pid])) and _actuated(self.own[pid])[0]["type"] == "prismatic"

    def transform(self, pid, values):
        """The transform of a part at the given joint values {joint id: value}; other joints are at the lower end of their range."""
        from fulldexart.scene.grasp import part_articulation_transform

        M = np.eye(4)
        for p in reversed(self.chain(pid)):
            for j in sorted(self.own.get(p, []), key=lambda j: j["index"]):
                if j["type"] in ("fixed", "free"):
                    continue
                M = M @ part_articulation_transform(j["type"], j["axis"], j["origin"], values.get(j["id"], j["range_min"]))
        return M

    def posed(self, pid, values):
        M = self.transform(pid, values)
        return self.points[pid] @ M[:3, :3].T + M[:3, 3]

    def joint(self, pid):
        return _actuated(self.own[pid])[0]


class Grid:
    def __init__(self, points, pitch, pad):
        lo = points.min(0) - pad
        (self.lo, self.pitch) = (lo, pitch)
        self.shape = tuple(np.ceil((points.max(0) + pad - lo) / pitch).astype(int) + 1)

    def index(self, points):
        i = np.floor((points - self.lo) / self.pitch).astype(int)
        ok = np.all((i >= 0) & (i < np.array(self.shape)), axis=1)
        return (i, ok)

    def splat(self, points):
        occ = np.zeros(self.shape, bool)
        (i, ok) = self.index(points)
        occ[tuple(i[ok].T)] = True
        return occ


def _solid(grid, points):
    """A part's closed volume: its surface voxels, closed by one voxel and filled."""
    from scipy import ndimage

    occ = grid.splat(points)
    (i, ok) = grid.index(points)
    if not ok.any():
        return occ
    (lo, hi) = (np.maximum(i[ok].min(0) - 2, 0), np.minimum(i[ok].max(0) + 3, grid.shape))
    box = tuple((slice(a, b) for (a, b) in zip(lo, hi)))
    sub = ndimage.binary_dilation(occ[box], iterations=1)
    occ[box] = ndimage.binary_erosion(ndimage.binary_fill_holes(sub), iterations=1, border_value=0) | occ[box]
    return occ


def _reachable_distance(grid, occupied, radius):
    """The distance (m) from each voxel to the nearest centre of a hand-sized ball that can come from outside."""
    from scipy import ndimage

    clearance = ndimage.distance_transform_edt(~occupied) * grid.pitch
    free = clearance >= radius
    (labels, _) = ndimage.label(free)
    border = np.unique(
        np.concatenate(
            [
                labels[0].ravel(),
                labels[-1].ravel(),
                labels[:, 0].ravel(),
                labels[:, -1].ravel(),
                labels[:, :, 0].ravel(),
                labels[:, :, -1].ravel(),
            ]
        )
    )
    reachable = np.isin(labels, border[border > 0])
    return (ndimage.distance_transform_edt(~reachable) * grid.pitch).astype(np.float32)


def analyse(category, source, model, targets=None, *, assets):
    """The blocking parts of each part of an object (or of `targets`), with their reasons and openings."""
    asset = Asset(category, source, model, assets=assets)
    radius = max(HAND_RADIUS, 1.5 * asset.pitch)
    targets = [pid for pid in asset.movable if targets is None or pid in targets]

    def scene(values, removed=()):
        gone = set()
        for pid in removed:
            gone |= {pid} | asset.descendants(pid)
        return np.concatenate([asset.posed(p, values) for p in asset.points if p not in gone])

    every = scene({})
    extremes = [every] + [asset.posed(p, {j["id"]: j["range_max"]}) for p in asset.movable for j in [asset.joint(p)]]
    (lo, hi) = (every.min(0), every.max(0))
    bounds = np.clip(np.concatenate([np.stack([x.min(0), x.max(0)]) for x in extremes]), lo - (hi - lo), hi + (hi - lo))
    grid = Grid(bounds, asset.pitch, radius + 4 * asset.pitch)

    def reach_fraction(distance, pid, values):
        pts = np.concatenate([asset.posed(p, values) for p in {pid} | asset.descendants(pid)])
        (i, ok) = grid.index(pts)
        d = np.full(len(pts), np.inf)
        d[ok] = distance[tuple(i[ok].T)]
        return float(np.mean(d <= radius + np.sqrt(3) * asset.pitch))

    def opened(pid, percent):
        """The joint values and the removed parts with `pid` opened by `percent` of its range."""
        j = asset.joint(pid)
        if asset.lift_off(pid) and percent >= 100:
            return ({}, (pid,))
        return ({j["id"]: _travel(j, percent)}, ())

    from collections import OrderedDict

    reached = OrderedDict()

    def reach_with(opening):
        """The distance field of _reachable_distance with the parts in ``opening`` {part: percent} open."""
        key = tuple(sorted(opening.items()))
        if key in reached:
            reached.move_to_end(key)
        else:
            while len(reached) >= 12:
                reached.popitem(last=False)
            (values, removed) = ({}, ())
            for q, percent in key:
                (v, r) = opened(q, percent)
                values |= v
                removed += r
            reached[key] = (_reachable_distance(grid, grid.splat(scene(values, removed)), radius), values)
        return reached[key]

    base = reach_with({})[0]
    solids = {}

    def solid(pid, percent=0):
        """A blocking part's volume when it is open by ``percent``."""
        if (pid, percent) not in solids:
            (values, removed) = opened(pid, percent) if percent else ({}, ())
            solids[pid, percent] = (
                np.zeros(grid.shape, bool)
                if pid in removed
                else _solid(grid, np.concatenate([asset.posed(p, values) for p in {pid} | asset.descendants(pid)]))
            )
        return solids[pid, percent]

    def intrusion(target, blocker_solid, until=SWEEP_UNTIL):
        """The share of the target's surface that enters the volume over the first ``until`` percent of its range; surface that touches it
        at the start (a seat under its lid) does not count.
        """
        j = asset.joint(target)
        moving = [target] + sorted(asset.descendants(target))
        start = entered = None
        for s in range(STEPS + 1):
            if 100 * s / STEPS > until + 1e-06:
                break
            values = {j["id"]: _travel(j, 100 * s / STEPS)}
            pts = np.concatenate([asset.posed(p, values) for p in moving])
            (i, ok) = grid.index(pts)
            inside = np.zeros(len(pts), bool)
            inside[ok] = blocker_solid[tuple(i[ok].T)]
            if start is None:
                (start, entered) = (inside, np.zeros_like(inside))
            else:
                entered |= inside & ~start
        return float(entered.mean())

    report = {}
    for target in targets:
        family = {target} | asset.descendants(target)
        ancestors = set(asset.chain(target)[1:])
        reach = reach_fraction(base, target, {})
        blockers = {}
        for q in asset.openers:
            if q in family or q in ancestors:
                continue
            closed_in = intrusion(target, solid(q))
            if closed_in < SWEEP_ENTER:
                continue
            open_in = intrusion(target, solid(q, 100))
            if closed_in - open_in < SWEEP_ENTER:
                continue
            open_full = intrusion(target, solid(q, 100), until=100)
            clear = next(
                (
                    percent
                    for percent in range(10, 101, 10)
                    if percent == 100 or intrusion(target, solid(q, percent), until=100) <= open_full + CLEAR_SLACK
                )
            )
            blockers[q] = dict(
                reason=["sweep"],
                sweep_intrusion=round(closed_in, 4),
                sweep_intrusion_opened=round(open_in, 4),
                clear_percent=clear,
            )
        enclosed = reach < ENCLOSED
        reach_open = reach
        if enclosed:
            chosen = [q for (q, b) in blockers.items() if b["clear_percent"] is not None]
            for _ in range(3):
                (d, values) = reach_with({q: 100 for q in chosen})
                reach_open = reach_fraction(d, target, values)
                if reach_open >= REACHED:
                    break
                gains = {}
                for q in asset.openers:
                    if q in family or q in chosen:
                        continue
                    (d, values) = reach_with({o: 100 for o in chosen + [q]})
                    gains[q] = reach_fraction(d, target, values)
                if not gains or max(gains.values()) <= reach_open + 0.001:
                    break
                chosen.append(max(gains, key=gains.get))
            if reach_open < REACHED:
                chosen = []
            for q in chosen:
                clear = None
                for percent in range(10, 101, 10):
                    (d, values) = reach_with({o: 100 for o in chosen if o != q} | {q: percent})
                    if reach_fraction(d, target, values) >= REACHED:
                        clear = percent
                        break
                if q in blockers:
                    blockers[q]["reason"].append("access")
                    blockers[q]["access_clear_percent"] = clear
                    if clear is not None:
                        blockers[q]["clear_percent"] = max(blockers[q]["clear_percent"], clear)
                    continue
                blockers[q] = dict(reason=["access"], clear_percent=clear, access_clear_percent=clear)
        for q, b in blockers.items():
            j = asset.joint(q)
            b.update(pid=q, label=asset.labels.get(q, ""), joint=j["id"], lift_off=asset.lift_off(q))
        report[str(target)] = dict(
            label=asset.labels.get(target, ""),
            reachable_closed=round(reach, 4),
            enclosed=enclosed,
            reachable_opened=round(reach_open, 4),
            blockers=sorted(blockers.values(), key=lambda b: b["pid"]),
        )
    return dict(
        version=VERSION,
        category=category,
        source=source,
        model=model,
        pitch=asset.pitch,
        hand_radius=radius,
        parts=chained(report),
    )


def chained(report):
    """Follow the chain: what blocks a blocking part must be opened too, by the amount that clears the part it blocks (``via``). Parts in
    each other's way cannot be opened in any order; those relations are left out (``cyclic``).
    """
    direct = {pid: {b["pid"]: b for b in r["blockers"]} for (pid, r) in report.items()}

    def reaches(start, goal, seen=()):
        return any((q == goal or (q not in seen and reaches(q, goal, seen + (q,))) for q in direct.get(str(start), {})))

    for pid, r in report.items():
        cyclic = [b for b in r["blockers"] if reaches(b["pid"], int(pid))]
        found = {b["pid"]: dict(b) for b in r["blockers"] if b not in cyclic}
        todo = list(found)
        while todo:
            q = todo.pop()
            for b in direct.get(str(q), {}).values():
                if b["pid"] != int(pid) and b["pid"] not in found and (not reaches(b["pid"], b["pid"])):
                    found[b["pid"]] = dict(b, via=q)
                    todo.append(b["pid"])
        r["blockers"] = sorted(found.values(), key=lambda b: b["pid"])
        if cyclic:
            r["cyclic"] = [b["pid"] for b in cyclic]
    return report


def path(category, source, model, assets):
    """Where the result of an object is kept."""
    return config.output_root() / "cache" / "part_obstruction" / f"{assets}_v{VERSION}" / category / source / f"{model}.json"


def obstructions(category, source, model, *, assets):
    """analyse, from the stored result when there is one."""
    p = path(category, source, model, assets)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    result = analyse(category, source, model, assets=assets)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    tmp.replace(p)
    return result


def blockers(row):
    """The parts to open before the part of a catalog row moves, each with its joints ([] when nothing is in the way)."""
    from fulldexart.scene import interaction_heuristics as H

    try:
        result = obstructions(row["category"], row["source"], row["model"], assets=row["assets"])
    except (Exception, MemoryError) as ex:
        raise ValueError(f"the obstruction analysis of {row['id']} failed: {type(ex).__name__}: {ex}") from ex
    found = result["parts"].get(str(row["pid"]), {}).get("blockers", [])
    if found:
        data = _articulations(config.asset_dir(row["assets"], row["category"], row["source"], row["model"]), row["model"])
        joints = H.normalized_joints(data or {})
        found = [dict(b, joints=[j for j in joints if j["pid"] == b["pid"]]) for b in found]
    return found
