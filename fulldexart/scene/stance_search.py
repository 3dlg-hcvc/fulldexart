"""The order in which an episode's free stances and hands are tried.

A stance is better the more it faces the object: free ones first (next to no surface of the room or the object inside the body), then by
the angle between the direction from the hand's point to the body and the object's front, then by the mean distance to the object's
parts. When no stance of the atlas is free in this sense, the circle is made wider (1.25 and 1.5 times the arm's length) and the best
radius is kept. Writes stage3/on_demand/stance_ranking.json (stances, best first) and stage3/on_demand/on_demand_report.json (hand: the
order of the hands, interaction_hands.hand_plan)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from fulldexart.scene import stance_places as atlas_stage

COARSE_PID_LIMIT = 10000
SURFACE_SAMPLES_PER_PART = 4000
STANCE_CLEAR_AREA_M2 = 0.1
CLEAR_RADIUS_MULTIPLIERS = (1.25, 1.5)


def surface_inside_bodies(episode, case, bodies, faces) -> list:
    """The area (m2) of room and object surface inside each body. Triangles below 3 cm are the floor the feet stand on and are left out.
    One sample per cm2 of the triangles near the body; the SMPL-X surface is closed but for the eye sockets, so a ray tells inside from
    outside."""
    import trimesh
    from fulldexart.body_motion import stance_atlas as S
    from fulldexart.scene.episode_object import load_object
    from fulldexart.scene.scene_environment_collision import load_environment_geometry

    (low, high) = (bodies.reshape(-1, 3).min(0) - 0.05, bodies.reshape(-1, 3).max(0) + 0.05)
    (vertices, triangles) = load_environment_geometry(episode, (low, high))[:2]
    (chunks, tri_chunks, offset) = ([np.asarray(vertices, np.float64)], [np.asarray(triangles, np.int64)], len(vertices))
    for pid, (v, f) in load_object(Path(episode) / "stage3")["part_world"].items():
        if int(pid) < COARSE_PID_LIMIT and len(f):
            chunks.append(S._to_solver(case, np.asarray(v, np.float64)))
            tri_chunks.append(np.asarray(f, np.int64) + offset)
            offset += len(v)
    (vertices, triangles) = (np.vstack(chunks), np.vstack(tri_chunks))
    corners = vertices[triangles]
    out = []
    for body_vertices in bodies:
        body = trimesh.Trimesh(body_vertices, faces, process=False)
        (lo, hi) = body.bounds
        near = trimesh.Trimesh(
            vertices, triangles[np.all((corners.max(1) >= lo) & (corners.min(1) <= hi), axis=1)], process=False
        )
        if not len(near.faces) or float(near.area) <= 0.0:
            out.append(0.0)
            continue
        (points, _) = trimesh.sample.sample_surface(near, max(200, int(near.area * 10000.0)), seed=0)
        out.append(float(body.contains(points).mean() * near.area))
    return out


def rank_stances(episode, case, seeds, bodies, faces) -> list:
    """The rows of stance_ranking.json for the free places `seeds` of an atlas, best first: rank, seed_id, index, approach_deg,
    mean_part_distance_m, surface_inside_body_m2, clear. `bodies`, `faces`: the bodies of the atlas."""
    import trimesh
    from fulldexart.body_motion import stance_atlas as S
    from fulldexart.scene.episode_object import load_object, object_front

    planar = {}
    for pid, (vertices, triangles) in sorted(load_object(Path(episode) / "stage3")["part_world"].items()):
        if int(pid) >= COARSE_PID_LIMIT or not len(vertices):
            continue
        points = np.asarray(vertices, np.float64)
        mesh = trimesh.Trimesh(points, np.asarray(triangles, np.int64), process=False)
        if len(mesh.faces) and float(mesh.area) > 0.0:
            points = np.vstack([points, trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES_PER_PART, seed=0)[0]])
        planar[int(pid)] = S._to_solver(case, points)[:, [0, 2]]
    inside = surface_inside_bodies(episode, case, np.asarray([bodies[int(s["index"])] for s in seeds]), faces)
    front = np.asarray(S._vector_to_solver(case, object_front(episode)["front_zup"]), np.float64)[[0, 2]]
    front /= np.linalg.norm(front)
    rows = []
    for seed, area in zip(seeds, inside):
        root = np.asarray(seed["root_yup_m"], np.float64)[[0, 2]]
        reach = root - np.asarray(seed["pivot_yup_m"], np.float64)[[0, 2]]
        approach = float(np.degrees(np.arccos(np.clip(reach @ front / max(np.linalg.norm(reach), 1e-09), -1.0, 1.0))))
        distance = float(np.mean([float(np.min(np.linalg.norm(points - root, axis=1))) for points in planar.values()]))
        rows.append(
            dict(
                seed_id=str(seed["candidate_id"]),
                index=int(seed["index"]),
                azimuth_deg=seed["azimuth_deg"],
                radius_m=seed["radius_m"],
                approach_deg=approach,
                mean_part_distance_m=distance,
                surface_inside_body_m2=area,
                clear=bool(area < STANCE_CLEAR_AREA_M2),
            )
        )
    rows.sort(key=lambda r: (not r["clear"], round(r["approach_deg"], 1), r["mean_part_distance_m"], r["index"]))
    return [dict(rank=i, **r) for (i, r) in enumerate(rows, 1)]


def rank(episode_dir, *, device="cuda:0", widen=True) -> dict:
    """Rank the free stances of the episode's atlas -> stage3/on_demand/stance_ranking.json as written: dict(radius_multiplier,
    radius_attempts, stances). With `widen`, the atlas is made again at a larger radius when no stance is clear."""
    from fulldexart.body_motion.solver_case import _episode_case_bundle

    episode = Path(episode_dir).resolve()
    (_, case, _) = _episode_case_bundle(episode)

    def ranked():
        (atlas, bodies) = atlas_stage.load_atlas(episode)
        free = [s for s in atlas["seeds"] if s["filter"]["accepted"]]
        if not free:
            raise RuntimeError(f"{episode.name}: no free place to stand")
        rows = rank_stances(episode, case, free, bodies["smplx_vertices"], np.asarray(bodies["smplx_faces"], np.int64))
        return (rows, atlas["seed_contract"]["radius_multiplier"], sum(r["clear"] for r in rows))

    (rows, multiplier, clear) = ranked()
    attempts = [dict(multiplier=multiplier, clear=clear, accepted=len(rows))]
    if widen and not clear:
        best = (0, -rows[0]["surface_inside_body_m2"], multiplier)
        for wider in (m for m in CLEAR_RADIUS_MULTIPLIERS if m > attempts[0]["multiplier"]):
            atlas_stage.build(episode, device=device, radius_multipliers=(wider,))
            (rows, multiplier, clear) = ranked()
            attempts.append(dict(multiplier=wider, clear=clear, accepted=len(rows)))
            best = max(best, (clear, -rows[0]["surface_inside_body_m2"], wider))
            if clear:
                break
        if best[2] != multiplier:
            atlas_stage.build(episode, device=device, radius_multipliers=(best[2],))
            (rows, multiplier, clear) = ranked()
    ranking = dict(radius_multiplier=multiplier, radius_attempts=attempts, stances=rows)
    _write(episode / "stage3/on_demand/stance_ranking.json", ranking)
    print(
        "stances, best first: "
        + ", ".join(
            f"{r['seed_id']} {r['approach_deg']:.0f} deg"
            + ("" if r["clear"] else f" ({r['surface_inside_body_m2']:.2f} m2 inside the body)")
            for r in rows
        ),
        flush=True,
    )
    return ranking


def _write(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def search(episode_dir, *, device="cuda:0") -> dict:
    """Rank the stances of an episode and order its hands -> the hand plan."""
    from fulldexart.body_motion.solver_case import _episode_case_bundle
    from fulldexart.scene.interaction_hands import episode_hand_geometry, hand_plan

    episode = Path(episode_dir).resolve()
    rank(episode, device=device)
    scenario = json.loads((episode / "scenario.json").read_text(encoding="utf-8"))
    geometry = None
    if scenario["hand_resolution"]["hand"] == "rule":
        (_, case, _) = _episode_case_bundle(episode)
        geometry = episode_hand_geometry(episode, case, case["contact_contract"]["pivot_yup_m"])
    plan = hand_plan(scenario, geometry)
    _write(episode / "stage3/on_demand/on_demand_report.json", dict(episode=episode.name, hand=plan))
    print(f"hand: {' then '.join(plan['order'])} ({plan['reason']})", flush=True)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank the stances of an episode and order its hands.")
    parser.add_argument("episode", help="episode folder")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    np.random.seed(0)  # trimesh's inside test takes random directions for ambiguous rays
    search(args.episode, device=args.device)


if __name__ == "__main__":
    main()
