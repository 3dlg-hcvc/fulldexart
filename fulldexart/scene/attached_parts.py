"""Parts that move with the actuated part although the object's part hierarchy does not say so.

The moving set of an episode is the actuated part and the parts that hang on it. In some objects every part hangs on the base, so
that handles and door shelves would stay behind. The geometry decides: a part joins the moving set when its surface lies within
6 mm of it, it is not a root, and either it has no joint and nothing fixed within 6 mm (it would float), or it has a joint but is
smaller than 15 cm with nothing fixed within 2 cm (a swing handle, a knob). Racks, bins and turntables keep their own joints. The
step repeats until nothing joins, and writes the parts to `affected_pids` of stage3/articulation_state.json, which every later
stage reads (the file before the step is kept beside it).
"""

import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from fulldexart.scene import config

SITS = 0.006  # a part this close to the moving set sits on it (m)
CLEAR = 0.006  # distance to fixed parts beyond which a part without a joint would float
CLEAR_JOINT = 0.02  # the same for a small part with a joint
SMALL = 0.15  # size of a small part
H = 0.006  # spacing of the surface samples
SUFFIXES = (".verified.articulations.json", ".corrected.articulations.json", ".articulations.json")


def samples(v, f, h=H, cap=120000):
    """The vertices and area-uniform samples of a surface, about one per h x h."""
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64).reshape(-1, 3)
    if not len(f):
        return v
    (a, b, c) = (v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
    ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = ar.sum()
    n = int(min(cap, max(2000, tot / (h * h))))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(f), n, p=ar / max(tot, 1e-12))
    u = rng.random((n, 2))
    m = u.sum(1) > 1
    u[m] = 1 - u[m]
    return np.concatenate([a[idx] + u[:, :1] * (b[idx] - a[idx]) + u[:, 1:] * (c[idx] - a[idx]), v])


def joints(ep):
    """{part: joint} of the episode's object, or None without an articulation file."""
    i = json.loads((ep / "episode_identity.json").read_text(encoding="utf-8"))
    src = i.get("asset_source") or str(i.get("asset_id", "")).split("-")[0]
    d = config.asset_dir(config.asset_collection(ep), i["category"], str(src), i["model_id"])
    for s in SUFFIXES:
        p = d / f"{i['model_id']}{s}"
        if p.exists():
            return {int(a["pid"]): a for a in json.loads(p.read_text(encoding="utf-8")).get("articulations", [])}
    return None


def closure(ep):
    """(the articulation state, the moving parts before, the parts that join: [(part, distance mm, clearance mm, size m, joint type)])."""
    E = ep / "stage3"
    art = json.loads((E / "articulation_state.json").read_text(encoding="utf-8"))
    z = np.load(E / "articulated_object_parts.npz", allow_pickle=True)
    P = {
        int(p): (np.asarray(v, float), np.asarray(f)) for (p, v, f) in zip(z["pids"], z["vertices"], z["faces"]) if int(p) < 10000
    }
    aff0 = sorted((int(p) for p in art.get("affected_pids") or [art.get("actuated_pid")] if p is not None))
    J = joints(ep)
    if J is None or not set(aff0) & set(P):
        return (art, aff0, [])
    parents = {int(k): v for (k, v) in (art.get("parent_by_pid") or {}).items()}
    roots = {p for p in P if parents.get(p) is None}
    S = {p: samples(*P[p]) for p in P}
    aff = set(aff0) & set(P)
    added = []
    while True:
        tm = cKDTree(np.concatenate([S[p] for p in aff]))
        big = float(np.linalg.norm(np.ptp(np.concatenate([P[p][0] for p in aff]), axis=0)))
        near = []
        for p in P:
            if p in aff or p in roots:
                continue
            ext = float(np.linalg.norm(np.ptp(P[p][0], axis=0)))
            d = float(tm.query(S[p])[0].min())
            if ext <= 0.9 * big and d <= SITS:
                near.append((p, d, ext))
        ids = {p for (p, _, _) in near}
        rest = [S[p] for p in P if p not in aff and p not in ids]
        tf = cKDTree(np.concatenate(rest)) if rest else None
        new = []
        for p, d, ext in near:
            c = float(tf.query(S[p])[0].min()) if tf is not None else 9.0
            j = (J.get(p) or {}).get("type")
            if j is None and c >= CLEAR or (j is not None and ext <= SMALL and (c >= CLEAR_JOINT)):
                new.append((p, round(d * 1000, 1), round(c * 1000, 1), round(ext, 3), j))
        if not new:
            return (art, aff0, added)
        added += new
        aff |= {x[0] for x in new}


def run(episode_dir) -> dict:
    """Add the parts that join to the episode's articulation state -> {'status': added | unchanged, 'added': their ids}."""
    ep = Path(episode_dir)
    (art, moving, added) = closure(ep)
    if not added:
        return dict(status="unchanged", added=[])
    f = ep / "stage3" / "articulation_state.json"
    before = f.with_name("articulation_state.pre_attach.json")
    if not before.exists():
        before.write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    art["affected_pids"] = sorted(set(moving) | {x[0] for x in added})
    art["attached_pids"] = [x[0] for x in added]
    tmp = f.with_name(f".articulation_state.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(art), encoding="utf-8")
    os.replace(tmp, f)
    return dict(status="added", added=art["attached_pids"])


def main():
    parser = argparse.ArgumentParser(description="Add the parts that move with the actuated part to an episode.")
    parser.add_argument("episode", help="episode folder")
    args = parser.parse_args()
    print(f"{Path(args.episode).name}: parts that move along: {run(args.episode)['added'] or 'none'}")


if __name__ == "__main__":
    main()
