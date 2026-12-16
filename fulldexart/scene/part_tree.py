"""The part hierarchy of an object (child part -> parent part).

The articulation file's ``graphParentByPid`` is the kinematic tree. Ids are the parts' own ids (``extras.id``); only coarse parts
(the first level of nodes with an id in the segmented mesh) enter the map. The mesh file holds a tree of its own
(``extras.flattened_graph``): its parent is taken for a part whose articulation entry is missing or names no coarse part, and for a
part that touches its mesh parent but not its articulation parent (the file's ``connectivity``). The whole mesh tree is used when
there is no articulation tree or the result has a cycle.
"""

import functools
import json
import struct
from pathlib import Path

GLB_SUFFIX = ".segmented.glb"
ARTICULATION_SUFFIXES = (".verified.articulations.json", ".corrected.articulations.json", ".articulations.json")


def glb_json(path):
    """The JSON chunk of a binary glTF (no geometry is read)."""
    with open(path, "rb") as f:
        (magic, _, _) = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"{path} is not a binary glTF")
        (length, kind) = struct.unpack("<I4s", f.read(8))
        if kind != b"JSON":
            raise ValueError(f"{path}: first chunk is not JSON")
        return json.loads(f.read(length))


def glb_tree(seg_glb):
    """(child -> parent from ``extras.flattened_graph``, the ids of the coarse parts) of a segmented mesh."""
    try:
        j = glb_json(seg_glb)
    except Exception:
        return ({}, set())
    flat = (j.get("extras") or {}).get("flattened_graph") or {}
    parents = {}
    for sid, node in flat.items():
        try:
            (cid, parent) = (int(sid), int((node or {}).get("parent", -1)))
        except (TypeError, ValueError):
            continue
        if parent != -1:
            parents[cid] = parent
    coarse = {int(k) for k in flat if str(k).lstrip("-").isdigit()}
    if not coarse:
        nodes = j.get("nodes") or []
        scenes = j.get("scenes") or []
        level = list((scenes[j.get("scene", 0)] if scenes else {}).get("nodes") or [])
        seen = set()
        while level and (not coarse):
            ids = [(nodes[i].get("extras") or {}).get("id") for i in level]
            coarse = {int(x) for x in ids if isinstance(x, (int, float)) or (isinstance(x, str) and x.lstrip("-").isdigit())}
            seen.update(level)
            level = [c for i in level for c in nodes[i].get("children") or [] if c not in seen]
    return (parents, coarse)


def articulation_tree(model_dir, model_id, suffixes=ARTICULATION_SUFFIXES, with_contacts=False):
    """``graphParentByPid`` of the first articulation file that has one (in the order of ``suffixes``), or None. ``with_contacts`` also
    returns that file's ``connectivity`` as {part: the parts it touches}.
    """
    for s in suffixes:
        p = Path(model_dir) / f"{model_id}{s}"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        g = data.get("graphParentByPid")
        if isinstance(g, dict):
            if not with_contacts:
                return g
            c = data.get("connectivity")
            items = enumerate(c) if isinstance(c, list) else c.items() if isinstance(c, dict) else ()
            touch = {}
            for k, v in items:
                try:
                    touch[int(k)] = {int(x) for x in v or []}
                except (TypeError, ValueError):
                    pass
            return (g, touch)
    return (None, {}) if with_contacts else None


def _has_cycle(parents):
    for start in parents:
        (seen, cur) = (set(), start)
        while cur in parents:
            if cur in seen:
                return True
            seen.add(cur)
            cur = parents[cur]
    return False


def _stamp(path):
    try:
        st = Path(path).stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


@functools.lru_cache(maxsize=4096)
def _parent_map(seg_glb, suffixes, stamps):
    seg_glb = Path(seg_glb)
    model_id = seg_glb.name[: -len(GLB_SUFFIX)] if seg_glb.name.endswith(GLB_SUFFIX) else seg_glb.stem
    (glb_parents, coarse) = glb_tree(seg_glb)
    (tree, touch) = articulation_tree(seg_glb.parent, model_id, suffixes, with_contacts=True)
    if tree is None:
        return dict(glb_parents)
    out = {}
    for sid, parent in tree.items():
        try:
            cid = int(sid)
        except (TypeError, ValueError):
            continue
        if coarse and cid not in coarse:
            continue
        if parent is None:
            continue
        try:
            parent = int(parent)
        except (TypeError, ValueError):
            continue
        if parent == cid or (coarse and parent not in coarse):
            if cid in glb_parents:
                out[cid] = glb_parents[cid]
            continue
        g = glb_parents.get(cid)
        if g is not None and g != parent and touch.get(cid) and (parent not in touch[cid]) and (g in touch[cid]):
            out[cid] = g
            continue
        out[cid] = parent
    for cid, parent in glb_parents.items():
        if str(cid) not in tree and cid not in tree:
            out[cid] = parent
    return dict(glb_parents) if _has_cycle(out) else out


def parent_map(seg_glb, suffixes=ARTICULATION_SUFFIXES):
    """Child part -> parent part (roots left out) of the object with the segmented mesh ``seg_glb``; its articulation files lie in the same
    folder. Cached per state of the files.
    """
    seg_glb = Path(seg_glb)
    model_id = seg_glb.name[: -len(GLB_SUFFIX)] if seg_glb.name.endswith(GLB_SUFFIX) else seg_glb.stem
    stamps = (_stamp(seg_glb),) + tuple((_stamp(seg_glb.parent / f"{model_id}{s}") for s in suffixes))
    return dict(_parent_map(str(seg_glb), tuple(suffixes), stamps))


def descendants(parents, root):
    """The part `root` and every part below it in {child: parent}, sorted."""
    (below, todo) = (set(), [int(root)])
    while todo:
        pid = todo.pop()
        if pid not in below:
            below.add(pid)
            todo += [int(c) for (c, p) in parents.items() if int(p) == pid]
    return sorted(below)
