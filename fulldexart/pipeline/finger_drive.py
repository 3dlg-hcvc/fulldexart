"""Grip drive: how a seated hand's contacts push the moving part along its motion.

A finger pushes along the inward surface normal, so a contact drives the part when its push has a positive component along the
part's velocity there (a finger behind a handle, a thumb on the far side of a door edge); contacts whose pushes are perpendicular
to or against the motion can only drag the part by friction. Used by the grasp optimization's contact-patch term and by the
selection's contact checks. The opposing groups of a grasp are fulldexart.hand_simulation.opposition's.
"""
import json

import numpy as np

NAMES = ['thumb', 'index', 'middle', 'ring', 'little', 'palm']
_EP = {}


def finger_of_vertex():
    """(778,) finger index of each MANO vertex: 0 thumb, 1 index, 2 middle, 3 ring, 4 little, 5 palm (hand anchor regions)."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import hand_regions as HR
    region = np.asarray(HR.region_of_vertex(), int)
    return np.where(region <= 2, 0, np.where(region <= 14, 1 + (region - 3) // 3, 5))


def episode_part(E):
    """The moving parts' mesh (world z-up, start state) and the part's motion (T, 4, 4), cached per episode."""
    if E not in _EP:
        import trimesh
        from fulldexart.body_motion import hand_path as CGP
        from fulldexart.scene import episode_object as EO
        art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
        aff = set(int(p) for p in (art.get('affected_pids') or [art.get('actuated_pid')]))
        pw = EO.load_object(E / 'stage3')['part_world']
        meshes = [(np.asarray(v, float), np.asarray(f)) for pid, (v, f) in pw.items() if int(pid) in aff]
        V = np.concatenate([v for v, f in meshes])
        off = np.cumsum([0] + [len(v) for v, f in meshes])
        F = np.concatenate([f + o for (v, f), o in zip(meshes, off)])
        M, _ = CGP.part_motion(E, 1)
        _EP[E] = (trimesh.Trimesh(V, F, process=False), np.asarray(M, float))
    return _EP[E]


def velocity(M, P, min_m=0.001):
    """Unit start velocity of the part at points P: the first frame of the motion M that moves each point >= min_m; and which
    points move at all."""
    out = np.zeros_like(P)
    left = np.ones(len(P), bool)
    for k in range(1, len(M)):
        d = P @ M[k][:3, :3].T + M[k][:3, 3] - P
        nd = np.linalg.norm(d, axis=1)
        take = left & (nd >= min_m)
        out[take] = d[take] / nd[take, None]
        left &= ~take
        if not left.any():
            break
    return out, ~left
