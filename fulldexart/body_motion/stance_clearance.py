"""Stance check against real surfaces: a stance is rejected when the head or the trunk crosses a surface of the room or
of the object's fixed parts.
"""

import numpy as np
from scipy.spatial import cKDTree

GATE_MM = 20.0
TRUNK = ((0, 3, "pelvis"), (3, 6, "spine"), (6, 9, "chest"), (9, 12, "upper chest"), (12, 15, "neck"))


def _seg(P, a, b):
    ab = b - a
    L2 = max(float(ab @ ab), 1e-12)
    u = np.clip((P - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(P - (a + u[:, None] * ab), axis=1)


def make_gate(e):
    from fulldexart.scene.object_collision import _triangle_surface_samples
    import fulldexart.body_motion.approach_plan as APL_
    import fulldexart.scene.scene_environment_collision as SEC

    V = np.asarray(e.seed["smplx_vertices"], np.float64)
    J = np.asarray(e.seed["smplx_joints"], np.float64)
    dom = e.model.lbs_weights.detach().cpu().numpy().argmax(1)
    rad = {}
    for j0, j1, nm in TRUNK:
        vs = V[dom == j0]
        rad[nm] = float(np.percentile(_seg(vs, J[j0], J[j1]), 40)) if len(vs) else 0.0
    vh = V[dom == 15]
    r_head = float(np.percentile(np.linalg.norm(vh - vh.mean(0), axis=1), 40))
    h_len = float(np.linalg.norm(vh.mean(0) - J[15]))
    st = {}

    def points(Jg):
        if "P" not in st:
            (lo, hi) = (Jg.reshape(-1, 3).min(0) - 0.8, Jg.reshape(-1, 3).max(0) + 0.8)
            P = []
            try:
                g = SEC.load_environment_geometry(e.E, (lo, hi))
                (v, f) = (np.asarray(g[0], np.float64), np.asarray(g[1], np.int64))
                if len(f):
                    P.append(_triangle_surface_samples(v[f], 0.02))
            except Exception as ex:
                print(f"[gate] room geometry unavailable: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            try:
                for v, f in APL_._object_meshes(e.E)[1]:
                    P.append(_triangle_surface_samples(np.asarray(v, np.float64)[np.asarray(f, np.int64)], 0.02))
            except Exception as ex:
                print(f"[gate] object geometry unavailable: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            samples = np.concatenate(P) if P else np.zeros((0, 3))
            st["P"] = cKDTree(samples[np.isfinite(samples).all(axis=1)])
        return st["P"]

    def gate(Jg):
        Jg = np.asarray(Jg, np.float64)
        tree = points(Jg)
        worst = 0.0
        if not tree.n:
            return 0.0
        for Jp in Jg:
            nk = Jp[15] - Jp[12]
            hc = Jp[15] + nk / max(float(np.linalg.norm(nk)), 1e-09) * h_len
            (lo, hi) = (np.minimum(Jp.min(0), hc) - 0.25, np.maximum(Jp.max(0), hc) + 0.25)
            # Only positive penetrations can change worst. A ball about each
            # segment midpoint with radius half its length plus its thickness
            # contains the entire capsule. Keep the original strict box test.
            def nearby(center, radius):
                ids = tree.query_ball_point(center, radius + 1e-9)
                Q = tree.data[ids]
                return Q[np.all((Q > lo) & (Q < hi), axis=1)]

            Q = nearby(hc, r_head)
            if len(Q):
                worst = max(worst, r_head - float(np.linalg.norm(Q - hc, axis=1).min()))
            for j0, j1, nm in TRUNK:
                a, b = Jp[j0], Jp[j1]
                Q = nearby((a + b) * 0.5, rad[nm] + 0.5 * np.linalg.norm(b - a))
                if len(Q):
                    worst = max(worst, rad[nm] - float(_seg(Q, a, b).min()))
        return max(worst, 0.0) * 1000

    return gate
