"""Wrist force feed-forward: the force and torque the simulated hand applied on the part, at the wrist.

The prediction's hand pose is the pose the deformable hand simulation realised under load; the evaluation tracks it with wrist
springs that carry no load at their target. The prediction therefore also gives the load the arm carried, per simulated frame of the
active hand (from the simulation's records, nothing simulated again):
  tau_need   the joint force the part needed (friction, damping, inertia and static load along the joint; report.json rows),
             about the evaluated joint axis with the sign of the predicted part motion;
  contact    the simulated pressure field (mano_pressure_kpa on mano_vertices_deformed), weights w_v = p_v / sum p;
  forces     the least-norm contact forces that give that joint force: f_v = tau w_v t_v / sum_v w_v |t_v|^2, t_v = the contact
             point's motion per unit joint motion (axis x (p_v - pivot) for a revolute joint, the axis for a prismatic one);
  wrench     F = sum f_v and T = sum (p_v - wrist) x f_v about the simulated wrist point, world frame, capped at FORCE_CAP_N and
             TORQUE_CAP_NM.
"""
import numpy as np

FORCE_CAP_N = 25.0
TORQUE_CAP_NM = 2.0


def wrist_feed_forward(part_state, joint, follow, report):
    """{side: (force (T, 3) N, torque (T, 3) N m)} float32, world frame; zero for the hand that was not simulated and on frames
    without a simulated load. part_state: the prediction's part_state (T,); joint: the evaluated joint {"type", "axis", "pivot"};
    follow / report: the deformable hand simulation's records of the active hand."""
    pq = np.asarray(part_state, float)
    T = len(pq)
    force = {s: np.zeros((T, 3)) for s in ("left", "right")}
    torque = {s: np.zeros((T, 3)) for s in ("left", "right")}
    side = "right" if bool(np.asarray(follow["is_rhand"]).ravel()[0]) else "left"
    rows = {int(x["frame"]): x for x in report["frames"]}
    fr = np.asarray(follow["frames"]).astype(int)
    ok = fr < T
    ax, pv = np.asarray(joint["axis"], float), np.asarray(joint["pivot"], float)
    P = np.asarray(follow["mano_pressure_kpa"], float)
    VD = np.asarray(follow["mano_vertices_deformed"], float)
    WP = np.asarray(follow["wrist_point"], float)
    th = np.asarray(follow["theta_deg"], float)
    # the sign that turns the simulation's joint direction into the evaluated axis's (+1 when either does not move)
    s_ax = (np.sign(pq[fr[ok][-1]] - pq[fr[ok][0]]) * np.sign(th[ok][-1] - th[ok][0])) or 1.0
    for k in np.where(ok)[0]:
        x = rows.get(int(fr[k]))
        if x is None or not x.get("tau_need") or P[k].sum() <= 0:
            continue
        w = P[k] / P[k].sum()
        t = np.cross(ax, VD[k] - pv) if joint["type"] == "revolute" else np.repeat(ax[None], len(w), 0)
        fv = (s_ax * float(x["tau_need"])) * w[:, None] * t / max(float((w * (t * t).sum(1)).sum()), 1e-12)
        Fh = fv.sum(0)
        Tq = np.cross(VD[k] - WP[k], fv).sum(0)
        force[side][fr[k]] = Fh * min(1, FORCE_CAP_N / max(np.linalg.norm(Fh), 1e-9))
        torque[side][fr[k]] = Tq * min(1, TORQUE_CAP_NM / max(np.linalg.norm(Tq), 1e-9))
    return {s: (force[s].astype(np.float32), torque[s].astype(np.float32)) for s in force}
