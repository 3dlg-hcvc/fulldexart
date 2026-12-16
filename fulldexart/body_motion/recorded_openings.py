"""Starts of the key body poses taken from real people opening things: recorded postures matched to the height and
distance of the grasp and placed at the stance.
"""

import numpy as np
from fulldexart.body_motion import posture_data as PD
from scipy.spatial.transform import Rotation as R
import fulldexart.body_motion.posture_mirror as SQ

NEUTRAL_PELVIS_CM = 87.58
_POSES = None


def poses():
    global _POSES
    if _POSES is None:
        z = PD.load(PD.OPENING_POSES)
        _POSES = dict(z)
    return _POSES


def subject_scale(e):
    (_, J) = e.fk([dict(e.seed, body_pose=np.asarray(e.seed["body_pose"], np.float32).reshape(63))])
    J = np.asarray(J[0], np.float64)
    return NEUTRAL_PELVIS_CM / (100.0 * (J[0, 1] - 0.5 * (J[7, 1] + J[8, 1])))


def pick_census(e, h_t, sc):
    import fulldexart.body_motion.recorded_low_reaches as PCN

    Z = PCN.poses()
    m = np.where(np.abs(Z["h"] - h_t) <= Z["bw_h"])[0]
    if not len(m):
        m = np.argsort(np.abs(Z["h"] - h_t), kind="stable")[:32]
    m = m[np.argsort(Z["knee"][m], kind="stable")]
    cw = np.cumsum(Z["v"][m]) / Z["v"][m].sum()
    out = []
    for i in [int(m[min(np.searchsorted(cw, (k + 0.5) / 6), len(m) - 1)]) for k in range(6)]:
        (go, bp) = (Z["go_z"][i].astype(np.float64), Z["body_pose"][i].astype(np.float64))
        mir = (str(Z["hand"][i]) == "R") != (e.side == "right")
        if mir:
            (go, bp) = SQ.mirror_z(go, bp)
        out.append(
            dict(
                go_z=np.asarray(go, np.float64).reshape(3),
                bp=np.asarray(bp, np.float64).reshape(21, 3),
                src=f"{Z['ds'][i]}:{Z['clip'][i]}:{int(Z['frame'][i])}{(' mirrored' if mir else '')}",
                h=float(Z["h"][i]),
                knee=float(Z["knee"][i]),
                lean=float(Z["lean"][i]),
                d=float(Z["d"][i]),
            )
        )
    return out


def pick(e, ref, target, census=0.0):
    Pz = poses()
    (_, J) = e.fk([dict(ref, body_pose=np.asarray(ref["body_pose"], np.float32).reshape(63))])
    J = np.asarray(J[0], np.float64)
    sc = subject_scale(e)
    h_t = 100.0 * (float(np.asarray(target, np.float64)[1]) - 0.5 * (J[7, 1] + J[8, 1])) * sc
    if census and h_t < census:
        return pick_census(e, h_t, sc)
    order = np.argsort(np.abs(Pz["h"] - h_t))[:6]
    out = []
    for i in order:
        (go, bp) = (Pz["go_z"][i].astype(np.float64), Pz["body_pose"][i].astype(np.float64))
        mir = (str(Pz["hand"][i]) == "R") != (e.side == "right")
        if mir:
            (go, bp) = SQ.mirror_z(go, bp)
        out.append(
            dict(
                go_z=np.asarray(go, np.float64).reshape(3),
                bp=np.asarray(bp, np.float64).reshape(21, 3),
                src=f"{Pz['seq'][i]}:{int(Pz['frame'][i])}{(' mirrored' if mir else '')}",
                h=float(Pz["h"][i]),
                knee=float(Pz["knee"][i]),
                lean=float(Pz["lean"][i]),
                d=float(Pz["d"][i]),
            )
        )
    return out


def placed(e, ref, target, rows):
    wj = 21 if e.side == "right" else 20
    (Vr, Jr) = e.fk([dict(ref, body_pose=np.asarray(ref["body_pose"], np.float32).reshape(63))])
    (_, h_ref) = e.feet_frame(dict(ref, smplx_vertices=Vr[0], smplx_joints=Jr[0]))
    tg = np.asarray(target, np.float64).reshape(3)
    out = []
    for q in rows:
        go_y = (SQ.RX.inv() * R.from_rotvec(q["go_z"])).as_rotvec()
        s = dict(
            global_orient=go_y.astype(np.float32),
            body_pose=q["bp"].reshape(63).astype(np.float32),
            transl=np.zeros(3, np.float32),
            left_hand_pose=np.asarray(ref["left_hand_pose"], np.float32),
            right_hand_pose=np.asarray(ref["right_hand_pose"], np.float32),
        )
        (V, J) = e.fk([s])
        (_, h_s) = e.feet_frame(dict(s, smplx_vertices=V[0], smplx_joints=J[0]))
        s["global_orient"] = (R.from_euler("y", h_ref - h_s) * R.from_rotvec(go_y)).as_rotvec().astype(np.float32)
        (V, J) = e.fk([s])
        dlt = np.array([tg[0] - J[0, wj, 0], float(e.floor) - float(V[0][:, 1].min()), tg[2] - J[0, wj, 2]])
        s["transl"] = (s["transl"] + dlt).astype(np.float32)
        out.append(s)
        (V, J) = e.fk([s])
    return out
