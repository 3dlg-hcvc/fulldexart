"""A held object brought to a use pose: any object lifted off its support and used in the hands (a bottle opened in front of the chest, a
spray aimed at something).

While a reach needs it the body leans to the object; once the object has left its support nothing holds the body there, so the object
comes to the person and the person stands as people stand:
  standing_trunk   the key body poses of the use phase stand on the trunk of people holding things (GRAB, 10 subjects, 56k frames: pelvis
                   -2.1 deg, total spine flexion 8 deg), not on the pick-up's lean or the standing seed's stoop
  work_height      the object's work point sits at 0.745 of stature (GRAB waterbottle_open: the bottle's top at 0.71-0.81, median 0.745)
Only the pelvis's tilt, the three spine joints and, to keep the thighs where they are, the hips change; feet and heading stay.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

# the trunk of people holding things (GRAB, median pose, rotation vectors): pelvis tilt and the three spine joints
TRUNK = dict(pelvis_rotvec=[-0.03609783098309864, -0.0001893912980090963, -0.0066936946726614596],
             spine1=[0.007443839916959405, 0.05101780779659748, -0.005511333234608173],
             spine2=[0.10951043292880058, -0.051308637484908104, 0.024224228225648403],
             spine3=[0.020582824014127254, 0.04028012603521347, -0.009233706165105104])
WORK_HEIGHT_FRAC = 0.745             # GRAB waterbottle_open: top of the bottle / stature 0.747, 0.745, 0.713, 0.809, 0.710
SPINE = {2: 'spine1', 5: 'spine2', 8: 'spine3'}   # body_pose slots of SMPL-X joints 3, 6, 9


def _toward(rv0, rv1, a):
    """rotvec a of the way from rv0 to rv1 (slerp)."""
    R0, R1 = R.from_rotvec(np.asarray(rv0, np.float64)), R.from_rotvec(np.asarray(rv1, np.float64))
    return (R0 * R.from_rotvec(float(a) * (R0.inv() * R1).as_rotvec())).as_rotvec()


def standing_trunk(e, base, a=1.):
    """The state base (solver frame, y up) with the use-pose trunk (a < 1: that share of the way to it). -> (state with fresh smplx_vertices /
    smplx_joints, info)."""
    out = {k: np.array(v, copy=True) for k, v in base.items()}
    bp = np.asarray(base['body_pose'], np.float64).reshape(21, 3).copy()
    Rg = R.from_rotvec(np.asarray(base['global_orient'], np.float64).reshape(3))
    fz = Rg.apply([0., 0., 1.]); yaw = float(np.arctan2(fz[0], fz[2]))
    Ry = R.from_euler('y', yaw)
    Rn = Ry * R.from_rotvec(_toward((Ry.inv() * Rg).as_rotvec(), TRUNK['pelvis_rotvec'], a))
    for j in (0, 1):                                                  # the hips: the thighs keep their world orientation
        bp[j] = (Rn.inv() * Rg * R.from_rotvec(bp[j])).as_rotvec()
    before = {SPINE[s]: np.round(np.degrees(bp[s]), 1).tolist() for s in SPINE}
    for s, n in SPINE.items():
        bp[s] = _toward(bp[s], TRUNK[n], a)
    out['global_orient'] = Rn.as_rotvec().astype(np.float32).reshape(np.shape(base['global_orient']))
    out['body_pose'] = bp.reshape(np.shape(base['body_pose'])).astype(np.float32)
    V, J = e.fk([dict(out, body_pose=bp.reshape(63).astype(np.float32))])
    moved = np.asarray(base['smplx_joints'], np.float64)[[7, 8, 10, 11]] - np.asarray(J[0], np.float64)[[7, 8, 10, 11]]
    out['smplx_vertices'], out['smplx_joints'] = V[0], J[0]
    pt = (R.from_euler('y', -yaw) * Rg).as_rotvec()
    return out, dict(rule='use pose trunk (GRAB)', pelvis_rotvec_before_deg=np.round(np.degrees(pt), 1).tolist(), spine_before_deg=before,
                     foot_shift_mm=round(float(np.linalg.norm(moved, axis=1).max()) * 1000., 1))


def least_lean(e, state, solve, tol_mm=26., shares=(1., .75, .5, .25)):
    """The reach gets the least lean that still reaches. state: a pose whose hand is on the object; solve(trunk state) -> (arm-solved state,
    {side: palm error mm, ...}). The standing trunk first, then shares of the way to it, until the palm reaches within the tolerance (at
    least 2 mm above what the solver reaches on the pose as it stands); none reaches: the state as it was. -> (state, info)."""
    rows = []
    worst = lambda err: max(float(v) for k, v in err.items() if k in ('left', 'right'))  # noqa: E731
    floor = worst(solve(state)[1])
    tol = max(float(tol_mm), floor + 2.)
    for a in shares:
        st, _ = standing_trunk(e, state, a)
        out, err = solve(st)
        mm = worst(err)
        rows.append(dict(share=a, palm_mm=round(mm, 1)))
        if mm <= tol:
            return out, dict(rule='least lean that reaches', share=a, floor_mm=round(floor, 1), tries=rows)
    return state, dict(rule='least lean that reaches', share=0., floor_mm=round(floor, 1), tries=rows)


def stature_z(e, state, Wi):
    """(floor z, top z) of the standing body in the world (Z up), from a state's vertices; Wi: solver -> world."""
    z = np.asarray(state['smplx_vertices'], np.float64) @ Wi[:3, :3].T[:, 2] + Wi[2, 3]
    return float(z.min()), float(z.max())
