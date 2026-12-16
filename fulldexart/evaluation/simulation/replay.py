"""Simulation-based evaluation: replay a motion's hands against the articulated part in SuperDex and record the part's motion.

Scene: the object's base (static) and its part on a revolute / prismatic joint (the fitted axis and pivot), both colliding through
signed-distance grids of the digital twins, and one articulated skin hand per side (hand_rig.HandRig). The hands are driven, not
prescribed: the wrist tracks its per-frame target through a capped PD spring, each finger joint through a capped PD torque
(the cap of a finger joint = its digit's force limit x the joint's lever arm to the fingertip); gravity on the hand is fed
forward. Targets are interpolated between frames (lerp / slerp) at every substep. The part receives no control: gravity's pull
about its joint is cancelled, and the joint resists with Coulomb friction (a share of the part's weight, with a floor) and
viscous damping. The three finger-force cases:
  no_pressing   the fingers track the motion's poses;
  pressing      a finger within the pressing distance of the part closes onto it with a fraction of its digit's force limit;
  own_forces    each digit presses with the method's own force, and the wrist target leads by the method's own wrench
                (the wrist force feed-forward), so the wrist spring carries that load.
Runs inside the SuperDex environment (numpy, scipy, superdex), as a file:

    python fulldexart/evaluation/simulation/replay.py --input <replay input .npz> --settings <settings .json> --out <result .json>
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

try:
    from .hand_rig import HandRig
    from .scoring import end_state_metrics
except ImportError:                                   # run as a file
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hand_rig import HandRig
    from scoring import end_state_metrics

TIP = {"index": 320, "middle": 443, "little": 671, "ring": 554, "thumb": 744}                 # MANO fingertip vertices
FINGER_OF_JOINT = ["index"] * 3 + ["middle"] * 3 + ["little"] * 3 + ["ring"] * 3 + ["thumb"] * 3   # rig joints 1..15
FORCE_ORDER = ["thumb", "index", "middle", "ring", "little"]                                 # finger_force_<side> columns
FORCE_COLUMN = [FORCE_ORDER.index(f) for f in FINGER_OF_JOINT]
GATE_COLUMN = np.arange(15) // 3                      # pressing_gate_<side> columns: index, middle, little, ring, thumb
GRAVITY = [0, 0, -9.81]


def finger_drives(geo, stiffness, limits):
    """per finger joint (stiffness, damping, saturation): the torque cap stiffness x saturation = the digit's force limit x the
    joint's lever arm to its fingertip in the bind hand."""
    rest = np.asarray(geo["hand_vertices"], float) - np.asarray(geo["hand_wrist"], float)
    joints = np.asarray(geo["bind_transforms"], float)[1:, :3, 3]
    out = []
    for j, f in enumerate(FINGER_OF_JOINT):
        cap = limits[f] * float(np.linalg.norm(rest[TIP[f]] - joints[j]))
        out.append((stiffness, 0.01 * stiffness, cap / stiffness))
    return out


def volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)


def box_inertia(v, mass):
    e = np.maximum(np.ptp(v, axis=0), .001)
    i = mass / 12 * np.array([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2])
    return dict(mass=float(mass), center_of_mass=np.mean(v, axis=0).tolist(), moment_of_inertia=[float(i[0]), 0., 0., float(i[1]), 0., float(i[2])])


def axis_inertia(v, mass, axis):
    """the part's moment of inertia about its joint axis through the pivot (box_inertia's, moved to the axis)."""
    e = np.maximum(np.ptp(v, axis=0), .001)
    icom = mass / 12 * np.diag([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2])
    c = np.mean(v, axis=0)
    r = c - np.dot(c, axis) * axis
    return float(axis @ icom @ axis + mass * r @ r)


def sdf_shape(p, path, T, origin=np.zeros(3)):
    """collider of a baked grid (metrics.sdf.bake), placed by T (world from scan frame) minus origin."""
    z = np.load(path)
    R, t = T[:3, :3], T[:3, 3] - origin
    v = z["mesh_v"] @ R.T + t
    grid = p.GridSdfData(dims=list(z["values"].shape), values=z["values"].ravel().astype("f"), bounds=p.Aabb(z["lo"].tolist(), z["hi"].tolist()),
                         negative_value_bounds=p.Aabb(z["neg_lo"].tolist(), z["neg_hi"].tolist()),
                         rotation=p.Quaternion(Rotation.from_matrix(R).as_quat().tolist()), translation=t.tolist())
    mesh = p.MeshData(nodes_per_element=3, coordinates=v.astype("f").ravel(), connectivity=z["mesh_f"].astype("i").ravel())
    return p.create_model_shape(mesh=mesh, sdf=grid), v, z["mesh_f"]


def interp_targets(q, f, a):
    """the target between frames f and f + 1 at fraction a: lerp offsets and fingers, slerp the wrist."""
    out = (1 - a) * q[f] + a * q[f + 1]
    out[3:6] = Slerp([0, 1], Rotation.from_rotvec(q[f:f + 2, 3:6]))(a).as_rotvec()
    return out


def hand_targets(z, side, s, finger, case):
    """the side's targets (T, 51) with the case's finger pressing and wrist force feed-forward applied."""
    q = np.asarray(z[f"hand_{side}_targets"], float).copy()
    k = s["finger"]["stiffness"]
    cap = np.array([f[0] * f[2] for f in finger])                                          # (15,) N m
    if case.get("pressing") or case.get("own_forces"):
        limits = s["finger"]["force_limits_n"]
        bound = np.array([limits[f] for f in FINGER_OF_JOINT])                              # (15,) N
        if case.get("own_forces"):          # the method's force per digit, as a fraction of the digit's limit
            frac = np.clip(np.asarray(z[f"finger_force_{side}"], float)[:, FORCE_COLUMN] / bound, 0, 1)
        else:
            frac = s["pressing"]["fraction"] * np.asarray(z[f"pressing_gate_{side}"], float)[:, GATE_COLUMN]
        axes = np.asarray(z[f"flexion_axes_{side}"], float)                                 # (15, 3)
        q[:, 6:] += ((frac * cap / k)[:, :, None] * axes[None]).reshape(len(q), -1)
    lead = None
    if case.get("wrist_feed_forward") and f"wrist_force_{side}" in z.files:
        lf, lt = np.asarray(z[f"wrist_force_{side}"], float), np.asarray(z[f"wrist_torque_{side}"], float)
        on = np.flatnonzero((np.abs(lf).sum(1) + np.abs(lt).sum(1)) > 0)
        q[on, :3] += lf[on] / s["wrist"]["position"][0]
        if len(on):
            q[on, 3:6] = (Rotation.from_rotvec(lt[on] / s["wrist"]["rotation"][0]) * Rotation.from_rotvec(q[on, 3:6])).as_rotvec()
        lead = int(len(on))
    return q, lead


def replay(z, s, case_name):
    """simulate one replay input (z: the loaded npz) under settings s (evaluation.yaml's simulation block, with the part's
    mass_kg); returns the result dict (q_sim, q_gt, hand_q_sim, contacts, ... and the end-state metrics)."""
    import superdex.physics as p
    case = s["cases"][case_name]
    meta = json.loads(str(z["meta"]))
    sides = [str(x) for x in z["sides"]]
    real = np.float64 if p.uses_double_precision() else np.float32
    p.initialize(num_worker_threads=0)
    started = time.perf_counter()
    res = dict(clip=meta["clip"], part=meta["part"], kind=meta["kind"], case=case_name, sides=sides)
    try:
        scene = p.create_scene("replay")
        scene.set_gravity(GRAVITY)
        sp = scene.get_solver_params()
        sp.non_linear_solver.max_iter = s["solver_iterations"]
        scene.set_solver_params(sp)
        c = s["contact"]
        cp = p.ContactParams(coulomb_friction_coefficient=c["friction"], penalty_coefficient=c["penalty"], normal_viscous_damping_coefficient=c["normal_damping"],
                             penalty_smoothing_half_distance=c["smoothing_m"], penalty_threshold_default=c["threshold_m"],
                             friction_falloff_vel=c["friction_falloff_m_s"])
        revolute = meta["kind"] == "revolute"
        axis, pivot = np.asarray(z["axis"], float), np.asarray(z["pivot"], float)
        # the part's link frame is world-aligned at the pivot
        part_shape, pv, pf = sdf_shape(p, str(z["part_sdf"]), np.asarray(z["part_T0"]), pivot)
        base_shape, _, _ = sdf_shape(p, str(z["base_sdf"]), np.asarray(z["base_T"]))
        mass = float(s["mass_kg"])
        # joint limits: the part's range; on the closed side the recording's own closed pose (never tighter than the clip's motion)
        lo, hi = np.asarray(meta["range"]) - meta["q0"]
        qr, qc = np.asarray(z["q_rel"], float), meta["closed_limit"]["q"] - meta["q0"]
        if meta["closed_limit"]["side"] == "lo":
            lo = max(lo, min(qc, qr.min()))
        else:
            hi = min(hi, max(qc, qr.max()))
        # joint friction: Coulomb max(min force, weight fraction x m g), at the radius of gyration for hinges; viscous = Coulomb / speed
        j = s["joint"]
        if revolute:
            r_g = float(np.sqrt(axis_inertia(pv, mass, axis) / mass))
            coulomb = max(j["min_force_n"] * r_g, j["weight_fraction"] * mass * 9.81 * r_g)
            damping = coulomb / j["viscous_speed"]["revolute"]
        else:
            coulomb = max(j["min_force_n"], j["weight_fraction"] * mass * 9.81)
            damping = coulomb / j["viscous_speed"]["prismatic"]
        com0 = np.mean(pv, axis=0)

        def gravity_load(q, g):
            """gravity g's torque (revolute) or force (prismatic) on the part about / along its joint at joint value q."""
            f = mass * np.asarray(g, float)
            return np.dot(axis, np.cross(Rotation.from_rotvec(axis * q).apply(com0), f)) if revolute else np.dot(axis, f)
        joint = p.ArticulatedJointParams(name="part_joint", type=p.ArticulatedJointType.REVOLUTE if revolute else p.ArticulatedJointType.PRISMATIC,
                                         axis=axis.tolist(), friction=p.ArticulatedJointFrictionParams(viscous=damping, coulomb=coulomb))
        joint.min_limit, joint.max_limit = (axis * lo).tolist(), (axis * hi).tolist()
        kind = "revolute" if revolute else "prismatic"
        joint.limit_stiffness, joint.limit_damping = j["limit_stiffness"][kind], j["limit_damping"][kind]
        obj = scene.create_articulated_actor(p.ArticulatedActorParams(name="object", world_from_root=p.TransformRT(translation=pivot.tolist()), joints=[joint],
                                                                      links=[p.ArticulatedLinkParams(name="part", parent_link=-1, shape=part_shape, collider_type=p.ColliderType.SDF,
                                                                                                     layer="object", contact=cp, **box_inertia(pv, mass))]))
        scene.create_rigid_actor(name="base", layer="fixed", is_static=True, shape=base_shape, collider_type=p.ColliderType.SDF, contact=cp)
        jq = np.zeros(obj.get_num_dofs(), dtype=real)

        def balance(g):
            """cancel gravity g on the part's joint at its current joint value."""
            obj.get_articulated_pose(out_pose=jq)
            obj.set_external_forces_on_dofs(np.zeros(1, dtype="i"), np.array([-gravity_load(jq[0], g)], dtype=real))
        scene.enable_layer_contact_symmetric("object", "fixed", enable=False)
        hands, rigs, targets, links = [], [], [], []
        w = s["wrist"]
        for side in sides:
            geo = {k[len(f"hand_{side}_"):]: z[k] for k in z.files if k.startswith(f"hand_{side}_") and not k.endswith("_targets")}
            rig = HandRig(geo)
            finger = finger_drives(geo, s["finger"]["stiffness"], s["finger"]["force_limits_n"])
            hand = rig.create(scene, p, cp, name=f"hand_{side}", wrist=w["position"], wrist_rot=w["rotation"], finger=finger)
            q, lead = hand_targets(z, side, s, finger, case)
            if lead is not None:
                res.setdefault("wrist_feed_forward_frames", {})[side] = lead
            if meta.get("own_timing"):                     # held at the last targets before scoring
                q = np.concatenate([q, np.repeat(q[-1:], s["hold_frames"], 0)])
            hand.set_articulated_pose_from_joints(q[0].astype(real).tolist())
            hand.set_articulated_target_pose(q[0].astype(real))
            hands.append(hand), rigs.append(rig), targets.append(q), links.append([scene.get_actor(x) for x in hand.get_nested_link_actors()])
        for layer in ("object", "fixed"):
            scene.enable_layer_contact_symmetric("hand_bones", layer, enable=False)
        for hand in hands:
            hand.register_query(p.QueryType.CONTACT_POINTS)
        n = len(targets[0])
        dt = 1 / s["fps"] / s["substeps"]
        oq = np.zeros(obj.get_num_dofs(), dtype=real)
        q_sim, contacts, wrist_err = [0.0], [], []
        zero = np.zeros(obj.get_num_dofs(), dtype=real)

        def drive(g, f=None, a=None):
            for hand, rig, q, lk in zip(hands, rigs, targets, links):
                support = np.zeros(rig.ndofs)                # gravity feed-forward on the hand
                for link in lk:
                    support += np.asarray(link.get_articulated_jacobian()).reshape(6, rig.ndofs)[:3].T @ np.array([0, 0, link.get_mass() * 9.81])
                hand.set_external_forces_on_dofs(np.arange(rig.ndofs, dtype="i"), support.astype(real))
                hand.set_articulated_target_pose((q[0] if f is None else interp_targets(q, f, a)).astype(real))
            balance(g)
        for _ in range(int(round(s["settle_s"] / dt))):     # the hands settle on their first targets with the part held at its start
            drive(GRAVITY)
            scene.step(dt)
            obj.set_articulated_pose_from_joints(zero.tolist())
            obj.set_articulated_joint_velocities(zero)
        pose = np.zeros(51, dtype=real)
        hand_q = {}
        for side, hand in zip(sides, hands):
            hand.get_articulated_pose(out_pose=pose)
            hand_q[side] = [pose.astype(float).tolist()]
        status = {}
        for f in range(n - 1):
            for k in range(1, s["substeps"] + 1):
                drive(GRAVITY, f, k / s["substeps"])
                scene.step(dt)
                st = scene.get_solver_stats().convergence_status
                status[st.name] = status.get(st.name, 0) + 1
                if st == p.ConvergenceStatus.DIVERGED:
                    raise RuntimeError(f"diverged at frame {f}")
            obj.get_articulated_pose(out_pose=oq)
            q_sim.append(float(oq[0]))
            contacts.append(sum(len(h.get_contact_points_world()) for h in hands))
            pose = np.zeros(51, dtype=real)
            errs = []
            for side, hand, q in zip(sides, hands, targets):
                hand.get_articulated_pose(out_pose=pose)
                errs.append(float(np.linalg.norm(pose[:3] - q[f + 1, :3])))
                hand_q[side].append(pose.astype(float).tolist())
            wrist_err.append(max(errs) if errs else 0.)
        res.update(q_sim=q_sim, q_gt=np.asarray(z["q_rel"], float).tolist(), hand_q_sim=hand_q, contacts=contacts, wrist_track_err_m=wrist_err,
                   status=status, own_timing=bool(meta.get("own_timing")), part_mass_kg=mass, joint_damping=damping, joint_coulomb=coulomb,
                   joint_limits=[float(lo), float(hi)], wall_s=time.perf_counter() - started)
        res.update(end_state_metrics(np.array(q_sim), np.asarray(z["q_rel"], float), revolute, s["success_tolerance"]))
    except Exception as exc:                            # a diverged replay counts as a failure
        res.update(error=str(exc), wall_s=time.perf_counter() - started)
    finally:
        p.shutdown()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="replay input (.npz)")
    ap.add_argument("--settings", required=True, help="simulation settings with the case and the part mass (.json)")
    ap.add_argument("--out", required=True, help="result (.json)")
    a = ap.parse_args()
    with open(a.settings, encoding="utf-8") as f:
        s = json.load(f)
    res = replay(np.load(a.input), s, s["case"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
