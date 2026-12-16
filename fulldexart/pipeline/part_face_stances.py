"""The inner face of the open hinged part as a facing target of the stance.

A stance may face the object's front, or the inner face of the hinged part as it stands at the start, from the inner side of its
panel and in front of the object. The part's rotation from closed to the start is its own transform at the first frame (the
identity at the joint's closed stop); the panel plane and the object's front plane both pass through the hinge axis of that
rotation. With the part closed the rotation is the identity and no stance qualifies (none is in front of the object and behind
its closed panel), so openings and drawers keep the object-front rule alone.
"""
import json

import numpy as np


def part_face_mask(E, sxy, shd, max_deg):
    """Stances facing the inner face of the hinged part as it stands at the start, from the inner side of its panel and in front
    of the object: (mask (S,), info). sxy (S, 2) pelvis positions, shd (S,) headings (facing = heading - 90 deg). The part's
    rotation closed -> start is its own frame-0 transform (identity at the closed stop), the panel plane and the object's front
    plane both pass through the hinge axis; a closed part or a slide gives no stance."""
    from scipy.spatial.transform import Rotation as Rot
    from fulldexart.body_motion.hand_path import screw_axis
    from fulldexart.scene.episode_object import object_front, object_world_matrix
    art = json.loads((E / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
    info = dict(rule='front_part', max_deg=float(max_deg))
    none = np.zeros(len(sxy), bool)
    if str(art.get('joint_type')) != 'revolute':
        return none, dict(info, why='not a hinged part')
    Mo, _ = object_world_matrix(E)
    L = [np.asarray(f['transform_local_yup'], float) for f in art['frames']]
    v0, v1 = float(art['frames'][0]['value']), float(art['frames'][-1]['value'])
    Mm = Mo @ L[-1] @ np.linalg.inv(L[0]) @ np.linalg.inv(Mo)
    if abs(v1 - v0) < 1e-6:
        return none, dict(info, why='the part does not move')
    p, ax = screw_axis(Mm)
    s = 1. if v1 > v0 else -1.
    ang = float(np.degrees(abs(v0)))
    info['part_open_deg'] = round(ang, 2)
    if ang < 1e-6:
        return none, dict(info, why='the part is closed at the start')
    Rc0 = Rot.from_rotvec(ax * (v0 * s)).as_matrix()
    fr = np.asarray(object_front(E)['front_zup'], float)
    into3 = -np.array([fr[0], fr[1], 0.])
    into3 /= np.linalg.norm(into3)
    d = Rc0 @ into3
    dh = d[:2]
    if abs(float(ax[2])) < np.cos(np.radians(45.)) or np.linalg.norm(dh) < 1e-9:
        return none, dict(info, why='the hinge is not upright: the part has no upright inner face')
    dh = dh / np.linalg.norm(dh)
    rel = np.asarray(sxy, float) - p[:2][None]
    inner = rel @ dh > 0
    in_front = rel @ (-into3[:2]) > 0
    look = np.arctan2(-dh[1], -dh[0])
    facing = np.abs(np.angle(np.exp(1j * (np.asarray(shd, float) - np.pi / 2 - look)))) <= np.radians(max_deg)
    m = inner & in_front & facing
    return m, dict(info, hinge_xy=[round(float(v), 3) for v in p[:2]], inner_dir=[round(float(v), 3) for v in dh],
                   inner_side=int(inner.sum()), in_front=int((inner & in_front).sum()), kept=int(m.sum()), of=int(len(m)))
