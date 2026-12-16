"""Which hand when the episode's hand rule has no preference (its hand plan is a seeded draw).

Each hand is scored by the most comfortable wrist it could have at the grasp: for each of the affordance field's best seed grasps
the wrist is put WRIST_M from the seed's chord midpoint toward that hand's shoulder at the first-ranked stance (the forearm points
at the shoulder), and the wrist comfort model scores it over a fixed set of orientations; a hand's cost is the lowest over the
orientations and seeds, in the model's own nats. The clearly better hand is taken; both hands when they are within DELTA nats.
"""
from pathlib import Path

import numpy as np

DELTA = 1.0          # nats: closer than this, no clear preference -> both hands
WRIST_M = 0.08       # m from the grasp to the wrist, toward the shoulder
N_ROT = 2000         # orientations scored per wrist position
K_SEEDS = 5
SHOULDER = {'left': 16, 'right': 17}   # SMPL-X joints of the stance body


def seed_points(field, M, k=K_SEEDS):
    """World (z up) chord midpoints of the affordance field's best seed grasps (object_affordance_field.field, in the asset's frame),
    placed by the episode's object-to-world matrix M."""
    from fulldexart.scene.episode_object import to_world
    seeds = list(field['seeds'])[:k]
    if not seeds:
        return np.zeros((0, 3))
    return to_world(0.5 * (field['P'][seeds] + field['Q'][seeds]), np.asarray(M, float))


def side_costs(episode_dir, points):
    """{side: (lowest cost in nats, its percentile)} at the points, for the episode's first-ranked stance."""
    import torch
    from scipy.spatial.transform import Rotation as Rot
    from fulldexart.scene.episode_scene import EpisodeScene
    from fulldexart.grasp_synthesis.placement_comfort import first_stance
    from fulldexart.scene import episode_frame
    from fulldexart.scene import hand_comfort_gate as HCG
    orig = Path(episode_dir)
    scene = EpisodeScene(orig)
    seed = scene.seed_by_id[first_stance(orig)]
    bj = np.asarray(scene.body_joints[int(seed['index'])])
    xy, head = HCG.stance_frame(scene.S, scene.case, bj[0], seed['global_orient_axis_angle'])
    world = np.asarray(scene.S._from_solver(scene.case, bj.reshape(-1, 3)))
    hc = HCG.HandComfort(orig, 'cpu')
    m = hc.model
    # the comfort model takes heights above the floor of the episode's room
    floor = np.array([0., 0., episode_frame.load_room_frame(scene.case['approach_params'])[1]])
    R = torch.tensor(Rot.random(N_ROT, random_state=0).as_matrix(), dtype=torch.float32)
    out = {}
    for side, j in SHOULDER.items():
        best = None
        for c in np.asarray(points, float):
            d = world[j] - c
            w = c + WRIST_M * d / max(np.linalg.norm(d), 1e-9) - floor
            with torch.no_grad():
                cost = m.score(torch.tensor(np.repeat(w[None], N_ROT, 0), dtype=torch.float32), R,
                               torch.tensor(np.repeat(np.asarray(xy, float)[None], N_ROT, 0), dtype=torch.float32),
                               torch.tensor([float(head)] * N_ROT, dtype=torch.float32), hc.ctx.expand(N_ROT, -1),
                               side=side, planted=True)
            v = float(cost.min())
            best = v if best is None else min(best, v)
        out[side] = (best, float(m.percentile(torch.tensor([best]))[0]) if best is not None else None)
    return out


def decide(costs, delta=DELTA):
    """['left'] / ['right'] for a clear preference, both (better first) within delta nats."""
    l, r = costs['left'][0], costs['right'][0]
    if l is None or r is None:
        return None
    if abs(l - r) < delta:
        return ['left', 'right'] if l <= r else ['right', 'left']
    return ['left'] if l < r else ['right']


def choose(episode_dir, device='cpu'):
    """(sides, record): the hands to search for an episode whose hand rule ties, from the affordance field of the episode's
    object alone at its start state (object_affordance_field.field). Without seed grasps the rule cannot run: (None, reason)."""
    from fulldexart.grasp_synthesis import object_affordance_field as DC
    from fulldexart.scene import episode_object as EO
    pts = seed_points(DC.field(episode_dir, device), EO.object_world_matrix(Path(episode_dir))[0])
    if not len(pts):
        return None, dict(reason='no seed grasps')
    costs = side_costs(episode_dir, pts)
    sides = decide(costs)
    # the first-ranked stance was ranked for the placed hand, so the other hand is measured from that hand's body: pessimistic
    # for switching hands
    return sides, dict(rule='wrist_cost_tie_break', seeds=len(pts), points=np.round(pts, 5).tolist(), delta_nats=DELTA,
                       stance='first-ranked for the placed hand', cost_nats={s: round(c[0], 3) for s, c in costs.items()},
                       pct={s: round(c[1], 1) for s, c in costs.items()}, sides=sides)
