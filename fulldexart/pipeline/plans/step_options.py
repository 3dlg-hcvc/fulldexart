"""The default-plan step options every custom plan passes, and the per-episode seeds of the plans.

A custom plan runs the default plan's steps (stance planning, body motion generation, the deformable hand simulation) with a few
option values of its own; everything else keeps the step's defaults.
"""
import zlib

# body motion generation: no idle-part term (1 cm margin), the late reach turn bounded by the hand's own
# world turn and started early enough that a 9 x 3 cm box around the hand clears the furniture
BODY = dict(ik_idle_part=0.0, ik_idle_part_margin=0.01, reach_rot_bound='hand', reach_rot_clear=0.015,
            reach_rot_clear_shape='box')

# stance planning on the grasp: the stance faces the object within 50 deg and its front within 30 deg; a stance from which a wall
# lies between the body and the hand is not used
STANCE_FACE = dict(face_max_deg=50, front_max_deg=30, access='on')

# the strokes of one use, drawn per episode: trigger pulls (revolute: 1-4, a 1-3 s cycle as people pace a sprayer) and presses
# (prismatic: 1-3, each held 0.4-2 s); durations in s
STROKES = dict(revolute=dict(counts=(1, 2, 3, 4), p=(.25, .40, .25, .10), press_s=(.45, .9), dwell_s=(.05, .25), return_s=(.45, .9),
                             gap_s=(.2, .8)),
               prismatic=dict(counts=(1, 2, 3), p=(.6, .3, .1), press_s=(.25, .5), dwell_s=(.4, 2.), return_s=(.25, .5), gap_s=(.3, .8)))
# a bottle opening, drawn per episode: thread turns of a screw cap, the first stroke's share of the turn, and the hold in front of the
# body (forward and lateral offsets in m; the closure's top at this fraction of the stature)
BOTTLE = dict(turns=(1.0, 2.0), stroke_first=(.55, .85), forward_m=(.26, .34), lateral_m=(.02, .10), work_frac=(.71, .78))

# deformable hand simulation: the ten behaviours of the default plan's simulation are off in the custom plans
SIMULATION_BEHAVIOURS = ('press_load', 'start_depenetration', 'normal_first_release', 'approach_clearance', 'release_reach', 'part_free',
                         'release_at_rest', 'angle_from_previous', 'press_need', 'release_body_turn')
SERVER = {name: False for name in SIMULATION_BEHAVIOURS}


def posix_cksum(data: bytes) -> int:
    """The POSIX cksum of data (CRC-32, polynomial 0x04C11DB7, the length appended)."""
    crc = 0

    def feed(byte):
        nonlocal crc
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF

    for b in data:
        feed(b)
    n = len(data)
    while n:
        feed(n & 0xFF)
        n >>= 8
    return (~crc) & 0xFFFFFFFF


def carry_seed(episode: str, cid: str) -> int:
    """Seed of the carry path draw of an episode's grasp candidate."""
    return posix_cksum(f'{episode} {cid}\n'.encode()) % 100000


def behaviour_seed(episode: str, grasp: str) -> int:
    """Seed of the behaviour draw (strokes per use and their timing) of an episode's grasp."""
    return zlib.crc32(f'{episode}|{grasp}|behav_v1'.encode()) & 0x7fffffff


def stroke_phase_seed(closure_episode: str) -> int:
    """Seed of the stroke variation of a bimanual opening (the closure episode's name)."""
    return zlib.crc32(str(closure_episode).encode()) & 0xffff
