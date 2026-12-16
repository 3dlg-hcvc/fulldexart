"""ParaHome recordings and the digital twins of its objects.

A recording (sequence s<N>) has per frame: the joint value of every articulated part (joint_states.pkl), the world pose of every
object part (object_transformations.pkl), the glove joint positions (joint_positions.pkl; 23..47 left hand, 48..72 right hand)
and the SMPL-X fit of the performer (smplx_seq/). World: z up, metres, 30 fps.
"""
import functools
import json
import os
import pickle

import numpy as np

from . import config

PRISMATIC = {"drawer_part1", "drawer_part2"}
HANDS = {"L": list(range(23, 48)), "R": list(range(48, 73))}


def root():
    return config.location("parahome")


def kind(part):
    return "prismatic" if part in PRISMATIC else "revolute"


def sequences():
    """every recording, in numeric order (zero-padded copies of s1..s5 are skipped)."""
    d = os.path.join(root(), "seq")
    return sorted((s for s in os.listdir(d) if s[1:].isdigit() and s == f"s{int(s[1:])}"), key=lambda s: int(s[1:]))


@functools.lru_cache(maxsize=None)
def performers():
    """sequence -> performer."""
    with open(os.path.join(root(), "metadata.json"), encoding="utf-8") as f:
        return {s: p for p, ss in json.load(f).items() for s in ss}


def _load(seq, name):
    with open(os.path.join(root(), "seq", seq, name), "rb") as f:
        return pickle.load(f)


@functools.lru_cache(maxsize=4)
def joint_states(seq):
    return _load(seq, "joint_states.pkl")


@functools.lru_cache(maxsize=4)
def object_poses(seq):
    return _load(seq, "object_transformations.pkl")


@functools.lru_cache(maxsize=4)
def glove_joints(seq):
    return np.asarray(_load(seq, "joint_positions.pkl"))


def text_segments(seq):
    with open(os.path.join(root(), "seq", seq, "text_annotation.json"), encoding="utf-8") as f:
        ta = json.load(f)
    return sorted((int(k.split()[0]), int(k.split()[1]), v) for k, v in ta.items())


@functools.lru_cache(maxsize=4)
def smplx_fit(seq):
    """(subject: gender, betas (1, 20); pose: global_orient, body_pose, transl, hand_pose per frame)."""
    with open(os.path.join(root(), "smplx_seq", seq, "smplx_params.pkl"), "rb") as f:
        prm = pickle.load(f)
    with open(os.path.join(root(), "smplx_seq", seq, "smplx_pose.pkl"), "rb") as f:
        pose = pickle.load(f)
    return prm, pose


def joint_info():
    with open(os.path.join(root(), "joint_info.pkl"), "rb") as f:
        return pickle.load(f)


def n_frames(seq):
    return len(smplx_fit(seq)[1]["transl"])


def part_track(seq, part, frames=None):
    """the part's joint values (frames: the given frames, else the whole recording), gaps filled with the median."""
    js = joint_states(seq)[part]
    if frames is None:
        x = np.full(n_frames(seq), np.nan)
        for f, v in js.items():
            if int(f) < len(x):
                x[int(f)] = v
    else:
        x = np.array([js.get(int(f), np.nan) for f in frames], float)
    return np.where(np.isnan(x), np.nanmedian(x), x)


def mesh_path(obj, part):
    """the digital twin of a part: a closed mesh in the part's scan frame."""
    return os.path.join(config.location("parahome_digital_twins"), obj, f"{part}.obj")


def load_obj(path):
    v, f = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                f.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.asarray(v), np.asarray(f)


@functools.lru_cache(maxsize=64)
def surface_samples(path, n=4000, seed=0):
    """n points sampled uniformly by area on a mesh's surface (fixed seed)."""
    v, f = load_obj(path)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random((2, n))
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
