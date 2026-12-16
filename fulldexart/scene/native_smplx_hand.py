"""The hand of the SMPL-X body itself: the hand that grasp optimization fits is the one the body carries.

A hand is given by its wrist pose and the rotations of its fingers (axis-angle); its size and shape are those of the body's shape
coefficients, which the episode's body seed holds (stage2/manipulation_seed_motion.npz).
"""

from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import torch

CONTRACT = "native_smplx_hand_v1"


@lru_cache(maxsize=8)
def model_for(device, gender):
    """The full-shape SMPL-X model of a gender (cached per device)."""
    from fulldexart.scene import body_model

    return body_model.full_shape_smplx(device, gender)


def episode_context(episode):
    """The body an episode's hand belongs to: shape coefficients, gender and where they come from."""
    path = Path(episode) / "stage2/manipulation_seed_motion.npz"
    if not path.exists():
        raise FileNotFoundError(f"the episode has no body seed: {path}")
    with np.load(path, allow_pickle=True) as z:
        if "production_betas" not in z:
            raise ValueError(f"no body shape in {path}")
        betas = np.asarray(z["production_betas"], np.float32).reshape(-1)
        gender = str(np.asarray(z.get("gender", z.get("production_gender", "male"))).reshape(()))
    return dict(
        deformation="wrist_local_exact_v1",
        root_policy="body_optimized",
        contract=CONTRACT,
        body_betas=betas.tolist(),
        gender=gender,
        body_shape_source=str(path.resolve()),
    )


def decode(trace):
    """The context saved in a fit (None when the fit is not of a body hand)."""
    if "native_smplx_hand_json" not in trace:
        return None
    return json.loads(str(np.asarray(trace["native_smplx_hand_json"]).reshape(())))


def pose_mean(context, side, device="cpu"):
    """The relaxed pose that SMPL-X adds to a hand's parameters (45)."""
    model = model_for(str(device), context["gender"])
    start = 75 if side == "left" else 120
    return model.pose_mean.reshape(-1)[start : start + 45]


def forward(params, device="cpu"):
    """(vertices, joints) of the hand in world coordinates, in the order of MANO."""
    from fulldexart.scene.pose_refinement import body_geometry
    from fulldexart.scene.body_model import mano_smplx_vertex_ids

    context = params["native_smplx_hand"]
    side = "right" if bool(params.get("is_rhand", True)) else "left"
    if context["contract"] != CONTRACT:
        raise ValueError("unknown hand context")
    if float(params.get("scale", 1.0)) != 1.0:
        raise ValueError("the body fixes the size of its hand: scale must be 1")
    from fulldexart.scene.native_hand_factorization import select_model

    model = select_model(context, device)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    ids = tensor(mano_smplx_vertex_ids(side)).long()
    betas = tensor(context["body_betas"]).reshape(1, -1)
    if betas.shape[1] > model.num_betas:
        raise ValueError("more shape coefficients than the model has")
    betas = torch.nn.functional.pad(betas, (0, model.num_betas - betas.shape[1]))
    pose = torch.zeros(1, 63, device=device)
    prepared = dict(
        model=model,
        betas=betas,
        geometry_vertex_ids=ids,
        left_hand_pose=torch.zeros(1, 45, device=device),
        right_hand_pose=torch.zeros(1, 45, device=device),
    )
    prepared[side + "_hand_pose"] = tensor(params["hand_pose"]).reshape(1, 45) - pose_mean(context, side, device)
    zero = torch.zeros(1, 3, device=device)
    out = body_geometry(pose, tensor(params["global_orient"]).reshape(1, 3), zero, prepared, return_verts=True)
    wrist_id = 21 if side == "right" else 20
    first = 40 if side == "right" else 25
    joints = out.joints[0, torch.tensor([wrist_id, *range(first, first + 15)], device=device)]
    shift = tensor(params["transl"]).reshape(3) - joints[0]
    return (out.vertices[0] + shift, joints + shift)


def bind_seed(hand, context, device):
    """The body hand at the wrist of a seed hand, with its finger pose."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K

    if hand.get("native_smplx_hand"):
        return dict(hand)
    with torch.no_grad():
        (_, j) = K.mano_forward(hand, device)
    return dict(hand, native_smplx_hand=context, scale=1.0, transl=j[0].detach().cpu().numpy())
