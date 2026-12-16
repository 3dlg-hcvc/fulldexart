"""SMPL-X with a hand that moves as one piece with its wrist."""

import copy
from functools import lru_cache

import torch

PROFILE = "wrist_local_exact_v1"


def enabled(context):
    """Whether the context asks for the wrist-local hand."""
    return bool(context and context.get("deformation") == PROFILE)


@lru_cache(maxsize=8)
def model_for(device, gender):
    """The SMPL-X model whose hand vertices follow only the wrist and the finger joints: the skinning weights of other joints go to the
    wrist, and their pose-dependent offsets are zero. The hand then has one shape for every arm pose.
    """
    from fulldexart.scene.body_model import full_shape_smplx
    from fulldexart.scene.body_model import mano_smplx_vertex_ids

    model = copy.deepcopy(full_shape_smplx(device, gender))
    with torch.no_grad():
        for side, wrist, start in [("left", 20, 25), ("right", 21, 40)]:
            ids = torch.as_tensor(mano_smplx_vertex_ids(side), device=model.lbs_weights.device, dtype=torch.long)
            outside = [j for j in range(model.lbs_weights.shape[1]) if j not in [wrist, *range(start, start + 15)]]
            weights = model.lbs_weights[ids].clone()
            weights[:, wrist] += weights[:, outside].sum(1)
            weights[:, outside] = 0
            model.lbs_weights[ids] = weights
            directions = model.posedirs.reshape(-1, model.lbs_weights.shape[0], 3)
            for joint in range(1, model.lbs_weights.shape[1]):
                if joint not in range(start, start + 15):
                    directions[(joint - 1) * 9 : joint * 9, ids] = 0
    return model


def select_model(context, device):
    """The model of a context: the wrist-local hand, or plain SMPL-X."""
    if enabled(context):
        return model_for(str(device), context["gender"])
    from fulldexart.scene.body_model import full_shape_smplx

    return full_shape_smplx(device, (context or {}).get("gender", "male"))
