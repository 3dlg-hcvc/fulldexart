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


def _hand_vertices(context, is_right, device, batch, *, with_joints=False):
    """Prepare a fixed shape for repeated hand evaluations with the same batch size."""
    from fulldexart.body_motion.key_poses_gpu import _LeanSMPLX
    from fulldexart.scene.body_model import mano_smplx_vertex_ids
    from fulldexart.scene.native_hand_factorization import select_model

    side = 'right' if is_right else 'left'
    model = select_model(context, device)
    ids = torch.as_tensor(mano_smplx_vertex_ids(side), dtype=torch.long, device=device)
    betas = torch.as_tensor(context['body_betas'], dtype=torch.float32, device=device).reshape(1, -1)
    betas = torch.nn.functional.pad(betas, (0, model.num_betas - betas.shape[1]))
    rest = betas.new_zeros((batch, 45))
    pose = betas.new_zeros((batch, 63))
    origin = betas.new_zeros((batch, 3))
    mean = pose_mean(context, side, device)
    body = _LeanSMPLX(model, betas, rest, rest, ordered=True, vertex_ids=ids)
    wrist = 21 if is_right else 20
    if with_joints:
        first = 40 if is_right else 25
        joint_ids = torch.tensor([wrist, *range(first, first + 15)], device=device)

    def vertices(hp, go, tr):
        active = hp.reshape(batch, 45) - mean
        hands = (rest, active) if is_right else (active, rest)
        out = body(pose, go.reshape(1, 3).expand(batch, 3), origin, hands=hands)
        if batch == 1:
            shift = tr.reshape(3) - out.joints[0, wrist]
            v = out.vertices[0] + shift
            if with_joints:
                return v, out.joints[0, joint_ids] + shift
            return v
        return out.vertices + (tr.reshape(1, 3) - out.joints[:, wrist])[:, None]

    return vertices


def fit_vertices(context, is_right, sample):
    """Prepare the fixed body and hand vertex subset for one iterative grasp fit."""
    device = sample[0].device
    vertices = _hand_vertices(context, is_right, device, 1)

    if device.type == 'cuda' and not torch.cuda.is_current_stream_capturing():
        with torch.cuda.device(device):
            try:
                inputs = tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in sample)
                replay = torch.cuda.make_graphed_callables(vertices, inputs, num_warmup_iters=2)
                # Keep the fixed geometry buffers alive for the captured kernels.
                replay.eager = vertices
                return replay
            except RuntimeError as exc:
                print(f"Hand geometry running eagerly ({str(exc).splitlines()[0]})", flush=True)
    return vertices


@lru_cache(maxsize=2)
def _finger_solver(device, gender, deformation, betas, right):
    """One fixed shape across consecutive chord solves. Wrist inputs change per solve."""
    context = dict(gender=gender, deformation=deformation, body_betas=betas)
    sample = (torch.zeros(45, device=device, requires_grad=True),
              torch.zeros(3, device=device), torch.zeros(3, device=device))
    return fit_vertices(context, right, sample)


def finger_vertices(hand, device, mano_forward):
    """Bind a single placed wrist for a sequence of finger-only optimization steps."""
    context = hand.get('native_smplx_hand')
    dev = torch.device(device)
    if (dev.type != 'cuda' or not context or context.get('contract') != CONTRACT
            or float(hand.get('scale', 1.)) != 1.):
        return lambda hp: mano_forward(dict(hand, hand_pose=hp), device)[0]
    go, tr = (torch.as_tensor(hand[k], device=dev, dtype=torch.float32).reshape(3).contiguous()
              for k in ('global_orient', 'transl'))
    if go.requires_grad or tr.requires_grad:
        return lambda hp: mano_forward(dict(hand, hand_pose=hp), device)[0]
    solver = _finger_solver(go.device, context['gender'], context.get('deformation'),
                            tuple(context['body_betas']), bool(hand.get('is_rhand', True)))
    return lambda hp: solver(hp.reshape(45), go, tr)


@lru_cache(maxsize=2)
def _placement_model(device, gender, deformation, betas, right):
    from fulldexart.priors.models.fastgraph import Graphed

    context = dict(gender=gender, deformation=deformation, body_betas=betas)
    return Graphed(_hand_vertices(context, right, device, 1, with_joints=True), 'placement hand')


def placement_forward(params, device):
    """Repeated no-grad evaluations of one body with different finger and wrist poses."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact

    context = params.get('native_smplx_hand')
    if (torch.is_grad_enabled() or torch.device(device).type != 'cuda' or not context
            or context.get('contract') != CONTRACT or float(params.get('scale', 1.)) != 1.):
        return contact.mano_forward(params, device)
    hp, go, tr = (torch.as_tensor(params[k], device=device, dtype=torch.float32).reshape(-1).contiguous()
                  for k in ('hand_pose', 'global_orient', 'transl'))
    model = _placement_model(hp.device, context['gender'], context.get('deformation'),
                             tuple(context['body_betas']), bool(params.get('is_rhand', True)))
    return model(hp, go, tr)
