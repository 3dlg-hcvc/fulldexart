"""SMPL-X forward kinematics for the solvers: the joints and all vertices, or a chosen subset of them."""


def _body_geometry_vertex_subset(body_pose, global_orient, transl, prepared, vertex_ids):
    """The joints and the vertices `vertex_ids` of a batch of bodies. The pose blend shapes and the skinning are separable by vertex, so
    only those vertices are computed; they and the 55 joints equal the full model's.
    """
    import torch
    from types import SimpleNamespace
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    model = prepared["model"]
    n = len(body_pose)
    vertex_ids = torch.as_tensor(vertex_ids, dtype=torch.long, device=body_pose.device).reshape(-1)

    def expanded(name):
        supplied = prepared.get(name)
        if supplied is None:
            supplied = getattr(model, name, None)
        if supplied is None:
            return None
        value = supplied
        if value.ndim == 1:
            value = value[None]
        return value.expand(n, -1)

    left_hand = expanded("left_hand_pose")
    right_hand = expanded("right_hand_pose")
    jaw = expanded("jaw_pose")
    leye = expanded("leye_pose")
    reye = expanded("reye_pose")
    expression = expanded("expression")
    if model.use_pca:
        left_hand = torch.einsum("bi,ij->bj", left_hand, model.left_hand_components)
        right_hand = torch.einsum("bi,ij->bj", right_hand, model.right_hand_components)
    full_pose = torch.cat(
        [
            global_orient.reshape(n, 1, 3),
            body_pose.reshape(n, model.NUM_BODY_JOINTS, 3),
            jaw.reshape(n, 1, 3),
            leye.reshape(n, 1, 3),
            reye.reshape(n, 1, 3),
            left_hand.reshape(n, 15, 3),
            right_hand.reshape(n, 15, 3),
        ],
        dim=1,
    ).reshape(n, -1)
    full_pose = full_pose + model.pose_mean
    betas = prepared["betas"]
    if len(betas) != n:
        betas = betas.expand(n, -1)
    expression = expression.expand(n, -1)
    shape_components = torch.cat([betas, expression], dim=-1)
    shapedirs = torch.cat([model.shapedirs, model.expr_dirs], dim=-1)
    v_shaped = model.v_template + blend_shapes(shape_components, shapedirs)
    joints = vertices2joints(model.J_regressor, v_shaped)
    rot_mats = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(n, -1, 3, 3)
    identity = torch.eye(3, dtype=body_pose.dtype, device=body_pose.device)
    pose_feature = (rot_mats[:, 1:] - identity).reshape(n, -1)
    columns = (3 * vertex_ids[:, None] + torch.arange(3, device=vertex_ids.device)[None]).reshape(-1)
    selected_posedirs = model.posedirs[:, columns]
    pose_offsets = (pose_feature @ selected_posedirs).reshape(n, -1, 3)
    posed = v_shaped[:, vertex_ids] + pose_offsets
    (transformed_joints, transforms) = batch_rigid_transform(rot_mats, joints, model.parents, dtype=body_pose.dtype)
    weights = model.lbs_weights[vertex_ids].unsqueeze(0).expand(n, -1, -1)
    transform = (weights @ transforms.reshape(n, -1, 16)).reshape(n, -1, 4, 4)
    homogeneous = torch.cat([posed, torch.ones(n, len(vertex_ids), 1, dtype=posed.dtype, device=posed.device)], dim=-1)
    vertices = (transform @ homogeneous[..., None])[..., :3, 0]
    vertices = vertices + transl.reshape(n, 1, 3)
    transformed_joints = transformed_joints + transl.reshape(n, 1, 3)
    return SimpleNamespace(vertices=vertices, joints=transformed_joints, full_pose=None)


def body_geometry(body_pose, global_orient, transl, prepared, *, return_verts=False):
    """The joints (and, with `return_verts`, the vertices) of a batch of bodies, differentiable. body_pose (N, 63), global_orient and transl
    (N, 3); `prepared`: dict(model, betas) and optionally left_hand_pose, right_hand_pose, jaw_pose, leye_pose, reye_pose, expression
    (one row or N) and geometry_vertex_ids (return these vertices only).
    """
    model = prepared["model"]
    n = len(body_pose)
    vertex_ids = prepared.get("geometry_vertex_ids")
    if return_verts and vertex_ids is not None:
        return _body_geometry_vertex_subset(
            body_pose.reshape(n, 63), global_orient.reshape(n, 3), transl.reshape(n, 3), prepared, vertex_ids
        )
    extra = {}
    for name in ("left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose", "expression"):
        supplied = prepared.get(name)
        if supplied is not None:
            value = supplied
            if value.ndim == 1:
                value = value[None]
            extra[name] = value.expand(n, -1)
            continue
        default = getattr(model, name, None)
        if default is not None:
            extra[name] = default.detach().reshape(1, -1).expand(n, -1)
    return model(
        body_pose=body_pose.reshape(n, 63),
        global_orient=global_orient.reshape(n, 3),
        transl=transl.reshape(n, 3),
        betas=prepared["betas"].expand(n, -1),
        return_verts=bool(return_verts),
        return_full_pose=False,
        **extra,
    )
