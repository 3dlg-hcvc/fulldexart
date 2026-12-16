"""The hand orientation a grasp placement is seeded from (the grounding frame), with or without an annotated keyframe."""
import numpy as np


def resolve(grasp, observation, device, *, placed_path=None, facing=None, use_recording=True):
    """Anatomical hand frame of the placement seed and its source:

    'selected_real_frame'  the hand orientation of the annotated keyframe `observation` (`use_recording` and it has one)
    'saved_placement'      the placed hand of `placed_path` (mano_joints_world, is_rhand) in the `facing` frame
    'canonical_grasp'      the grasp template's own hand

    use_recording=False grounds on the saved placement / the template only (the canonical-frame grounding)."""
    from fulldexart.grasp_synthesis import grasp_transfer as GT
    if use_recording:
        from fulldexart.scene.annotated_keyframes import orientation
        frame = orientation(observation)                 # None without a keyframe or without a measured hand
        if frame is not None:
            return frame, 'selected_real_frame'
    if placed_path is not None:
        from pathlib import Path
        if Path(placed_path).is_file():
            with np.load(placed_path) as z:
                joints=np.asarray(z['mano_joints_world'],float)
                joints=joints.reshape(-1,3)
                local=(joints-joints[0]) @ np.asarray(facing,float)
                if not bool(np.asarray(z['is_rhand']).item()):
                    local[:,0]*=-1
                return GT.mano_anatomical_frame(local)[0], 'saved_placement'
    import torch
    from fulldexart.grasp_synthesis import grasp_episode as GE
    with torch.no_grad():
        _, joints=GE.K.mano_forward(grasp['params'],device)
    return GT.mano_anatomical_frame(joints.detach().cpu().numpy())[0], 'canonical_grasp'
