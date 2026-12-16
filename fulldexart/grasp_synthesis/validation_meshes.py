"""The geometry the grasp validation measures one (episode, grasp template, hand) pair against, and the folders of its
optimized grasps."""
import tempfile
from pathlib import Path

import numpy as np


class Geo:
    """The pair's repaired part, the object's field and the whole object, as the grasp validation measures them. The
    hand-first measures split what is inside the hand by the feature part's rigid group (rigid_group=True: the group
    registered with validation_collision) or by the repaired part alone."""
    def __init__(self, episode_dir, grasp, side, device, rigid_group=True):
        import trimesh
        from fulldexart.scene import joint_grasp_optimizer as J
        from fulldexart.scene import non_target_contact as NTC
        from fulldexart.grasp_synthesis import validation_collision as BC
        episode_dir = Path(episode_dir)
        with tempfile.TemporaryDirectory() as scratch:     # the placement source's working folder (guide assets)
            src = J.fitting_source(episode_dir, grasp, Path(scratch), device, hand_side=side)
        self.PV = np.asarray(src['collision_vertices'], float); self.PF = np.asarray(src['collision_faces'], np.int64)
        self.part = trimesh.Trimesh(self.PV, self.PF, process=False)
        self.field = src['whole_collision']
        self.OV, self.OF = np.asarray(self.field.vertices, float), np.asarray(self.field.faces, np.int64)
        self.part_tree = BC.surface_tree(self.part)
        fpid = (src.get('row') or {}).get('feature_pid')
        BC.register_group(self.part, NTC.grasp_group_mesh(episode_dir, fpid, rigid_group=rigid_group) if fpid is not None else None)


def fit_dir(episode_dir, folder, fit):
    """The folder of one optimized grasp (<episode>/stage3/<folder>/<fit>), None when it holds no optimization trace."""
    d = Path(episode_dir) / 'stage3' / folder / fit
    return d if (d / 'joint_grasp_trace.npz').exists() else None
