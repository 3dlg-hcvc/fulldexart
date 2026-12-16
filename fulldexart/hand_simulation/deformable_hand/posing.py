"""The deformable hand's kinematics: MANO's joints and linear blend skinning of the skin and tissue nodes."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand.mano_surface import FINGERS


def unit(x):
    return x / np.linalg.norm(x)


class HandModel:
    """The deformable hand model file: MANO's joints and the tissue's nodes, elements, skinning weights and bones. Poses
    the skin and the tissue by linear blend skinning; the nail-bonded skin moves with its bone."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.z = z
        for k in [
            'skin_vertices',
            'skin_faces',
            'skin_weights',
            'nodes',
            'tets',
            'node_kind',
            'node_bone',
            'node_weights',
            'elem_volume',
            'elem_depth',
            'elem_joint',
            'joints',
            'parents',
            'tip_rows',
            'dorsal',
            'bone_names',
            'bone_joint',
            'mano_rows',
            'skin_level',
        ]:
            setattr(self, k, z[k])
        self.finger_names = [str(f) for f in z['finger_names']]
        self.bone_names = [str(b) for b in self.bone_names]
        self.n_skin = len(self.skin_vertices)
        self.dorsal_dir = {f: self.dorsal[i] for i, f in enumerate(self.finger_names)}
        self.tips = {f: self.skin_vertices[self.tip_rows[i]] for i, f in enumerate(self.finger_names)}

    def bone(self, name):
        i = self.bone_names.index(name)
        return (self.z[f'bone{i}_vertices'], self.z[f'bone{i}_faces'])

    def flexion_axis(self, finger, seg):
        """The axis that flexes a finger segment toward the pad."""
        js, _ = FINGERS[finger]
        j = js[seg]
        child = self.joints[js[seg + 1]] if seg < 2 else self.tips[finger]
        a = unit(child - self.joints[j])
        d = self.dorsal_dir[finger] - a * (self.dorsal_dir[finger] @ a)
        d = unit(d)
        return unit(np.cross(d, a))

    def joint_rotations(self, flex_deg):
        """Relative joint rotations from each finger's flexion angles (deg)."""
        rel = np.tile(np.eye(3), (16, 1, 1))
        for finger, angles in flex_deg.items():
            js, _ = FINGERS[finger]
            for seg, ang in enumerate(angles):
                k = self.flexion_axis(finger, seg)
                rel[js[seg]] = Rotation.from_rotvec(np.radians(ang) * k).as_matrix()
        return rel

    def global_transforms(self, rel, root=np.eye(3), root_t=np.zeros(3)):
        """World rotation and translation of every joint."""
        J = self.joints
        Rw = np.zeros((16, 3, 3))
        Tw = np.zeros((16, 3))
        for j in range(16):
            p = self.parents[j]
            if p < 0:
                Rw[j] = root @ rel[j]
                Tw[j] = root @ J[j] + root_t
            else:
                Rw[j] = Rw[p] @ rel[j]
                Tw[j] = Rw[p] @ (J[j] - J[p]) + Tw[p]
        return (Rw, Tw)

    def skin_rest(self, rel):
        return self.skin_vertices

    def lbs(self, points, weights, Rw, Tw):
        J = self.joints
        local = points[:, None, :] - J[None]
        moved = np.einsum('jab,pjb->pja', Rw, local) + Tw[None]
        return np.einsum('pj,pja->pa', weights, moved)

    def pose_nodes(self, flex_deg, root=np.eye(3), root_t=np.zeros(3)):
        return self.pose_nodes_rel(self.joint_rotations(flex_deg), root, root_t)

    def pose_nodes_rel(self, rel, root=np.eye(3), root_t=np.zeros(3)):
        """Every node posed from relative joint rotations (the first is the root's)."""
        Rw, Tw = self.global_transforms(rel, root, root_t)
        x = self.lbs(self.nodes, self.node_weights, Rw, Tw)
        rigid = self.node_bone >= 0
        bj = self.bone_joint[self.node_bone[rigid]]
        J = self.joints
        x[rigid] = np.einsum('pab,pb->pa', Rw[bj], self.nodes[rigid] - J[bj]) + Tw[bj]
        return (x, Rw, Tw)
