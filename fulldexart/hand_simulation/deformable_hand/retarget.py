"""MANO hands on the deformable hand: the right-hand MANO model's forward pass in numpy (Mano) and the contact
vertices of a grasp by MANO vertex id (transfer_contacts).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand.mano_surface import load_mano, mano_file, read_mano


def rodrigues(aa):
    return Rotation.from_rotvec(np.asarray(aa, float).reshape(-1, 3)).as_matrix()


class Mano:
    """The right-hand MANO model (<mano_models>/MANO_RIGHT.pkl): its shape and pose blend shapes and skinning."""

    def __init__(self):
        self.m0 = load_mano(mano_file('right'))
        d = read_mano(mano_file('right'))
        arr = lambda x: np.asarray(x.r if hasattr(x, 'r') else x, float)
        self.shapedirs = arr(d['shapedirs'])
        self.v_template = arr(d['v_template'])
        self.faces = np.asarray(d['f'], int)

    def forward(self, betas, global_orient, hand_pose, transl=np.zeros(3), add_mean=False, correctives=True, vtemp=None):
        """The posed hand's vertices and joints; vtemp replaces the shaped template, add_mean adds the mean hand pose."""
        m0 = self.m0
        if vtemp is not None:
            v = np.asarray(vtemp, float)
        else:
            b = np.zeros(10) if betas is None else np.asarray(betas, float)[:10]
            v = self.v_template + self.shapedirs[:, :, : len(b)] @ b
        J = m0['joint_regressor'] @ v
        hp = np.asarray(hand_pose, float).reshape(15, 3) + (m0['hands_mean'].reshape(15, 3) if add_mean else 0.0)
        R = np.concatenate([rodrigues(global_orient), rodrigues(hp)])
        if correctives:
            feat = (R[1:] - np.eye(3)).reshape(-1)
            v = v + m0['posedirs'] @ feat
        par = m0['parents']
        G = np.zeros((16, 4, 4))
        for j in range(16):
            L = np.eye(4)
            L[:3, :3] = R[j]
            L[:3, 3] = J[j] - (J[par[j]] if par[j] >= 0 else 0.0)
            G[j] = L if par[j] < 0 else G[par[j]] @ L
        Gs = G.copy()
        Gs[:, :3, 3] -= np.einsum('jab,jb->ja', G[:, :3, :3], J)
        T = np.einsum('vj,jab->vab', m0['weights'], Gs)
        out = np.einsum('vab,vb->va', T[:, :3, :3], v) + T[:, :3, 3] + np.asarray(transl, float)
        return (out, G[:, :3, 3] + np.asarray(transl, float))


def rel_rotations(global_orient, hand_pose, add_mean=False, hands_mean=None):
    """The relative joint rotations (root first) of a MANO pose."""
    hp = np.asarray(hand_pose, float).reshape(15, 3) + (hands_mean.reshape(15, 3) if add_mean else 0.0)
    return np.concatenate([rodrigues(global_orient), rodrigues(hp)])


def transfer_contacts(v_subj, obj, thresh=0.002):
    """The MANO vertices within thresh of an object, and their distances."""
    d, _ = obj.query(v_subj)
    ids = np.flatnonzero(d < thresh)
    return (ids, d[ids])
