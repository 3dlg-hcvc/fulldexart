"""A placed hand against the grasped part, for its closing (close_grip.close).

flex_axes: per hand_pose joint, the flexion axis perpendicular to the finger's proximal bone and the palm normal at rest
(from the side's own rest skeleton), its sign set so MANO's mean hand pose (slightly curled) flexes along +axis.
HandContact holds one grasp's hand side against one part and the object's field: the part's surface tree, the fingers'
vertex sets and flexion axes, and the batched forward of a placed hand (MANO, or the native SMPL-X body hand the grasp
sources are bound to).
"""
import os

import numpy as np
import torch

FINGERS = ['Index', 'Mid', 'Pinky', 'Ring', 'Thumb']       # MANO joint order: hand_pose rows 3f .. 3f+2


def _model(device, is_rhand):
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    return K.get_model(device, is_rhand=is_rhand)


def _mean_pose(device, is_rhand):
    """MANO's mean hand pose (15, 3) of one side, from its model file (the mano_models entry of configs/paths.yaml)."""
    import smplx
    from fulldexart import paths
    f = os.path.join(paths.get('mano_models'), 'MANO_RIGHT.pkl' if is_rhand else 'MANO_LEFT.pkl')
    m = smplx.create(model_path=f, model_type='mano', use_pca=False, is_rhand=bool(is_rhand), flat_hand_mean=False).to(device)
    return m.hand_mean.detach().cpu().numpy().reshape(15, 3)


_AXES = {}


def flex_axes(device, is_rhand):
    """(15, 3) flexion axis per hand_pose joint for one side: perpendicular to the finger's proximal bone and the palm
    normal at rest (grasp_taxonomy.contact.default_flex_axis, here from the side's own rest skeleton), its sign set so
    MANO's mean hand pose (slightly curled) flexes along +axis."""
    key = (str(device), bool(is_rhand))
    if key in _AXES:
        return _AXES[key]
    m = _model(device, is_rhand)
    with torch.no_grad():
        o = m(betas=torch.zeros(1, 10, device=device), global_orient=torch.zeros(1, 3, device=device),
              hand_pose=torch.zeros(1, 45, device=device), transl=torch.zeros(1, 3, device=device))
    J = o.joints[0].cpu().numpy()
    mean = _mean_pose(device, is_rhand)
    pa = lambda f: 1 + 3 * FINGERS.index(f)                 # noqa: E731  proximal joint index
    palm_n = np.cross(J[pa('Index')] - J[0], J[pa('Pinky')] - J[0]); palm_n /= np.linalg.norm(palm_n)
    A = np.zeros((15, 3))
    for fi, f in enumerate(FINGERS):
        jp = pa(f)
        bone = J[jp + 1] - J[jp]; bone /= np.linalg.norm(bone)
        ax = np.cross(bone, palm_n); ax /= np.linalg.norm(ax)
        if (mean[3 * fi:3 * fi + 3] @ ax).sum() < 0:        # the mean pose curls the finger: that sense is flexion
            ax = -ax
        A[3 * fi:3 * fi + 3] = ax
    _AXES[key] = A
    return A


class HandContact:
    """One grasp's hand side against one part (and the object's field), for the closing."""

    def __init__(self, part, field, device, is_rhand, part_tree):
        """part: the grasped part (trimesh); field: the object's field (SceneCollision); part_tree: the part's surface tree
        (the placement stage's surface_tree)."""
        from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
        self.PV, self.PF = np.asarray(part.vertices, float), np.asarray(part.faces, np.int64)
        self.device, self.is_rhand, self.field = device, bool(is_rhand), field
        self.tree = part_tree
        self.grips = {}
        self.F = np.asarray(K.mano_faces(dict(is_rhand=is_rhand), device), np.int64)
        self.axes = flex_axes(device, is_rhand)
        self.finger_of_v = K._finger_of_vertex()
        self.vsets = [np.flatnonzero(self.finger_of_v == f) for f in FINGERS]

    def _forward(self, params, hand_poses):
        """World vertices (T, 778, 3) for a batch of hand poses (T, 45) of one placed hand: MANO, or the native SMPL-X
        body hand (native_smplx_hand.forward, batched; the grasp sources are bound to the episode's body)."""
        if params.get('native_smplx_hand') is not None:
            return self._native_forward(params, hand_poses)
        m = _model(self.device, self.is_rhand)
        T = len(hand_poses)
        t = lambda x, n: torch.as_tensor(np.asarray(x, np.float32).reshape(1, n), device=self.device).expand(T, n)  # noqa: E731
        with torch.no_grad():
            o = m(betas=t(params['betas'], 10), global_orient=t(params['global_orient'], 3),
                  hand_pose=torch.as_tensor(np.asarray(hand_poses, np.float32), device=self.device),
                  transl=torch.zeros(T, 3, device=self.device))
        s = float(params['scale'])
        return (s * o.vertices + torch.as_tensor(np.asarray(params['transl'], np.float32).reshape(1, 1, 3), device=self.device)).cpu().numpy()

    @torch.no_grad()
    def _native_forward(self, params, hand_poses):
        from fulldexart.priors.models.fastgraph import Graphed
        from fulldexart.scene.native_smplx_hand import _hand_vertices

        context = params['native_smplx_hand']
        right = bool(params.get('is_rhand', True))
        count = len(hand_poses)
        # Each placement sweeps the same body through a new set of finger angles.
        key = (right, count, context['gender'], context.get('deformation'), tuple(context['body_betas']))
        if getattr(self, '_sweep_key', None) != key:
            vertices = _hand_vertices(context, right, self.device, count)
            self._sweep = Graphed(vertices, 'grip sweep')
            self._sweep_key = key
        f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        v = self._sweep(f32(hand_poses), f32(params['global_orient']), f32(params['transl']))
        return v.reshape(count, -1, 3).cpu().numpy()
