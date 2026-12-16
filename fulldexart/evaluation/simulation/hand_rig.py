"""Articulated skin hand for SuperDex: the hand of the evaluated motion as a simulated, driven hand.

16 links: a free wrist root and 15 spherical finger joints (MANO order: index, middle, little, ring, thumb), 6 + 45 degrees of
freedom. Contact comes from the linear-blend-skinned 778-vertex skin; the links carry inertia only. Pose q: q[:3] = wrist offset
from its bind position, q[3:6] = wrist world rotation (rotation vector about the wrist), q[6:] = finger rotations relative to
the bind pose. The wrist and every finger joint track their targets through PD springs whose force (torque) is capped at
stiffness x saturation. Numpy and scipy only (it runs inside the SuperDex environment).
"""
import numpy as np
from scipy.spatial.transform import Rotation

HAND_PARENTS = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14])


class HandRig:
    """geometry: hand_vertices (778, 3) at the bind pose, hand_faces, skin_weights (778, 16), bind_transforms (16, 4, 4)
    (wrist-centred), relative_bind_transforms, hand_parents, hand_wrist (3,)."""

    def __init__(self, geometry):
        self.g = geometry
        self.parents = geometry["hand_parents"].astype(int)
        self.bind = geometry["bind_transforms"]
        self.relative = geometry["relative_bind_transforms"]
        self.weights = geometry["skin_weights"]
        self.wrist = geometry["hand_wrist"]
        self.nlinks = len(self.parents)
        self.ndofs = 6 + 3 * (self.nlinks - 1)
        vertices = geometry["hand_vertices"] - self.wrist
        inv = np.linalg.inv(self.bind)
        self.local = np.einsum("bij,vj->vbi", inv[:, :3, :3], vertices) + inv[None, :, :3, 3]

    def transforms(self, q):
        q = np.asarray(q)
        out = self.relative.copy()
        delta = Rotation.from_rotvec(q[6:].reshape(self.nlinks - 1, 3)).as_matrix()
        out[0, :3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        out[0, :3, 3] = q[:3]
        for i in range(1, self.nlinks):
            out[i, :3, :3] = self.relative[i, :3, :3] @ delta[i - 1]
            out[i] = out[self.parents[i]] @ out[i]
        out[:, :3, 3] += self.wrist
        return out

    def vertices(self, q):
        """the skin (778, 3) at pose q."""
        t = self.transforms(q)
        return np.einsum("vb,vbi->vi", self.weights, np.einsum("bij,vbj->vbi", t[:, :3, :3], self.local) + t[None, :, :3, 3])

    def create(self, scene, p, contact, name, wrist, wrist_rot, finger):
        """the hand as an articulated actor of `scene`; wrist / wrist_rot: (stiffness, damping, saturation); finger: one such
        triple per finger joint (15)."""
        def rt(t):
            return p.TransformRT(rotation=p.Quaternion(Rotation.from_matrix(t[:3, :3]).as_quat().tolist()), translation=t[:3, 3].tolist())
        joints, links = [], []
        for i in range(self.nlinks):
            joints.append(p.ArticulatedJointParams(name=f"{name}_joint_{i}", type=p.ArticulatedJointType.FREE if i == 0 else p.ArticulatedJointType.SPHERICAL,
                                                   parent_link_from_joint=(p.TransformRT(translation=self.wrist.tolist()) if i == 0 else rt(self.relative[i])),
                                                   friction=p.ArticulatedJointFrictionParams(viscous=.001)))
            dominant = self.weights.argmax(1) == i
            vertices = self.local[dominant, i]
            if not len(vertices):
                vertices = np.array([[0, 0, 0], [.005, .005, .005]])
            mass = .2 if i == 0 else .2 / 15
            extent = np.maximum(np.ptp(vertices, axis=0), .005)
            inertia = mass / 12 * np.array([extent[1] ** 2 + extent[2] ** 2, extent[0] ** 2 + extent[2] ** 2, extent[0] ** 2 + extent[1] ** 2])
            links.append(p.ArticulatedLinkParams(name=f"{name}_link_{i}", parent_link=int(self.parents[i]),
                                                 shape=p.create_sphere_shape(center=[0, 0, 0], radius=.001), collider_type=p.ColliderType.NONE, layer="hand_bones",
                                                 mass=mass, center_of_mass=vertices.mean(0).tolist(), moment_of_inertia=[inertia[0], 0, 0, inertia[1], 0, inertia[2]]))
        coords = self.g["hand_vertices"] - self.wrist
        shape = p.create_mesh_shape(nodes_per_element=3, coordinates=coords.astype("f").ravel(), connectivity=self.g["hand_faces"].astype("i").ravel(),
                                    skinning=p.SkinningData(weights_per_node=self.nlinks, indices=np.tile(np.arange(self.nlinks, dtype="i"), len(coords)),
                                                            weights=self.weights.astype("f").ravel()))
        actor = scene.create_articulated_actor(p.ArticulatedActorParams(name=name, world_from_root=p.TransformRT(), joints=joints, links=links,
                                                                        skin=p.ArticulatedSkinParams(shape=shape, layer="hand", contact=contact)))
        ctl = p.PoseControllerParams(self.nlinks)
        ctl.link_pos_tracking[0] = p.PoseTrackingParams(stiffness=wrist[0], damping=wrist[1], saturation=wrist[2])
        ctl.link_rot_tracking[0] = p.PoseTrackingParams(stiffness=wrist_rot[0], damping=wrist_rot[1], saturation=wrist_rot[2])
        for i in range(1, self.nlinks):
            k, d, s = finger[i - 1]
            ctl.joint_tracking[i] = p.PoseTrackingParams(stiffness=float(k), damping=float(d), saturation=float(s))
        scene.enable_layer_contact_symmetric("hand", "hand_bones", enable=False)
        scene.enable_layer_contact_symmetric("hand_bones", "hand_bones", enable=False)
        actor.add_articulated_pose_controller(ctl)
        actor.reset_articulated_target_pose(np.zeros(self.ndofs, dtype="f"))
        return actor
