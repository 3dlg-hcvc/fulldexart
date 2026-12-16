"""Posed volumetric regions of the hand tissue model.

A PosedVolume is everything a contact solve needs from the hand model: tet mesh of
the simulated region in the posed hand frame, which nodes move rigidly with the
skeleton, which skin nodes may touch the object, element materials and stress-free
shapes, and the distal phalanx frame that orients the finger.

hand_region.HandRegions cuts a region from the whole-hand model (hand_model.py):
TetGen tissue between the subdivided MANO skin and the anatomical bones, nail
bonded to bone, layered near-incompressible materials (average nodal pressure).
"""
from dataclasses import dataclass, field

import numpy as np
import trimesh

from fulldexart.hand_simulation.deformable_hand.fem import lame, material_params

NODE_INTERIOR, NODE_SKIN, NODE_BONE, NODE_NAIL = 0, 1, 2, 3


@dataclass
class PosedVolume:
    name: str
    X: np.ndarray            # (N, 3) node positions, posed hand frame
    tets: np.ndarray         # (E, 4)
    rigid: np.ndarray        # (N,) bool: moves with the skeleton
    contact: np.ndarray      # (N,) bool: free skin nodes that may touch the object
    skin_faces: np.ndarray   # (F, 3) skin triangles of the region (local ids)
    params: np.ndarray       # (E, 4)
    kappa: np.ndarray        # (E,)
    Dm: np.ndarray           # (E, 3, 3)
    frame: tuple             # (origin, a, d, l): distal phalanx axis frame
    context_vertices: np.ndarray = None   # whole posed hand skin, for rendering
    context_faces: np.ndarray = None
    region_skin_ids: np.ndarray = None    # context vertex id of each region skin node (-1 if none)
    meta: dict = field(default_factory=dict)


@dataclass
class Material:
    """Two soft-tissue layers by depth below the skin (dermis/epidermis, pulp)."""
    skin_E: float = 60e3
    skin_nu: float = 0.49
    skin_c2: float = 0.0
    skin_c3: float = 0.0
    skin_depth: float = 1.2e-3
    pulp_E: float = 6e3
    pulp_nu: float = 0.499
    pulp_c2: float = 0.5
    pulp_c3: float = 0.0
    volumetric: str = 'anp'
    element_lam: float = 0.0       # element bulk share, in units of mu (anp only)
    # Tension-only collagen terms (0 disables): radial septa in the pulp (skin-to-bone
    # tethers, Duprez et al. 2023) and an in-plane dermal membrane in the skin layer.
    radial_k1: float = 0.0
    radial_k2: float = 10.0
    membrane_k1: float = 0.0
    membrane_k2: float = 10.0
    # Skin collagen network (0 disables): four tension-only exponential fibre
    # families in the skin's tangent plane, the J-shaped response of dermis
    # (soft at small stretch, locking as the collagen straightens).
    skin_net_k1: float = 0.0
    skin_net_k2: float = 15.0
    # Septa direction in the pulp: 'normal' (along the local skin normal) or 'bone'
    # (toward the nearest point of the bone: the collagen cords run from under the
    # epidermis to the periosteum "like the cords of a parachute", Hauck et al. 2004,
    # so they converge on the phalanx and resist sideways shear of the pad).
    septa_dir: str = 'normal'
    # Inclination of the septa around that direction (0: one family along it; > 0:
    # four families inclined by this angle, a stand-in for the 3D septal network,
    # Hauck 2004, which resists shear of the pad at first order).
    septa_cone_deg: float = 0.0
    # In-vivo pre-stress (Serina et al. 1998: initial skin tension over a
    # pressurised, near-incompressible pulp). The skin's stress-free shape is the
    # posed shape shrunk in its tangent plane by skin_prestretch; the pulp's is
    # dilated by pulp_prestrain (volumetric). An unloaded equilibrium solve with
    # the skeleton fixed then gives the pre-stressed state the solve starts from.
    skin_prestretch: float = 0.0
    pulp_prestrain: float = 0.0
    # Element compression limiter (0 disables): penalty mu * limit_k * <limit_j0 - J>^2.
    limit_j0: float = 0.0
    limit_k: float = 0.0

    @property
    def fibers(self):
        return self.radial_k1 > 0 or self.membrane_k1 > 0 or self.skin_net_k1 > 0 or self.septa_cone_deg > 0

    def params(self, depth, fiber_dir=None):
        ncol = 11 if self.fibers else 4
        out = np.zeros((len(depth), ncol))
        kappa = np.zeros(len(depth))
        skin = depth < self.skin_depth
        for sel, E, nu, c2, c3 in [(skin, self.skin_E, self.skin_nu, self.skin_c2, self.skin_c3),
                                   (~skin, self.pulp_E, self.pulp_nu, self.pulp_c2, self.pulp_c3)]:
            mu, lam = lame(E, nu)
            row, kap = material_params(mu, lam, c2, c3, volumetric=self.volumetric,
                                       element_lam=self.element_lam * mu)
            out[sel, :4] = row
            kappa[sel] = kap
        if self.fibers:
            if fiber_dir is None:
                raise ValueError('fibre directions required')
            out[~skin, 4:6] = [self.radial_k1, self.radial_k2]
            out[skin, 6:8] = [self.membrane_k1, self.membrane_k2]
            out[:, 5] = np.where(out[:, 5] > 0, out[:, 5], 1.0)
            out[:, 7] = np.where(out[:, 7] > 0, out[:, 7], 1.0)
            out[:, 8:11] = fiber_dir
        if self.limit_k > 0 or self.skin_net_k1 > 0:
            out = np.hstack([out, np.tile([self.limit_j0, self.limit_k], (len(out), 1))])
        if self.skin_net_k1 > 0 or self.septa_cone_deg > 0:
            if out.shape[1] == 11:
                out = np.hstack([out, np.tile([self.limit_j0, self.limit_k], (len(out), 1))])
            net = np.zeros((len(out), 2))
            net[:, 1] = 1.0
            net[skin] = [self.skin_net_k1, self.skin_net_k2]
            out = np.hstack([out, net])
        if self.septa_cone_deg > 0:
            out = np.hstack([out, np.where(skin, 0.0, np.radians(self.septa_cone_deg))[:, None]])
        return out, kappa


def stress_free_shapes(rest, posed, tets, lo=0.05, hi=20.0):
    """Stress-free edge matrices: the LBS-posed shape wherever it is valid.

    The posed hand is stress-free by definition, so any element LBS left with a
    positive volume keeps its posed shape. Only near-inverted or inverted elements
    use their rest-pose shape rotated by the polar rotation of the posing map.
    """
    def edges(P):
        Xe = P[tets]
        return np.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)
    Dr, Dp = edges(rest), edges(posed)
    ratio = np.linalg.det(Dp) / np.linalg.det(Dr)
    bad = ~((ratio > lo) & (ratio < hi))
    Dm = Dp.copy()
    if bad.any():
        F = Dp[bad] @ np.linalg.inv(Dr[bad])
        U, _, Vt = np.linalg.svd(F)
        flip = np.linalg.det(U @ Vt) < 0
        U[flip, :, -1] *= -1
        Dm[bad] = (U @ Vt) @ Dr[bad]
    return Dm, bad


def tet_quality(nodes, tets):
    """Volume relative to a regular tet with the same longest edge (1 = regular)."""
    X = nodes[tets]
    vol = np.abs(np.linalg.det(X[:, 1:] - X[:, :1])) / 6
    lmax = np.max([np.linalg.norm(X[:, i] - X[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)], axis=0)
    return vol / (lmax ** 3 / (6 * np.sqrt(2)))


def flat_surface_caps(model, quality=0.05):
    """Nearly flat tets whose four nodes all lie on the skin or nail.

    TetGen cannot split the preserved surface, so concave regions get thin caps
    spanning surface triangles. They hold no volume but invert at the slightest
    tangential motion of a free skin node beside the rigid nail.
    """
    tets = model.tets
    on_surface = np.isin(model.node_kind[tets], [NODE_SKIN, NODE_NAIL]).all(1)
    Xe = model.nodes[tets]
    vol = np.abs(np.linalg.det(Xe[:, 1:] - Xe[:, :1])) / 6
    lmax = np.max([np.linalg.norm(Xe[:, i] - Xe[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)], axis=0)
    return on_surface & (vol / (lmax ** 3 / (6 * np.sqrt(2))) < quality)


def skin_normal_field(X, skin_faces, tets):
    """Outward skin normal at each element's closest skin point (posed frame).

    Used as the radial septum direction in the pulp (skin-to-bone) and as the
    membrane normal in the skin layer.
    """
    m = trimesh.Trimesh(X, skin_faces, process=False)
    c = X[tets].mean(1)
    _, _, tri = trimesh.proximity.closest_point(m, c)
    n = m.face_normals[tri]
    return n / np.linalg.norm(n, axis=1, keepdims=True)
