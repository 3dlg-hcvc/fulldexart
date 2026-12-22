"""Clearance from everything but the grasped part.

The non-target contact field is built from the object without the episode's feature part, and for a door handle the
feature part is the door link: the door itself is missing from it, so points inside the door next to the handle read as
outside. OtherContact is a drop-in for NonTargetContact (same margin, report, loss; .field.signed_distance) for everything
but the grasped part: the door, the body and every other part stay, the handle goes.
  - the rest's faces: the whole-object faces of the grasp optimization that do not lie on the grasped part (their vertices,
    edge midpoints and centroid all within PART_TOL of it); faces of the door that merely touch the handle stay. Vertices
    alone are not enough: a door front triangulated through the handle posts' footprints has triangles with all three
    corners on the footprints that span the door between the posts, right behind the bar; dropping them would open a hole
    in the door where wrapping fingers go;
  - inside the rest: where the whole object's own field says inside, the part's generalized winding number says the point
    is not in the part, and either the rest's faces are at least as near as the part's or the point is deeper than the
    field's resolution (whole < -its pitch). A grid of the rest's faces cannot be used: removing the handle opens a hole in
    the door's shell where it was attached, and the grid's flood fill then calls the door's inside outside;
  - value: outside, the exact distance to the rest's faces; inside, minus the exact distance to the nearest face of the
    object (the rest's or the part's: behind a handle that is a patch of the door's surface, the door's depth is measured
    to that patch).
Resolution guard: the whole field is a 1.5 mm flood-filled grid, and within a voxel of the part it reads slightly inside on
the part's outer side. Within that voxel the nearer body's faces decide; deeper, the field's sign is trusted.
Values only (no gradient): the grasp placement reads clearances, it does not optimize through them.
"""
import numpy as np
import torch

from fulldexart.scene.non_target_contact import NonTargetContact, policy

PART_TOL = 3e-4          # a whole-object face lies on the grasped part when all its vertices are this close to it


def _scene(V, F, c):
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene(nthreads=torch.get_num_threads())
    s.add_triangles(o3d.core.Tensor((np.asarray(V, float) - c).astype(np.float32)), o3d.core.Tensor(np.asarray(F).astype(np.uint32)))
    return s


class OtherField:
    def __init__(self, V, F, whole, part, device):
        self.c = V.mean(0)
        self.scene = _scene(V, F, self.c)
        self.whole, self.device = whole, device
        self.PV, self.PF = np.asarray(part.vertices, float), np.asarray(part.faces, np.int64)
        self.triangles = torch.as_tensor(self.PV[self.PF], device=device, dtype=torch.float32)
        self.part_scene = _scene(self.PV, self.PF, self.c)
        # the whole field's resolution where the hand is: its refined box's pitch (1.5 mm), else the coarse pitch
        self.blur = float((getattr(whole, 'info', None) or {}).get('refined_pitch_m') or 0.004)

    def signed_distance(self, P):
        import open3d as o3d
        from fulldexart.grasp_synthesis.winding import inside
        Pt = P if torch.is_tensor(P) else torch.as_tensor(np.asarray(P), dtype=torch.float32, device=self.device)
        X = Pt.detach().reshape(-1, 3).cpu().numpy().astype(float)
        d = self.scene.compute_distance(o3d.core.Tensor((X - self.c).astype(np.float32)), nthreads=torch.get_num_threads()).numpy().astype(float)
        with torch.no_grad():
            w = self.whole.signed_distance(Pt.detach().reshape(-1, 3).to(self.device)).reshape(-1).cpu().numpy().astype(float)
        out = d.copy()
        idx = np.flatnonzero(w < 0)
        if len(idx):
            dp = self.part_scene.compute_distance(o3d.core.Tensor((X[idx] - self.c).astype(np.float32)), nthreads=torch.get_num_threads()).numpy().astype(float)
            keep = (d[idx] <= dp) | (w[idx] < -self.blur)
            if keep.any():
                k = np.flatnonzero(keep)
                points = torch.as_tensor(X[idx[k]], device=self.device, dtype=torch.float32)
                chunk = max(64, 20_000_000 // max(len(self.PF), 1))
                in_part = inside(points, self.triangles, chunk, unsigned=True).cpu().numpy()
                k = k[~in_part]
                out[idx[k]] = -np.minimum(d[idx[k]], dp[k])
        return torch.as_tensor(out, dtype=torch.float32, device=Pt.device)


class OtherContact(NonTargetContact):
    def __init__(self, episode, part, whole, device, output=None, focus=None, focus_radius=None):
        """`part`: the grasped part (trimesh); `whole`: the whole-object field of the grasp optimization (with .vertices /
        .faces / .signed_distance). `output` / `focus` are accepted for NonTargetContact's signature."""
        import open3d as o3d
        self.margin = policy(episode)
        V = np.asarray(whole.vertices, float); F = np.asarray(whole.faces, np.int64)
        c = np.asarray(part.vertices, float).mean(0)
        scene = o3d.t.geometry.RaycastingScene(nthreads=torch.get_num_threads())
        scene.add_triangles(o3d.core.Tensor((np.asarray(part.vertices, float) - c).astype(np.float32)),
                            o3d.core.Tensor(np.asarray(part.faces).astype(np.uint32)))
        tri = V[F]                                       # each face's vertices, centroid and edge midpoints
        probes = np.concatenate([tri, tri.mean(1, keepdims=True), 0.5 * (tri + tri[:, [1, 2, 0]])], 1)
        dv = scene.compute_distance(o3d.core.Tensor((probes.reshape(-1, 3) - c).astype(np.float32)), nthreads=torch.get_num_threads()).numpy().reshape(len(F), -1)
        on_part = (dv <= PART_TOL).all(1)
        self.removed_faces = int(on_part.sum())
        self.field = OtherField(V, F[~on_part], whole, part, device) if (~on_part).any() else None
