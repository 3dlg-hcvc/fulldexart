"""SOMA body of the SEED data (SOMA-X layer, 18056 vertices, 77 joints) and its surface map into SMPL-X topology.

Poses are (T, 77, 3) axis-angle relative to the SOMA T-pose; transl is the Hips world position. Identity backends:
'mhr' (the SEED actors) and 'smplx' (gendered SMPL-X shapes, used for the identity conversion).

The surface map M (10475, 18056) places every SMPL-X vertex on the SOMA surface (barycentric closest point on SOMA-X's
SMPLX/SOMA_wrap.obj, the SOMA topology lying on the SMPL-X base body), so that SMPL-X landmarks and vertex targets can be
measured on a SOMA mesh: verts_smplx_like = M @ verts_soma.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import torch

from fulldexart import paths

_LAYERS: dict = {}


def soma_assets() -> str:
    return os.path.join(paths.get("soma_x"), "assets")


def get_soma_layer(identity_model_type: str = "mhr", gender: str = "neutral", device: str = "cuda"):
    """Cached SOMALayer (mid level of detail)."""
    from soma import SOMALayer
    g = gender if gender in ("male", "female") else "neutral"
    key = (identity_model_type, g if identity_model_type == "smplx" else None, str(device))
    if key not in _LAYERS:
        kw = {}
        if identity_model_type == "smplx":
            kw["identity_model_kwargs"] = {"model_path": os.path.join(paths.get("smplx_models"), f"SMPLX_{g.upper()}.npz"),
                                           "num_betas": 20}
        _LAYERS[key] = SOMALayer(soma_assets(), identity_model_type=identity_model_type,
                                 device=device, mode="warp", lod="mid", **kw)
    return _LAYERS[key]


class SomaBody:
    def __init__(self, identity_model_type="mhr", gender="neutral", device="cuda"):
        self.layer = get_soma_layer(identity_model_type, gender, device)
        self.device = torch.device(device)
        self._ident_key = None

    @torch.no_grad()
    def prepare(self, identity_coeffs, scale_params=None):
        ic = torch.as_tensor(np.asarray(identity_coeffs, np.float32).reshape(1, -1), device=self.device)
        key = (ic.cpu().numpy().tobytes(), None if scale_params is None else np.asarray(scale_params).tobytes())
        if key == self._ident_key:
            return
        kw = {}
        if scale_params is not None:
            kw["scale_params"] = torch.as_tensor(np.asarray(scale_params, np.float32).reshape(1, -1), device=self.device)
        self.layer.prepare_identity(ic, **kw)
        self._ident_key = key

    @torch.no_grad()
    def forward(self, poses, transl, chunk: int = 384):
        """-> vertices (T, 18056, 3), joints, on the device."""
        poses = torch.as_tensor(np.asarray(poses, np.float32), device=self.device)
        transl = torch.as_tensor(np.asarray(transl, np.float32), device=self.device)
        rot = poses.shape[-1] == 3 and poses.ndim == 3
        Vs, Js = [], []
        for s in range(0, poses.shape[0], chunk):
            o = self.layer.pose(poses[s:s + chunk].contiguous(), transl=transl[s:s + chunk].contiguous(),
                                pose2rot=rot, fk_only=False)
            Vs.append(o["vertices"])
            Js.append(o["joints"])
        return torch.cat(Vs), torch.cat(Js)


# ------------------------------------------------------------------ surface map into SMPL-X topology

def _load_obj(path):
    """OBJ reader that keeps the file's vertex order; polygons are fan-triangulated."""
    V, F = [], []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                F.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def barycentric_map(query: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """(Q, N) matrix: each query point = barycentric combination of the vertices of its closest triangle."""
    import trimesh
    mesh = trimesh.Trimesh(verts, faces, process=False)
    pts, _, tri = trimesh.proximity.closest_point(mesh, query)
    bc = trimesh.triangles.points_to_barycentric(mesh.triangles[tri], pts)
    bc = np.clip(bc, 0, None)
    bc /= bc.sum(1, keepdims=True)
    rows = np.repeat(np.arange(len(query)), 3)
    return sp.csr_matrix((bc.reshape(-1), (rows, faces[tri].reshape(-1))), shape=(len(query), len(verts)))


@lru_cache(maxsize=1)
def smplx_from_soma() -> sp.csr_matrix:
    """(10475, 18056): each SMPL-X base-body vertex on the SOMA wrap of the SMPL-X body."""
    a = soma_assets()
    v_smplx, _ = _load_obj(os.path.join(a, "SMPLX", "base_body.obj"))
    v_wrap, _ = _load_obj(os.path.join(a, "SMPLX", "SOMA_wrap.obj"))
    tri = np.load(os.path.join(a, "SOMA_neutral.npz"))["triangles"].astype(np.int64)
    return barycentric_map(v_smplx, v_wrap, tri).tocsr()


@lru_cache(maxsize=None)
def _surface_map(device: str) -> torch.Tensor:
    M = smplx_from_soma().tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape,
                                   device=device).coalesce()


def to_smplx_topology(V: torch.Tensor) -> torch.Tensor:
    """(T, 18056, 3) SOMA vertices -> (T, 10475, 3) through the surface map."""
    M = _surface_map(str(V.device))
    T, N, _ = V.shape
    X = V.float().permute(1, 0, 2).reshape(N, T * 3)
    return torch.sparse.mm(M, X).reshape(-1, T, 3).permute(1, 0, 2)


@lru_cache(maxsize=None)
def _landmark_matrix(device: str) -> torch.Tensor:
    """(L, 18056): the SMPL-X landmarks (smplx_body.landmark_regressor) measured on the SOMA surface."""
    from fulldexart.priors.models.smplx_body import landmark_regressor
    A = np.asarray((smplx_from_soma().T @ landmark_regressor().T).T, np.float32)
    return torch.from_numpy(A).to(device)


def landmarks(V: torch.Tensor) -> np.ndarray:
    """(T, 18056, 3) SOMA vertices -> (T, L, 3) landmarks."""
    A = _landmark_matrix(str(V.device))
    return torch.einsum("lv,tvc->tlc", A, V.float()).cpu().numpy()
