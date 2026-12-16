"""SMPL-X shape of every SEED actor, converted once per actor from the actor's MHR identity.

The conversion fits gendered SMPL-X betas (20) to the actor's SOMA body in the SOMA bind pose with SOMA-X's
convert_identity_parameters (tools/identity_conversion.py of the SOMA-X repository); motion never influences shape.
Table: <motion_corpus>/identities/seed_smplx.npz (actor, gender, betas, bind-pose vertex error in metres).
"""
from __future__ import annotations

import importlib.util
import os
from functools import lru_cache

import numpy as np

from fulldexart import paths


def table_path() -> str:
    return os.path.join(paths.get("motion_corpus"), "identities", "seed_smplx.npz")


@lru_cache(maxsize=1)
def _convert_identity_parameters():
    f = os.path.join(paths.get("soma_x"), "tools", "identity_conversion.py")
    spec = importlib.util.spec_from_file_location("soma_x_identity_conversion", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.convert_identity_parameters


def convert_batch(coeffs, scale, gender: str, device: str, iterations: int = 250):
    """MHR identities (N, 45) + scale parameters (N, 68) -> SMPL-X betas (N, 20), bind-pose vertex error (N,) in m."""
    from .soma_body import get_soma_layer
    src = get_soma_layer("mhr", gender, device)
    tgt = get_soma_layer("smplx", gender, device)
    res = _convert_identity_parameters()(src, tgt, np.asarray(coeffs, np.float32),
                                         source_scale_params=np.asarray(scale, np.float32),
                                         optimize_scale_params=False, iterations=iterations)
    return np.asarray(res.identity_coeffs), np.asarray(res.vertex_error)


def build_seed_smplx(actors_gender: dict, device: str = "cuda", batch: int = 64) -> dict:
    """{actor: gender} (manifest order) -> {actor: (betas, err_m, gender)}; actors are converted per gender, in
    manifest order, in batches of `batch`."""
    from .sources.seed import actor_identity
    table = {}
    for g in ("female", "male", "neutral"):
        grp = [a for a in actors_gender if actors_gender[a] == g]
        for s in range(0, len(grp), batch):
            chunk = grp[s:s + batch]
            ids = np.stack([actor_identity(a)["identity_params"].reshape(-1) for a in chunk])
            scs = np.stack([actor_identity(a)["scale_params"].reshape(-1) for a in chunk])
            betas, err = convert_batch(ids, scs, gender=g, device=device)
            for a, b, e in zip(chunk, betas, err):
                table[a] = (b.astype(np.float32), float(e), g)
            print(f"SEED actors to SMPL-X ({g}): {s + len(chunk)}/{len(grp)}", flush=True)
    return table


def save_table(table: dict):
    p = table_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    actors = list(table)
    tmp = p[:-len(".npz")] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, actor=np.array(actors), gender=np.array([table[a][2] for a in actors]),
             betas=np.stack([table[a][0] for a in actors]), err_m=np.array([table[a][1] for a in actors], np.float64))
    os.replace(tmp, p)


@lru_cache(maxsize=1)
def _table() -> dict:
    with np.load(table_path()) as z:
        return {str(a): (b, float(e)) for a, b, e in zip(z["actor"], z["betas"], z["err_m"])}


def seed_smplx_betas(actor: str) -> tuple[np.ndarray, float]:
    """-> (betas (20,) float32, bind-pose vertex error in m) of a SEED actor."""
    return _table()[actor]
