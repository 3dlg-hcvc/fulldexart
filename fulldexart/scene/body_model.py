"""Body and hand models: SMPL-X with its full shape space and the MANO vertices embedded in SMPL-X.

The model files come from configs/paths.yaml: `smplx_models` (SMPLX_<GENDER>.npz) and `mano_smplx_vertex_ids`
(MANO_SMPLX_vertex_ids.pkl, from the SMPL-X website).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from fulldexart import paths

MANO_SMPLX_CORRESPONDENCE_SHA256 = "e5abe70b6574de25470475091e8008314a5b90127eb48c3e63bfa0adf8c04dcf"

# loaded once per process (and device / gender)
_SMPLX_SHAPE_MODEL_BY_DEVICE = {}
_MANO_SMPLX_VERTEX_IDS = None


def smplx_model_file(gender: str = "neutral") -> Path:
    """The SMPL-X model file of `gender` (neutral, male or female)."""
    return Path(paths.get("smplx_models")) / f"SMPLX_{str(gender).upper()}.npz"


def mano_smplx_vertex_ids(side="left"):
    """The SMPL-X vertex of each of the 778 MANO vertices of the left or right hand.

    The correspondence is model data, not a nearest-neighbour association: the file is checked against its published
    checksum before it is unpickled, and each hand must map to 778 distinct SMPL-X vertices.
    """
    global _MANO_SMPLX_VERTEX_IDS
    if _MANO_SMPLX_VERTEX_IDS is None:
        import pickle

        payload = Path(paths.get("mano_smplx_vertex_ids")).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != MANO_SMPLX_CORRESPONDENCE_SHA256:
            raise RuntimeError(f"unexpected MANO-SMPL-X correspondence checksum: {digest}")
        data = pickle.loads(payload, encoding="latin1")
        checked = {}
        for name in ("left_hand", "right_hand"):
            ids = np.asarray(data[name], dtype=np.int64).reshape(-1)
            if len(ids) != 778 or len(np.unique(ids)) != 778:
                raise RuntimeError(f"invalid {name} MANO-SMPL-X correspondence")
            checked[name] = ids
        _MANO_SMPLX_VERTEX_IDS = checked
    key = "left_hand" if str(side).lower().startswith("left") else "right_hand"
    return _MANO_SMPLX_VERTEX_IDS[key].copy()


def full_shape_smplx(device, gender="male"):
    """SMPL-X with its complete 300-dimensional joint body and hand shape space, for one pose at a time (smplx builds the
    batch size into the model), on `device` (the CPU when no GPU is available)."""
    import smplx
    import torch

    from fulldexart.scene.grasp import pin_kinematic_tree_to_host

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    key = (str(dev), str(gender), 1)
    if key not in _SMPLX_SHAPE_MODEL_BY_DEVICE:
        shape_model = (
            smplx.create(
                str(smplx_model_file(gender)),
                model_type="smplx",
                gender=str(gender),
                num_betas=300,
                use_pca=False,
                batch_size=1,
            )
            .to(dev)
            .eval()
        )
        pin_kinematic_tree_to_host(shape_model)
        for parameter in shape_model.parameters():
            parameter.requires_grad_(False)
        _SMPLX_SHAPE_MODEL_BY_DEVICE[key] = shape_model
    return _SMPLX_SHAPE_MODEL_BY_DEVICE[key]
