"""Copies of an optimized grasp: the folder of its optimization (joint_grasp_trace.npz, joint_grasp_trace.json) taken into another folder
or episode."""

import json
import shutil
import stat
from pathlib import Path

import numpy as np


def copy_fit(src: Path, dst: Path, src_episode: str, episode: str) -> Path:
    """Copy the folder `src` of an optimized grasp of `src_episode` to `dst`, a folder of `episode`; returns the copy's report.

    The report names the copy: its trace, its episode and, as `verified_from`, its source. A source without a report (a grasp package) gets
    one with its candidate and hand. An existing `dst` takes the source's trace and the folders it does not have."""
    (src, dst) = (Path(src), Path(dst))
    (trace, report) = (dst / "joint_grasp_trace.npz", dst / "joint_grasp_trace.json")
    if dst.exists():
        for path in (trace, report):
            path.unlink(missing_ok=True)
        shutil.copy2(src / trace.name, trace)
        for path in src.iterdir():
            if path.is_dir() and not (dst / path.name).exists():
                shutil.copytree(path, dst / path.name)
    else:
        shutil.copytree(src, dst)
    for path in (dst, *dst.rglob("*")):  # a write-protected source gives a write-protected copy
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    if (src / report.name).exists():
        record = json.loads((src / report.name).read_text(encoding="utf-8"))
    else:
        with np.load(trace, allow_pickle=True) as z:
            side = str(z["hand_side"].reshape(())) if "hand_side" in z else "right" if bool(z["hand_is_rhand"]) else "left"
        record = dict(cid=dst.name, source="grasp package", side=side)
    record.update(trace_npz=str(trace), episode=episode, verified_from=str(src))
    body = record.get("native_smplx_hand")
    if body and src_episode != episode:
        body["body_shape_source"] = str(dst.parents[2] / "stage2/manipulation_seed_motion.npz")
    report.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return report
