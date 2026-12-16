"""The motion prior's own output of a run on the neutral body, and the foot sliding of each stage (prior, retargeted,
final).
"""

from fulldexart.body_motion.part_motion import RX, to_subject
import json
import shutil
from pathlib import Path
import numpy as np
import torch

CONTACT_M = 0.03
FOOT_JOINTS = {"left": (7, 10), "right": (8, 11)}


def foot_slide(J, segments):
    out = {}
    for name, (a, b) in segments.items():
        row = {}
        for side, joints in FOOT_JOINTS.items():
            (speeds, slide) = ([], 0.0)
            for j in joints:
                p = J[a : b + 1, j]
                low = p[:, 1] <= J[:, j, 1].min() + CONTACT_M
                step = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)
                contact = low[1:] & low[:-1]
                speeds += list(step[contact] * 30.0 * 100)
                slide += float(step[contact].sum() * 100)
            sp = np.asarray(speeds) if speeds else np.zeros(1)
            row[side] = dict(
                median_cm_s=round(float(np.median(sp)), 2),
                p95_cm_s=round(float(np.percentile(sp, 95)), 2),
                max_cm_s=round(float(sp.max()), 2),
                slide_cm=round(slide / len(joints), 2),
                contact_frames=int(len(speeds) // len(joints)),
            )
        out[name] = row
    return out


def pelvis_travel(J, segments):
    return {
        name: round(float(np.linalg.norm((J[b, 0] - J[a, 0])[[0, 2]]) * 100), 1) for (name, (a, b)) in segments.items()
    }


def process(run, dev, prior, articulation=None):
    """Writes the foot sliding of a run and the prior's own output on the neutral body into the run's folder (articulation:
    the part motion the run followed, by default the episode's).
    """
    import fulldexart.body_motion.episode_motion as PM

    run = Path(run)
    report = json.loads((run / "prior_motion_report.json").read_text(encoding="utf-8"))
    seq = {k: np.asarray(v, np.float32) for (k, v) in report["prior_sequence"].items()}
    final = dict(np.load(run / "manipulation_motion_full.npz", allow_pickle=True))
    stance_dir = Path(report["stance_dir"])
    e = PM.Episode(stance_dir, dev, prior, articulation=articulation)
    F = len(seq["global_orient"])
    segments = {k: tuple(v) for (k, v) in report["segments"].items()}
    (m0, m1) = segments["manipulation"]
    (lh, rh) = (np.asarray(final["left_hand_pose"], np.float32), np.asarray(final["right_hand_pose"], np.float32))
    if report.get("dvec") is not None:
        dvec = np.asarray(report["dvec"], float)
    else:
        (Fr, Fm) = (m0 + 1, m1 - m0 + 1)
        dvec = np.concatenate(
            [
                np.linspace(e.d_seed, e.d_closed, Fr),
                np.linspace(e.d_closed, e.d_open, Fm)[1:],
                np.linspace(e.d_open, e.d_stand_open, F - m1)[1:],
            ]
        )
    import smplx
    from fulldexart.priors.models.paths import smplx_file

    neutral = (
        smplx.create(
            str(smplx_file("neutral")), model_type="smplx", gender="neutral", num_betas=10, use_pca=False, batch_size=1
        )
        .to(dev)
        .eval()
    )
    nb = torch.zeros(1, neutral.num_betas, device=dev)
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    with torch.no_grad():
        j0 = (
            e.body_geometry(
                torch.zeros(1, 63, device=dev),
                torch.zeros(1, 3, device=dev),
                torch.zeros(1, 3, device=dev),
                dict(model=neutral, betas=nb),
            )
            .joints[0, 0]
            .cpu()
            .numpy()
        )
    go_y = (RX.inv() * PM.R.from_rotvec(seq["global_orient"].astype(np.float64))).as_rotvec().astype(np.float32)
    bp = seq["body_pose"].reshape(F, 63).astype(np.float32)
    tl_raw = (e.to_y(seq["pelvis"].astype(np.float64)) - j0[None]).astype(np.float32)
    with torch.no_grad():
        o = e.body_geometry(
            T(bp),
            T(go_y),
            T(tl_raw),
            dict(model=neutral, betas=nb, left_hand_pose=T(lh), right_hand_pose=T(rh)),
            return_verts=True,
        )
    (V_raw, J_raw) = (o.vertices.cpu().numpy(), o.joints[:, :127].cpu().numpy())
    (go_t, bp_t, tl_t) = to_subject(e, seq, dvec)
    (_, J_t) = e.fk(
        [
            dict(global_orient=go_t[f], body_pose=bp_t[f], transl=tl_t[f], left_hand_pose=lh[f], right_hand_pose=rh[f])
            for f in range(F)
        ]
    )
    J_final = np.asarray(final["smplx_joints"])
    audit = dict(
        run=str(run),
        contact_threshold_m=CONTACT_M,
        segments=segments,
        floor_y=float(e.floor),
        foot_slide=dict(
            raw=foot_slide(J_raw, segments), retarget=foot_slide(J_t, segments), final=foot_slide(J_final, segments)
        ),
        pelvis_travel_cm=dict(raw=pelvis_travel(J_raw, segments), final=pelvis_travel(J_final, segments)),
        lowest_foot_y_m=dict(
            raw=float(J_raw[:, [7, 8, 10, 11], 1].min()),
            retarget=float(J_t[:, [7, 8, 10, 11], 1].min()),
            final=float(J_final[:, [7, 8, 10, 11], 1].min()),
        ),
        prefill_audit=report.get("prefill_audit"),
    )
    (run / "foot_slide_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    out = run / "prior_output"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / "manipulation_motion_full.npz",
        body_pose=bp,
        global_orient=go_y,
        transl=tl_raw,
        left_hand_pose=lh,
        right_hand_pose=rh,
        smplx_vertices=V_raw.astype(np.float32),
        smplx_joints=J_raw.astype(np.float32),
        smplx_faces=final["smplx_faces"],
        smplx_frame_ids=np.arange(F, dtype=np.int32),
        fps=np.float32(30.0),
        coord_system=np.array("right_handed_yup_v1"),
        backend=np.array("motion_prior_raw"),
        production_betas=np.zeros(neutral.num_betas, np.float32),
        native_smplx_hand_json=final["native_smplx_hand_json"],
        active_side=final["active_side"],
        segment_boundaries_json=final["segment_boundaries_json"],
        keyframe_run=final["keyframe_run"],
        body_model=np.array("smplx_neutral_betas0"),
    )
    shutil.copy(run / "articulation_state.timeline.json", out / "articulation_state.timeline.json")
    (out / "prior_motion_report.json").write_text(
        json.dumps(
            dict(
                report,
                generator=report.get("generator", "") + " -- raw output of the motion prior on the neutral body",
                raw_of=str(run),
                foot_slide=audit["foot_slide"]["raw"],
                summary=dict(
                    **{"post-processing": "none (the motion prior's own output on the neutral body)"},
                    **{
                        f"foot slide {k} (cm, L/R)": f"{v['left']['slide_cm']}/{v['right']['slide_cm']}"
                        for (k, v) in audit["foot_slide"]["raw"].items()
                    },
                ),
            ),
            indent=1,
        ), encoding="utf-8"
    )
    return audit
