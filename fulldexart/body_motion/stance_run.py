"""The stance plan run: a standing body at the planned stance, in the form the body motion generation reads."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class _Ep:
    def __init__(self, E: Path, side: str, gender: str, dev: str = "cpu"):
        import torch
        import fulldexart.scene.floor_contact as FC
        import fulldexart.body_motion.solver_case as FS
        from fulldexart.scene.body_model import full_shape_smplx
        from fulldexart.scene.pose_refinement import body_geometry

        (self.E, self.side, self.dev) = (E, side, dev)
        (_, self._case, _) = FS._episode_case_bundle(E)
        self.floor = 0.0
        self.model = full_shape_smplx(dev, gender)
        self.betas = torch.zeros(1, self.model.num_betas, device=dev)
        with np.load(E / "stage2/manipulation_seed_motion.npz", allow_pickle=True) as z_:
            b_ = (
                np.asarray(z_["production_betas"], np.float32).reshape(-1)
                if "production_betas" in z_.files
                else np.zeros(0, np.float32)
            )
        if b_.size and np.abs(b_).max() > 0:
            self.betas[0, : min(b_.size, self.model.num_betas)] = torch.as_tensor(
                b_[: self.model.num_betas], device=dev
            )
        self.body_geometry = body_geometry
        self.sole = FC.build_sole_contacts(self.model, self.betas, dev)
        ap = np.load(E / "stage2/manipulation_seed_motion.npz", allow_pickle=True)
        import fulldexart.body_motion.episode_motion as PM

        bp = np.asarray(ap["body_pose"][0], np.float32).reshape(21, 3).copy()
        bp[PM.STANDING_LEG_JOINTS] = 0.0
        seed = dict(
            global_orient=np.asarray(ap["global_orient"][0], np.float32),
            transl=np.asarray(ap["transl"][0], np.float32).copy(),
            body_pose=bp.reshape(63),
            left_hand_pose=np.asarray(ap["left_hand_pose"][0], np.float32),
            right_hand_pose=np.asarray(ap["right_hand_pose"][0], np.float32),
        )
        (V, J) = self.fk([seed])
        seed["transl"][1] += self.floor - float(V[0, self.sole["sole_vertex_ids"].cpu().numpy(), 1].min())
        (V, J) = self.fk([seed])
        (seed["smplx_vertices"], seed["smplx_joints"]) = (V[0], J[0])
        self.seed = seed
        self.faces = np.asarray(ap["smplx_faces"])

    def fk(self, states):
        import torch

        T = lambda k: torch.tensor(
            np.stack([np.asarray(s[k], np.float32).reshape(-1) for s in states]), dtype=torch.float32, device=self.dev
        )
        prep = dict(
            model=self.model, betas=self.betas, left_hand_pose=T("left_hand_pose"), right_hand_pose=T("right_hand_pose")
        )
        with torch.no_grad():
            o = self.body_geometry(T("body_pose"), T("global_orient"), T("transl"), prep, return_verts=True)
        return (o.vertices.cpu().numpy(), o.joints[:, :127].cpu().numpy())


def runs_dir(episode_dir, cid):
    """The folder of the stance plan runs of candidate `cid`."""
    return Path(episode_dir) / "stage3/scene_stance_search/diagnostics/k2_optimizer_inspector" / "circle_01" / cid


def run(episode_dir, cid, variant="nok2_comfort", stance_json=None):
    """Writes the stance plan run of candidate `cid` (stance_json: the stance plan, by default the episode's). Returns its
    folder (stance_dir).
    """
    import fulldexart.scene.native_smplx_hand as NH
    import fulldexart.body_motion.episode_stance as SPE

    E = Path(episode_dir)
    import fulldexart.grasp_synthesis.grasp_fits as GF

    fit = GF.fit_dir(E, cid)
    tr = np.load(fit / "joint_grasp_trace.npz", allow_pickle=True)
    ctx_json = str(tr["native_smplx_hand_json"])
    ctx = json.loads(ctx_json)
    side = "right" if bool(tr["hand_is_rhand"]) else "left"
    gender = ctx.get("gender", "male")
    sj = stance_json or E / "stage3/stance_comfort" / cid / "stance_comfort.json"
    plan = json.loads(Path(sj).read_text(encoding="utf-8"))
    cp = plan.get("chosen_plan") or {}
    st = cp.get("start") or plan["best_whole_opening"]
    (xy, hd) = (np.asarray(st["pelvis_xy"], float), float(np.radians(st["heading_deg"])))
    e = _Ep(E, side, gender)
    hp_act = np.asarray(tr["hand_pose"][-1], np.float64) - NH.pose_mean(ctx, side).numpy()
    body = SPE._standing_at(e, xy, hd, hp_act)
    out = runs_dir(E, cid) / variant
    out.mkdir(parents=True, exist_ok=True)
    for tag in ("closed", "open"):
        np.savez_compressed(
            out / f"trace_states.{tag}_full.npz",
            optimization_event=np.array(["standing_at_planned_stance"]),
            global_orient=np.asarray(body["global_orient"], np.float32)[None],
            transl=np.asarray(body["transl"], np.float32)[None],
            body_pose=np.asarray(body["body_pose"], np.float32).reshape(1, 63),
            left_hand_pose=np.asarray(body["left_hand_pose"], np.float32).reshape(1, 45),
            right_hand_pose=np.asarray(body["right_hand_pose"], np.float32).reshape(1, 45),
            smplx_joints=np.asarray(body["smplx_joints"], np.float32)[None],
            smplx_vertices=np.asarray(body["smplx_vertices"], np.float32)[None],
            smplx_faces=e.faces.astype(np.int32),
            native_smplx_hand_json=np.array(ctx_json),
            active_side=np.array(side),
            production_betas=np.pad(e.betas[0].cpu().numpy().astype(np.float32), (0, max(0, 300 - e.betas.shape[1])))[
                :300
            ],
            coord_system=np.array("right_handed_yup_v1"),
            backend=np.array("stance_plan_run"),
        )
    (out / "stub.json").write_text(
        json.dumps(
            dict(
                kind="stance_plan_run",
                episode=E.name,
                cid=cid,
                side=side,
                gender=gender,
                stance=dict(pelvis_xy=xy.tolist(), heading_deg=float(st["heading_deg"])),
                stance_json=str(sj),
                fit=str(fit),
                note="the standing body at the planned stance, with the finger pose of the optimized grasp",
            ),
            indent=1,
        ), encoding="utf-8"
    )
    return dict(status="ok", stance_dir=str(out))
