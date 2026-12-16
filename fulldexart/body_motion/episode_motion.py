"""The episode of a body motion: scene, body, part motion and the standing poses before and after, in the frame of the
solver.
"""

import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import fulldexart.body_motion.part_motion as PT
from fulldexart.body_motion.part_motion import FOOT_JOINTS, RX, last_state, resample_transforms

ARM_SLOTS = {"right": [13, 16, 18, 20], "left": [12, 15, 17, 19]}
WRIST_JOINT = {"right": 21, "left": 20}
STANDING_LEG_JOINTS = [0, 1, 3, 4, 6, 7, 9, 10]


class Episode(PT.Episode):
    """One episode for body motion generation, from its stance plan run.

    articulation: the part motion to follow (default: the episode's); whole_carry: the whole object moves with the
    hand; deterministic: the self-penetration's gradient is summed in a fixed order on the GPU.
    """

    def __init__(self, stance_dir, dev, prior, articulation=None, whole_carry=False, deterministic=True):
        import fulldexart.body_motion.solver_case as FS
        import fulldexart.scene.floor_contact as FC
        from fulldexart.scene.body_model import full_shape_smplx
        from fulldexart.scene.episode_object import part_frames
        from fulldexart.scene.episode_object import reference_transform
        from fulldexart.scene.pose_refinement import body_geometry
        from fulldexart.priors.models.fk import FK
        from fulldexart.scene.body_model import mano_smplx_vertex_ids as _mano_smplx_vertex_ids

        stance_dir = Path(stance_dir).resolve()
        (self.run, self.base, self.dev) = (stance_dir.name, stance_dir.parent, dev)
        self.articulation = Path(articulation).resolve() if articulation else None
        (self.whole_carry, self.deterministic, self.leg_fill) = (bool(whole_carry), bool(deterministic), None)
        (self.grasp, seed) = (stance_dir.parent.name, stance_dir.parent.parent.name)
        self.E = stance_dir.parents[6] if stance_dir.parents[5].name == "stage3" else None
        if self.E is None or not (self.E / "scenario.json").exists():
            raise ValueError(
                f"{stance_dir} is not <episode>/stage3/scene_stance_search/diagnostics/k2_optimizer_inspector/<seed>/<grasp>/<variant>"
            )
        self.key = f"{self.E.name}:{seed}:{self.grasp}:{self.run}"
        (_, self.case, _) = FS._episode_case_bundle(self.E)
        self.floor = 0.0
        self.K = []
        for tag in ("closed", "open"):
            (s, z) = last_state(stance_dir, tag)
            self.K.append(s)
        self.zmeta = z
        self.faces = np.asarray(z["smplx_faces"])
        hand_json = json.loads(str(z["native_smplx_hand_json"]))
        self.gender = hand_json.get("gender", "male")
        self.side = (
            str(z["active_side"]) if "active_side" in z.files else "left" if self.grasp.endswith("__left") else "right"
        )
        (self.slots, self.wrist_joint) = (ARM_SLOTS[self.side], WRIST_JOINT[self.side])
        self.rid = np.asarray(_mano_smplx_vertex_ids(self.side))
        self.model = full_shape_smplx(dev, self.gender)
        self.betas_np = np.asarray(z["production_betas"], np.float32)
        self.betas = torch.tensor(self.betas_np, device=dev).reshape(1, -1)[:, : self.model.num_betas]
        self.body_geometry = body_geometry
        self.sole = FC.build_sole_contacts(self.model, self.betas, dev)
        (Ts, self.art) = part_frames(self.E, art_json=PT.episode_articulation_json(self.E, self.articulation))
        self.art_frames = list(self.art["frames"])
        if len(Ts) % 2 == 0:
            n2 = len(Ts) + 1
            Ts = resample_transforms(Ts, n2)
            local = resample_transforms(np.array([f["transform_local_yup"] for f in self.art_frames], np.float64), n2)
            vals = np.interp(
                np.linspace(0, len(self.art_frames) - 1, n2),
                np.arange(len(self.art_frames)),
                [float(f.get("value", 0.0)) for f in self.art_frames],
            )
            self.art_frames = [
                dict(frame=k, value=float(v), transform_local_yup=L.tolist())
                for (k, (v, L)) in enumerate(zip(vals, local))
            ]
        self.M = np.array([T @ np.linalg.inv(reference_transform(self.E, self.art, Ts)) for T in Ts])
        self.n_art = len(Ts)
        ap = np.load(self.E / "stage2/manipulation_seed_motion.npz", allow_pickle=True)
        bp = np.asarray(ap["body_pose"][0], np.float32).reshape(21, 3).copy()
        bp[STANDING_LEG_JOINTS] = 0.0
        seed_state = dict(
            global_orient=np.asarray(ap["global_orient"][0], np.float32),
            transl=np.asarray(ap["transl"][0], np.float32).copy(),
            body_pose=bp.reshape(63),
            left_hand_pose=np.asarray(ap["left_hand_pose"][0], np.float32),
            right_hand_pose=np.asarray(ap["right_hand_pose"][0], np.float32),
        )
        (V, J) = self.fk([seed_state])
        seed_state["transl"][1] += self.floor - float(V[0, self.sole["sole_vertex_ids"].cpu().numpy(), 1].min())
        (V, J) = self.fk([seed_state])
        (seed_state["smplx_vertices"], seed_state["smplx_joints"]) = (V[0], J[0])
        self.seed = seed_state
        self.stand_open = self.placed_like(seed_state, self.K[1])
        with torch.no_grad():
            z0 = torch.zeros(1, 63, device=dev)
            self.J0rest = (
                self.body_geometry(
                    z0,
                    torch.zeros(1, 3, device=dev),
                    torch.zeros(1, 3, device=dev),
                    dict(model=self.model, betas=self.betas),
                )
                .joints[0, 0]
                .cpu()
                .numpy()
            )
        self.ctx = prior.proportions_from_smplx(self.betas_np[None, :10], gender=self.gender)[0].cpu().numpy()
        self.nfk = FK("cpu")
        ds = []
        for s in (self.seed, *self.K):
            Jn = self.neutral_joints(s["global_orient"], s["body_pose"], self.to_z(s["smplx_joints"][0]))
            ds.append(float(Jn[FOOT_JOINTS, 2].min() - self.to_z(s["smplx_joints"][FOOT_JOINTS])[:, 2].min()))
        self.d_by_keyframe = ds
        (self.d_seed, self.d_closed, self.d_open) = ds
        self.d_stand_open = self.d_seed
        tr = np.load(self.E / f"stage3/grasp_joint_optimization/{self.grasp}/joint_grasp_trace.npz")
        pins = np.unique(tr["hand_faces"][tr["contact_faces"]])
        self.escape = []
        for s in self.K:
            u = s["smplx_joints"][self.wrist_joint] - s["smplx_vertices"][self.rid[pins]].mean(0)
            self.escape.append(u / np.linalg.norm(u))

    def neutral_wrist(self, s, d):
        ps = self.prior_state(s, d)
        (Jn, Gn) = self.neutral_joints(s["global_orient"], s["body_pose"], ps["pelvis"], rotations=True)
        return (Jn[self.wrist_joint], Gn[self.wrist_joint])

    def hand_path_targets(self, path):
        from fulldexart.scene.episode_frame import world_to_solver

        z = np.load(path)
        W = world_to_solver(self.E)
        Wi = np.linalg.inv(W)
        Gs = np.array([W @ np.asarray(g, float) @ Wi for g in z["G"]])
        prog = getattr(self, "path_progress", None)
        (idx_, mode_) = PT.part_state_path_index(
            [float(f_.get("value", 0.0)) for f_ in self.art_frames[: self.n_art]],
            z,
            progress=prog,
            prefix=PT.art_is_prefix(getattr(self, "art", None)),
        )
        piv_ = (W @ np.r_[np.asarray(z["deformed"][0], np.float64).mean(0), 1.0])[:3] if "deformed" in z.files else None
        if mode_ != "uniform" and len(idx_) == self.n_art:
            Gs = _sample_T_at(Gs, idx_, pivot=piv_)
        elif len(Gs) != self.n_art:
            Gs = resample_transforms(Gs, self.n_art, pivot=piv_)
        (p_c, R_c) = self.neutral_wrist(self.K[0], self.d_closed)
        lead = int(getattr(self, "hand_lead", 0) or 0)
        (P, Rm) = ([], [])
        for t in range(self.n_art):
            w = t / max(self.n_art - 1, 1)
            dt = (1 - w) * self.d_closed + w * self.d_open
            tl = min(t + lead, self.n_art - 1)
            P.append(self.carry(Gs[tl], p_c, self.d_closed, dt))
            Rm.append((RX * R.from_matrix(Gs[tl][:3, :3]) * RX.inv()).as_matrix() @ R_c)
        return (np.array(P), np.array(Rm))

    def wrist_prompt(self, frames, P, Rm):
        other = "left" if self.side == "right" else "right"
        return {
            "frames": list(frames),
            self.side: np.asarray(P),
            f"{self.side}_rot": np.asarray(Rm),
            other: None,
            f"{other}_rot": None,
        }

    def approach_targets(self, k, F, n=6, dist=0.06, reach=True):
        (s, d) = (self.K[0], self.d_closed) if reach else (self.K[1], self.d_open)
        (p, G) = self.neutral_wrist(s, d)
        u = self.escape[0 if reach else 1]
        uz = np.array([u[0], -u[2], u[1]])
        frames = list(range(F - 1 - n, F - 1)) if reach else list(range(1, n + 1))
        amount = [(F - 1 - f) / n for f in frames] if reach else [f / n for f in frames]
        return self.wrist_prompt(frames, [p + dist * w * uz for w in amount], np.repeat(G[None], len(frames), 0))


def _sample_T_at(mats, ks, pivot=None):
    from scipy.spatial.transform import Rotation as R_, Slerp as Slerp_

    mats = np.asarray(mats, np.float64)
    k = len(mats)
    ks = np.clip(np.asarray(ks, np.float64), 0.0, k - 1)
    rots = Slerp_(np.arange(k), R_.from_matrix(mats[:, :3, :3]))(ks).as_matrix()
    trans = np.stack([np.interp(ks, np.arange(k), mats[:, i, 3]) for i in range(3)], 1)
    trans = PT._pivot_translation(mats, ks, rots, trans, pivot)
    out = np.tile(np.eye(4), (len(ks), 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = trans
    return out


def build_barriers(ep):
    import fulldexart.body_motion.arm_anatomy as SPS
    from fulldexart.scene.moving_part_barrier import MovingPartBarrier, StaticTaskObjectBarrier

    mv = MovingPartBarrier(
        ep.case,
        ep.model,
        ep.betas,
        ep.side,
        ep.n_art,
        device=ep.dev,
        state_path=ep.case["articulation"],
        vertices_per_part=SPS.COLLISION_VERTICES_PER_PART,
    )
    fo = StaticTaskObjectBarrier(
        ep.case,
        ep.model,
        ep.betas,
        ep.side,
        device=ep.dev,
        excluded_pids=mv.samples["affected_pids_source"],
        vertices_per_part=SPS.COLLISION_VERTICES_PER_PART,
        whole_carry=ep.whole_carry,
    )
    fo.margin_m = 0.0
    return (mv, fo)


def prefill_audit(e, out, wrists, side):
    go = torch.tensor(np.asarray(out["global_orient"], np.float32))
    bp = torch.tensor(np.asarray(out["body_pose"], np.float32).reshape(-1, 21, 3))
    with torch.no_grad():
        J = e.nfk(go, bp).numpy() + np.asarray(out["pelvis"], np.float32)[:, None]
    frames = list(wrists["frames"])
    miss = np.linalg.norm(J[frames, WRIST_JOINT[side]] - np.asarray(wrists[side], np.float32), axis=-1) * 1000
    speed = np.linalg.norm(np.diff(J, axis=0), axis=-1).mean(1) * 30.0
    med = float(np.median(speed)) + 1e-06
    return dict(
        wrist_targets=len(frames),
        wrist_unreachable=int((miss > 5.0).sum()),
        wrist_miss_max_mm=float(miss.max()),
        into_B_speed_ratio=float(speed[-3:].max() / med),
        into_B_speed_mps=float(speed[-3:].max()),
        median_speed_mps=med,
    )
