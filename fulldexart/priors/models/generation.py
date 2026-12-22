"""The motion prior's inference API (plan model + decoder): body motion generation between key poses.

    from fulldexart.priors.models.generation import HandPromptedGenerator
    gen = HandPromptedGenerator.load_prefill(device="cuda")
    outs = gen.generate_prefill([{"A": A, "B": B, "ctx": ctx,
                                  "wrists": {"frames": [...], "left": (n,3) or None, "right": (n,3) or None,
                                             "left_rot": optional (n,3) rotvec / (n,3,3) world hand orientation,
                                             "right_rot": ...},
                                  "pelvis": {"frames": [...], "xy": (n,2), "height": (n,), "heading": (n,)}}],
                                num_frames=61, plan="plan")
    outs[0]["global_orient"] (F,3), outs[0]["body_pose"] (F,21,3), outs[0]["pelvis"] (F,3)   # 30 Hz, A .. B inclusive

generate_prefill writes every condition into the decoder's own state (decoder.EEBridgePrior): the key poses, the
wrist positions and orientations, the pelvis and the other window keys, and with plan= the plan of each 61-frame window
(the trajectories of the pelvis, wrists and ankles from the plan model, plan_model).  The decoder, an any-order model,
draws the frames in the order set by `order` (frames with conditions first), each given its conditions and the frames
drawn before it, then redraws every frame given all the others (Gibbs sweeps).  The prescribed quantities come out
exact wherever they are reachable, with no optimisation and no low-pass.

Conventions: the data world, Z up, floor at z = 0, metres, 30 Hz.  A / B: dicts with global_orient (3,), body_pose
(21,3) raw SMPL-X axis-angle, pelvis (3,) world position of the pelvis joint.  Wrist targets are world positions of
the SMPL-X wrist joints (20 left, 21 right) of the NEUTRAL body skeleton (the priors' forward kinematics); subject
betas shift them by ~1 cm.  ctx (8,) body proportions (api.PosePrior.proportions_from_smplx).
Returned body poses are canonicalised (same joint positions as the raw convention; twist re-assigned).  Inputs from a
Y-up world must be rotated by +90 deg about x first.
"""
from __future__ import annotations

import numpy as np
import torch

from fulldexart.priors.models.paths import weights_file
from fulldexart.priors.models.fk import FK
from fulldexart.priors.models.state import frames_to_state, tilt_to_orient


_TEXT_CACHE = {}
DECODER = "motion_prior/decoder.pt"                      # weights of the decoder
PLAN_DIR = "motion_prior/plan"                           # plan hierarchies <name>.json and their levels
PROMPTS = "motion_prior/prompts.json"                    # the pipeline's text prompts
PROMPT_EMBEDDINGS = "motion_prior/prompt_embeddings.npy"  # their sentence embeddings, same order


def fixed_frames(o):
    """(W,F) frames whose keep-out state no redraw can change: the whole body is prescribed."""
    return o["rot_on"].flatten(2).all(-1) & o["pelvis_on"]


def embed_texts(texts):
    """Sentence embeddings (N,4096) as in training: Kimodo's LLM2Vec encoder. Sentences of the released prompt table
    (weights/motion_prior/prompts.json) are looked up; others are encoded (loads the 8B encoder once; needs a GPU and the
    kimodo package)."""
    import json
    if "table" not in _TEXT_CACHE:
        tab = {}
        for i, t in enumerate(json.loads(weights_file(PROMPTS).read_text(encoding="utf-8"))):
            tab.setdefault(t, i)
        _TEXT_CACHE["table"], _TEXT_CACHE["emb"] = tab, np.load(weights_file(PROMPT_EMBEDDINGS)).astype(np.float32)
    out = np.zeros((len(texts), 4096), np.float32)
    new = [t for t in texts if t not in _TEXT_CACHE["table"]]
    if new:
        if "enc" not in _TEXT_CACHE:
            from kimodo.model.llm2vec import LLM2VecEncoder

            from fulldexart.priors.training_data.embed import ADAPTER, BASE
            _TEXT_CACHE["enc"] = LLM2VecEncoder(base_model_name_or_path=BASE, peft_model_name_or_path=ADAPTER,
                                                dtype="bfloat16", llm_dim=4096, device="cuda")
        e, _ = _TEXT_CACHE["enc"](new)
        fresh = dict(zip(new, e[:, 0].float().cpu().numpy()))
    for i, t in enumerate(texts):
        out[i] = _TEXT_CACHE["emb"][_TEXT_CACHE["table"][t]] if t in _TEXT_CACHE["table"] else fresh[t]
    return out



class HandPromptedGenerator:
    """The motion prior's sampler: the decoder (load_prefill) and the plan hierarchies by name (generate_prefill)."""

    def __init__(self, fm, ar, device):
        self.fm, self.ar, self.dev = fm, ar, device
        self.fk = FK(device).to(device)

    @classmethod
    def load_prefill(cls, device="cuda"):
        """The generator with the released decoder: generate_prefill(...). Needs a CUDA GPU."""
        if not torch.cuda.is_available():
            raise RuntimeError("the motion prior needs a CUDA GPU: its decoder samples through pinned host memory, and torch finds no GPU")
        g = cls(None, None, device)
        g._ee_model()
        return g

    def _plan_model(self, name):
        """The plan hierarchy `name` ("plan" or "body": weights/motion_prior/plan/<name>.json), cached."""
        from fulldexart.priors.models.plan_model import PlanFM
        if getattr(self, "_pm", (None, None))[0] != name:
            self._pm = (name, PlanFM.load(weights_file(f"{PLAN_DIR}/{name}.json"), self.dev))
        return self._pm[1]

    def _ee_model(self):
        """The released decoder, cached."""
        from fulldexart.priors.models.decoder import load_ee_prior
        if getattr(self, "_ee", (None, None))[0] != DECODER:
            self._ee = (DECODER, load_ee_prior(weights_file(DECODER), self.dev))
        return self._ee[1]

    def _frame(self, X):
        from fulldexart.priors.models.canon import canonicalize
        meta = self.ar.meta if self.ar is not None else self._ee[1].meta
        bp, _ = canonicalize(np.asarray(X["body_pose"], np.float64).reshape(1, 21, 3), tol=meta["canon_tol"],
                             pronation=meta.get("canon_pronation", True))
        st = frames_to_state(np.asarray(X["global_orient"], np.float64)[None], bp, np.asarray(X["pelvis"])[None, 2])
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)  # noqa: E731
        return {"h": t(st["root_h"][:, 0]), "tilt": t(st["root_tilt"]), "rot": t(st["rot"]), "pos": t(np.asarray(X["pelvis"])[None, :2]),
                "head": t(st["heading"])}

    @staticmethod
    def _rotmats(r):
        from scipy.spatial.transform import Rotation
        r = np.asarray(r, np.float64)
        return r if r.ndim == 3 else Rotation.from_rotvec(r).as_matrix()

    @torch.no_grad()
    def generate_prefill(self, windows, num_frames, n_try=32, refine=2,
                         order="obs_first", n_try_max=None, rom=False, split="greedy", budget_split="length", t0=None,
                         hinge_arc=0, reach_frac=1.0, plan=None, plan_temperature=0.0, keepout=None,
                         keepout_radius=(0.15, 0.06), collide=None, plan_overlap=0, wrist_rom=0, plan_align_kf=0, plan_align_mode="runup", plan_commit_kf=0):
        """Body motion between the key poses A and B of each window, with every condition written into the decoder's
        state (exact by design).  -> one dict per window: global_orient (F,3), body_pose (F,21,3) (canonical), pelvis
        (F,3), fps; self.last_stats: the sampler's counts (position targets, those out of reach, rejections that still
        fail).

        windows: one dict per sample; frames are segment frames (0: A, num_frames - 1: B):
            "A", "B":  the first and last frame (raw SMPL-X, module docstring), reproduced exactly
            "ctx":     (8,) body proportions (default: the decoder's mean proportions)
            "wrists":  {"frames", "left"/"right": (n,3) wrist joint (20 / 21) world positions, "left_rot"/"right_rot":
                       (n,3) rotvec / (n,3,3) world hand orientations}
            "feet":    {"frames", "left"/"right": (n,3) ankle joint (7 / 8) world positions, "left_rot"/"right_rot"}
            "elbows":  {"frames", "left"/"right": (n,3)} elbow joint (18 / 19) positions (used with the wrist positions)
            "knees":   {"frames", "left"/"right": (n,3)} knee joint (4 / 5) positions (used with the foot positions)
                       NaN rows in a "left" / "right" array: no target for that side on that frame; NaN rows in
                       "left_rot" / "right_rot": that frame's orientation is free (the position stays prescribed)
            "plant_feet": True - every foot whose ankle moves less than 3 cm between A and B is held at A's ankle
                       position and orientation on every frame (stationary segments: no foot skating by construction)
            "head":    {"frames", "rot": (n,3) rotvec / (n,3,3) world head joint (15) orientation, "pos": (n,3) optional}
            "pelvis":  {"frames", "xy": (n,2), "heading": (n,), "height": (n,)}, any of the three (all three: the full
                       reference, also seen by the other frames; a subset: a partial one, written into its frames only)
            "budget":  {"travel_cm": float, "turn_deg": float} (either optional): the most the pelvis may travel
                       (horizontal path) / turn (accumulated heading change) over the whole segment
            "text":    a description of the segment (embed_texts)
            "joints":  {"frames", "rot": {j: (n,3) rotvec}} local rotations of SMPL-X body joints j = 1..21 in the
                       canonical convention of the outputs (raw SMPL-X fits go through canon.canonicalize first), any
                       subset of joints and frames; the toes (10 / 11) are not modelled and are ignored
            "keyframes": {"frames", "global_orient": (n,3), "body_pose": (n,21,3), "pelvis": (n,3)} full-body poses
                       (raw SMPL-X, as A / B) at frames inside the segment: known frames, reproduced exactly like A and B
                       and drawn right after A (the toes follow the neighbouring known frames); other targets on those
                       frames are dropped; "free_joints": SMPL-X body joints (1..21) left free on them.  Use this, not
                       "joints" plus a full "pelvis", to pin a whole pose: the pelvis tilt is part of it
            "weak" (with plan): a list of weak conditions (weak.parse): a joint at a position on some frame of an
                       interval, or on every frame of it a joint held at a position, inside / outside a region, a facing
                       direction.  The coarse plan level's Hermite bases are moved into the conditions; a plan frame or
                       a whole window plan that misses one is drawn again (up to 8 times each, keeping the least
                       violation); the first pass runs again (up to twice) while one of the windows' end frames misses
                       an every-frame condition, and the plan windows end more than 8 frames outside the every-frame
                       intervals where starting earlier allows it
            "still" (with plan): a list of at most one condition, [{"joint": "left_wrist" or "right_wrist", "frames":
                       [a, b], "lam": 10, "K": 8, "mode": "resample", "T": None, "anchor_lam": 0, "hold_kf": False}]
                       (defaults): the plan model's draws of that wrist are tilted towards a wrist still relative to the
                       pelvis over the frames (plan_model.ARLevel.fill).  "resample": one of K draws kept with weight
                       exp(-lam * speed) (lam per m/s; None or inf: the stillest draw); "gauss": the wrist block's
                       mixture times exp(-lam * speed^2), plus anchor_lam per m^2 away from the first pass's wrist
                       offset from the pelvis; T: the redraws' temperature (None: the level's).  The first pass's arm
                       (collar, shoulder, elbow, wrist) is held from the interval's first frame (interpolated between
                       keyframes that pin it); hold_kf: True - those keyframes keep the arm of the interval's first
                       pinned frame.  joint, frames, lam and anchor_lam are per window; K (the largest), mode, T and
                       hold_kf (the last given) and a lam of None / inf apply to every window of the call
        num_frames: the segment length F (frames at 30 Hz).
        Sampling: every frame is drawn at temperature 0.5, except frames whose nearest known frames on both sides (given
        or already drawn) lie within 2 frames (temperature 0); then `refine` Gibbs sweeps redraw every frame given all
        the others (temperature 0; constraints stay exact).  n_try: draws per frame with a position target, of which
        one that reaches every target is kept (else the one that misses by the least); n_try_max: a frame whose n_try
        draws all miss a target gets fresh rounds of n_try draws, up to n_try_max in all (default: one round).
        Segments longer than the decoder's window (97 frames) are generated in windows overlapping by 33 frames, each
        continuing from the previous one's frames with every constraint inside it written in, B in the last.
        order: "obs_first" (every frame with any prescribed quantity first, then the rest) or "anchor_first" (only
        frames whose quantities say where the body is - pelvis, hand / foot / head positions, keyframes, joint
        rotations - go first; orientation-only references such as a gaze on every frame do not flatten the order).
        rom=True: draws whose prescribed hand / foot orientations would need the wrist / ankle beyond the real data's
        99.9th percentile (95 / 70 deg) count as infeasible too (use with n_try_max).
        wrist_rom: True or a margin in degrees (True = 10): draws whose wrist - the hand's rotation relative to the
        forearm - lies outside the real data's range on any axis (twist / pronation-supination and the two swing axes;
        decoder.WRIST_ROM, 0.1 / 99.9 percentiles, + the margin) count as infeasible on frames with a prescribed
        hand orientation.
        hinge_arc: True or a margin in degrees (True = 10): elbows / knees placed on their circle (a hand / foot position
        prescribed) bend only within the real data's range of bend directions (decoder.HINGE_ARC, + the margin): no
        hyperextension.
        reach_frac: a hand target counts as attainable only within this fraction of the arm's length.
        t0: how the decoder's temperature-0 draws pick their value (model.MoGHead.t0: "sample", "argmax" or "mean";
        None: the model's, "sample").
        split: how a segment longer than the decoder's window is cut.  "greedy": windows of the full 97 frames, so
        the last one may add only a frame or two - a 99-frame segment is drawn as frames 0-96 without seeing B, then one
        more frame before B, which then snaps into place.  "even": the fewest windows of equal length, each adding the
        same number of frames (99 frames: 0-65 and 33-98, 32 added frames before B).  A window never sees constraints
        beyond its end, with either split.
        budget_split: how a budget reaches the windows of a long segment.  "length": each window gets the total times
        its share of the frames, so travel concentrated in one window (a walk, then a stance) can exceed that window's
        share - every draw is then over budget, and with n_try_max every frame spends all its retries.  "remaining":
        each window gets the total minus the path / turning already generated before its first frame - the budget as
        one ceiling on the whole segment.  With plan, budget_split applies to the decoder's own windows (the first
        pass); the plan windows always get the total times their share of the frames.
        collide: None, or {"scene": a callable (points (N,3), segment frames (N,)) -> signed distances (m), e.g.
        scene.Scene, "margin": 0.01, "w": 0.1, "exclude": ("hands",)}: per-frame collision rejection in the decoder's
        sampler (decoder.EEBridgePrior.inbetween) - every frame is drawn as n_try candidates and one whose body
        spheres (hands excluded) are at most `margin` inside the scene is kept (n_try_max: more rounds; none free: the
        least excess, w times the penetration added to the targets' reach excess).
        plan: None (the decoder alone) or the name of a plan hierarchy, "plan" or "body", whose weights the loader
        resolves.  Each 61-frame window gets a plan from the plan model (the pelvis path, both ankles' positions and
        orientations, both wrists on every frame; prescribed pelvis, ankle and wrist positions and keyframes kept
        exactly), then the decoder follows the plan's pelvis, feet and wrists.  Segments longer than 61 frames: a first
        pass of the decoder alone gives the windows' end frames, then every window is drawn by the plan model and the
        decoder between two of them (the last one ends at B), each with the constraints inside it.  Needs segments of
        at least 61 frames.
        plan_temperature: the plan model's temperature (0: its least random draws).
        keepout (with plan): a floor keep-out map (scene.FloorMap, or a callable (xy (...,2), radius) -> bool); the
        pelvis must stay keepout_radius[0] and both ankles keepout_radius[1] (m) from it.  A window's plan that enters
        it is drawn again (up to 8 times; the draw with the fewest offending frames is kept - a rejection sampler, so
        the plan's distribution restricted to the allowed plans), and the first pass is drawn again (up to 4 times)
        while one of the windows' end frames enters it.
        plan_overlap (with plan): each plan window starts this many frames before the previous one's last frame and
        gets the previous one's frames there as known whole-body frames (prescribed keyframes for the plan, known frames for the
        decoder), so velocities carry across the seams (0: each window starts from the previous one's last frame).
        plan_align_kf (with plan): M > 0 places the window ends against the full-body keyframes, by plan_align_mode:
            "runup":   no window ends within M frames before a keyframe (a window cannot see a keyframe past its end):
                       such an end moves earlier (at most to 8 frames after the previous end) until the keyframe has M
                       free frames of the next window before it, or as many as it can get
            "pinend":  windows end on the keyframes: the next window ends on the next keyframe when it lies within a
                       step (60 - plan_overlap frames; the overlap down to 4 frames less than plan_overlap); a keyframe
                       up to two steps away gets a window ending one step before it, so the window ending on it has the
                       whole step to move into it
            "pinend2": windows end on the keyframes as in "pinend", on the next one when it lies within 57 frames of
                       the previous window's end; for a keyframe up to one step further, the bridge window's end
                       avoids [t - 15, t + 10] around each walk arrival t before the keyframe (the last frame of a
                       prescribed pelvis path) where such an end exists (else as "pinend")
            last_stats["plan_window_starts"] (and "plan_align_arrivals" with "pinend2"): the window grid used.
        plan_commit_kf (with plan and plan_overlap > 0): M > 0 - a window end that is not on a pin (a keyframe or a
        prescribed pelvis frame) is the first pass's state, not a commitment: when the next pin lies within M frames
        after it, the next window keeps the previous one's frames only up to M frames before that pin (at least 4 of
        them)."""
        F, W, dev = int(num_frames), len(windows), self.dev
        m = self._ee_model()
        t0_prev = [hd.t0 for hd in m.net.frame_dec.heads]
        if t0 is not None:
            for hd in m.net.frame_dec.heads:
                hd.t0 = t0
        try:
            arc_prev = getattr(m, "hinge_arc", 0)
            m.hinge_arc = hinge_arc
            return self._generate_prefill(m, windows, F, W, dev, n_try, refine, order, n_try_max, rom, split, budget_split,
                                          reach_frac, plan, plan_temperature, keepout, keepout_radius, collide, plan_overlap, wrist_rom, plan_align_kf, plan_align_mode, plan_commit_kf)
        finally:
            for hd, v in zip(m.net.frame_dec.heads, t0_prev):
                hd.t0 = v
            m.hinge_arc = arc_prev if "arc_prev" in dir() else 0

    def _generate_prefill(self, m, windows, F, W, dev, n_try, refine, order, n_try_max, rom, split, budget_split, reach_frac=1.0, plan=None, plan_temperature=0.0, keepout=None, keepout_radius=(0.15, 0.06), collide=None, plan_overlap=0, wrist_rom=0, plan_align_kf=0, plan_align_mode="runup", plan_commit_kf=0):
        wr_margin = None if not wrist_rom else np.radians(10.0 if wrist_rom is True else float(wrist_rom))
        from fulldexart.priors.models import weak as WK
        wk_all = WK.parse_batch([w.get("weak") for w in windows], dev)       # weak conditions (plan mode)
        if wk_all is not None and plan is None:
            raise ValueError('"weak" conditions need a plan (plan="plan" or "body")')
        # "still" conditions (plan mode; the window key "still" of generate_prefill): the plan sampler tilted towards a
        # still free wrist (plan_model.ARLevel.fill), one condition per window
        st_all = None
        if any(w.get("still") for w in windows):
            if plan is None:
                raise ValueError('"still" conditions need a plan (plan="plan" or "body")')
            jm_ = {"left_wrist": 1, "lwrist": 1, "left_hand": 1, "right_wrist": 2, "rwrist": 2, "right_hand": 2}
            st_all = {"j": torch.zeros(W, dtype=torch.long, device=dev), "a": torch.zeros(W, dtype=torch.long, device=dev),
                      "b": torch.zeros(W, dtype=torch.long, device=dev), "lam": torch.zeros(W, device=dev), "K": 1, "T": None,
                      "greedy": False, "lam_a": torch.zeros(W, device=dev)}
            for w_, win_ in enumerate(windows):
                cs_ = win_.get("still") or []
                if len(cs_) > 1:
                    raise ValueError('"still": one condition per window')
                for c_ in cs_:
                    lam_ = c_.get("lam", 10.0)
                    st_all["j"][w_] = jm_[c_["joint"]]
                    st_all["a"][w_], st_all["b"][w_] = int(c_["frames"][0]), int(c_["frames"][1])
                    if lam_ is None or float(lam_) == float("inf"):
                        st_all["greedy"] = True
                    else:
                        st_all["lam"][w_] = float(lam_)
                    st_all["K"] = max(st_all["K"], int(c_.get("K", 8)))
                    st_all["mode"] = str(c_.get("mode", st_all.get("mode", "resample")))   # "resample" | "gauss" (plan_model.ARLevel.fill)
                    st_all["T"] = c_.get("T", st_all["T"])
                    st_all["lam_a"][w_] = float(c_.get("anchor_lam", 0.0) or 0.0)
                    st_all["hold_kf"] = bool(c_.get("hold_kf", st_all.get("hold_kf", False)))   # keyframes keep the interval's first arm

        def rom_(on):                                                       # the decoder's range-of-motion rejection
            r_ = {"wrist": np.radians(95.0), "ankle": np.radians(70.0)} if on else {}
            if wr_margin is not None:
                r_["wrist_axes"] = wr_margin
            return r_ or None
        z = lambda *sh: torch.zeros(W, F, *sh, device=dev)  # noqa: E731
        eye = torch.eye(3, device=dev)
        o = {"end": z(4, 3), "end_on": z(4).bool(), "end_rot": eye.repeat(W, F, 4, 1, 1), "end_rot_on": z(4).bool(),
             "mid": z(4, 3), "mid_on": z(4).bool(), "head_rot": eye.repeat(W, F, 1, 1), "head_rot_on": z().bool(),
             "head_pos": z(3), "head_pos_on": z().bool(), "pelvis_xy": z(2), "pelvis_h": z(), "pelvis_head": z(), "pelvis_on": z().bool(),
             "budget_travel": torch.zeros(W, device=dev), "budget_travel_on": torch.zeros(W, dtype=torch.bool, device=dev),
             "budget_turn": torch.zeros(W, device=dev), "budget_turn_on": torch.zeros(W, dtype=torch.bool, device=dev),
             "text": torch.zeros(W, 4096, device=dev), "text_on": torch.zeros(W, dtype=torch.bool, device=dev),
             "rot": z(21, 3), "rot_on": z(21).bool(), "pelvis_xy_on": z().bool(), "pelvis_head_on": z().bool(),
             "pelvis_h_on": z().bool(), "pelvis_tilt": z(2), "pelvis_tilt_on": z().bool()}
        texts = [win.get("text") for win in windows]
        if any(t for t in texts):
            emb = embed_texts([t for t in texts if t])
            k = 0
            for w_, t in enumerate(texts):
                if t:
                    o["text"][w_], o["text_on"][w_] = torch.as_tensor(emb[k], device=dev), True; k += 1
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
        A = {k: [] for k in ("h", "tilt", "rot", "pos", "head")}
        Bk = {k: [] for k in A}
        C = []
        ctx_mu = (self.ar if self.ar is not None else m).ctx_mu
        for w, win in enumerate(windows):
            a, b = self._frame(win["A"]), self._frame(win["B"])
            for k in A:
                A[k].append(a[k][:, None] if k == "h" else a[k]); Bk[k].append(b[k][:, None] if k == "h" else b[k])
            Bk["head"][-1] = a["head"] + torch.atan2(torch.sin(b["head"] - a["head"]), torch.cos(b["head"] - a["head"]))
            c = win.get("ctx")
            C.append(T(c if c is not None else ctx_mu.cpu().numpy()).reshape(1, -1))
            if win.get("plant_feet"):                                           # feet that stay put between A and B
                from fulldexart.priors.models.refine import joints
                ends = {}
                for key, st_ in (("A", a), ("B", b)):
                    one = {k: (st_[k][:, None] if k != "h" else st_[k][:, None]) for k in st_}
                    Jx, Gx = joints(self.fk, one, rotations=True)
                    ends[key] = (Jx[0, 0], Gx[0, 0])
                for slot, j in ((2, 7), (3, 8)):
                    if float((ends["A"][0][j] - ends["B"][0][j]).norm()) < 0.03:
                        o["end"][w, :, slot] = ends["A"][0][j]; o["end_on"][w, :, slot] = True
                        o["end_rot"][w, :, slot] = ends["A"][1][j]; o["end_rot_on"][w, :, slot] = True
            for group, slots in (("wrists", (0, 1)), ("feet", (2, 3))):
                g = win.get(group)
                if g is None:
                    continue
                for side, k in zip(("left", "right"), slots):
                    fr = list(g["frames"])
                    if g.get(side) is not None:                          # (NaN rows: no position target on that frame)
                        v_ = np.asarray(g[side], np.float64).reshape(-1, 3)
                        okp = ~np.isnan(v_).any(1)
                        fp = [f_ for f_, o_ in zip(fr, okp) if o_]
                        if fp:
                            o["end"][w, fp, k] = T(v_[okp]); o["end_on"][w, fp, k] = True
                    if g.get(side + "_rot") is not None:                 # (NaN rows: orientation free on that frame,
                        r_ = np.asarray(g[side + "_rot"], np.float64)     # the position still prescribed)
                        ok_ = ~np.isnan(r_.reshape(len(r_), -1)).any(1)
                        if ok_.any():
                            fo = [f_ for f_, v_ in zip(fr, ok_) if v_]
                            o["end_rot"][w, fo, k] = T(self._rotmats(r_[ok_])); o["end_rot_on"][w, fo, k] = True
            for group, slots in (("elbows", (0, 1)), ("knees", (2, 3))):
                g = win.get(group)
                if g is None:
                    continue
                for side, k in zip(("left", "right"), slots):
                    if g.get(side) is not None:                          # (NaN rows: no target on that frame)
                        v_ = np.asarray(g[side], np.float64).reshape(-1, 3)
                        ok_ = ~np.isnan(v_).any(1)
                        fr = [f_ for f_, o_ in zip(list(g["frames"]), ok_) if o_]
                        if fr:
                            o["mid"][w, fr, k] = T(v_[ok_]); o["mid_on"][w, fr, k] = True
            hd = win.get("head")
            if hd is not None:
                fr = list(hd["frames"])
                if hd.get("rot") is not None:
                    o["head_rot"][w, fr] = T(self._rotmats(hd["rot"])); o["head_rot_on"][w, fr] = True
                if hd.get("pos") is not None:
                    o["head_pos"][w, fr] = T(hd["pos"]); o["head_pos_on"][w, fr] = True
            bg = win.get("budget")
            if bg:
                if bg.get("travel_cm") is not None:
                    o["budget_travel"][w], o["budget_travel_on"][w] = float(bg["travel_cm"]) / 100.0, True
                if bg.get("turn_deg") is not None:
                    o["budget_turn"][w], o["budget_turn_on"][w] = float(np.radians(bg["turn_deg"])), True
            jt = win.get("joints")
            if jt is not None:
                fr = list(jt["frames"])
                for j, r in jt["rot"].items():
                    if not 1 <= int(j) <= 21:
                        raise ValueError(f"joint {j}: body joints are 1..21 (the pelvis is given with 'pelvis')")
                    if int(j) in (10, 11):                                       # not coordinates of the decoder
                        import warnings
                        warnings.warn("joints: the toe joints (10 / 11) are not modelled by the decoder (they follow the "
                                      "neighbouring frames); their targets are ignored", stacklevel=2)
                        continue
                    o["rot"][w, fr, int(j) - 1] = T(r); o["rot_on"][w, fr, int(j) - 1] = True
            pv = win.get("pelvis")
            if pv is not None:
                fr = list(pv["frames"])
                for key, dst in (("xy", "pelvis_xy"), ("height", "pelvis_h"), ("heading", "pelvis_head")):
                    if pv.get(key) is not None:
                        o[dst][w, fr] = T(pv[key])
                given = [pv.get(k) is not None for k in ("xy", "heading", "height")]
                if all(given):
                    o["pelvis_on"][w, fr] = True
                else:
                    for g_, flag in zip(given, ("pelvis_xy_on", "pelvis_head_on", "pelvis_h_on")):
                        if g_:
                            o[flag][w, fr] = True
            kf = win.get("keyframes")
            if kf is not None:                                                  # last: a keyframe fixes its whole frame
                for i, f_ in enumerate(kf["frames"]):
                    if not 0 < int(f_) < F - 1:
                        raise ValueError(f"keyframes: frame {f_} is not inside the segment (A and B are given as A / B)")
                    s_ = self._frame({k: np.asarray(kf[k])[i] for k in ("global_orient", "body_pose", "pelvis")})
                    for k in ("end_on", "end_rot_on", "mid_on", "head_rot_on", "head_pos_on", "pelvis_xy_on", "pelvis_head_on", "pelvis_h_on"):
                        o[k][w, f_] = False                                     # other targets there are redundant (a limb
                    o["rot"][w, f_], o["rot_on"][w, f_] = s_["rot"][0], True     # target would re-solve the limb)
                    if kf.get("free_joints"):                                   # "free_joints": these SMPL-X body joints
                        o["rot_on"][w, f_, [int(j_) - 1 for j_ in kf["free_joints"]]] = False   # (1..21) left free
                    o["pelvis_xy"][w, f_], o["pelvis_h"][w, f_] = s_["pos"][0], s_["h"][0]
                    o["pelvis_head"][w, f_] = a["head"][0] + torch.atan2(torch.sin(s_["head"][0] - a["head"][0]), torch.cos(s_["head"][0] - a["head"][0]))
                    o["pelvis_on"][w, f_] = True
                    o["pelvis_tilt"][w, f_], o["pelvis_tilt_on"][w, f_] = s_["tilt"][0], True
        A = {k: torch.cat(v) for k, v in A.items()}
        Bk = {k: torch.cat(v) for k, v in Bk.items()}
        C = torch.cat(C)
        from fulldexart.priors.models.decoder import WINDOW_KEYS
        Wm = int(m.args["N"]) + 1
        starts = [0]
        while starts[-1] + Wm < F:                                               # windows of the decoder's length,
            if 33 >= Wm:                                                         # overlapping by 33 frames
                raise ValueError(f"the decoder's window overlap (33 frames) must be in [2, {Wm - 1}]")
            starts.append(starts[-1] + Wm - 33)
        if split == "even" and len(starts) > 1:                                  # the same windows, of equal length
            k = len(starts)
            Wm = -(-(F + (k - 1) * 33) // k)
            starts = [i * (Wm - 33) for i in range(k)]
        elif split not in ("greedy", "even"):
            raise ValueError(f"split must be 'greedy' or 'even', not {split!r}")
        if budget_split not in ("length", "remaining"):
            raise ValueError(f"budget_split must be 'length' or 'remaining', not {budget_split!r}")

        def sampler_counts():
            counts = dict(unreachable=0, reach=0, draw_batches=0, retry_batches=0, candidate_draws=0)
            if collide is not None:
                counts["collide_left"] = 0
            return counts

        def run(o_, sel=None):
            """The decoder alone over the segment; sel (long): only those windows (rejection redraws)."""
            Ws, A_, B_, C_ = W, A, Bk, C
            if sel is not None:
                Ws, C_ = len(sel), C[sel]
                A_, B_ = {k: v[sel] for k, v in A.items()}, {k: v[sel] for k, v in Bk.items()}
                o_ = {k: (v[sel] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == W else v) for k, v in o_.items()}
            gen_ = {"h": torch.zeros(Ws, F, 1, device=dev), "tilt": torch.zeros(Ws, F, 2, device=dev), "rot": torch.zeros(Ws, F, 21, 3, device=dev),
                    "pos": torch.zeros(Ws, F, 2, device=dev), "head": torch.zeros(Ws, F, device=dev)}
            fr_ = lambda i: {k: v[:, i] for k, v in gen_.items()}  # noqa: E731
            stats_ = sampler_counts()
            for k_, s0 in enumerate(starts):
                e0 = min(s0 + Wm, F)
                frac = (e0 - s0 - 1) / max(F - 1, 1)
                if budget_split == "remaining" and k_ > 0:                         # the total minus what is already used
                    kn = torch.zeros(Ws, F, dtype=torch.bool, device=dev)
                    kn[:, :s0 + 1] = True
                    used_t, used_h = m.known_path(gen_["pos"], gen_["head"], kn)
                ob = {}
                for k, v in o_.items():
                    if k in WINDOW_KEYS:
                        if k in ("budget_travel", "budget_turn") and budget_split == "remaining":
                            ob[k] = v if k_ == 0 else (v - (used_t if k == "budget_travel" else used_h)).clamp_min(0.01)
                        elif k in ("budget_travel", "budget_turn"):
                            ob[k] = v * frac                                         # budgets split by length
                        else:
                            ob[k] = v
                    else:
                        ob[k] = v[:, s0:e0]
                known = {i: fr_(s0 + i) for i in range(1, 33)} if k_ > 0 else None
                st = m.inbetween(A_ if k_ == 0 else fr_(s0), B_ if e0 == F else None, e0 - s0, torch.ones(Ws, dtype=torch.long, device=dev), C_,
                                 temperature=0.5, known=known, obs=ob, order=order, n_try=n_try, temp_fine=0.0,
                                 refine=refine, temp_refine=None, skate_lambda=0.0, skate_K=16,
                                 contact_lambda=0.0, skate_gap=1, n_try_max=n_try_max,
                                 rom=rom_(rom), reach_frac=reach_frac,
                                 collide=None if collide is None else dict(collide, t0=s0))      # (posed parts: segment frames)
                for k in gen_:
                    gen_[k][:, s0:e0] = st[k]
                for k in stats_:
                    stats_[k] += m.last_stats.get(k, 0)
            return gen_, stats_

        if plan is not None:                                                    # plan mode: the plan model, then the decoder
            from fulldexart.priors.models.joint_api import plan_obs
            pm = self._plan_model(plan)
            n = int(pm.n)
            if F < n:
                raise ValueError(f"plan: segments of at least {n} frames (this one has {F})")
            ov = int(plan_overlap)                                              # windows [s, s + n - 1], each overlapping the
            if not 0 <= ov <= n - 3:                                            # previous by ov frames; the last one ends at B
                raise ValueError(f"plan_overlap must be in [0, {n - 3}]")
            # (weak conditions) the windows' ends - frames of the first pass, which does not see the conditions - are kept
            # out of the every-frame conditions' intervals (8 frames clear: two coarse plan steps to leave a region from a
            # pinned frame) by starting the window as little earlier as does it (more overlap, never less than plan_overlap)
            ivs = []
            if wk_all is not None:
                alk_ = wk_all["valid"] & (wk_all["typ"] != WK.EXISTS[0]) & (wk_all["typ"] != WK.EXISTS[1])
                ivs = list(zip(wk_all["a"][alk_].tolist(), wk_all["b"][alk_].tolist()))

            def inside_iv(e_):
                return any(a_ - 8 <= e_ <= b_ + 8 for a_, b_ in ivs)
            # plan_align_kf = M > 0, "runup": no window ends within M frames before a full-body keyframe.  A window cannot
            # see a keyframe past its end, so it holds the pose it has (its end state is the first pass's, which holds too)
            # and the next window, its first frames known from this one, has only a few free frames to reach a keyframe
            # just past the seam: the body rushes into the pose and bounces back.  Each window end is moved earlier (more
            # overlap, never less than plan_overlap) to the latest frame with no keyframe in the M frames after it, so
            # every keyframe has >= M free frames of its window before it.
            kf_al = sorted({int(f_) for w_ in windows for f_ in ((w_.get("keyframes") or {}).get("frames") or [])})
            M_al = int(plan_align_kf or 0)

            def end_ok(e_):
                return not any(e_ < p_ < e_ + M_al for p_ in kf_al)
            # ("pinend2") the walk arrivals: the last frame of each prescribed pelvis path (pelvis-conditioned frames other
            # than keyframes with no other one in the next 15 frames).  A window end near one freezes the first pass's
            # mid-step pose there, and the next window then drags a foot into the contact stance.
            arr_al = []
            if plan_align_mode == "pinend2":
                pel_on_ = (o["pelvis_on"] | o["pelvis_xy_on"]).any(0)
                pf_ = [f_ for f_ in torch.nonzero(pel_on_)[:, 0].tolist() if f_ not in set(kf_al)]
                arr_al = [f_ for i_, f_ in enumerate(pf_) if i_ == len(pf_) - 1 or pf_[i_ + 1] - f_ > 15]
            js = [0]                                                            # the window starts
            while js[-1] + n - 1 < F - 1:
                s_ = min(js[-1] + n - 1 - ov, F - n)
                if M_al > 0 and kf_al and s_ + n - 1 < F - 1 and plan_align_mode == "pinend2":
                    # ("pinend2") windows end ON the keyframes as in "pinend"; the next window ends on the next
                    # keyframe when it lies within n - 4 frames (>= 4 frames shared). A keyframe further away (within one more step)
                    # gets one bridge window whose end stays out of [t - 15, t + 10] around a walk arrival t between them: the
                    # latest end before it (the keyframe's window then walks the last steps in itself, seeing where the feet end
                    # up), else the first after it that leaves >= 30 frames to move into the keyframe, else pinend's (one step
                    # before the keyframe). Without an arrival in between: pinend's.
                    st_ = n - 1 - ov
                    e0_ = js[-1] + n - 1
                    near_ = n - 4
                    nx_ = [p_ for p_ in kf_al if p_ >= e0_ + 5]
                    if nx_ and nx_[0] - e0_ <= near_ and nx_[0] <= F - 2:
                        en_ = nx_[0]
                    elif nx_ and nx_[0] - e0_ <= near_ + st_:
                        k_ = nx_[0]
                        ain_ = [t_ for t_ in arr_al if e0_ - 15 < t_ < k_]
                        en_ = max(k_ - st_, e0_ + 5)
                        if ain_:
                            cand_ = [x_ for x_ in range(max(e0_ + 5, k_ - near_), k_ - 4)
                                     if not any(t_ - 15 <= x_ <= t_ + 10 for t_ in ain_)]
                            pre_ = [x_ for x_ in cand_ if x_ < min(ain_)]
                            post_ = [x_ for x_ in cand_ if x_ > max(ain_) and k_ - x_ >= 30]
                            if pre_:
                                en_ = max(pre_)
                            elif post_:
                                en_ = min(post_)
                    else:
                        en_ = e0_ + st_
                    s_ = max(min(min(en_, F - 1) - n + 1, F - n), js[-1] + 1)
                elif M_al > 0 and kf_al and s_ + n - 1 < F - 1 and plan_align_mode == "pinend":
                    # ("pinend") windows END ON the keyframes: the next window ends on the next keyframe when it lies
                    # within a step (the overlap down to 4 frames less than plan_overlap); a keyframe further away gets a
                    # window ending one step before it, so the window ending on it has the whole step to move into it
                    # (the "runup" rule's earlier ends can still lie where the first pass holds the pose).  Every keyframe
                    # is a window's known end; the reach shares a window with it.
                    st_ = n - 1 - ov
                    e0_ = js[-1] + n - 1
                    nx_ = [p_ for p_ in kf_al if p_ >= e0_ + 5]
                    if nx_ and nx_[0] - e0_ <= st_ + 4 and nx_[0] <= F - 2:
                        en_ = nx_[0]
                    elif nx_ and nx_[0] - e0_ <= 2 * st_:
                        en_ = max(nx_[0] - st_, e0_ + 5)
                    else:
                        en_ = e0_ + st_
                    s_ = max(min(min(en_, F - 1) - n + 1, F - n), js[-1] + 1)
                elif M_al > 0 and kf_al and s_ + n - 1 < F - 1 and not end_ok(s_ + n - 1):
                    # the latest end giving the next keyframe the longest run-up (M if possible; keyframes closer than M
                    # apart: the end on a keyframe, the next one gets the whole gap)
                    best_ = None
                    for e_ in range(s_ + n - 1, js[-1] + n - 1 + 8 - 1, -1):
                        nx_ = [p_ - e_ for p_ in kf_al if e_ < p_ < e_ + M_al]
                        sc_ = min(nx_) if nx_ else M_al
                        if best_ is None or sc_ > best_[0]:
                            best_ = (sc_, e_)
                        if sc_ >= M_al:
                            break
                    s_ = best_[1] - n + 1
                if ivs and s_ + n - 1 < F - 1 and inside_iv(s_ + n - 1):       # (weak conditions) the end out of the
                    for d_ in range(1, n - 2 - ov):                             # every-frame intervals
                        if s_ - d_ > js[-1] and not inside_iv(s_ - d_ + n - 1):
                            s_ -= d_
                            break
                js.append(s_)
            if wk_all is not None and not hasattr(pm, "levels"):
                raise ValueError('"weak" conditions need a plan hierarchy (plan="plan" or "body")')
            wb_prev = [int(getattr(lv, "weak_base", 0)) for lv in getattr(pm, "levels", [])]
            if wk_all is not None:                                          # (restored at the end)
                ws_ = ("own" if any(wb_prev) else "coarse")
                if ws_ != "own":                                            # levels with their own weak_base keep it; else
                    for li, lv in enumerate(pm.levels):                     # the coarse level's Hermite bases are moved into
                        lv.weak_base = 3 if (ws_ == "coarse" and li == 0) else 0   # the conditions (plan_model.ARLevel._weak_shape)
            if keepout is not None and hasattr(keepout, "to"):
                keepout.to(dev)

            def offending(pos, ank, ob_=None, idx=None, sel=None):
                """Frames whose pelvis (pos (W,T,2)) or ankles (ank (W,T,2,3)) are in the keep-out, as a count (W,); frames
                where the caller prescribes the pelvis / an ankle (ob_ at frames idx) do not count for it.  sel: the
                windows pos / ank / ob_ are (for a per-window keep-out)."""
                if keepout is None:
                    return torch.zeros(pos.shape[0], device=dev)
                kp = keepout.subset(sel) if (sel is not None and getattr(keepout, "per_window", False)) else keepout
                bp = kp(pos, keepout_radius[0])
                ba = kp(ank[..., :2], keepout_radius[1])
                if ob_ is not None:
                    sel = (lambda v: v) if idx is None else (lambda v: v[:, idx])  # noqa: E731
                    bp = bp & ~(sel(ob_["pelvis_on"]) | sel(ob_["pelvis_xy_on"]))
                    ba = ba & ~sel(ob_["end_on"])[..., 2:4]
                return (bp | ba.any(-1)).float().sum(1)
            stats = sampler_counts()

            def ppts(pl_):
                """A window's plan -> pelvis (W,n,2), ankles (W,n,2,3)."""
                return pl_["pos"], pl_["ank"]
            # ("still" hold_kf) the keyframes inside the interval keep the free arm (collar, shoulder, elbow and wrist
            # angles) of its first pinned frame: keyframes can disagree on the free arm by tens of cm, and the arm would
            # glide between them
            if st_all is not None and bool(st_all.get("hold_kf", False)):
                arm_h = {1: [12, 15, 17, 19], 2: [13, 16, 18, 20]}
                for w_ in range(W):
                    j_ = int(st_all["j"][w_])
                    a_, b_ = max(int(st_all["a"][w_]), 0), min(int(st_all["b"][w_]), F - 1)
                    if j_ <= 0:
                        continue
                    ixh_ = torch.tensor(arm_h[j_], device=dev)
                    pins_h = [f_ for f_ in range(a_, b_ + 1) if bool(o["rot_on"][w_, f_, ixh_].all())]
                    for f_ in pins_h[1:]:
                        o["rot"][w_, f_, ixh_] = o["rot"][w_, pins_h[0], ixh_]
            draft = run(o)[0] if F > n else None                               # the first pass (the decoder alone): the windows' end frames
            if draft is not None and keepout is not None:                      # window end frames in the keep-out: the first pass again
                from fulldexart.priors.models.refine import joints as _jts
                kfr = torch.tensor([s_ + n - 1 for s_ in js if s_ + n - 1 < F - 1], device=dev, dtype=torch.long)

                def kbad(g_, sel=None):
                    if len(kfr) == 0:
                        return torch.zeros(g_["pos"].shape[0], device=dev)
                    J_ = _jts(self.fk, {"h": g_["h"][:, kfr, 0], "tilt": g_["tilt"][:, kfr], "rot": g_["rot"][:, kfr], "pos": g_["pos"][:, kfr],
                                        "head": g_["head"][:, kfr]})
                    o_s = o if sel is None else {k: (v[sel] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == W else v) for k, v in o.items()}
                    return offending(g_["pos"][:, kfr], J_[:, :, [7, 8]], o_s, kfr, sel)
                cnt = kbad(draft)
                floor_ = torch.zeros_like(cnt)                                  # (keep-out floor) offending frames a redraw cannot be expected to clear
                if len(kfr):
                    Jf_ = _jts(self.fk, {"h": draft["h"][:, kfr, 0], "tilt": draft["tilt"][:, kfr], "rot": draft["rot"][:, kfr], "pos": draft["pos"][:, kfr], "head": draft["head"][:, kfr]})
                    bf_ = keepout(draft["pos"][:, kfr], keepout_radius[0]) & ~(o["pelvis_on"][:, kfr] | o["pelvis_xy_on"][:, kfr])
                    af_ = keepout(Jf_[:, :, [7, 8]][..., :2], keepout_radius[1]) & ~o["end_on"][:, kfr][..., 2:4]
                    floor_ = ((bf_ | af_.any(-1)) & fixed_frames(o)[:, kfr]).float().sum(1)
                for _ in range(min(8, 4)):
                    if not bool((cnt > floor_).any()):
                        break
                    sel = torch.nonzero(cnt > floor_)[:, 0]                     # only the windows that can still improve
                    d2 = run(o, sel)[0]
                    c2 = kbad(d2, sel)
                    better = c2 < cnt[sel]
                    for k in draft:
                        draft[k][sel[better]] = d2[k][better]
                    cnt[sel[better]] = c2[better]
                stats["keepout_keyframes_left"] = int((cnt > 0).sum())
            # (weak conditions) the windows' end frames against the every-frame conditions: the first pass again (a redraw
            # kept only if its end frames stay out of the keep-out)
            if draft is not None and wk_all is not None:
                from fulldexart.priors.models.refine import joints as _jtw
                kfw = torch.tensor([s_ + n - 1 for s_ in js if s_ + n - 1 < F - 1], device=dev, dtype=torch.long)
                allk = ~((wk_all["typ"] == WK.EXISTS[0]) | (wk_all["typ"] == WK.EXISTS[1]))

                def wbad(g_, sel=None):
                    if len(kfw) == 0:
                        return torch.zeros(g_["pos"].shape[0], device=dev)
                    J_ = _jtw(self.fk, {"h": g_["h"][:, kfw, 0], "tilt": g_["tilt"][:, kfw], "rot": g_["rot"][:, kfw], "pos": g_["pos"][:, kfw],
                                        "head": g_["head"][:, kfw]})
                    wk_ = wk_all if sel is None else {k: v[sel] for k, v in wk_all.items()}
                    al_ = allk if sel is None else allk[sel]
                    v_ = WK.frame_violation(wk_, J_[:, :, [0, 20, 21, 7, 8]], g_["head"][:, kfw]).clamp_min(0)       # (W',nk,K)
                    on_ = ((kfw[None, :, None] >= wk_["a"][:, None]) & (kfw[None, :, None] <= wk_["b"][:, None])
                           & (wk_["valid"] & al_)[:, None])
                    return (v_ * on_.float()).sum((1, 2))
                cnt = wbad(draft)
                for _ in range(2):                       # (each a whole first pass: costly)
                    if not bool((cnt > 0).any()):
                        break
                    sel = torch.nonzero(cnt > 0)[:, 0]
                    d2 = run(o, sel)[0]
                    c2 = wbad(d2, sel)
                    better = c2 < cnt[sel]
                    if keepout is not None:
                        better = better & (kbad(d2, sel) == 0)
                    for k in draft:
                        draft[k][sel[better]] = d2[k][better]
                    cnt[sel[better]] = c2[better]
                stats["weak_keyframes_left"] = int((cnt > 0).sum())
            # ("still") the first pass's free arm (collar, shoulder, elbow, wrist) held from the interval's first frame: the
            # plan windows' end frames inside it come from this pass and must agree with a still arm, or each window rushes
            # the arm to wherever the unguided first pass left it.  Where keyframes pin the arm inside the interval, it is
            # interpolated from one pinned pose to the next (a held arm would meet the next pin in one frame), and held
            # after the last.
            if draft is not None and st_all is not None:
                arm_ = {1: [12, 15, 17, 19], 2: [13, 16, 18, 20]}
                for w_ in range(W):
                    j_ = int(st_all["j"][w_])
                    a_, b_ = max(int(st_all["a"][w_]), 0), min(int(st_all["b"][w_]), F - 1)
                    if j_ > 0 and b_ > a_:
                        ix_ = torch.tensor(arm_[j_], device=dev)
                        pin_ = [f_ for f_ in range(a_ + 1, b_ + 1) if bool(o["rot_on"][w_, f_, ix_].all())]
                        knots_ = [a_] + pin_
                        for k1_, k2_ in zip(knots_[:-1], knots_[1:]):
                            for f_ in range(k1_ + 1, k2_):
                                u_ = (f_ - k1_) / float(k2_ - k1_)
                                draft["rot"][w_, f_, ix_] = (1.0 - u_) * draft["rot"][w_, k1_, ix_] + u_ * draft["rot"][w_, k2_, ix_]
                        if knots_[-1] < b_:
                            draft["rot"][w_, knots_[-1] + 1:b_ + 1, ix_] = draft["rot"][w_, knots_[-1], ix_]

            def _anc_path(g_):
                """("still" anchor) per frame, the free wrist's offset from the pelvis in the pelvis-heading frame (W,F,3)
                of the motion g_ - on the first pass with its arm held from the interval's start, where the held arm puts
                the wrist: the target the plan's free wrist is tilted to, the same pose the windows' end frames carry."""
                from fulldexart.priors.models.refine import joints as _jnt_
                Jg, _ = _jnt_(self.fk, {"h": g_["h"][..., 0], "tilt": g_["tilt"], "rot": g_["rot"], "pos": g_["pos"],
                                        "head": g_["head"]}, rotations=True)
                jw_ = 19 + st_all["j"].clamp(1, 2)                                # joint 20 (left) / 21 (right) per row
                v_ = Jg[torch.arange(W, device=dev), :, jw_] - Jg[:, :, 0]       # (W,F,3)
                c_, s_ = torch.cos(-g_["head"]), torch.sin(-g_["head"])
                return torch.stack([c_ * v_[..., 0] - s_ * v_[..., 1], s_ * v_[..., 0] + c_ * v_[..., 1], v_[..., 2]], -1)
            st_anchor = None
            if draft is not None and st_all is not None and bool((st_all["lam_a"] > 0).any()):
                st_anchor = _anc_path(draft)
            gen = {"h": torch.zeros(W, F, 1, device=dev), "tilt": torch.zeros(W, F, 2, device=dev), "rot": torch.zeros(W, F, 21, 3, device=dev),
                   "pos": torch.zeros(W, F, 2, device=dev), "head": torch.zeros(W, F, device=dev)}
            frm = lambda g_, i: {k: v[:, i] for k, v in g_.items()}            # noqa: E731
            for k_, s0 in enumerate(js):
                e0 = s0 + n
                Ak = A if s0 == 0 else frm(gen, s0)
                Bw = Bk if e0 == F else frm(draft, e0 - 1)
                ob = {}
                for k, v in o.items():
                    if k in WINDOW_KEYS:
                        ob[k] = v * ((e0 - s0 - 1) / max(F - 1, 1)) if k in ("budget_travel", "budget_turn") else v
                    else:
                        ob[k] = v[:, s0:e0]
                kn_w = None
                # overlap: the previous window's frames are known - whole-body keyframes for the plan, known frames for the
                # decoder (velocities carry across the seam)
                if ov > 0 and k_ > 0 and js[k_ - 1] + n - 1 > s0:
                    ko = range(1, js[k_ - 1] + n - s0)
                    # plan_commit_kf: a window end off the pins (keyframes, prescribed pelvis frames) is the first pass's
                    # state, not a commitment: with a pin just after it, this window keeps the previous one only up to
                    # plan_commit_kf frames before the pin
                    if int(plan_commit_kf or 0) > 0:
                        pe_ = js[k_ - 1] + n - 1
                        po_ = (o["pelvis_on"] | o["pelvis_xy_on"]).any(0)
                        pc_ = sorted(set(kf_al) | set(torch.nonzero(po_)[:, 0].tolist()))
                        nx_c = [p_ for p_ in pc_ if p_ > pe_]
                        if pe_ not in pc_ and nx_c and nx_c[0] - pe_ < int(plan_commit_kf):
                            ko = range(1, min(max(nx_c[0] - int(plan_commit_kf) - s0, 4), pe_ - s0) + 1)      # never past the previous window: later frames do not exist yet
                            stats["plan_commit_released"] = stats.get("plan_commit_released", 0) + int(pe_ - s0 - max(ko))
                    kn_w = {i: frm(gen, s0 + i) for i in ko}
                    idx_ = torch.tensor(list(ko), device=dev)
                    for k in ("rot", "rot_on", "pelvis_xy", "pelvis_h", "pelvis_head", "pelvis_on", "pelvis_tilt", "pelvis_tilt_on"):
                        ob[k] = ob[k].clone()
                    ob["rot"][:, idx_], ob["rot_on"][:, idx_] = gen["rot"][:, s0 + idx_], True
                    ob["pelvis_xy"][:, idx_], ob["pelvis_h"][:, idx_] = gen["pos"][:, s0 + idx_], gen["h"][:, s0 + idx_, 0]
                    ob["pelvis_head"][:, idx_], ob["pelvis_tilt"][:, idx_] = gen["head"][:, s0 + idx_], gen["tilt"][:, s0 + idx_]
                    ob["pelvis_on"][:, idx_], ob["pelvis_tilt_on"][:, idx_] = True, True
                with torch.no_grad():
                    T_ = plan_temperature
                    wkw = WK.window_tokens(wk_all, s0, n, js) if wk_all is not None else None   # this window's weak conditions
                    wkw = wkw if (wkw is not None and bool(wkw["valid"].any())) else None
                    wkkw = {} if wkw is None else {"weak": wkw, "weak_tries": 8, "weak_frame_tries": 8}
                    draw = lambda: (pm.sample(Ak, Bw, C, temperature=T_, obs=ob, boxes=None, **wkkw))
                    pm.still = None if st_all is None else dict(st_all, a=st_all["a"] - s0, b=st_all["b"] - s0, n=0, phi_first=0.0, phi=0.0,
                                                                 anchor=None if st_anchor is None else st_anchor[:, s0:e0])
                    pl = draw()
                    if keepout is not None:                 # rejection: the window's plan again while it enters the keep-out
                        cnt = offending(*ppts(pl), ob)                          # (the draw with the fewest offending frames kept)
                        pp_, pa_ = ppts(pl)                                     # the keep-out floor: offending frames no redraw
                        pb_ = keepout(pp_, keepout_radius[0]) & ~(ob["pelvis_on"] | ob["pelvis_xy_on"])   # can change (the
                        pc_ = keepout(pa_[..., :2], keepout_radius[1]) & ~ob["end_on"][..., 2:4]          # window's ends are given)
                        pin_ = fixed_frames(ob)
                        pin_[:, 0] = True
                        pin_[:, -1] = True
                        pfl_ = ((pb_ | pc_.any(-1)) & pin_).float().sum(1)
                        for _ in range(8):
                            if not bool((cnt > pfl_).any()):
                                break
                            p2 = draw()
                            c2 = offending(*ppts(p2), ob)
                            better = c2 < cnt
                            for k in pl:
                                pl[k][better] = p2[k][better]
                            cnt = torch.where(better, c2, cnt)
                        stats["keepout_windows_left"] = stats.get("keepout_windows_left", 0) + int((cnt > 0).sum())
                    if pm.still is not None:                                    # ("still") the tilt's effect: frames
                        for k_s, v_s in (("still_frames", pm.still["n"]), ("still_phi_first", pm.still["phi_first"]),   # tilted, and
                                         ("still_phi_kept", pm.still["phi"])):    # the summed speed of the first / kept draws
                            stats[k_s] = stats.get(k_s, 0) + v_s
                        pm.still = None
                    if wkw is not None:                          # windows whose plan still misses a condition
                        stats["weak_windows_left"] = stats.get("weak_windows_left", 0) + int((WK.plan_violation(wkw, pl)[0] > 1e-6).sum())
                        stats["weak_native"] = False
                    st = m.inbetween(Ak, Bw, n, torch.ones(W, dtype=torch.long, device=dev), C, temperature=0.5, known=kn_w,
                                     obs=plan_obs(pl, W, n, dev, obs=ob), order=order, n_try=n_try, temp_fine=0.0, refine=refine,
                                     temp_refine=None, n_try_max=n_try_max,
                                     rom=rom_(rom), reach_frac=reach_frac,
                                     collide=None if collide is None else dict(collide, t0=s0))
                for k in gen:
                    gen[k][:, s0:e0] = st[k]
                if draft is not None and st_all is not None:
                    for w_ in range(W):
                        j_ = int(st_all["j"][w_])
                        a_, b_ = max(int(st_all["a"][w_]), 0), min(int(st_all["b"][w_]), F - 1)
                for k in stats:
                    stats[k] += m.last_stats.get(k, 0)
            for lv, wb_ in zip(getattr(pm, "levels", []), wb_prev):
                lv.weak_base = wb_
        else:
            gen, stats = run(o)
        if plan is not None and int(plan_align_kf or 0) > 0 and "js" in dir():   # the window grid used (added after the
            stats = dict(stats, plan_window_starts=[int(j_) for j_ in js])   # per-window sums)
            if plan_align_mode == "pinend2":
                stats = dict(stats, plan_align_arrivals=[int(t_) for t_ in arr_al])
        self.last_stats = stats
        outs = []
        for w in range(W):
            go = tilt_to_orient(gen["head"][w].cpu().numpy().astype(np.float64), gen["tilt"][w].cpu().numpy().astype(np.float64))
            pel = torch.cat([gen["pos"][w], gen["h"][w]], -1).cpu().numpy()
            outs.append({"global_orient": go.astype(np.float32), "body_pose": gen["rot"][w].cpu().numpy(), "pelvis": pel.astype(np.float32), "fps": 30.0})
        return outs
