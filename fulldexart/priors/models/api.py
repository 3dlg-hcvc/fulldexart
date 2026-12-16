"""The pose prior: the likelihood of a static body pose, an objective of the key pose optimization and a score for
discarding unnatural poses (torch, differentiable).

    from fulldexart.priors.models.api import PosePrior
    prior = PosePrior.load(device="cuda")
    ctx = prior.proportions_from_smplx(betas, gender="neutral")          # (B, 8), once per subject
    E = prior.energy(global_orient, body_pose, pelvis_height, ctx)       # (B,) nats, differentiable
    S = prior.block_scores(global_orient, body_pose, pelvis_height, ctx) # (B, 16) per anatomical block
    P = prior.percentiles(S, kind="fixed")                               # (B, 16) vs held-out real poses
    M = prior.marginal_scores(...)    # each block alone: "is this joint angle possible at all"
    C = prior.conditional_scores(...) # each block given the rest: "is it typical given the rest of the body"

Inputs are SMPL-X parameters in the canonical world frame of the data (Z up, floor at z=0):
  global_orient (B,3) axis-angle, body_pose (B,21,3) or (B,63) axis-angle,
  pelvis_height (B,) metres above the floor (SMPL-X pelvis joint z), ctx (B,8) body proportions.
Heading (yaw) is factored out.  The pose prior is trained and calibrated on limb-twist-canonicalised poses
(`meta['canon']`; canon).  Feed raw SMPL-X parameters: every score applies the canonicalisation first
(differentiable torch form, `canonicalize_inputs=True`, the default), so percentiles are calibrated for raw input
and the energy is invariant to how twist is split between a limb segment and its hinge (it does not spend a
solver's effort moving twist between shoulder and elbow, which changes no joint position).  Pass
canonicalize_inputs=False only for poses that are already canonical.
Block order: prior.block_names (root_h, root_tilt, spine, hips, knees, ankles, neck_head, girdles,
elbows, wrists).
"""
from __future__ import annotations

import numpy as np
import torch

from fulldexart.priors.models.paths import weights_file

from fulldexart.priors.models.prior import Prior
from fulldexart.priors.models.state import BLOCK_NAMES, quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat

# rest orientation of an upright SMPL-X body in the Z-up world: +90 deg about x (as state.R0)
_R0 = torch.tensor([np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], dtype=torch.float32)   # x,y,z,w


def tilt_from_orient(global_orient: torch.Tensor) -> torch.Tensor:
    """(B,3) axis-angle -> (B,2) root tilt (heading removed), differentiable torch form of
    state.heading_tilt: R = Rz(psi) S R0, tilt = rotvec(S)[:2]."""
    q = quat_mul(rotvec_to_quat(global_orient), quat_conj(_R0.to(global_orient)).expand(len(global_orient), 4))
    qi = quat_conj(q)                                                    # R_g^-1
    tw = torch.stack([torch.zeros_like(qi[:, 0]), torch.zeros_like(qi[:, 0]), qi[:, 2], qi[:, 3]], -1)
    tw = tw / (tw.norm(dim=-1, keepdim=True) + 1e-12)                    # twist about z of R_g^-1
    s = quat_mul(tw, q)                                                  # S = Tw * R_g
    return quat_to_rotvec(s)[:, :2]


class PosePrior(torch.nn.Module):
    def __init__(self, prior: Prior, calib: dict | None = None, info: dict | None = None, canonicalize_inputs: bool = True):
        super().__init__()
        m = prior.meta
        self.canon = bool(m.get("canon")) and canonicalize_inputs
        self.canon_kw = {"tol": float(m.get("canon_tol") or 0.0), "pronation": bool(m.get("canon_pronation", True))}
        self.p = prior
        self.calib = calib or {}
        self.info = info or {}
        self.block_names = list(BLOCK_NAMES)
        self.any_order = float(prior.args.get("any_order_p", 0.0)) > 0

    @classmethod
    def load(cls, path=None, device="cuda", canonicalize_inputs: bool = True):
        """The pose prior of `path` (default: the released weights/pose_prior/pose_prior.pt)."""
        path = path or weights_file("pose_prior/pose_prior.pt")
        ck = torch.load(path, map_location=device, weights_only=False)
        a = ck["args"]
        if a.get("sigma_max", 0) > 0:
            raise ValueError(f"{path}: a noise-conditional pose prior")
        p = Prior(ck["meta"], width=a["width"], depth=a["depth"], heads=a["heads"], K=a["K"],
                  dropout=0.0).to(device)
        p.load_state_dict(ck["state_dict"])
        p.eval()
        p.meta, p.args = ck["meta"], a
        for q in p.parameters():
            q.requires_grad_(False)
        return cls(p, ck.get("calib"), ck.get("info"), canonicalize_inputs).to(device)

    @property
    def meta(self):
        return self.p.meta

    # -------------------------------------------------------------- inputs
    def _state(self, global_orient, body_pose, pelvis_height):
        go = torch.as_tensor(global_orient, dtype=torch.float32, device=self.p.ctx_mu.device)
        bp = torch.as_tensor(body_pose, dtype=torch.float32, device=go.device).reshape(len(go), 21, 3)
        h = torch.as_tensor(pelvis_height, dtype=torch.float32, device=go.device).reshape(-1, 1)
        if self.canon:
            from fulldexart.priors.models.canon import canonicalize_torch
            bp = canonicalize_torch(bp, **self.canon_kw)
        return h, tilt_from_orient(go), bp

    @torch.no_grad()
    def proportions_from_smplx(self, betas, gender="neutral", v_template=None):
        """(B,num_betas) SMPL-X betas -> (B,8) proportions as in training (stature + 7 segment ratios),
        measured on the rest-pose landmarks."""
        from fulldexart.priors.models.smplx_body import LM, get_smplx
        dev = self.p.ctx_mu.device
        b = get_smplx(gender, str(dev))
        B = np.atleast_2d(np.asarray(betas, np.float32))
        z = np.zeros((len(B), 3), np.float32)
        out = []
        for i in range(len(B)):
            V, _ = b.forward(z[i:i + 1], np.zeros((1, 63), np.float32), z[i:i + 1], B[i], v_template=v_template)
            L = b.landmarks(V)[0].cpu().numpy()                          # (32,3), SMPL-X frame (y up)
            d = lambda x, y: float(np.linalg.norm(L[LM[x]] - L[LM[y]]))  # noqa: E731
            vy = V[0, :, 1].cpu().numpy()
            stat = float(L[LM["head_top"], 1] - vy.min())
            segs = [0.5 * (d("l_shoulder", "l_elbow") + d("r_shoulder", "r_elbow")), 0.5 * (d("l_elbow", "l_wrist") + d("r_elbow", "r_wrist")),
                    0.5 * (d("l_hip", "l_knee") + d("r_hip", "r_knee")), 0.5 * (d("l_knee", "l_ankle") + d("r_knee", "r_ankle")),
                    d("l_shoulder", "r_shoulder"), d("l_hip", "r_hip"), d("pelvis", "neck")]
            out.append([stat] + [s / stat for s in segs])
        return torch.tensor(out, dtype=torch.float32, device=dev)

    def mean_proportions(self, n=1):
        return self.p.ctx_mu[None].expand(n, -1).clone()

    # -------------------------------------------------------------- scores (nats)
    def block_scores(self, global_orient, body_pose, pelvis_height, ctx, sigma=None):
        """(B,16) per-block NLL in the fixed (training) order: each block given the blocks before it."""
        h, t, bp = self._state(global_orient, body_pose, pelvis_height)
        return self.p.block_nll(h, t, bp, torch.as_tensor(ctx, dtype=torch.float32, device=h.device), sigma=sigma)

    def energy(self, global_orient, body_pose, pelvis_height, ctx, sigma=None):
        """(B,) exact NLL of the pose (nats) - the solver term; differentiable w.r.t. the inputs."""
        return self.block_scores(global_orient, body_pose, pelvis_height, ctx, sigma).sum(-1)

    def _ordered(self, global_orient, body_pose, pelvis_height, ctx, first: bool, sigma=None):
        if not self.any_order:
            raise RuntimeError("marginal / conditional scores need an any-order model (args.any_order_p > 0)")
        h, t, bp = self._state(global_orient, body_pose, pelvis_height)
        c = torch.as_tensor(ctx, dtype=torch.float32, device=h.device)
        nb = len(self.block_names)
        out = torch.empty(len(h), nb, device=h.device)
        for j in range(nb):
            others = [k for k in range(nb) if k != j]
            order = torch.tensor([j] + others if first else others + [j], device=h.device)
            out[:, j] = self.p.block_nll(h, t, bp, c, order=order, sigma=sigma)[:, j]
        return out

    def marginal_scores(self, global_orient, body_pose, pelvis_height, ctx, sigma=None):
        """(B,16): each block given only the body proportions.  One batched transformer pass over
        length-1 sequences (the marginal of block j only needs the first causal token: context +
        query of j); equals the 16-order evaluation of `_ordered(first=True)`."""
        if not self.any_order:
            raise RuntimeError("marginal / conditional scores need an any-order model (args.any_order_p > 0)")
        h, t, bp = self._state(global_orient, body_pose, pelvis_height)
        P, net = self.p, self.p.net
        tok, lj = P.charts.to_tokens(h, t, bp)
        c = net.ctx(P.context(torch.as_tensor(ctx, dtype=torch.float32, device=h.device), sigma))      # (B,W)
        nb = len(self.block_names)
        x = (c[:, None, :] + net.query_emb[None]).reshape(len(c) * nb, 1, -1)
        # chunked: very large batches of length-1 sequences exceed CUDA kernel grid limits
        hid = torch.cat([net.norm(net.tf(x[i:i + 32768])) for i in range(0, len(x), 32768)]).reshape(len(c), nb, -1)
        from fulldexart.priors.models.state import BLOCK_DIMS
        n = torch.stack([net.heads[j].nll(hid[:, j], tok[:, j, :BLOCK_DIMS[j]]) for j in range(nb)], -1)
        return n + P.charts.std_logdet() + lj

    def convention_residual(self, body_pose, pronation=False):
        """(B,) sum over joints of the squared rotation angle (rad^2) between the raw body pose and its canonical
        form: zero while every elbow / knee is within the hinge tolerance, positive when twist has drifted
        between an upper arm / thigh and its elbow / knee (a raw 'side-bend' with the same joint positions).
        The prior's energies are invariant to that drift (they canonicalise inside), so a solver can wander
        along it for free and its anatomy checks on the raw parameters (elbow margins) then disagree with the prior.
        Add w * convention_residual(pose) to keep the raw parameters in the convention; it never changes joint
        positions.  pronation=True also asks for the canonical forearm-twist split between elbow and wrist."""
        from fulldexart.priors.models.canon import canonicalize_torch
        from fulldexart.priors.models.state import rotvec_to_quat
        bp = body_pose.reshape(-1, 21, 3)
        can = canonicalize_torch(bp, hinge=True, pronation=pronation, tol=self.canon_kw["tol"])
        dot = (rotvec_to_quat(bp) * rotvec_to_quat(can)).sum(-1)
        return (4.0 * (1.0 - dot ** 2)).sum(-1)                        # ~ angle^2 for small angles, smooth at 0

    def feasibility_energy(self, global_orient, body_pose, pelvis_height, ctx, level=99, sigma=None, blocks=None,
                           kind="marginal", symmetric=False):
        """(B,) solver term that only acts on joints outside the range of real poses: sum over blocks of
        softplus(score - its `level` percentile among held-out real poses).  ~0 with ~0 gradient
        for plausible joints (no pull towards the typical pose).
        kind: "marginal" (is this joint possible at all; the default), "fixed" (the fixed-order block conditional:
        atypical given the joints before it) or "conditional" (the full conditional: atypical given the whole body).
        The hinge is what makes the gradient point at the offending joint: the raw NLL's gradient is dominated by
        the stiff directions of every healthy block.
        symmetric=True: mean over the pose and its sagittal mirror image, exactly mirror-invariant (the block order
        puts left before right), at twice the cost.  blocks: indices of the blocks to include (default: all)."""
        if symmetric:
            from fulldexart.priors.models.fk import orient
            from fulldexart.priors.models.motion_api import heading_tilt_torch
            from fulldexart.priors.models.state import mirror_rot, mirror_tilt
            _, tilt = heading_tilt_torch(global_orient)
            go_m = orient(torch.zeros_like(tilt[..., 0]), mirror_tilt(tilt))
            bp_m = mirror_rot(body_pose.reshape(-1, 21, 3))
            kw = dict(level=level, sigma=sigma, kind=kind)
            if blocks is not None:                                    # left/right block indices swap under the mirror
                from fulldexart.priors.models.state import BLOCK_NAMES
                sw = {n: n[:-1] + ("r" if n.endswith("l") else "l") for n in BLOCK_NAMES if n[-2:] in ("_l", "_r")}
                blocks_m = [BLOCK_NAMES.index(sw.get(BLOCK_NAMES[b], BLOCK_NAMES[b])) for b in blocks]
            else:
                blocks_m = None
            return 0.5 * (self.feasibility_energy(global_orient, body_pose, pelvis_height, ctx, blocks=blocks, **kw)
                          + self.feasibility_energy(go_m, bp_m, pelvis_height, ctx, blocks=blocks_m, **kw))
        q = self.calib[kind]
        Q = torch.as_tensor(q["quantiles"], dtype=torch.float32, device=self.p.ctx_mu.device)[list(q["levels"]).index(level)]
        score = {"marginal": self.marginal_scores, "fixed": self.block_scores, "conditional": self.conditional_scores}[kind]
        M = score(global_orient, body_pose, pelvis_height, ctx, sigma=sigma)
        F = torch.nn.functional.softplus(M - Q)
        # blocks: indices to include, e.g. range(14) to leave out wrists dictated by a grasp
        return (F if blocks is None else F[:, list(blocks)]).sum(-1)

    def conditional_scores(self, *a, sigma=None):
        """(B,16): each block given all other blocks (16 forward passes)."""
        return self._ordered(*a, first=False, sigma=sigma)

    def percentiles(self, scores: torch.Tensor, kind: str = "fixed") -> torch.Tensor:
        """Per-block percentile (0-100) of `scores` among held-out real poses (the calibration stored with the
        weights: "fixed", "marginal" or "conditional" scores)."""
        q = self.calib.get(kind)
        if q is None:
            raise KeyError(f"no '{kind}' calibration in the loaded weights")
        Q = torch.as_tensor(q["quantiles"], dtype=scores.dtype, device=scores.device)     # (nq, 16)
        levels = torch.as_tensor(q["levels"], dtype=scores.dtype, device=scores.device)   # (nq,)
        out = torch.empty_like(scores)
        for j in range(scores.shape[1]):
            idx = torch.searchsorted(Q[:, j].contiguous(), scores[:, j].contiguous()).clamp(1, len(levels) - 1)
            lo, hi = Q[idx - 1, j], Q[idx, j]
            w = ((scores[:, j] - lo) / (hi - lo).clamp_min(1e-9)).clamp(0, 1)
            out[:, j] = levels[idx - 1] + w * (levels[idx] - levels[idx - 1])
        return out

    @torch.no_grad()
    def sample(self, n=8, ctx=None, temperature=1.0):
        """Ancestral samples -> dict(pelvis_height (n,), tilt (n,2), body_pose (n,21,3)) (heading 0)."""
        c = self.mean_proportions(n) if ctx is None else torch.as_tensor(ctx, dtype=torch.float32, device=self.p.ctx_mu.device)
        tok = self.p.net.sample(self.p.context(c), temperature)
        h, tilt, rot = self.p.charts.from_tokens(tok)
        return {"pelvis_height": h[:, 0], "tilt": tilt, "body_pose": rot}
