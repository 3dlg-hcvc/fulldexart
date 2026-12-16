"""Part motion and body states of an episode: the articulation a run follows, transforms between its samples and the
state files of the stance plan.
"""

from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R, Slerp

RX = R.from_euler("x", 90, degrees=True)
FOOT_JOINTS = [7, 8, 10, 11]


def last_state(run_dir, tag):
    z = np.load(run_dir / f"trace_states.{tag}_full.npz", allow_pickle=True)
    i = len(z["optimization_event"]) - 1
    out = {
        k: np.asarray(z[k][i], np.float32)
        for k in (
            "global_orient",
            "transl",
            "body_pose",
            "left_hand_pose",
            "right_hand_pose",
            "smplx_joints",
            "smplx_vertices",
        )
    }
    out["body_pose"] = out["body_pose"].reshape(63)
    return (out, z)


def resample_transforms(mats, n, pivot=None):
    k = len(mats)
    t = np.linspace(0, k - 1, n)
    rots = Slerp(np.arange(k), R.from_matrix(np.asarray(mats)[:, :3, :3]))(t).as_matrix()
    trans = np.stack([np.interp(t, np.arange(k), np.asarray(mats)[:, i, 3]) for i in range(3)], 1)
    trans = _pivot_translation(mats, t, rots, trans, pivot)
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = trans
    return out


def _pivot_translation(mats, t, rots, trans, pivot):
    if pivot is None:
        return trans
    mats = np.asarray(mats, np.float64)
    c = np.asarray(pivot, np.float64).reshape(3)
    k = len(mats)
    t = np.asarray(t, np.float64)
    P = np.einsum("kij,j->ki", mats[:, :3, :3], c) + mats[:, :3, 3]
    p = np.stack([np.interp(t, np.arange(k), P[:, i]) for i in range(3)], 1)
    out = p - np.einsum("kij,j->ki", rots, c)
    whole = np.abs(t - np.round(t)) < 1e-09
    out[whole] = trans[whole]
    return out


def episode_articulation_json(E, override=None):
    """The articulation a run follows: `override` when given, else the episode's own."""
    return Path(override) if override else Path(E) / "stage3/articulation_state.json"


def sample_transforms_at(mats, ks, pivot=None):
    mats = np.asarray(mats, np.float64)
    k = len(mats)
    ks = np.clip(np.asarray(ks, np.float64), 0.0, k - 1)
    if k == 1:
        return np.repeat(mats, len(ks), 0)
    rots = Slerp(np.arange(k), R.from_matrix(mats[:, :3, :3]))(ks).as_matrix()
    trans = np.stack([np.interp(ks, np.arange(k), mats[:, i, 3]) for i in range(3)], 1)
    trans = _pivot_translation(mats, ks, rots, trans, pivot)
    out = np.tile(np.eye(4), (len(ks), 1, 1))
    out[:, :3, :3] = rots
    out[:, :3, 3] = trans
    return out


def path_part_values(path):
    files = getattr(path, "files", None) or list(path.keys())
    if "part_value" in files:
        v = np.asarray(path["part_value"], np.float64).reshape(-1)
        return np.abs(v - v[0])
    if "part_motion" in files:
        M = np.asarray(path["part_motion"], np.float64)
        R0 = M[0, :3, :3]
        rot = np.array([np.linalg.norm(R.from_matrix(Mk[:3, :3] @ R0.T).as_rotvec()) for Mk in M])
        if rot.max() > 0.001:
            return rot
        return np.linalg.norm(M[:, :3, 3] - M[0, :3, 3], axis=1)
    if "theta_deg" in files:
        th = np.radians(np.asarray(path["theta_deg"], np.float64).reshape(-1))
        return np.abs(th - th[0])
    return None


def art_is_prefix(art):
    return bool(((art or {}).get("timing") or {}).get("replan"))


def part_state_path_index(run_values, path, progress=None, prefix=False):
    pa = path_part_values(path)
    k = len(pa) if pa is not None else len(np.asarray(path["G"]))
    q = np.abs(
        np.asarray(run_values, np.float64).reshape(-1) - float(np.asarray(run_values, np.float64).reshape(-1)[0])
    )
    n = len(q)
    files = getattr(path, "files", None) or list(path.keys())
    if "ik_hand" in files and k == n:
        return (np.arange(n, dtype=np.float64), "own_clock")
    if pa is not None and k > 1:
        (span, qs) = (float(pa.max()), float(q.max()))
        mono = bool((np.diff(pa) >= -max(1e-06, 0.01 * span)).all())
        if (
            span > 1e-06
            and qs > 1e-06
            and mono
            and (abs(qs - span) <= 0.05 * max(span, qs) or (prefix and qs <= span * 1.05))
        ):
            env = np.maximum.accumulate(pa) + np.arange(k) * (1e-09 * span)
            return (
                np.clip(np.interp(np.minimum(q, env[-1]), env, np.arange(k, dtype=np.float64)), 0.0, k - 1.0),
                "part_state",
            )
    if progress is not None and len(progress) == n:
        return (np.clip(np.asarray(progress, np.float64) * (k - 1), 0.0, k - 1.0), "progress")
    return (np.linspace(0.0, k - 1.0, n), "uniform")


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Episode:
    def feet_frame(self, s):
        import fulldexart.scene.floor_contact as FC

        V = torch.tensor(s["smplx_vertices"][None], dtype=torch.float32, device=self.dev)
        c = FC.sole_points(V, self.sole)[0].mean(0).cpu().numpy()
        fwd = R.from_rotvec(s["global_orient"]).apply([0.0, 0.0, 1.0])
        return (c, float(np.arctan2(fwd[0], fwd[2])))

    def placed_like(self, s, ref):
        ((cs, hs), (cr, hr)) = (self.feet_frame(s), self.feet_frame(ref))
        Ry = R.from_euler("y", hr - hs)
        out = {k: np.array(v, copy=True) for (k, v) in s.items()}
        out["global_orient"] = (Ry * R.from_rotvec(s["global_orient"])).as_rotvec().astype(np.float32)
        pel = s["smplx_joints"][0]
        new_pel = Ry.apply(pel - cs) + np.array([cr[0], cs[1], cr[2]])
        out["transl"] = (s["transl"] + new_pel - pel).astype(np.float32)
        (V, J) = self.fk([out])
        (out["smplx_vertices"], out["smplx_joints"]) = (V[0], J[0])
        return out

    def to_z(self, p):
        p = np.asarray(p, np.float64)
        return np.stack([p[..., 0], -p[..., 2], p[..., 1] - self.floor], -1)

    def to_y(self, p):
        p = np.asarray(p, np.float64)
        return np.stack([p[..., 0], p[..., 2] + self.floor, -p[..., 1]], -1)

    def neutral_joints(self, go_y, bp, pelvis_z, rotations=False):
        go_z = (RX * R.from_rotvec(np.asarray(go_y, np.float64).reshape(3))).as_rotvec()
        with torch.no_grad():
            out = self.nfk(
                torch.tensor(go_z[None], dtype=torch.float32),
                torch.tensor(np.asarray(bp).reshape(1, 21, 3), dtype=torch.float32),
                rotations=rotations,
            )
        if rotations:
            (J, G) = out
            return (J[0].numpy() + np.asarray(pelvis_z)[None], G[0].numpy())
        return out[0].numpy() + np.asarray(pelvis_z)[None]

    def prior_state(self, s, d):
        return dict(
            global_orient=(RX * R.from_rotvec(s["global_orient"])).as_rotvec(),
            body_pose=s["body_pose"].reshape(21, 3),
            pelvis=self.to_z(s["smplx_joints"][0]) - np.array([0, 0, d]),
        )

    def neutral_wrist(self, s, d):
        ps = self.prior_state(s, d)
        (Jn, Gn) = self.neutral_joints(s["global_orient"], s["body_pose"], ps["pelvis"], rotations=True)
        return (Jn[21], Gn[21])

    def approach_targets(self, k, F, n=6, dist=0.06, reach=True):
        (s, d) = (self.K[0], self.d_closed) if reach else (self.K[1], self.d_open)
        (p, G) = self.neutral_wrist(s, d)
        u = self.escape[0 if reach else 1]
        uz = np.array([u[0], -u[2], u[1]])
        frames = list(range(F - 1 - n, F - 1)) if reach else list(range(1, n + 1))
        amount = [(F - 1 - f) / n for f in frames] if reach else [f / n for f in frames]
        return dict(
            frames=frames,
            right=np.array([p + dist * w * uz for w in amount]),
            right_rot=np.repeat(G[None], len(frames), 0),
            left=None,
        )

    def fk(self, states, hands=None):
        T = lambda k: torch.tensor(np.stack([s[k] for s in states]), dtype=torch.float32, device=self.dev)
        prep = dict(
            model=self.model, betas=self.betas, left_hand_pose=T("left_hand_pose"), right_hand_pose=T("right_hand_pose")
        )
        with torch.no_grad():
            o = self.body_geometry(T("body_pose"), T("global_orient"), T("transl"), prep, return_verts=True)
        return (o.vertices.cpu().numpy(), o.joints[:, :127].cpu().numpy())

    def carry(self, M, p_z, d_from, d_to):
        py = self.to_y(np.asarray(p_z) + np.array([0, 0, d_from]))
        py = py @ M[:3, :3].T + M[:3, 3]
        return self.to_z(py) - np.array([0, 0, d_to])

    def wrist_targets(self):
        n = self.n_art
        ends = [self.neutral_wrist(self.K[0], self.d_closed), self.neutral_wrist(self.K[1], self.d_open)]
        (P, Rm) = ([], [])
        Minv_end = np.linalg.inv(self.M[-1])
        for t in range(n):
            w = t / (n - 1)
            dt = (1 - w) * self.d_closed + w * self.d_open
            (Mt0, Mt1) = (self.M[t], self.M[t] @ Minv_end)
            (p0, p1) = (self.carry(Mt0, ends[0][0], self.d_closed, dt), self.carry(Mt1, ends[1][0], self.d_open, dt))
            Rz0 = (RX * R.from_matrix(Mt0[:3, :3]) * RX.inv()).as_matrix() @ ends[0][1]
            Rz1 = (RX * R.from_matrix(Mt1[:3, :3]) * RX.inv()).as_matrix() @ ends[1][1]
            P.append((1 - w) * p0 + w * p1)
            Rm.append(Slerp([0, 1], R.from_matrix(np.stack([Rz0, Rz1])))([w]).as_matrix()[0])
        return (np.array(P), np.array(Rm))


def to_subject(ep, out, dvec):
    go = (RX.inv() * R.from_rotvec(np.asarray(out["global_orient"], np.float64))).as_rotvec().astype(np.float32)
    pel = np.asarray(out["pelvis"], np.float64) + np.concatenate([np.zeros((len(go), 2)), np.asarray(dvec)[:, None]], 1)
    transl = (ep.to_y(pel) - ep.J0rest[None]).astype(np.float32)
    return (go, np.array(out["body_pose"], np.float32).reshape(-1, 63), transl)
