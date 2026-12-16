"""Abrupt joint-speed changes, measured against real motion.

For each joint, its speed s_t = |p_{t+1} - p_t| * 30 (m/s) per transition and the change d_t = s_t - s_{t-1}. From real
training windows, per joint and per bin of the previous speed s_{t-1}: the 99.9th percentile of the increase and the 0.1th
percentile of the change. A transition whose joint speeds up (or slows down) more sharply than real motion does from that
speed in 99.9 % of cases is abrupt.
"""
import numpy as np

from fulldexart.priors.models.paths import weights_file

BINS = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 100.0])      # previous speed (m/s)
THRESHOLDS = "motion_prior/abrupt_thresholds.npz"


def speeds(J):
    """(P,T,22,3) joint positions at 30 Hz -> (P,T-1,22) speeds (m/s)."""
    return np.linalg.norm(J[:, 1:] - J[:, :-1], axis=-1) * 30.0


def changes(s):
    """-> previous speed bin (P,T-1,22) int, change d (P,T-1,22)."""
    prev = s[:, :-1]
    return np.clip(np.digitize(prev, BINS) - 1, 0, len(BINS) - 2), s[:, 1:] - prev


def calibrate(train, out, n=4000, seed=0):
    """Thresholds from n random 61-frame windows of the motion arrays `train` (the training split's train.npz), written to
    `out` (.npz: bins, inc32 / dec32 the 99.9th / 0.1th percentile of the change per speed bin and joint, cnt32 the
    transitions per bin; bins with fewer than 200 transitions never flag)."""
    import torch

    from fulldexart.priors.models.fk import FK, orient
    zf = np.load(train)
    z = {k: zf[k] for k in ("heading", "root_tilt", "rot", "pos", "root_h", "run_start", "run_len")}
    rng = np.random.default_rng(seed)
    ok = np.nonzero(z["run_len"] >= 61)[0]
    runs = rng.choice(ok, n)
    starts = z["run_start"][runs] + (rng.random(n) * (z["run_len"][runs] - 61 + 1)).astype(int)
    idx = (starts[:, None] + np.arange(61)[None]).reshape(-1)
    fk = FK("cpu")
    t = lambda k: torch.as_tensor(z[k][idx], dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        J, _ = fk(orient(t("heading"), t("root_tilt")), t("rot"), rotations=True)
        J = (J + torch.cat([t("pos"), t("root_h").reshape(-1, 1)], -1)[:, None]).view(n, 61, 22, 3).numpy()
    b, d = changes(speeds(J))
    inc = np.full((len(BINS) - 1, 22), np.inf)
    dec = np.full((len(BINS) - 1, 22), -np.inf)
    cnt = np.zeros((len(BINS) - 1, 22), int)
    for k in range(len(BINS) - 1):
        for j in range(22):
            v = d[..., j][b[..., j] == k]
            cnt[k, j] = len(v)
            if len(v) >= 200:
                inc[k, j], dec[k, j] = np.quantile(v, 0.999), np.quantile(v, 0.001)
    np.savez(out, bins=BINS, inc32=inc, dec32=dec, cnt32=cnt)


def load_thresholds(path=None):
    """The calibrated thresholds (default: the released ones)."""
    return dict(np.load(path or weights_file(THRESHOLDS)))


def flags(J, thr):
    """(P,T,22,3) float32 joint positions -> (P,T-1,22) abrupt transitions (transition t: speeds t-1 -> t)."""
    b, d = changes(speeds(J))
    jj = np.arange(22)[None, None]
    return (d > thr["inc32"][b, jj]) | (d < thr["dec32"][b, jj])
