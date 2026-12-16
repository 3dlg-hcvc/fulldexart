"""How people hold their body at a low reach: recorded postures that rank the starts of the key body poses."""

import numpy as np
from fulldexart.body_motion import posture_data as PD

CHI2_95 = 9.488
_Z = None


def poses():
    global _Z
    if _Z is None:
        z = PD.load(PD.LOW_REACH_CENSUS)
        h = z["h"].astype(np.float64)
        keep = h >= 0.0
        (h, ds) = (h[keep], z["ds"][keep])
        band = np.floor(h / 10.0).astype(np.int64)
        v = np.zeros(len(h))
        for b in np.unique(band):
            for d_ in np.unique(ds[band == b]):
                m = (band == b) & (ds == d_)
                v[m] = 1.0 / m.sum()
        v /= v.sum()
        mu = (v * h).sum()
        bw_h = float(np.sqrt((v * (h - mu) ** 2).sum()) * (1.0 / (v**2).sum()) ** (-1.0 / 8.0))
        f = {k: z[k][keep].astype(np.float64) for k in ("knee", "lean", "d", "ahead", "curl")}
        L = f["knee"] < 90.0
        X = np.stack([h, f["d"], np.ones(len(h))], 1)[L]
        Y = np.stack([f["ahead"], f["lean"], f["knee"], f["curl"]], 1)[L]
        W = v[L]
        B = np.linalg.solve((X * W[:, None]).T @ X, (X * W[:, None]).T @ Y)
        R = Y - X @ B
        _Z = dict(
            go_z=z["go_z"][keep],
            body_pose=z["body_pose"][keep],
            hand=z["hand"][keep],
            ds=ds,
            clip=z["clip"][keep],
            frame=z["frame"][keep],
            h=h,
            v=v,
            bw_h=bw_h,
            B=B,
            Si=np.linalg.inv((R * W[:, None]).T @ R / W.sum()),
            leg_cm=float(z["neutral_leg_cm"]),
            **f,
        )
    return _Z


def features(J, wj):
    J = np.asarray(J, np.float64)
    lr = J[:, 1] - J[:, 2]
    fw = np.stack([-lr[:, 2], np.zeros(len(J)), lr[:, 0]], -1)
    fw /= np.linalg.norm(fw, axis=1, keepdims=True).clip(1e-09)
    mid = 0.5 * (J[:, 7] + J[:, 8])
    up = J[:, 12] - J[:, 0]

    def ang(u, v):
        return np.degrees(
            np.arccos(
                np.clip(
                    (u * v).sum(-1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)).clip(1e-12), -1.0, 1.0
                )
            )
        )

    knee = 0.5 * (
        180.0 - ang(J[:, 1] - J[:, 4], J[:, 7] - J[:, 4]) + (180.0 - ang(J[:, 2] - J[:, 5], J[:, 8] - J[:, 5]))
    )
    leg = (
        0.5
        * (
            np.linalg.norm(J[:, 1] - J[:, 4], axis=1)
            + np.linalg.norm(J[:, 4] - J[:, 7], axis=1)
            + np.linalg.norm(J[:, 2] - J[:, 5], axis=1)
            + np.linalg.norm(J[:, 5] - J[:, 8], axis=1)
        )
        * 100.0
    )
    sc = 100.0 * poses()["leg_cm"] / leg.clip(1e-06)
    return dict(
        knee=knee,
        lean=np.degrees(np.arctan2((up * fw).sum(-1), up[:, 1])),
        curl=ang(J[:, 6] - J[:, 0], J[:, 12] - J[:, 6]),
        h=(J[:, wj, 1] - mid[:, 1]) * sc,
        d=((J[:, wj] - mid) * fw).sum(-1) * sc,
        ahead=((J[:, 0] - mid) * fw).sum(-1) * sc,
    )


def lean_m2(J, wj):
    (Z, q) = (poses(), features(J, wj))
    r = (
        np.stack([q["ahead"], q["lean"], q["knee"], q["curl"]], 1)
        - np.stack([q["h"], q["d"], np.ones(len(q["h"]))], 1) @ Z["B"]
    )
    return np.einsum("ni,ij,nj->n", r, Z["Si"], r)
