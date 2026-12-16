"""The wrist's posture as people hold it: how likely a bend of the hand against the forearm is."""

import math
import numpy as np
import torch

MU = {"left": (17.9, -0.3), "right": (13.6, 3.9)}
SD = (19.5, 11.5)
AXIS = {"left": (0.99573, 0.09176, -0.00977), "right": (-0.99795, -0.01815, -0.06135)}


def fd_t(rv, side):
    a = np.asarray(AXIS[side], np.float64)
    (ax, ay, az) = (float(x) for x in a / np.linalg.norm(a))
    th = rv.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    k = rv / th
    (c, s) = (torch.cos(th)[..., 0], torch.sin(th)[..., 0])
    (k0, k1, k2) = (k[..., 0], k[..., 1], k[..., 2])
    ka = k0 * ax + k1 * ay + k2 * az
    d0 = ax * c - (k1 * az - k2 * ay) * s + k0 * ka * (1.0 - c)
    d1 = ay * c - (k2 * ax - k0 * az) * s + k1 * ka * (1.0 - c)
    d2 = az * c - (k0 * ay - k1 * ax) * s + k2 * ka * (1.0 - c)
    (w0, w1, w2) = (ay * d2 - az * d1, az * d0 - ax * d2, ax * d1 - ay * d0)
    sn = (w0 * w0 + w1 * w1 + w2 * w2 + 1e-16).sqrt()
    ang = torch.atan2(sn, ax * d0 + ay * d1 + az * d2)
    sg = 1.0 if side == "right" else -1.0
    return (torch.rad2deg(sg * w2 / sn * ang), torch.rad2deg(sg * w1 / sn * ang))


def energy_t(rv, side):
    (fx, dv) = fd_t(rv, side)
    return 0.5 * ((fx - MU[side][0]) / SD[0]).pow(2) + 0.5 * ((dv - MU[side][1]) / SD[1]).pow(2)


ARM = (65.6, 82.0, -62.7, 14.4)


def arm_energy_t(sh, el, wr):
    u = el - sh
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    d = wr - sh
    h = d[:, 1]
    hz = (d[:, 0] ** 2 + d[:, 2] ** 2 + 1e-12).sqrt()
    elev = torch.acos((-u[:, 1]).clamp(-0.99999, 0.99999)) * (180.0 / math.pi)
    return 0.5 * (torch.relu(elev - (ARM[0] + ARM[1] * h + ARM[2] * hz)) / ARM[3]) ** 2
