# The angle sampling and the surface construction follow the superquadric meshing of SuperFlex
# (https://github.com/GabrielTavernini/superflex, superflex/utils/predictions_handler.py), whose arc-length sampling adapts the
# one of SuperDec (https://github.com/elisabettafedele/superdec). Both are released under the MIT License:
#
#   Copyright (c) 2026 Gabriel Tavernini
#   Copyright (c) 2025 Elisabetta Fedele
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
"""Meshes of the deformable superquadrics of the primitive library.

A decomposed part (runs/<model>/superflex/parts/part_<pid>/superquadric_parameters.npz) holds, per primitive slot, the size,
shape exponents, rotation, translation, tapering and bending in the decomposition's normalised frame and whether the slot
exists, plus the normalisation (object frame = normalised * scale + translation). Each primitive is meshed on an n x n grid of
polar and azimuthal angles, placed at about equal arc length along the two superellipses that generate the surface.
"""
from pathlib import Path

import numpy as np
import trimesh

PARAMETERS = ('scale', 'exponents', 'rotation', 'translation', 'tapering', 'bending', 'exist')


def _spow(x, p):
    """sign(x) |x|^p."""
    return np.sign(x) * np.abs(x) ** p


def superellipse_angles(a, b, e, start, end, n):
    """n angles from start to end at which the superellipse (a cos^e t, b sin^e t) is sampled at about equal arc length: the
    midpoint angle of an interval takes the slot that splits the interval's free slots by the chord lengths on its two sides."""
    def point(t):
        return a * _spow(np.cos(t), e), b * _spow(np.sin(t), e)

    def chord(p, q):
        return np.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)

    angles = np.empty(n)
    angles[0], angles[n - 1] = start, end
    intervals = [(point(start), point(end), start, end, n - 2, 1)]
    while intervals:
        pa, pb, ta, tb, free, first = intervals.pop()
        if free <= 0:
            continue
        tm = (ta + tb) / 2
        pm = point(tm)
        da, db = chord(pa, pm), chord(pm, pb)
        left = free // 2 if da + db < 1e-12 else int(round(da / (da + db) * (free - 1)))
        angles[first + left] = tm
        intervals.append((pa, pm, ta, tm, left, first))
        intervals.append((pm, pb, tm, tb, free - left - 1, first + left + 1))
    return angles


def _bend(x, y, z, k, alpha, axis):
    """Bending about one axis: curvature k in the plane at angle alpha around the axis; |k| < 1e-3 leaves the points."""
    if np.abs(k) < 1e-3:
        return x, y, z
    u, v, w = {'z': (x, y, z), 'x': (y, z, x), 'y': (z, x, y)}[axis]
    sin_a, cos_a = np.sin(alpha), np.cos(alpha)
    r = np.sqrt(u ** 2 + v ** 2) * np.cos(alpha - np.arctan2(v, u))
    radius = 1.0 / k
    gamma = w * k
    rho = radius - r
    shift = (radius - rho * np.cos(gamma)) - r
    u = u + shift * cos_a
    v = v + shift * sin_a
    w = rho * np.sin(gamma)
    return {'z': (u, v, w), 'x': (w, u, v), 'y': (v, w, u)}[axis]


def grid_triangles(n):
    """Triangles of the n x n grid: two per cell, the seam that closes each row, and two triangles closing the poles."""
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij')
    a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
    rows = np.arange(n - 1)
    sa, sb, sc, sd = rows * n + n - 1, rows * n, (rows + 1) * n + n - 1, (rows + 1) * n
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([c, b, d], -1).reshape(-1, 3),
                           np.stack([sa, sb, sc], -1), np.stack([sc, sb, sd], -1),
                           np.array([[(n - 1) * n + n - 1, (n - 1) * n, n - 1], [n - 1, (n - 1) * n, 0]])])


def superquadric_mesh(scale, exponents, rotation, translation, tapering, bending, n):
    """(vertices, triangles) of one superquadric on an n x n grid (polar x azimuth).

    Surface (a1 c1^e1 c2^e2, a2 c1^e1 s2^e2, a3 s1^e1), with c1, s1 the cosine and sine of the polar angle, c2, s2 those of the
    azimuth, and signed powers; tapering scales x by (1 + kx z / a3) and y by (1 + ky z / a3); bending (k, alpha) about y, then x,
    then z; then the rotation and the translation."""
    a1, a2, a3 = scale[0], scale[1], scale[2]
    e1, e2 = exponents[0], exponents[1]
    azimuth = np.tile(superellipse_angles(a1, a2, e2, -np.pi, np.pi, n), n)
    polar = np.repeat(superellipse_angles(a1, a3, e1, -np.pi / 2, np.pi / 2, n), n)
    if np.linalg.det(rotation) < 0:
        azimuth = azimuth[::-1]
    c1 = _spow(np.cos(polar), e1)
    x = a1 * c1 * _spow(np.cos(azimuth), e2)
    y = a2 * c1 * _spow(np.sin(azimuth), e2)
    z = a3 * _spow(np.sin(polar), e1)
    x[:n] = 0.0                                   # the pole rows
    x[-n:] = 0.0
    zn = z / a3
    x = x * (tapering[0] * zn + 1)
    y = y * (tapering[1] * zn + 1)
    for axis, (k, alpha) in (('y', bending[4:6]), ('x', bending[2:4]), ('z', bending[0:2])):
        x, y, z = _bend(x, y, z, k, alpha, axis)
    vertices = (rotation @ np.stack([x, y, z], axis=1).T).T + translation
    return vertices, grid_triangles(n)


def primitive_meshes(params, translation, scale, resolution):
    """[(slot, trimesh)] of the existing primitives, in the object's frame. params: PARAMETERS -> per-slot arrays (normalised
    frame); translation, scale: the normalisation."""
    out = []
    for p in range(params['scale'].shape[0]):
        if params['exist'][p] <= 0.5:
            continue
        v, f = superquadric_mesh(params['scale'][p], params['exponents'][p], params['rotation'][p], params['translation'][p],
                                 params['tapering'][p], params['bending'][p], resolution)
        out.append((p, trimesh.Trimesh(v * scale + translation, f, process=False)))
    return out


def part_meshes(part_dir, resolution):
    """The primitives of one decomposed part in the object's frame: [(slot, trimesh)]; [] when the part has no decomposition."""
    path = Path(part_dir) / 'superquadric_parameters.npz'
    if not path.exists():
        return []
    d = np.load(path)
    return primitive_meshes({k: d[k] for k in PARAMETERS}, d['normalization_translation'], float(d['normalization_scale']),
                            resolution)
