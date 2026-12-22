"""Nearest triangles for the detached contact-patch queries in grasp fitting."""
import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _dot(x, y, z, u, v, w):
        # The order of Torch CUDA's contiguous three-element reductions.
        return x * u + z * w + y * v

    @triton.jit
    def _ratio(x, y):
        return tl.div_rn(x, tl.where(tl.abs(y) < 1.e-12, 1.e-12, y))

    @triton.jit
    def _coordinate(a, b, c, v, w, ab, ac, bc, region):
        q = a + v * (b - a) + w * (c - a)
        q = tl.where(region == 1, a + ab * (b - a), q)
        q = tl.where(region == 2, a + ac * (c - a), q)
        q = tl.where(region == 3, b + bc * (c - b), q)
        q = tl.where(region == 4, a, q)
        q = tl.where(region == 5, b, q)
        return tl.where(region == 6, c, q)

    @triton.jit
    def _closest(points, triangles, out, idx, n, BLOCK: tl.constexpr):
        row, tile = tl.program_id(0), tl.program_id(1)
        k = tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(points + 3 * row)
        y = tl.load(points + 3 * row + 1)
        z = tl.load(points + 3 * row + 2)
        t = triangles + 9 * k
        ax = tl.load(t, k < n, 0.)
        ay = tl.load(t + 1, k < n, 0.)
        az = tl.load(t + 2, k < n, 0.)
        bx = tl.load(t + 3, k < n, 0.)
        by = tl.load(t + 4, k < n, 0.)
        bz = tl.load(t + 5, k < n, 0.)
        cx = tl.load(t + 6, k < n, 0.)
        cy = tl.load(t + 7, k < n, 0.)
        cz = tl.load(t + 8, k < n, 0.)
        # Match primitive_sdf._closest_point_on_tris, including precedence at edges.
        d1 = _dot(bx-ax, by-ay, bz-az, x-ax, y-ay, z-az)
        d2 = _dot(cx-ax, cy-ay, cz-az, x-ax, y-ay, z-az)
        d3 = _dot(bx-ax, by-ay, bz-az, x-bx, y-by, z-bz)
        d4 = _dot(cx-ax, cy-ay, cz-az, x-bx, y-by, z-bz)
        d5 = _dot(bx-ax, by-ay, bz-az, x-cx, y-cy, z-cz)
        d6 = _dot(cx-ax, cy-ay, cz-az, x-cx, y-cy, z-cz)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        v = _ratio(vb, va + vb + vc)
        w = _ratio(vc, va + vb + vc)
        ab = tl.clamp(_ratio(d1, d1 - d3), 0., 1.)
        ac = tl.clamp(_ratio(d2, d2 - d6), 0., 1.)
        bc = tl.clamp(_ratio(d4 - d3, (d4 - d3) + (d5 - d6)), 0., 1.)
        region = tl.where((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1, 0)
        region = tl.where((vb <= 0) & (d2 >= 0) & (d6 <= 0), 2, region)
        region = tl.where((va <= 0) & (d4 >= d3) & (d5 >= d6), 3, region)
        region = tl.where((d1 <= 0) & (d2 <= 0), 4, region)
        region = tl.where((d3 >= 0) & (d4 <= d3), 5, region)
        region = tl.where((d6 >= 0) & (d5 <= d6), 6, region)
        qx = _coordinate(ax, bx, cx, v, w, ab, ac, bc, region)
        qy = _coordinate(ay, by, cy, v, w, ab, ac, bc, region)
        qz = _coordinate(az, bz, cz, v, w, ab, ac, bc, region)
        dist = _dot(x-qx, y-qy, z-qz, x-qx, y-qy, z-qz)
        best, offset = tl.min(tl.where(k < n, dist, float('inf')), 0, return_indices=True)
        dest = row * tl.num_programs(1) + tile
        take = k == tile * BLOCK + offset
        tl.store(idx + dest, tile * BLOCK + offset)
        tl.store(out + dest * 4, best)
        tl.store(out + dest * 4 + 1, tl.sum(tl.where(take, qx, 0.), 0))
        tl.store(out + dest * 4 + 2, tl.sum(tl.where(take, qy, 0.), 0))
        tl.store(out + dest * 4 + 3, tl.sum(tl.where(take, qz, 0.), 0))


def closest(points, triangles):
    """Each tile returns its first minimum. Resolve ties across tiles in input order."""
    shape = (len(points), triton.cdiv(len(triangles), 256))
    out = points.new_empty((*shape, 4))
    ids = points.new_empty(shape, dtype=torch.int32)
    _closest[shape](points.contiguous(), triangles.contiguous(), out, ids, len(triangles),
                    BLOCK=256, enable_fp_fusion=False)
    row = torch.arange(len(points), device=points.device)
    col = out[..., 0].argmin(dim=1)
    return out[row, col, 1:], ids[row, col].long()


_failed = False


def detached_surface(points, triangles, normals, chunk=4096):
    """Only for projection targets or diagnostics. Differentiable queries use Torch."""
    from fulldexart.grasp_synthesis.grasp_taxonomy import primitive_sdf

    global _failed
    points = points.detach()
    if (not _failed and triton is not None and points.is_cuda and not torch.version.hip
            and points.dtype == triangles.dtype == torch.float32 and len(points) and len(triangles)
            and len(triangles) < 2 ** 27):
        try:
            with torch.cuda.device(points.device):
                q, ids = closest(points, triangles)
            n = normals[ids]
            return q, n, ((points - q) * n).sum(-1)
        except (RuntimeError, triton.compiler.errors.CompilationError) as exc:
            _failed = True
            warnings.warn(f'CUDA triangle query unavailable, using Torch: {exc}')
    return primitive_sdf.nearest_surface_mesh(points, triangles, normals, chunk=chunk)
