"""Inside tests for grasp fitting. Only the thresholded winding number is used."""
import warnings

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


def winding(points, triangles):
    a, b, c = (v[None] - points[:, None] for v in triangles.unbind(1))
    la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
    num = (a * torch.linalg.cross(b, c, dim=-1)).sum(-1)
    den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
    return (2 * torch.atan2(num, den)).sum(-1) / (4 * np.pi)


if triton is not None:
    @triton.jit
    def _angles(points, triangles, out, count, BLOCK: tl.constexpr, CLAMP: tl.constexpr = False):
        # One row per query. Keep the nine offsets and all products in registers.
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = col < count
        x = tl.load(points + 3 * row)
        y = tl.load(points + 3 * row + 1)
        z = tl.load(points + 3 * row + 2)
        t = triangles + col * 9
        ax = tl.load(t, valid, 0.) - x
        ay = tl.load(t + 1, valid, 0.) - y
        az = tl.load(t + 2, valid, 0.) - z
        bx = tl.load(t + 3, valid, 0.) - x
        by = tl.load(t + 4, valid, 0.) - y
        bz = tl.load(t + 5, valid, 0.) - z
        cx = tl.load(t + 6, valid, 0.) - x
        cy = tl.load(t + 7, valid, 0.) - y
        cz = tl.load(t + 8, valid, 0.) - z
        # Match CUDA Torch's three-element reduction order and cross-product FMAs.
        la = tl.sqrt_rn(ax * ax + az * az + ay * ay)
        lb = tl.sqrt_rn(bx * bx + bz * bz + by * by)
        lc = tl.sqrt_rn(cx * cx + cz * cz + cy * cy)
        if CLAMP:
            la = tl.maximum(la, 1.e-12)
            lb = tl.maximum(lb, 1.e-12)
            lc = tl.maximum(lc, 1.e-12)
        num = ax * tl.fma(by, cz, -bz * cy) + az * tl.fma(bx, cy, -by * cx) + ay * tl.fma(bz, cx, -bx * cz)
        den = (la * lb * lc + (ax * bx + az * bz + ay * by) * lc
               + (bx * cx + bz * cz + by * cy) * la + (cx * ax + cz * az + cy * ay) * lb)
        tl.store(out + row * count + col, 2 * libdevice.atan2(num, den), valid)


_failed = False


def winding_batch(points, triangles, chunk):
    """Use the Torch reference on CPU and recheck ambiguous or nonfinite GPU results."""
    global _failed

    def reference(p):
        return torch.cat([winding(q, triangles) for q in p.split(chunk)])

    if (triton is None or _failed or not points.is_cuda or torch.version.hip
            or points.dtype != torch.float32 or triangles.dtype != torch.float32
            or not len(points) or not len(triangles)):
        w = reference(points)
    else:
        try:
            faces = triangles.contiguous()
            # Bound scratch space even for large meshes. Preserve Torch's row sum.
            rows = max(1, (8 * 1024 * 1024) // len(faces))
            result, near_face = [], []
            for q in points.split(rows):
                angles = points.new_empty((len(q), len(faces)))
                _angles[(len(q), triton.cdiv(len(faces), 256))](
                    q.contiguous(), faces, angles, len(faces), BLOCK=256, enable_fp_fusion=False)
                result.append(angles.sum(-1) / (4 * np.pi))
                # A triangle can change sign at the branch cut of atan2
                # even when the resulting winding is far from the threshold.
                lo, hi = torch.aminmax(angles, dim=1)
                near_face.append((lo < -6.) | (hi > 6.))
                del angles
            w = torch.cat(result)
        except (RuntimeError, triton.compiler.errors.CompilationError) as exc:
            _failed = True
            warnings.warn(f'Winding kernel unavailable, using Torch: {exc}')
            return winding_batch(points, triangles, chunk)
        uncertain = torch.cat(near_face) | ((w.abs() - .5).abs() < .01) | ~torch.isfinite(w)
        if bool(uncertain.any()):
            w[uncertain] = reference(points[uncertain])
    return w


def inside(points, triangles, chunk, *, unsigned=False):
    w = winding_batch(points, triangles, chunk)
    return (w.abs() if unsigned else w) > .5


def finger_winding(points, triangles):
    """Fixed-size winding and a per-point ambiguity flag for the contact mask."""
    global _failed
    if (triton is None or _failed or not points.is_cuda or torch.version.hip
            or points.dtype != torch.float32 or triangles.dtype != torch.float32
            or not len(points) or not len(triangles)):
        return None
    total = points.new_zeros(len(points))
    uncertain = torch.zeros_like(total, dtype=torch.bool)
    try:
        # Preserve mesh_winding_inside's clamping, chunk size and reduction order.
        for faces in triangles.split(512):
            angles = points.new_empty((len(points), len(faces)))
            _angles[(len(points), triton.cdiv(len(faces), 256))](
                points.contiguous(), faces.contiguous(), angles, len(faces),
                BLOCK=256, CLAMP=True, enable_fp_fusion=False)
            total += angles.sum(1)
            lo, hi = torch.aminmax(angles, dim=1)
            uncertain |= (lo < -6.283) | (hi > 6.283)
    except triton.compiler.errors.CompilationError as exc:
        _failed = True
        warnings.warn(f'Finger winding unavailable, using Torch: {exc}')
        return None
    uncertain |= ((total.abs() - 2 * np.pi).abs() < .13) | ~torch.isfinite(total)
    return total.abs() > 2 * np.pi, uncertain
