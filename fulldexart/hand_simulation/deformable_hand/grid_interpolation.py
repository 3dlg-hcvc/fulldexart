"""Distance-only trilinear interpolation for the hand trajectory planners."""
import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _sample(U, V, Out, Grad, N, X, Y, Z, BACK: tl.constexpr, BLOCK: tl.constexpr):
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = p < N
        x = tl.load(U + p * 3, valid, 0.)
        y = tl.load(U + p * 3 + 1, valid, 0.)
        z = tl.load(U + p * 3 + 2, valid, 0.)
        i = tl.minimum(tl.maximum(tl.floor(x).to(tl.int32), 0), X - 2)
        j = tl.minimum(tl.maximum(tl.floor(y).to(tl.int32), 0), Y - 2)
        k = tl.minimum(tl.maximum(tl.floor(z).to(tl.int32), 0), Z - 2)
        x, y, z = x - i, y - j, z - k
        tx = tl.minimum(tl.maximum(x, 0.), 1.)
        ty = tl.minimum(tl.maximum(y, 0.), 1.)
        tz = tl.minimum(tl.maximum(z, 0.), 1.)
        base = V + (i * Y + j) * Z + k
        a, b = tl.load(base), tl.load(base + Y * Z)
        c, d = tl.load(base + 1), tl.load(base + Y * Z + 1)
        e, f = tl.load(base + Z), tl.load(base + Y * Z + Z)
        g, h = tl.load(base + Z + 1), tl.load(base + Y * Z + Z + 1)
        c00 = a * (1. - tx) + b * tx
        c01 = c * (1. - tx) + d * tx
        c10 = e * (1. - tx) + f * tx
        c11 = g * (1. - tx) + h * tx
        c0 = c00 * (1. - ty) + c10 * ty
        c1 = c01 * (1. - ty) + c11 * ty
        if BACK:
            # Preserve the reverse accumulation order of the Torch expression,
            # including clamp's derivative at the two endpoints.
            w = tl.load(Grad + p, valid, 0.)
            w0, w1 = w * (1. - tz), w * tz
            w00, w01 = w0 * (1. - ty), w1 * (1. - ty)
            w10, w11 = w0 * ty, w1 * ty
            dx = w11 * h - w11 * g + w10 * f - w10 * e + w01 * d - w01 * c + w00 * b - w00 * a
            dy = w1 * c11 - w1 * c01 + w0 * c10 - w0 * c00
            dz = w * c1 - w * c0
            tl.store(Out + p * 3, tl.where((x >= 0.) & (x <= 1.), dx, 0.), valid)
            tl.store(Out + p * 3 + 1, tl.where((y >= 0.) & (y <= 1.), dy, 0.), valid)
            tl.store(Out + p * 3 + 2, tl.where((z >= 0.) & (z <= 1.), dz, 0.), valid)
        else:
            tl.store(Out + p, c0 * (1. - tz) + c1 * tz, valid)


def _run(u, grid, grad=None):
    result = torch.empty_like(u) if grad is not None else u.new_empty(len(u))
    with torch.cuda.device(u.device):
        _sample[(triton.cdiv(len(u), 256),)](
            u, grid, result, grad, len(u), *grid.shape, grad is not None, 256, enable_fp_fusion=False)
    return result


class _Interpolate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, grid):
        ctx.save_for_backward(u, grid)
        return _run(u, grid)

    @staticmethod
    def backward(ctx, grad):
        u, grid = ctx.saved_tensors
        return _run(u, grid, grad.contiguous()), None


def distance(u, grid):
    if (triton is None or torch.version.hip or not u.is_cuda or u.dtype != torch.float32
            or grid.ndim != 3 or u.ndim != 2 or u.shape[1] != 3 or u.numel() >= 2**31
            or grid.device != u.device or grid.dtype != u.dtype or not grid.is_contiguous() or min(grid.shape) < 2 or grid.numel() >= 2**31
            or not len(u) or grid.requires_grad):
        return None
    try:
        return _Interpolate.apply(u.contiguous(), grid)
    except triton.compiler.errors.CompilationError as exc:
        warnings.warn(f'Grid interpolation unavailable, using Torch: {exc}')
        return None
