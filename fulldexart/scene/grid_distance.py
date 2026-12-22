"""Separable squared Euclidean distance to occupied voxels on CUDA."""
import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _axis(src, dst, PITCH, length, stride, FIRST: tl.constexpr, LAST: tl.constexpr,
              WIDTH: tl.constexpr, TILE: tl.constexpr, HALF_CELL: tl.constexpr):
        # One tile of query voxels on one line. Exhaustive integer minima
        # along each axis yield the exact 3D squared distance after three passes.
        line = tl.program_id(0)
        start = (line // stride) * length * stride + line % stride
        k = tl.arange(0, WIDTH)
        q = tl.program_id(1) * TILE + tl.arange(0, TILE)
        value = tl.load(src + start + k * stride, k < length, 0)
        if FIRST:
            value = tl.where(value != 0, 0, 1 << 28)
        value = tl.where(k < length, value, 1 << 28)
        delta = q[:, None] - k[None, :]
        d2 = tl.min(value[None, :] + delta * delta, axis=1)
        if LAST:
            # Scale in float64 before rounding the result to float32.
            pitch = tl.load(PITCH)
            result = tl.sqrt(d2.to(tl.float64)) * pitch
            if HALF_CELL:
                result -= 0.5 * pitch
        else:
            result = d2
        tl.store(dst + start + q * stride, result, q < length)


def distance_to(surface, pitch, device, *, half_cell=False):
    """Return None for grids better handled by SciPy or when CUDA is unavailable."""
    if (triton is None or torch.version.hip or surface.size < 1000000
            or surface.size > 200000000 or max(surface.shape) > 1024 or not surface.any()):
        return None
    try:
        with torch.cuda.device(device):
            src = torch.as_tensor(surface, device=device).contiguous()
            scale = torch.tensor(pitch, device=device, dtype=torch.float64)
            for axis in (2, 1, 0):
                n = src.shape[axis]
                dst = torch.empty_like(src, dtype=torch.float32 if axis == 0 else torch.int32)
                grid = (src.numel() // n, triton.cdiv(n, 16))
                _axis[grid](src, dst, scale, n, src.stride(axis), axis == 2, axis == 0,
                            triton.next_power_of_2(n), 16, half_cell)
                src = dst
            return src.cpu().numpy()
    except (RuntimeError, triton.compiler.errors.CompilationError) as exc:
        warnings.warn(f'CUDA distance transform unavailable, using SciPy: {exc}')
        return None
