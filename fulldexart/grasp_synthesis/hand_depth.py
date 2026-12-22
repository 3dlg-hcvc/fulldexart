"""Exact maximum penetration against a changing sampled hand surface."""
import warnings

import numpy as np
from scipy.spatial import cKDTree
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_failed = False


if triton is not None:
    @triton.jit
    def _nearest(samples, queries, out, n, BLOCK: tl.constexpr):
        row, block = tl.program_id(0), tl.program_id(1)
        k = block * BLOCK + tl.arange(0, BLOCK)
        dx = tl.load(samples + 3 * k, k < n, 0.) - tl.load(queries + 3 * row)
        dy = tl.load(samples + 3 * k + 1, k < n, 0.) - tl.load(queries + 3 * row + 1)
        dz = tl.load(samples + 3 * k + 2, k < n, 0.) - tl.load(queries + 3 * row + 2)
        d2 = tl.where(k < n, dx * dx + dy * dy + dz * dz, float('inf'))
        tl.store(out + row * tl.num_programs(1) + block, tl.min(d2, 0))


def _maximum(samples, points, coarse):
    """Any sample bounds nearest distance from above. Only full searches update best."""
    if len(points) > 32:
        bounds = coarse.query(points, eps=1.)[0]
        order = np.argsort(-bounds)
        points = points[order]
        bounds = bounds[order]
    queries = torch.as_tensor(points, device=samples.device, dtype=torch.float64).contiguous()
    best = 0.
    for i in range(0, len(points), 32):
        if i and bounds[i] <= best:
            break
        q = queries[i:i + 32]
        out = samples.new_empty(len(q), triton.cdiv(len(samples), 512))
        # Float64, same xyz accumulation order as cKDTree.
        _nearest[out.shape](samples, q, out, len(samples), BLOCK=512, enable_fp_fusion=False)
        best = max(best, np.sqrt(float(out.amin(1).max())))
    return best * 1000


def maximum_depths(samples, groups):
    """One small tree for both contact groups. Return None to use the full CPU tree."""
    global _failed
    if _failed or triton is None or torch.version.hip or not samples.is_cuda:
        return None
    samples = samples.to(dtype=torch.float64).contiguous()
    coarse = None
    if any(len(p) > 32 for p in groups):
        coarse = cKDTree(samples[::16].cpu().numpy(), balanced_tree=False, compact_nodes=False, leafsize=32)
    try:
        with torch.cuda.device(samples.device):
            return [_maximum(samples, p, coarse) for p in groups]
    except (RuntimeError, triton.compiler.errors.CompilationError) as exc:
        warnings.warn(f'GPU hand distance unavailable, using CPU tree: {exc}')
        _failed = True
        return None
