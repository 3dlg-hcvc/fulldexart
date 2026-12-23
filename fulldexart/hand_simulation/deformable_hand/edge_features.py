"""Inference on disjoint contact graphs with valid edges sorted by destination.

Gather directly into the linear layer's autocast dtype. Residuals and the
per-node sum stay in float32, in original edge order. No training buffers
are modified. The graph builders guarantee valid, nonnegative indices.
"""
import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _pack(E, H, Dst, Src, Out, N, WIDTH: tl.constexpr, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, WIDTH)
        valid = row < N
        dst = tl.load(Dst + row, valid, 0)
        src = tl.load(Src + row, valid, 0)
        out = Out + row[:, None] * (3 * WIDTH) + col[None, :]
        for k in tl.static_range(3):
            if k == 0:
                a = tl.load(E + row[:, None] * WIDTH + col[None, :], valid[:, None], 0.)
            elif k == 1:
                a = tl.load(H + dst[:, None] * WIDTH + col[None, :])
            else:
                a = tl.load(H + src[:, None] * WIDTH + col[None, :])
            tl.store(out + k * WIDTH, a, valid[:, None])


    @triton.jit
    def _project(E, H, Dst, Src, W, Bias, Out, N, ROWS: tl.constexpr, K: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, 128)
        valid = row < N
        dst = tl.load(Dst + row, valid, 0)
        src = tl.load(Src + row, valid, 0)
        acc = tl.full((ROWS, 128), 0., tl.float32)
        # Same channel order as cat([edge, destination, source]). Keep one
        # accumulator across all three inputs, rounding only after bias.
        for part in tl.static_range(3):
            for tile in tl.static_range(128 // K):
                k = tile * K + tl.arange(0, K)
                if part == 0:
                    x = tl.load(E + row[:, None] * 128 + k[None, :], valid[:, None], 0.)
                elif part == 1:
                    x = tl.load(H + dst[:, None] * 128 + k[None, :])
                else:
                    x = tl.load(H + src[:, None] * 128 + k[None, :])
                weight = tl.load(W + col[:, None] * 384 + part * 128 + k[None, :])
                acc = tl.dot(x.to(tl.bfloat16), tl.trans(weight), acc)
        bias = tl.load(Bias + col)
        # Match autocast rounding before and after SiLU.
        x = (acc + bias[None, :]).to(tl.bfloat16).to(tl.float32)
        activated = x / (1. + tl.exp(-x))
        tl.store(Out + row[:, None] * 128 + col[None, :], activated, valid[:, None])


def project(layer, activation, e, h, dst, src):
    """Apply the first edge linear layer and SiLU without writing its 384-channel input."""
    weight, bias = layer.weight, layer.bias
    if (triton is not None and e.is_cuda and not torch.version.hip and not torch.is_grad_enabled()
            and 1024 <= len(e) < 2**31 // 384 and e.shape[1] == h.shape[1] == 128
            and type(layer) is torch.nn.Linear and type(activation) is torch.nn.SiLU
            and weight.shape == (128, 384) and bias is not None
            and e.dtype == h.dtype == weight.dtype == bias.dtype == torch.float32
            and torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda') == torch.bfloat16
            and all(t.is_contiguous() and t.device == e.device for t in (e, h, dst, src, weight, bias))
            and torch.cuda.get_device_capability(e.device)[0] >= 8):
        try:
            with torch.cuda.device(e.device):
                out = torch.empty((len(e), 128), device=e.device, dtype=torch.bfloat16)
                _project[(triton.cdiv(len(e), 64),)](
                    e, h, dst, src, weight.bfloat16(), bias.bfloat16(), out, len(e), 64, 32, num_warps=4
                )
                return out
        except triton.compiler.errors.CompilationError as exc:
            warnings.warn(f'Contact projection unavailable, using Torch: {exc}')
    return activation(layer(pack(e, h, dst, src)))


def pack(e, h, dst, src):
    if (triton is not None and e.is_cuda and not torch.version.hip and not torch.is_grad_enabled()
            and len(e) >= 1024 and e.shape[1] == 128 and h.shape[1] == 128
            and e.is_contiguous() and h.is_contiguous() and dst.is_contiguous() and src.is_contiguous()
            and e.dtype == h.dtype == torch.float32 and torch.is_autocast_enabled()
            and torch.get_autocast_dtype('cuda') == torch.bfloat16):
        try:
            with torch.cuda.device(e.device):
                out = torch.empty((len(e), 384), device=e.device, dtype=torch.bfloat16)
                _pack[(triton.cdiv(len(e), 16),)](e, h, dst, src, out, len(e), 128, 16)
                return out
        except triton.compiler.errors.CompilationError as exc:
            warnings.warn(f'Contact edge packing unavailable, using Torch: {exc}')
    return torch.cat([e, h[dst], h[src]], 1)


if triton is not None:
    @triton.jit
    def _sum_edges(E, Update, Starts, Total, WIDTH: tl.constexpr):
        node = tl.program_id(0)
        start = tl.load(Starts + node)
        stop = tl.load(Starts + node + 1)
        col = tl.arange(0, WIDTH)
        value = tl.full((WIDTH,), 0., tl.float32)
        for i in range(start, stop):
            offset = i * WIDTH + col
            edge = tl.load(E + offset) + tl.load(Update + offset)
            tl.store(E + offset, edge)
            value += edge
        tl.store(Total + node * WIDTH + col, value)


def segments(e, dst, n):
    """Boundaries for every layer, including empty rows for isolated nodes."""
    if (triton is not None and e.is_cuda and not torch.version.hip and not torch.is_grad_enabled()
            and 1024 <= len(e) < 2**31 // 384 and e.shape[1] == 128 and e.is_contiguous()
            and e.dtype == torch.float32 and dst.device == e.device and dst.dtype == torch.long):
        return torch.searchsorted(dst, torch.arange(n + 1, device=e.device))
    return None


def add_and_sum(e, update, starts, dst, h):
    """The old edge state is dead after the MLP, so reuse it for the residual."""
    total = torch.empty(h.shape, dtype=torch.float32, device=h.device)
    if starts is not None and update.is_contiguous() and update.dtype == torch.float32:
        try:
            with torch.cuda.device(e.device):
                _sum_edges[(len(h),)](e, update, starts, total, 128, num_warps=1)
                return e, total
        except triton.compiler.errors.CompilationError as exc:
            warnings.warn(f'Contact edge reduction unavailable, using Torch: {exc}')
    e = e + update
    return e, total.zero_().index_add_(0, dst, e.float())
