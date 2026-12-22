"""CUDA-graph replay of pure tensor functions on the sampler's hot path: the same computation with fewer kernel launches.

The sampler decodes a handful of body quantities thousands of times per frame with tiny tensors: the cost is the
launch of hundreds of small kernels, not their arithmetic. Graphed(fn) captures fn's kernels once per input signature
(shapes, strides, dtypes, alignment) and replays them: the captured kernels are exactly the ones eager mode launches for
those inputs, so the results are bitwise the same. Inputs are copied into static buffers with the caller's strides and
alignment; outputs are cloned. fn runs eagerly on CPU, with autograd on, and for a signature whose capture fails; fn
must avoid host syncs. For draws using the default CUDA generator, set uses_rng to isolate warmup draws. A signature is captured on its second call
(one-off shapes stay eager); inside another capture fn runs eagerly (its kernels join the outer graph)."""
from __future__ import annotations


from contextlib import contextmanager, nullcontext

import torch
_POOL = None
_WARNED = set()
_MISSING = object()


_STREAMS = {}


@contextmanager
def capture(graph, pool):
    """Capture small inference graphs without collecting the entire Python heap per block."""
    device = torch.cuda.current_device()
    # Keep Torch's normal cache cleanup when device memory is tight.
    if torch.cuda.mem_get_info(device)[0] < 2 * 1024**3:
        with torch.cuda.graph(graph, pool=pool):
            yield
        return
    if device not in _STREAMS:
        _STREAMS[device] = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(_STREAMS[device]):
        graph.capture_begin(pool=pool)
        try:
            yield
        finally:
            graph.capture_end()


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = torch.cuda.graph_pool_handle()
    return _POOL


def _static_like(a):
    """An uninitialised tensor with a's shape, strides, dtype, device and data-pointer alignment (mod 16 bytes)."""
    es = a.element_size()
    span = 1 + sum((s - 1) * st for s, st in zip(a.shape, a.stride())) if a.numel() else 1
    off = (a.data_ptr() % 16) // es
    base = torch.empty(span + off + 16 // es, dtype=a.dtype, device=a.device)
    return base.as_strided(a.shape, a.stride(), storage_offset=off)


_DIX = {}


def dix(lst, dev):
    """A device LongTensor of the ints `lst`, built once per (lst, device): indexing a CUDA tensor with a Python list copies
    the list to the device on every call, which synchronises the stream (the same indexing kernel either way)."""
    k = (tuple(int(i) for i in lst), str(dev))
    t = _DIX.get(k)
    if t is None:
        t = _DIX[k] = torch.tensor(k[0], dtype=torch.long, device=dev)
    return t


def _dedup(t):
    """t without the repeats of its broadcast (stride-0) dimensions: a view that can be written to (copy_ into an expanded
    tensor is refused), covering the same memory."""
    if not any(st == 0 and sz > 1 for sz, st in zip(t.shape, t.stride())):
        return t
    return t[tuple(slice(0, 1) if (st == 0 and sz > 1) else slice(None) for sz, st in zip(t.shape, t.stride()))]


class Graphed:
    def __init__(self, fn, name="", min_calls=2, *, uses_rng=False):
        self.uses_rng = uses_rng
        self.fn, self.name, self.cache, self.min_calls, self.seen = fn, name, {}, min_calls, {}

    @staticmethod
    def _key(args):
        return tuple((tuple(a.shape), a.stride(), a.dtype, str(a.device), a.data_ptr() % 16) for a in args)

    def __call__(self, *args):
        if torch.is_grad_enabled() or not all(torch.is_tensor(a) and a.is_cuda for a in args):
            return self.fn(*args)
        if torch.cuda.is_current_stream_capturing():
            return self.fn(*args)
        key = self._key(args)
        ent = self.cache.get(key, _MISSING)
        if ent is None:                                     # (a signature whose capture failed)
            return self.fn(*args)
        if ent is _MISSING:
            n = self.seen.get(key, 0) + 1
            if n < self.min_calls:
                self.seen[key] = n
                return self.fn(*args)
            self.seen.pop(key, None)
            try:
                sin = [_static_like(a) for a in args]
                for s, a in zip(sin, args):
                    _dedup(s).copy_(_dedup(a))
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                # CUDA replay advances the generator on each real draw. Warmup
                # launches must leave its offset unchanged, including on fallback.
                rng = torch.random.fork_rng(devices=[args[0].device]) if self.uses_rng else nullcontext()
                with rng, torch.cuda.stream(side):
                    for _ in range(2):
                        self.fn(*sin)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with capture(g, _pool()):
                    out = self.fn(*sin)
            except RuntimeError as exc:                     # not capturable (a host sync inside, an overlapping input):
                if self.name not in _WARNED:                # eager for this signature (an error of fn itself recurs there)
                    _WARNED.add(self.name)
                    print(f"[fastgraph] {self.name}: capture failed, eager ({str(exc).splitlines()[0][:120]})", flush=True)
                self.cache[key] = None
                return self.fn(*args)
            out = out if isinstance(out, tuple) else (out,)
            ent = (g, sin, out)
            self.cache[key] = ent
        g, sin, out = ent
        for s, a in zip(sin, args):
            _dedup(s).copy_(_dedup(a))
        g.replay()
        res = tuple(o.clone() for o in out)
        return res if len(res) > 1 else res[0]
