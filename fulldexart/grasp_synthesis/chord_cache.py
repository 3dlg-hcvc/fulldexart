"""Share a placement field between pair workers in one episode invocation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def shared_field(inputs, compute):
    """Serialize only numeric arrays and metadata. Each reader owns its mutable seed lists."""
    root = os.environ.get('FULLDEXART_CHORD_CACHE')
    if not root:
        return compute()
    import fcntl
    from fulldexart.grasp_synthesis.placement import _jsonable

    h = hashlib.sha256()
    for name, value in sorted(inputs.items()):
        h.update(name.encode())
        if isinstance(value, np.ndarray):
            a = np.ascontiguousarray(value)
            h.update(repr((a.shape, a.dtype.str)).encode())
            h.update(a.data)
        else:
            h.update(json.dumps(_jsonable(value), sort_keys=True).encode())
    path = Path(root) / (h.hexdigest() + '.npz')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                out = json.loads(str(data['metadata']))
                out['pick_why'] = {int(k): v for k, v in out['pick_why'].items()}
                out['terms'] = {}
                for k in data.files:
                    if k.startswith('term_'):
                        out['terms'][k[5:]] = data[k]
                    elif k not in ('metadata', 'ok'):
                        out[k] = data[k]
                print('   chord stage: reused episode field', flush=True)
                return out, data['ok']

        out, ok = compute()
        arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
        metadata = {k: v for k, v in out.items() if k not in arrays and k != 'terms'}
        arrays.update({'term_' + k: v for k, v in out['terms'].items()})
        # A worker can be interrupted during a write. Publish only complete fields.
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            np.savez(tmp, metadata=json.dumps(_jsonable(metadata)), ok=ok, **arrays)
        os.replace(tmp.name, path)
        return out, ok
