"""CPU contact graph shared by training and inference."""

import numpy as np
from scipy.spatial import cKDTree


def knn_graph(x, k):
    """Return symmetric edges in lexicographic order, matching the Torch graph."""
    n = len(x)
    if not k:
        return np.empty((2, 0), dtype=np.int32)
    _, nb = cKDTree(x).query(x, k=k + 1)
    src = nb[:, 1:].ravel()
    dst = np.repeat(np.arange(n, dtype=np.int64), k)
    # Sorting scalar keys avoids NumPy's much slower structured row sort.
    codes = np.unique(np.concatenate([dst * n + src, src * n + dst]))
    return np.stack(np.divmod(codes, n)).astype(np.int32)
