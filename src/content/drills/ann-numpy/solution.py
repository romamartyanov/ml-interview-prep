import numpy as np


def _l2sq(X, q):
    # squared L2 distance from q to every row of X (broadcasting; ||x||^2 - 2 x.q + ||q||^2 is the faster form)
    return ((X - q) ** 2).sum(axis=1)


def exact_topk(X, q, k, metric="l2"):
    X = np.asarray(X, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if metric == "l2":
        d = _l2sq(X, q)                      # smaller is better
    elif metric == "ip":
        d = -(X @ q)                         # larger inner product is better
    elif metric == "cos":
        d = -(X @ q) / (np.linalg.norm(X, axis=1) * np.linalg.norm(q))
    else:
        raise ValueError(f"unknown metric {metric!r}")
    k = min(k, len(d))
    # a stable sort keeps equal distances in index order, so ties go to the lower index
    return np.argsort(d, kind="stable")[:k]


def recall_at_k(approx_idx, exact_idx):
    exact = list(exact_idx)
    if not exact:
        return 1.0
    hit = len(set(np.asarray(approx_idx).tolist()[: len(exact)]) & set(np.asarray(exact).tolist()))
    return hit / len(exact)


def ivf_build(X, centroids):
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    # (n, nlist) squared distances; argmin returns the first minimum, so ties go to the lower centroid
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    assign = d.argmin(axis=1)
    return [np.flatnonzero(assign == c) for c in range(len(C))]


def ivf_search(X, centroids, lists, q, k, nprobe):
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    probe = np.argsort(_l2sq(C, q), kind="stable")[:nprobe]
    cand = np.sort(np.concatenate([np.asarray(lists[c], dtype=np.int64) for c in probe]))
    if cand.size == 0:
        return cand
    order = np.argsort(_l2sq(X[cand], q), kind="stable")[:k]
    return cand[order]


def pq_encode(X, codebooks):
    X = np.asarray(X, dtype=np.float64)
    B = np.asarray(codebooks, dtype=np.float64)       # (m, ksub, ds)
    m, ksub, ds = B.shape
    sub = X.reshape(len(X), m, ds)                     # (n, m, ds)
    # (n, m, ksub) squared distances from each sub-vector to each centroid of its sub-space
    d = ((sub[:, :, None, :] - B[None, :, :, :]) ** 2).sum(-1)
    return d.argmin(axis=2).astype(np.uint8)


def pq_adc(q, codes, codebooks):
    q = np.asarray(q, dtype=np.float64)
    B = np.asarray(codebooks, dtype=np.float64)
    codes = np.asarray(codes)
    m, ksub, ds = B.shape
    # look-up table: T[j, c] = ||q_j - B[j, c]||^2, computed once per query (ksub * d multiply-adds)
    T = ((q.reshape(m, 1, ds) - B) ** 2).sum(-1)       # (m, ksub)
    # each distance is m look-ups and adds
    return T[np.arange(m)[None, :], codes].sum(axis=1)
