import numpy as np

# X: (n, d) database vectors, q: (d,) query. Inputs may be lists or arrays; do not modify them.
# Tie rule everywhere: when two distances are equal, the lower index comes first.


def exact_topk(X, q, k, metric="l2"):
    # metric "l2": smallest squared Euclidean distance first; "ip": largest inner product first;
    # "cos": largest cosine similarity first. Return an integer array of the k best indices, best first.
    # Hint: compute all n scores at once with X @ q, then np.argsort(..., kind="stable") (or argpartition + a stable sort).
    raise NotImplementedError


def recall_at_k(approx_idx, exact_idx):
    # |approx ∩ exact| / k with k = len(exact_idx); order does not matter;
    # only the first k entries of approx_idx count, and missing entries count as misses
    raise NotImplementedError


def ivf_build(X, centroids):
    # inverted lists: a Python list with one integer array per centroid,
    # lists[c] = ascending indices of the vectors whose nearest centroid (L2) is c
    raise NotImplementedError


def ivf_search(X, centroids, lists, q, k, nprobe):
    # L2 only. Rank the centroids by distance to q, scan the lists of the nprobe closest,
    # return the k best candidate indices (best first). Fewer than k candidates: return all of them, sorted.
    raise NotImplementedError


def pq_encode(X, codebooks):
    # codebooks: (m, ksub, d // m) with ksub <= 256. Split each vector into m sub-vectors of length d // m;
    # code[i, j] = index of the nearest centroid of sub-space j. Return an (n, m) uint8 array.
    raise NotImplementedError


def pq_adc(q, codes, codebooks):
    # asymmetric distance computation: build the (m, ksub) table T[j, c] = ||q_j - codebooks[j, c]||^2 once,
    # then distance[i] = sum_j T[j, codes[i, j]]. Return an (n,) float array of approximate squared L2 distances.
    raise NotImplementedError
