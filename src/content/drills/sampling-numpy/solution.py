import numpy as np


def softmax_t(logits, temperature=1.0):
    z = np.asarray(logits, dtype=float)
    if temperature <= 0:
        out = np.zeros_like(z)
        out[np.argmax(z)] = 1.0
        return out
    z = (z - z.max()) / temperature       # subtract the max first: no overflow, even for tiny T
    e = np.exp(z)                         # exp(-inf) = 0
    return e / e.sum()


def top_k_filter(logits, k):
    z = np.asarray(logits, dtype=float)
    if k >= len(z):
        return z.copy()
    out = np.full_like(z, -np.inf)
    keep = np.argsort(-z, kind="stable")[:k]
    out[keep] = z[keep]
    return out


def top_p_filter(logits, p):
    z = np.asarray(logits, dtype=float)
    if p >= 1:
        return z.copy()
    probs = softmax_t(z)
    order = np.argsort(-probs, kind="stable")
    before = np.cumsum(probs[order]) - probs[order]   # mass of the better tokens; 0 for the top one
    keep = order[before < p]
    out = np.full_like(z, -np.inf)
    out[keep] = z[keep]
    return out


def min_p_filter(logits, min_p):
    z = np.asarray(logits, dtype=float)
    if min_p <= 0:
        return z.copy()
    probs = softmax_t(z)
    return np.where(probs >= min_p * probs.max(), z, -np.inf)


def sample(logits, rng, temperature=1.0, top_k=None, top_p=None):
    z = np.asarray(logits, dtype=float)
    if temperature <= 1e-5:
        return int(np.argmax(z))
    z = z / temperature
    if top_k is not None:
        z = top_k_filter(z, top_k)
    if top_p is not None:
        z = top_p_filter(z, top_p)
    probs = softmax_t(z)
    return int(rng.choice(len(probs), p=probs))
