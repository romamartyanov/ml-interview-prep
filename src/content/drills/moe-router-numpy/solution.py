import math

import numpy as np


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def topk_route(logits, k, renorm=True):
    logits = np.asarray(logits, dtype=np.float64)
    T, N = logits.shape
    if not 1 <= k <= N:
        raise ValueError(f"k = {k} must be between 1 and N = {N}")
    p = _softmax(logits)
    # stable sort on -p: equal probabilities keep index order, so the lower index wins
    idx = np.argsort(-p, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(p, idx, axis=1)
    if renorm:
        w = w / w.sum(axis=1, keepdims=True)
    return idx, w


def moe_forward(x, W_r, experts, k, renorm=True):
    x = np.asarray(x, dtype=np.float64)
    idx, w = topk_route(x @ W_r, k, renorm)
    y = np.zeros_like(x)
    for e, (W1, W2) in enumerate(experts):
        tok, slot = np.nonzero(idx == e)  # tokens that chose expert e, and in which slot
        if tok.size:
            out = np.maximum(x[tok] @ W1, 0.0) @ W2
            np.add.at(y, tok, w[tok, slot][:, None] * out)
    return y


def switch_aux_loss(probs, idx, n_experts):
    probs = np.asarray(probs, dtype=np.float64)
    idx = np.asarray(idx).reshape(len(probs), -1)
    T, k = idx.shape
    f = np.bincount(idx.ravel(), minlength=n_experts) / (T * k)
    P = probs.mean(axis=0)
    return float(n_experts * np.sum(f * P))


def expert_capacity(n_tokens, n_experts, k, cf):
    return int(math.ceil(cf * k * n_tokens / n_experts - 1e-9))


def dispatch_with_capacity(idx, n_experts, capacity):
    idx = np.asarray(idx)
    flat = idx.reshape(len(idx), -1)
    kept = np.zeros(flat.shape, dtype=bool)
    load = np.zeros(n_experts, dtype=int)
    for t in range(flat.shape[0]):
        for j in range(flat.shape[1]):
            e = flat[t, j]
            if load[e] < capacity:
                kept[t, j] = True
            load[e] += 1
    return kept.reshape(idx.shape), load
