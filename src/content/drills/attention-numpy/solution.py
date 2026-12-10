import numpy as np


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)          # all -inf row: avoid inf - inf
    e = np.exp(x - m)
    s = np.sum(e, axis=axis, keepdims=True)
    return np.divide(e, s, out=np.zeros_like(e), where=s > 0)


def causal_mask(n):
    return np.tril(np.ones((n, n), dtype=bool))


def attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    w = softmax(scores, axis=-1)
    return w @ V, w


def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, causal=True):
    n, d = X.shape
    dh = d // n_heads

    def split(T):  # (n, d) -> (h, n, dh)
        return T.reshape(n, n_heads, dh).transpose(1, 0, 2)

    q, k, v = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    out, _ = attention(q, k, v, causal_mask(n) if causal else None)
    return out.transpose(1, 0, 2).reshape(n, d) @ Wo
