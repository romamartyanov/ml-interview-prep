import numpy as np

# Reference solution for the flash-attention-numpy drill.


def online_softmax(x_blocks):
    blocks = [np.asarray(b, dtype=float).ravel() for b in x_blocks]
    if sum(b.size for b in blocks) == 0:
        raise ValueError("online_softmax needs at least one logit")
    m, l = -np.inf, 0.0
    for b in blocks:                        # pass 1: streaming max and sum
        if b.size == 0:
            continue
        m_new = max(m, float(b.max()))
        l = l * np.exp(m - m_new) + float(np.exp(b - m_new).sum())   # exp(-inf) = 0 on the first block
        m = m_new
    x = np.concatenate(blocks)
    return np.exp(x - m) / l                # pass 2: normalise


def flash_attention(Q, K, V, block, causal=False):
    Q, K, V = (np.asarray(a, dtype=float) for a in (Q, K, V))
    n, d = Q.shape
    m_keys = K.shape[0]
    if block < 1:
        raise ValueError("block must be >= 1")
    if causal and n != m_keys:
        raise ValueError("causal attention here needs as many queries as keys")
    scale = 1.0 / np.sqrt(d)                # keeps the score variance near 1 for unit-variance q, k
    O = np.empty((n, V.shape[1]))
    lse = np.empty(n)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        q = Q[i0:i1] * scale
        m = np.full(i1 - i0, -np.inf)
        l = np.zeros(i1 - i0)
        acc = np.zeros((i1 - i0, V.shape[1]))
        for j0 in range(0, m_keys, block):
            if causal and j0 > i1 - 1:      # the whole key block is in the future: skip the tile
                break
            j1 = min(m_keys, j0 + block)
            s = q @ K[j0:j1].T
            if causal:
                rows = np.arange(i0, i1)[:, None]
                cols = np.arange(j0, j1)[None, :]
                s = np.where(cols <= rows, s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))     # finite: with causal + square, key i0 is always visible
            alpha = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = alpha * l + p.sum(axis=1)
            acc = alpha[:, None] * acc + p @ V[j0:j1]
            m = m_new
        O[i0:i1] = acc / l[:, None]
        lse[i0:i1] = m + np.log(l)
    return O, lse


def sliding_window_mask(n, w):
    if w < 1:
        raise ValueError("window must be >= 1")
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    return (j <= i) & (i - j < w)


def _phi(x):
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))


def linear_attention_parallel(Q, K, V, causal=True):
    Q, K, V = (np.asarray(a, dtype=float) for a in (Q, K, V))
    A = _phi(Q) @ _phi(K).T
    if causal:
        A = np.tril(A)
    return (A @ V) / A.sum(axis=1, keepdims=True)


def linear_attention_recurrent(Q, K, V):
    Q, K, V = (np.asarray(a, dtype=float) for a in (Q, K, V))
    S = np.zeros((Q.shape[1], V.shape[1]))
    z = np.zeros(Q.shape[1])
    out = np.empty((Q.shape[0], V.shape[1]))
    for t, (q, k, v) in enumerate(zip(_phi(Q), _phi(K), V)):
        S += np.outer(k, v)
        z += k
        out[t] = q @ S / (q @ z)
    return out


def kv_bytes_per_token(kind, n_layers, bytes_per_elem, n_kv_heads=None, head_dim=None, d_c=None, d_r=None):
    if kind in ("mha", "gqa"):
        return int(2 * n_layers * n_kv_heads * head_dim * bytes_per_elem)
    if kind == "mla":
        return int(n_layers * (d_c + d_r) * bytes_per_elem)
    raise ValueError(f"unknown kind {kind!r}")
