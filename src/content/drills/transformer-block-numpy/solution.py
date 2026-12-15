import numpy as np

# Shapes: x is (T, d_model). Every weight matrix is used as x @ W, so W has shape (d_in, d_out).


def rms_norm(x, weight, eps=1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms * weight


def silu(z):
    return z / (1.0 + np.exp(-z))


def swiglu_ffn(x, w_gate, w_up, w_down):
    return (silu(x @ w_gate) * (x @ w_up)) @ w_down


def softmax(s, axis=-1):
    s = s - s.max(axis=axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=axis, keepdims=True)


def causal_self_attention(x, wq, wk, wv, wo, n_heads):
    T, d = x.shape
    dh = d // n_heads

    def heads(m):                                    # (T, d) -> (n_heads, T, dh)
        return m.reshape(T, n_heads, dh).transpose(1, 0, 2)

    q, k, v = heads(x @ wq), heads(x @ wk), heads(x @ wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)  # (n_heads, T, T)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)       # mask BEFORE softmax
    out = softmax(scores) @ v                        # (n_heads, T, dh)
    out = out.transpose(1, 0, 2).reshape(T, d)       # join the heads
    return out @ wo


def decoder_block(x, p):
    h = x + causal_self_attention(rms_norm(x, p["norm1"]), p["wq"], p["wk"], p["wv"], p["wo"], p["n_heads"])
    return h + swiglu_ffn(rms_norm(h, p["norm2"]), p["w_gate"], p["w_up"], p["w_down"])


def count_params(d_model, n_heads, d_ff, vocab, n_layers, n_kv_heads=None, tied=False):
    d = d_model
    kv = n_heads if n_kv_heads is None else n_kv_heads
    head_dim = d // n_heads
    attn = 2 * d * d + 2 * d * kv * head_dim
    ffn = 3 * d * d_ff
    norms = 2 * d
    per_layer = attn + ffn + norms
    embed = vocab * d
    head = 0 if tied else vocab * d
    return n_layers * per_layer + embed + d + head
