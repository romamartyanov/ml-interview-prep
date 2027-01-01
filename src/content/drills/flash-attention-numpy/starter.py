import numpy as np

# numpy only. Work in float64. Return NEW arrays; do not modify inputs in place.
# Q: (n, d), K: (m, d), V: (m, dv). Scores are Q @ K.T / sqrt(d).


def online_softmax(x_blocks):
    # x_blocks: a list of 1-D arrays (some may be empty); together they are one row of logits.
    # Pass 1, over the blocks: keep a running max m and a running sum l = sum(exp(x - m)),
    #   rescaling l by exp(m_old - m_new) whenever the max grows.
    # Pass 2: return exp(x - m) / l for the concatenated row, as one 1-D array.
    # Must not overflow for logits around 1e4. Total length 0 -> ValueError.
    raise NotImplementedError


def flash_attention(Q, K, V, block, causal=False):
    # Tiled forward pass, FA-2 order: for each block of `block` query rows, stream over blocks of
    # `block` key/value rows, keeping per row: running max m, running sum l, un-normalised output acc.
    # block >= 1 (else ValueError); it does not have to divide n or m.
    # causal=True: query i may attend to keys j <= i; requires n == m (else ValueError).
    #   Skip key blocks that are entirely in the future of the whole query block.
    # returns (O, lse): O = acc / l of shape (n, dv); lse = m + log(l) of shape (n,)
    raise NotImplementedError


def sliding_window_mask(n, w):
    # (n, n) boolean, True where query i may attend to key j: j <= i and i - j < w
    # (causal, window w INCLUDES the token itself; w = 1 -> only itself). w < 1 -> ValueError.
    raise NotImplementedError


def linear_attention_parallel(Q, K, V, causal=True):
    # phi(x) = elu(x) + 1 (x + 1 for x > 0, exp(x) otherwise), applied elementwise.
    # A = phi(Q) @ phi(K).T, lower-triangular (j <= i) if causal.
    # returns (A @ V) / A.sum(axis=1, keepdims=True), shape (n, dv)
    raise NotImplementedError


def linear_attention_recurrent(Q, K, V):
    # Causal recurrent form with a (d, dv) state S and a (d,) normaliser z, both starting at zero:
    #   S += outer(phi(k_t), v_t); z += phi(k_t); out_t = phi(q_t) @ S / (phi(q_t) @ z)
    # Must equal linear_attention_parallel(Q, K, V, causal=True).
    raise NotImplementedError


def kv_bytes_per_token(kind, n_layers, bytes_per_elem, n_kv_heads=None, head_dim=None, d_c=None, d_r=None):
    # Cache bytes per token for the whole model.
    # "mha" or "gqa": 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem
    #   (for "mha", n_kv_heads is the number of attention heads)
    # "mla": n_layers * (d_c + d_r) * bytes_per_elem   (latent + shared RoPE key)
    # any other kind -> ValueError. Return an int.
    raise NotImplementedError
