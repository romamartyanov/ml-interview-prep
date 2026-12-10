import numpy as np


def softmax(x, axis=-1):
    # numerically stable; an all -inf row must give zeros
    raise NotImplementedError


def causal_mask(n):
    # bool (n, n), True = may attend
    raise NotImplementedError


def attention(Q, K, V, mask=None):
    # returns (out, weights)
    raise NotImplementedError


def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, causal=True):
    raise NotImplementedError
