import numpy as np

# Shapes: x is (T, d_model). Every weight matrix is used as x @ W, so W has shape (d_in, d_out).


def rms_norm(x, weight, eps=1e-6):
    # x / sqrt(mean(x**2 over the last axis) + eps) * weight; weight: (d_model,)
    raise NotImplementedError


def swiglu_ffn(x, w_gate, w_up, w_down):
    # (silu(x @ w_gate) * (x @ w_up)) @ w_down, where silu(z) = z * sigmoid(z)
    # w_gate, w_up: (d_model, d_ff); w_down: (d_ff, d_model)
    raise NotImplementedError


def causal_self_attention(x, wq, wk, wv, wo, n_heads):
    # wq, wk, wv, wo: (d_model, d_model). Split into n_heads heads of size d_model // n_heads,
    # scores / sqrt(head size), causal mask (a token sees itself and earlier tokens),
    # stable softmax over the keys, mix the values, join the heads, project with wo.
    raise NotImplementedError


def decoder_block(x, params):
    # Pre-norm Llama-style block:
    #   h   = x + attention(rms_norm(x, params["norm1"]))
    #   out = h + ffn(rms_norm(h, params["norm2"]))
    # params keys: "norm1", "wq", "wk", "wv", "wo", "n_heads", "norm2", "w_gate", "w_up", "w_down"
    raise NotImplementedError


def count_params(d_model, n_heads, d_ff, vocab, n_layers, n_kv_heads=None, tied=False):
    # Llama-style model, no biases:
    #   per layer: W_Q and W_O (d × d), W_K and W_V (d × n_kv_heads·head_dim),
    #              SwiGLU FFN (3 matrices of d × d_ff), two RMSNorm weights (d each)
    #   plus: token embedding (vocab × d), final RMSNorm (d), output head (vocab × d) unless tied
    # n_kv_heads=None means n_kv_heads = n_heads (plain multi-head attention)
    raise NotImplementedError
