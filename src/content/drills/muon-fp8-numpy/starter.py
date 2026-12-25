import numpy as np

# numpy only. Work in float64. Return NEW arrays; do not modify inputs in place.

# Muon's quintic Newton–Schulz coefficients (Keller Jordan, 2024)
A, B, C = 3.4445, -4.7750, 2.0315


def newton_schulz(G, steps=5, eps=1e-7):
    # X = G / (||G||_F + eps); if X has more rows than columns, work on X.T and transpose back at the end
    # repeat `steps` times:  S = X @ X.T ;  X = A*X + (B*S + C*S@S) @ X
    # returns an array with the shape of G
    raise NotImplementedError


def muon_step(W, G, M, lr, beta=0.95, wd=0.0):
    # momentum:  M_new = beta*M + (1 - beta)*G
    # Nesterov:  U = (1 - beta)*G + beta*M_new
    # W_new = W*(1 - lr*wd) - lr * sqrt(max(1, rows/cols)) * newton_schulz(U)
    # returns (W_new, M_new)
    raise NotImplementedError


def lion_step(W, G, M, lr, beta1=0.9, beta2=0.99, wd=0.0):
    # c = beta1*M + (1 - beta1)*G ;  W_new = W - lr*(sign(c) + wd*W)
    # M_new = beta2*M + (1 - beta2)*G      (note: two different betas)
    # returns (W_new, M_new)
    raise NotImplementedError


def quantize_e4m3(x):
    # round every value to the nearest FP8 E4M3 number (ties to even), keep the sign
    # E4M3: 3 mantissa bits, smallest normal exponent -6 (subnormals below 2**-6 use the step 2**-9), max 448
    # values above 448 saturate to 448 (no NaN, no inf)
    raise NotImplementedError


def quantize_blockwise(x, block=32, fmt="e4m3"):
    # x: 1-D array whose length is a multiple of `block`; fmt: "e4m3" (max 448) or "e2m1" (FP4, max 6)
    # per block: scale = smallest power of two with max|x_block| / scale <= format max (all-zero block: scale 1)
    # deq = quantize(x_block / scale) * scale
    # returns (deq with the shape of x, scales: one per block)
    raise NotImplementedError
