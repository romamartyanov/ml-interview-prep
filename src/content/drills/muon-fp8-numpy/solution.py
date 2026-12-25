import numpy as np

# Muon's quintic Newton–Schulz coefficients (Keller Jordan, 2024)
A, B, C = 3.4445, -4.7750, 2.0315


def newton_schulz(G, steps=5, eps=1e-7):
    X = np.asarray(G, dtype=float) / (np.linalg.norm(G) + eps)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        S = X @ X.T
        X = A * X + (B * S + C * S @ S) @ X
    return X.T if tall else X


def muon_step(W, G, M, lr, beta=0.95, wd=0.0):
    M_new = beta * M + (1 - beta) * G
    U = (1 - beta) * G + beta * M_new  # Nesterov
    O = newton_schulz(U)
    rows, cols = W.shape
    W_new = W * (1 - lr * wd) - lr * max(1.0, rows / cols) ** 0.5 * O
    return W_new, M_new


def lion_step(W, G, M, lr, beta1=0.9, beta2=0.99, wd=0.0):
    c = beta1 * M + (1 - beta1) * G
    W_new = W - lr * (np.sign(c) + wd * W)
    M_new = beta2 * M + (1 - beta2) * G
    return W_new, M_new


def _round_float(x, mbits, emin, maxv):
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    _, ex = np.frexp(a)  # a = m * 2**ex, m in [0.5, 1)
    e = np.maximum(ex - 1, emin)  # floor(log2 a), but not below the subnormal exponent
    step = np.ldexp(1.0, e - mbits)
    q = np.minimum(np.round(a / step) * step, maxv)  # np.round: ties to even
    return np.sign(x) * q


def quantize_e4m3(x):
    return _round_float(x, 3, -6, 448.0)


def quantize_e2m1(x):
    return _round_float(x, 1, 0, 6.0)


FORMATS = {"e4m3": (quantize_e4m3, 448.0), "e2m1": (quantize_e2m1, 6.0)}


def quantize_blockwise(x, block=32, fmt="e4m3"):
    q, maxv = FORMATS[fmt]
    xb = np.asarray(x, dtype=float).reshape(-1, block)
    amax = np.abs(xb).max(axis=1)
    # smallest power of two with amax / scale <= max (log2 can be off by one at the edges, so fix it up)
    e = np.ceil(np.log2(np.where(amax > 0, amax / maxv, 1.0))).astype(int)
    e = np.where(amax / np.ldexp(1.0, e) > maxv, e + 1, e)
    e = np.where(amax / np.ldexp(1.0, e - 1) <= maxv, e - 1, e)
    scales = np.where(amax > 0, np.ldexp(1.0, e), 1.0)
    deq = q(xb / scales[:, None]) * scales[:, None]
    return deq.reshape(np.shape(x)), scales
