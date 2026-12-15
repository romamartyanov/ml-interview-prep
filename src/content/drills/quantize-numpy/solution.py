import numpy as np

# Integer quantization: q = clip(round(x / scale) + zero_point, qmin, qmax);  x_hat = scale * (q - zero_point)
# Use np.round (round half to even). Return integer arrays for q (any integer dtype).


def quantize_sym(x, bits):
    x = np.asarray(x, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    amax = float(np.abs(x).max()) if x.size else 0.0
    scale = amax / qmax if amax > 0 else 1.0
    q = np.clip(np.round(x / scale), -qmax, qmax).astype(np.int32)
    return q, scale


def quantize_asym(x, bits):
    x = np.asarray(x, dtype=np.float64)
    qmax = 2 ** bits - 1
    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    if hi == lo:
        return np.zeros(x.shape, dtype=np.int32), 1.0, 0
    scale = (hi - lo) / qmax
    zero_point = int(np.clip(np.round(-lo / scale), 0, qmax))
    q = np.clip(np.round(x / scale) + zero_point, 0, qmax).astype(np.int32)
    return q, scale, zero_point


def dequantize(q, scale, zero_point=0):
    return np.asarray(scale, dtype=np.float64) * (np.asarray(q, dtype=np.float64) - np.asarray(zero_point, dtype=np.float64))


def quantize_per_group(w, bits, group_size):
    w = np.asarray(w, dtype=np.float64)
    n = w.shape[-1]
    if group_size <= 0 or n % group_size:
        raise ValueError(f"last axis {n} is not divisible by group_size {group_size}")
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(*w.shape[:-1], n // group_size, group_size)
    amax = np.abs(g).max(axis=-1)
    scales = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.round(g / scales[..., None]), -qmax, qmax).astype(np.int32)
    return q.reshape(w.shape), scales


def effective_bits(bits, group_size, scale_bits=16, zero_bits=0):
    return bits + (scale_bits + zero_bits) / group_size
