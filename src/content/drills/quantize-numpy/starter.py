import numpy as np

# Integer quantization: q = clip(round(x / scale) + zero_point, qmin, qmax);  x_hat = scale * (q - zero_point)
# Use np.round (round half to even). Return integer arrays for q (any integer dtype).


def quantize_sym(x, bits):
    # symmetric: zero point 0, codes in [-(2**(bits-1) - 1), 2**(bits-1) - 1], e.g. -7..7 for 4 bits
    # scale = max|x| / qmax; if x is all zeros, use scale = 1.0
    # return (q, scale)
    raise NotImplementedError


def quantize_asym(x, bits):
    # asymmetric: codes in [0, 2**bits - 1]; widen the range to include 0: lo = min(x.min(), 0), hi = max(x.max(), 0)
    # scale = (hi - lo) / (2**bits - 1); zero_point = round(-lo / scale) (an integer); if hi == lo use scale 1.0, zero 0
    # return (q, scale, zero_point)
    raise NotImplementedError


def dequantize(q, scale, zero_point=0):
    # scale * (q - zero_point), as float; scale / zero_point may be arrays that broadcast with q
    raise NotImplementedError


def quantize_per_group(w, bits, group_size):
    # symmetric quantization with one scale per `group_size` consecutive values along the LAST axis
    # w: shape (..., n) with n % group_size == 0, else raise ValueError
    # return (q, scales): q has w's shape, scales has shape (..., n // group_size); all-zero group -> scale 1.0
    raise NotImplementedError


def effective_bits(bits, group_size, scale_bits=16, zero_bits=0):
    # bits per weight including the stored scale (and zero point) of each group
    raise NotImplementedError
