import numpy as np

# Shapes follow PyTorch: x is (N, C_in, H, W), w is (C_out, C_in, k_h, k_w), b is (C_out,) or None.
# stride, padding and dilation are an int or a pair (along H, along W).
# Like PyTorch, compute cross-correlation: do NOT flip the kernel.


def conv2d_output_size(n, k, s=1, p=0, d=1):
    # output length along one axis: floor((n + 2p - d(k - 1) - 1) / s) + 1, as an int
    raise NotImplementedError


def conv2d(x, w, b=None, stride=1, padding=0, dilation=1):
    # (N, C_in, H, W), (C_out, C_in, k_h, k_w) -> (N, C_out, H_out, W_out); zero padding
    raise NotImplementedError


def receptive_field(layers):
    # layers: list of (k, s, d) tuples, input first -> receptive field size (int) of the last layer
    raise NotImplementedError
