import numpy as np

# Images are arrays of shape (H, W, C). A patch is flattened in (p, p, C) order:
# pixel rows of the patch one after another, the C channel values of each pixel kept together.


def patchify(img, p):
    # (H, W, C) -> (N, p*p*C), N = (H/p) * (W/p), patches in raster order (row by row, left to right)
    # raise ValueError if H or W is not divisible by p
    raise NotImplementedError


def unpatchify(patches, h, w, p, c):
    # (N, p*p*C) -> (h, w, c), the exact inverse of patchify
    raise NotImplementedError


def num_tokens(h, w, p, cls=True):
    # number of tokens the encoder sees: patches, plus 1 for [CLS] when cls=True
    # raise ValueError if h or w is not divisible by p
    raise NotImplementedError


def embed_patches(img, p, W, b):
    # linear patch embedding: (H, W, C) -> (N, D) with W: (p*p*C, D), b: (D,)
    raise NotImplementedError


def sincos_2d(grid_h, grid_w, dim):
    # fixed 2D sin-cos position embeddings, shape (grid_h * grid_w, dim), raster order; dim % 4 == 0
    # layout of each row: [sin(y*w), cos(y*w), sin(x*w), cos(x*w)], each block dim/4 numbers,
    # w_k = 1 / 10000 ** (k / (dim/4)) for k = 0 .. dim/4 - 1; y = patch row, x = patch column
    # raise ValueError if dim is not divisible by 4
    raise NotImplementedError
