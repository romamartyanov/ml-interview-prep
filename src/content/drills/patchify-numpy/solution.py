import numpy as np

# Images are arrays of shape (H, W, C). A patch is flattened in (p, p, C) order:
# pixel rows of the patch one after another, the C channel values of each pixel kept together.


def patchify(img, p):
    h, w, c = img.shape
    if h % p or w % p:
        raise ValueError(f"image {h}x{w} is not divisible by patch size {p}")
    gh, gw = h // p, w // p
    x = img.reshape(gh, p, gw, p, c)          # split each axis into (grid index, offset inside the patch)
    x = x.transpose(0, 2, 1, 3, 4)            # (gh, gw, p, p, c): grid axes first
    return x.reshape(gh * gw, p * p * c)       # raster order, (p, p, c) flatten


def unpatchify(patches, h, w, p, c):
    gh, gw = h // p, w // p
    if patches.shape != (gh * gw, p * p * c):
        raise ValueError(f"expected shape {(gh * gw, p * p * c)}, got {patches.shape}")
    x = patches.reshape(gh, gw, p, p, c).transpose(0, 2, 1, 3, 4)
    return x.reshape(h, w, c)


def num_tokens(h, w, p, cls=True):
    if h % p or w % p:
        raise ValueError(f"image {h}x{w} is not divisible by patch size {p}")
    return (h // p) * (w // p) + (1 if cls else 0)


def embed_patches(img, p, W, b):
    return patchify(img, p) @ W + b            # the same W for every patch = a conv with kernel = stride = p


def _sincos_1d(pos, dim):
    # pos: (M,) -> (M, dim) as [sin(pos * w), cos(pos * w)], w_k = 1 / 10000 ** (k / (dim/2))
    omega = 1.0 / 10000 ** (np.arange(dim // 2) / (dim // 2))
    angles = np.outer(pos, omega)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


def sincos_2d(grid_h, grid_w, dim):
    if dim % 4:
        raise ValueError(f"dim must be divisible by 4, got {dim}")
    ys, xs = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")   # (grid_h, grid_w) each
    ey = _sincos_1d(ys.reshape(-1), dim // 2)   # first half: the row
    ex = _sincos_1d(xs.reshape(-1), dim // 2)   # second half: the column
    return np.concatenate([ey, ex], axis=1)
