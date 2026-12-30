import numpy as np

# Boxes are float arrays of shape (N, 4) in xyxy format: x1, y1, x2, y2 (width = x2 - x1, no +1).


def iou_matrix(a, b):
    # given: (N, 4) and (M, 4) -> (N, M) IoU, 0 when the union is 0
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


def generate_anchors(feature_h, feature_w, stride, sizes, ratios):
    # -> (feature_h * feature_w * len(sizes) * len(ratios), 4)
    # centre of cell (i, j) = ((j + 0.5) * stride, (i + 0.5) * stride)
    # ratio = h / w and area = size**2, so w = size / sqrt(ratio), h = size * sqrt(ratio)
    # order: row i, then column j, then size, then ratio (ratio changes fastest)
    raise NotImplementedError


def encode(anchors, gt):
    # (N, 4) anchors and (N, 4) matched gt boxes -> (N, 4) deltas: dx, dy, dw, dh
    raise NotImplementedError


def decode(anchors, deltas):
    # inverse of encode: (N, 4) anchors and (N, 4) deltas -> (N, 4) boxes
    raise NotImplementedError


def match(anchors, gt, pos_thr, neg_thr):
    # -> labels (N,) int: 1 positive, 0 negative, -1 ignored
    #    matched (N,) int: gt index for positives, -1 for the rest
    raise NotImplementedError
