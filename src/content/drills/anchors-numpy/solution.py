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
    sizes = np.asarray(sizes, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    # base shapes, size-major and ratio-minor: (S * R,)
    w = (sizes[:, None] / np.sqrt(ratios)[None, :]).reshape(-1)
    h = (sizes[:, None] * np.sqrt(ratios)[None, :]).reshape(-1)
    base = np.stack([-w / 2, -h / 2, w / 2, h / 2], axis=1)            # (S * R, 4), centred at 0
    cy, cx = np.meshgrid((np.arange(feature_h) + 0.5) * stride,
                         (np.arange(feature_w) + 0.5) * stride, indexing="ij")
    shifts = np.stack([cx, cy, cx, cy], axis=-1).reshape(-1, 1, 4)      # (H * W, 1, 4), row-major
    return (shifts + base[None]).reshape(-1, 4)


def _cxcywh(b):
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return b[:, 0] + w / 2, b[:, 1] + h / 2, w, h


def encode(anchors, gt):
    ax, ay, aw, ah = _cxcywh(anchors)
    gx, gy, gw, gh = _cxcywh(gt)
    return np.stack([(gx - ax) / aw, (gy - ay) / ah, np.log(gw / aw), np.log(gh / ah)], axis=1)


def decode(anchors, deltas):
    ax, ay, aw, ah = _cxcywh(anchors)
    cx, cy = ax + deltas[:, 0] * aw, ay + deltas[:, 1] * ah
    w, h = aw * np.exp(deltas[:, 2]), ah * np.exp(deltas[:, 3])
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def match(anchors, gt, pos_thr, neg_thr):
    n = len(anchors)
    labels = np.zeros(n, dtype=np.int64)
    matched = np.full(n, -1, dtype=np.int64)
    if len(gt) == 0:
        return labels, matched
    ious = iou_matrix(anchors, gt)                     # (N, M)
    best = ious.max(axis=1)
    arg = ious.argmax(axis=1)
    labels[(best >= neg_thr) & (best < pos_thr)] = -1
    pos = best >= pos_thr
    labels[pos] = 1
    matched[pos] = arg[pos]
    # each gt's best anchor is positive, even below pos_thr
    for j in range(len(gt)):
        k = int(np.argmax(ious[:, j]))
        if ious[k, j] > 0:
            labels[k] = 1
            matched[k] = j
    return labels, matched
