import numpy as np


def box_area(boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return w * h


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])   # (N, M, 2) top-left of the overlap
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])   # (N, M, 2) bottom-right of the overlap
    wh = np.clip(rb - lt, 0, None)                    # no overlap -> 0
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def iou(box, boxes):
    return iou_matrix(np.asarray(box, dtype=float).reshape(1, 4), boxes)[0]


def nms(boxes, scores, iou_threshold):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")        # high score first, ties keep index order
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        order = rest[iou(boxes[i], boxes[rest]) <= iou_threshold]   # remove only IoU > threshold
    return np.array(keep, dtype=np.int64)


def batched_nms(boxes, scores, class_ids, iou_threshold):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    # Offset trick: move each class to its own region, so boxes of different classes never overlap.
    span = boxes.max() - boxes.min() + 1
    offset = np.asarray(class_ids, dtype=float)[:, None] * span
    return nms(boxes + offset, scores, iou_threshold)
