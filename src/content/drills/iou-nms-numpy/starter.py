import numpy as np

# Boxes are float arrays of shape (N, 4) in xyxy format: x1, y1, x2, y2 (width = x2 - x1, no +1).


def box_area(boxes):
    # (N, 4) -> (N,); a box with x2 < x1 or y2 < y1 has area 0
    raise NotImplementedError


def iou(box, boxes):
    # (4,) and (N, 4) -> (N,); IoU is 0 when the union is 0 (no NaN)
    raise NotImplementedError


def iou_matrix(a, b):
    # (N, 4) and (M, 4) -> (N, M), vectorised (no Python loops)
    raise NotImplementedError


def nms(boxes, scores, iou_threshold):
    # kept indices (int array), highest score first; remove a box when IoU > iou_threshold
    # equal scores: the lower index goes first
    raise NotImplementedError


def batched_nms(boxes, scores, class_ids, iou_threshold):
    # NMS within each class only; kept indices, highest score first
    raise NotImplementedError
