import numpy as np


# ---------- 1. Confusion matrix and mIoU ----------

def confusion_matrix(pred, target, num_classes, ignore_index=255):
    pred = np.asarray(pred).reshape(-1).astype(np.int64)        # int64: uint8 masks would overflow in t * C + p
    target = np.asarray(target).reshape(-1).astype(np.int64)
    keep = target != ignore_index
    idx = target[keep] * num_classes + pred[keep]               # one number per (true, predicted) pair
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def iou_per_class(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp          # predicted as c, but the truth is another class
    fn = cm.sum(axis=1) - tp          # truly c, but predicted as another class
    denom = tp + fp + fn
    return np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def mean_iou(cm):
    iou = iou_per_class(cm)
    return float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan")


def dataset_miou(preds, targets, num_classes, ignore_index=255):
    # sum the confusion matrices over all images first, then compute IoU once
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(preds, targets):
        cm += confusion_matrix(p, t, num_classes, ignore_index)
    return mean_iou(cm)


# ---------- 2. Dice ----------

def dice(pred_mask, target_mask):
    p = np.asarray(pred_mask, dtype=bool)
    t = np.asarray(target_mask, dtype=bool)
    total = p.sum() + t.sum()
    if total == 0:
        return 1.0                    # both empty: perfect agreement
    return float(2.0 * np.logical_and(p, t).sum() / total)


# ---------- 3. Boundary IoU ----------

def _erode(mask):
    # 3x3 min filter; pixels outside the image count as background
    m = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.ones_like(mask, dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out &= m[dy:dy + h, dx:dx + w]
    return out


def boundary(mask, d):
    mask = np.asarray(mask, dtype=bool)
    inner = mask
    for _ in range(d):
        inner = _erode(inner)
    return mask & ~inner              # mask pixels within chessboard distance d of the background


def boundary_iou(pred, target, d):
    p = boundary(pred, d)
    g = boundary(target, d)
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0                    # both empty
    return float(np.logical_and(p, g).sum() / union)


# ---------- 4. Sliding-window inference ----------

def _starts(length, tile, stride):
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)  # last tile ends exactly at the border
    return starts


def sliding_window_predict(image, model, tile, overlap):
    image = np.asarray(image, dtype=float)
    H, W = image.shape
    stride = tile - overlap
    # an image smaller than a tile is padded (reflect) at the bottom / right, then cropped back
    ph, pw = max(0, tile - H), max(0, tile - W)
    padded = np.pad(image, ((0, ph), (0, pw)), mode="reflect") if ph or pw else image
    Hp, Wp = padded.shape

    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).astype(float)   # 1, 2, ..., 2, 1
    weight = ramp[:, None] * ramp[None, :]

    acc = np.zeros((Hp, Wp))
    wsum = np.zeros((Hp, Wp))
    for y in _starts(Hp, tile, stride):
        for x in _starts(Wp, tile, stride):
            prob = np.asarray(model(padded[y:y + tile, x:x + tile]), dtype=float)
            acc[y:y + tile, x:x + tile] += weight * prob
            wsum[y:y + tile, x:x + tile] += weight
    return (acc / wsum)[:H, :W]


# ---------- 5. Panoptic quality ----------

def panoptic_quality(gt, pred, gt_classes, pred_classes):
    gt = np.asarray(gt).astype(np.int64)
    pred = np.asarray(pred).astype(np.int64)
    gt_area = {g: int((gt == g).sum()) for g in gt_classes}
    pred_area = {p: int((pred == p).sum()) for p in pred_classes}
    void_area = {p: int(((pred == p) & (gt == 0)).sum()) for p in pred_classes}   # pred pixels on gt void

    stats = {}                        # class -> [tp, fp, fn, sum of matched IoU]
    def st(c):
        return stats.setdefault(c, [0, 0, 0, 0.0])

    matched_gt, matched_pred = set(), set()
    for g, gc in gt_classes.items():
        for p, pc in pred_classes.items():
            if gc != pc:
                continue
            inter = int(((gt == g) & (pred == p)).sum())
            if inter == 0:
                continue
            union = gt_area[g] + pred_area[p] - inter - void_area[p]
            iou = inter / union
            if iou > 0.5:             # strictly greater: makes the match unique
                s = st(gc)
                s[0] += 1
                s[3] += iou
                matched_gt.add(g)
                matched_pred.add(p)

    for g, gc in gt_classes.items():
        if g not in matched_gt:
            st(gc)[2] += 1            # false negative
    for p, pc in pred_classes.items():
        if p in matched_pred:
            continue
        if void_area[p] / pred_area[p] > 0.5:
            continue                  # mostly on unlabelled pixels: not counted
        st(pc)[1] += 1                # false positive

    per_class = {}
    for c, (tp, fp, fn, iou_sum) in stats.items():
        if tp + fp + fn == 0:
            continue
        sq = iou_sum / tp if tp > 0 else 0.0
        rq = tp / (tp + 0.5 * fp + 0.5 * fn)
        per_class[c] = {"pq": sq * rq, "sq": sq, "rq": rq, "tp": tp, "fp": fp, "fn": fn}
    if not per_class:
        return {"pq": float("nan"), "sq": float("nan"), "rq": float("nan"), "per_class": {}}
    mean = lambda k: float(np.mean([v[k] for v in per_class.values()]))
    return {"pq": mean("pq"), "sq": mean("sq"), "rq": mean("rq"), "per_class": per_class}
