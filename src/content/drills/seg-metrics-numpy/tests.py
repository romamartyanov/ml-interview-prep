# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _sigmoid(x):
    return 1.0 / (1.0 + _np.exp(-x))


def _iou_bool(a, b):
    u = _np.logical_or(a, b).sum()
    return _np.logical_and(a, b).sum() / u


def _square(shape, r0, c0, size):
    m = _np.zeros(shape, dtype=bool)
    m[r0:r0 + size, c0:c0 + size] = True
    return m


def _ref_boundary(mask, d):
    # plain-Python reference: a mask pixel is on the boundary if some pixel within
    # chessboard distance d is background or outside the image
    h, w = mask.shape
    out = _np.zeros_like(mask, dtype=bool)
    for i in range(h):
        for j in range(w):
            if not mask[i, j]:
                continue
            for di in range(-d, d + 1):
                for dj in range(-d, d + 1):
                    y, x = i + di, j + dj
                    if not (0 <= y < h and 0 <= x < w) or not mask[y, x]:
                        out[i, j] = True
    return out


def _blobs(shape, n):
    # a few random rectangles and discs: masks with corners, curves and thin parts
    h, w = shape
    yy, xx = _np.mgrid[:h, :w]
    m = _np.zeros(shape, dtype=bool)
    for _ in range(n):
        y, x = _rng.integers(0, h), _rng.integers(0, w)
        if _rng.random() < 0.5:
            m[y:y + _rng.integers(1, 8), x:x + _rng.integers(1, 8)] = True
        else:
            m |= (yy - y) ** 2 + (xx - x) ** 2 <= _rng.integers(2, 20)
    return m


def _n_tiles(length, tile, stride):
    if length <= tile:
        return 1
    return -(-(length - tile) // stride) + 1     # ceil((length - tile) / stride) + 1


def _counts(res, c):
    v = res["per_class"][c]
    return (v["tp"], v["fp"], v["fn"])


# ---------- 1. Confusion matrix and mIoU ----------

def test_confusion_matrix_example():
    "confusion_matrix: hand example, rows = true class, columns = predicted class"
    target = _np.array([[0, 0, 1, 1],
                        [0, 0, 1, 1],
                        [2, 2, 2, 2],
                        [2, 2, 2, 2]])
    pred = _np.array([[0, 1, 1, 1],
                      [0, 0, 1, 2],
                      [2, 2, 2, 2],
                      [0, 2, 2, 1]])
    want = _np.array([[3, 1, 0],     # true 0: 3 right, 1 predicted as 1
                      [0, 3, 1],     # true 1: 3 right, 1 predicted as 2
                      [1, 1, 6]])    # true 2: 6 right, 1 as 0, 1 as 1
    got = _np.asarray(confusion_matrix(pred, target, 3))
    assert got.shape == (3, 3), f"shape {got.shape}, expected (3, 3)"
    assert _np.array_equal(got, want), f"got\n{got}\nexpected\n{want}"
    assert _np.issubdtype(got.dtype, _np.integer), f"dtype {got.dtype}, expected integer counts"


def test_confusion_matrix_ignore():
    "confusion_matrix: pixels with target == ignore_index are skipped, whatever is predicted there"
    target = _np.array([[0, 255, 1],
                        [255, 1, 1]])
    pred = _np.array([[0, 1, 1],
                      [2, 0, 1]])
    got = _np.asarray(confusion_matrix(pred, target, 3))
    want = _np.array([[1, 0, 0], [1, 2, 0], [0, 0, 0]])
    assert _np.array_equal(got, want), f"got\n{got}\nexpected\n{want}"
    assert got.sum() == 4, f"counted {got.sum()} pixels, expected 4 (2 are ignored)"
    # another ignore value, and a prediction outside 0..C-1 on an ignored pixel
    target = _np.array([0, 1, 9, 9, 1])
    pred = _np.array([0, 1, 7, 0, 0])
    got = _np.asarray(confusion_matrix(pred, target, 2, ignore_index=9))
    assert _np.array_equal(got, [[1, 0], [1, 1]]), f"ignore_index=9: got\n{got}"


def test_confusion_matrix_reference():
    "confusion_matrix matches a pixel loop on random uint8 masks with 21 classes (no overflow)"
    target = _rng.integers(0, 21, (40, 50)).astype(_np.uint8)
    target[_rng.random((40, 50)) < 0.1] = 255
    pred = _rng.integers(0, 21, (40, 50)).astype(_np.uint8)
    want = _np.zeros((21, 21), dtype=int)
    for t, p in zip(target.ravel().tolist(), pred.ravel().tolist()):
        if t != 255:
            want[t, p] += 1
    got = _np.asarray(confusion_matrix(pred, target, 21))
    assert got.shape == (21, 21), f"shape {got.shape}, expected (21, 21)"
    assert _np.array_equal(got, want), "counts differ from a pixel loop (uint8 overflow in target * C + pred?)"


def test_iou_per_class():
    "iou_per_class: TP / (TP + FP + FN); NaN only for a class absent from both target and prediction"
    cm = _np.array([[3, 1, 0, 0],
                    [0, 3, 1, 0],
                    [1, 1, 6, 0],
                    [0, 0, 0, 0]])
    got = _np.asarray(iou_per_class(cm), dtype=float)
    want = [3 / 5, 3 / 6, 6 / 9, _np.nan]   # class 0: TP 3, FP 1, FN 1 -> 3 / 5
    assert got.shape == (4,), f"shape {got.shape}, expected (4,)"
    _np.testing.assert_allclose(got, want, atol=1e-12)
    # class 1 is only predicted, never in the target: IoU 0, not NaN
    got = _np.asarray(iou_per_class(_np.array([[5, 2], [0, 0]])), dtype=float)
    _np.testing.assert_allclose(got, [5 / 7, 0.0], atol=1e-12)


def test_mean_iou():
    "mean_iou: mean over classes, skipping NaN"
    cm = _np.array([[3, 1, 0, 0], [0, 3, 1, 0], [1, 1, 6, 0], [0, 0, 0, 0]])
    got = mean_iou(cm)
    want = (3 / 5 + 3 / 6 + 6 / 9) / 3
    assert abs(got - want) < 1e-12, f"got {got}, expected {want:.6f} (class 3 is absent and must be skipped)"


def test_accuracy_vs_miou():
    "imbalanced image: pixel accuracy 0.9984 but mIoU below 0.5"
    target = _np.zeros((100, 100), dtype=int)
    target[10:14, 10:14] = 1                 # a 16-pixel object
    pred = _np.zeros((100, 100), dtype=int)  # the model predicts background everywhere
    cm = _np.asarray(confusion_matrix(pred, target, 2))
    acc = _np.trace(cm) / cm.sum()
    assert abs(acc - 0.9984) < 1e-12, f"pixel accuracy from your matrix is {acc}, expected 9984 / 10000"
    got = mean_iou(cm)
    want = (9984 / 10000 + 0) / 2
    assert abs(got - want) < 1e-12, f"mIoU {got}, expected {want}"


def test_dataset_miou():
    "dataset_miou sums confusion matrices over images first; differs from the mean of per-image mIoU"
    # image 1: large, object found well; image 2: small, object missed (predicted as background)
    t1 = _np.zeros((20, 20), dtype=int)
    t1[:, :10] = 1
    p1 = t1.copy()
    p1[0, :10] = 0                           # 10 of 200 object pixels missed
    t2 = _np.zeros((4, 6), dtype=int)
    t2[0, 0] = 1
    p2 = _np.zeros((4, 6), dtype=int)
    got = dataset_miou([p1, p2], [t1, t2], 2)
    # whole dataset: TP0 = 200 + 23, FN1 = 10 + 1 -> IoU0 = 223 / 234, IoU1 = 190 / 201
    want = (223 / 234 + 190 / 201) / 2
    per_image = ((200 / 210 + 190 / 200) / 2 + (23 / 24 + 0) / 2) / 2
    assert abs(got - per_image) > 0.1, f"got {got:.4f}: this is the mean of per-image mIoUs, not the dataset mIoU"
    assert abs(got - want) < 1e-12, f"got {got}, expected {want:.6f}"
    # ignore pixels are skipped here too
    t3 = t2.copy()
    t3[0, 0] = 255
    got = dataset_miou([p1, p2], [t1, t3], 2)
    want = (223 / 233 + 190 / 200) / 2
    assert abs(got - want) < 1e-12, f"with an ignored pixel: got {got}, expected {want:.6f}"


# ---------- 2. Dice ----------

def test_dice_example():
    "dice: 2·|A∩B| / (|A| + |B|); 1 when both masks are empty, 0 when only one is"
    a = _np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    b = _np.array([[1, 0, 0], [1, 1, 1]], dtype=bool)
    got = dice(a, b)
    assert abs(got - 2 * 2 / (3 + 4)) < 1e-12, f"got {got}, expected 4 / 7"
    e = _np.zeros((3, 3), dtype=bool)
    assert dice(e, e) == 1.0, f"two empty masks gave {dice(e, e)}, expected 1.0"
    assert dice(e, _np.ones((3, 3), dtype=bool)) == 0.0, "empty prediction vs full target should give 0"


def test_dice_vs_iou():
    "on random masks Dice = 2·IoU / (1 + IoU), and Dice ≥ IoU"
    for p_on in (0.1, 0.3, 0.6):
        a = _rng.random((30, 40)) < p_on
        b = _rng.random((30, 40)) < 0.4
        j = _iou_bool(a, b)
        got = dice(a, b)
        assert abs(got - 2 * j / (1 + j)) < 1e-12, f"Dice {got}, IoU {j}: expected Dice {2 * j / (1 + j)}"
        assert got >= j


# ---------- 3. Boundary IoU ----------

def test_boundary_example():
    "boundary: 5×5 square gives rings of 16 / 24 / 25 pixels for d = 1 / 2 / 3"
    m = _square((9, 9), 2, 2, 5)
    for d, n in ((1, 16), (2, 24), (3, 25)):
        got = _np.asarray(boundary(m, d), dtype=bool)
        assert got.shape == m.shape, f"shape {got.shape}, expected {m.shape}"
        assert got.sum() == n, f"d={d}: {got.sum()} pixels, expected {n}"
        assert not _np.any(got & ~m), f"d={d}: boundary pixels outside the mask"


def test_boundary_border_and_diagonal():
    "boundary: the image border counts as background; distance is chessboard (8 neighbours)"
    m = _np.ones((7, 7), dtype=bool)
    got = _np.asarray(boundary(m, 1), dtype=bool)
    assert got.sum() == 24, f"full 7×7 mask, d=1: {got.sum()} pixels, expected the 24-pixel outer ring"
    m[3, 3] = False                                   # one hole in the middle
    got = _np.asarray(boundary(m, 1), dtype=bool)
    assert got.sum() == 24 + 8, f"with a hole: {got.sum()} pixels, expected 24 + 8 (all 8 neighbours of the hole)"


def test_boundary_reference():
    "boundary matches a brute-force distance check on random shapes for d = 1, 2, 3"
    for d in (1, 2, 3):
        m = _blobs((24, 30), 6)
        got = _np.asarray(boundary(m, d), dtype=bool)
        want = _ref_boundary(m, d)
        assert _np.array_equal(got, want), f"d={d}: {int((got != want).sum())} pixels differ"


def test_boundary_iou_identical():
    "boundary_iou of a mask with itself is 1, also for two empty masks"
    m = _blobs((30, 30), 5)
    assert abs(boundary_iou(m, m, 2) - 1.0) < 1e-12, "identical masks should give 1"
    e = _np.zeros((10, 10), dtype=bool)
    assert boundary_iou(e, e, 2) == 1.0, f"two empty masks gave {boundary_iou(e, e, 2)}, expected 1.0"


def test_boundary_iou_shift():
    "1-pixel shift of a 60×60 square: mask IoU ≈ 0.967, boundary IoU (d = 2) much lower"
    g = _square((100, 100), 20, 20, 60)
    p = _square((100, 100), 20, 21, 60)                 # shifted 1 px to the right
    mask_iou = _iou_bool(p, g)                          # 59·60 / (61·60) = 59 / 61
    # boundary of a square = the square minus the square shrunk by d on every side
    gb = g & ~_square((100, 100), 22, 22, 56)
    pb = p & ~_square((100, 100), 22, 23, 56)
    want = _iou_bool(pb, gb)
    got = boundary_iou(p, g, 2)
    assert abs(got - want) < 1e-12, f"got {got:.4f}, expected {want:.4f}"
    assert mask_iou - got > 0.3, f"mask IoU {mask_iou:.3f}, boundary IoU {got:.3f}: should drop much more"


def test_boundary_iou_thin():
    "a 1-pixel line vs an empty prediction gives 0; a line is its own boundary"
    line = _np.zeros((20, 20), dtype=bool)
    line[10, 3:17] = True
    e = _np.zeros_like(line)
    assert boundary_iou(e, line, 1) == 0.0, f"empty prediction gave {boundary_iou(e, line, 1)}, expected 0"
    assert _np.array_equal(_np.asarray(boundary(line, 1), dtype=bool), line), "a 1-px line should be all boundary"
    below = _np.roll(line, 1, axis=0)
    assert boundary_iou(below, line, 3) == 0.0, "a line shifted by 1 px shares no pixels: boundary IoU 0"


# ---------- 4. Sliding-window inference ----------

def test_sliding_window_exact():
    "pointwise model: tiled result equals the model on the full image (several sizes and overlaps)"
    for (h, w), tile, overlap in [((64, 64), 32, 0), ((100, 130), 32, 8), ((97, 61), 32, 16),
                                  ((50, 77), 24, 5), ((33, 128), 32, 31)]:
        img = _rng.normal(size=(h, w))
        got = _np.asarray(sliding_window_predict(img, _sigmoid, tile, overlap))
        assert got.shape == (h, w), f"{h}×{w}: output shape {got.shape}"
        err = _np.abs(got - _sigmoid(img)).max()
        assert err < 1e-9, f"{h}×{w}, tile {tile}, overlap {overlap}: max error {err:.3g}"


def test_sliding_window_small_image():
    "image smaller than a tile (in one or both sides): padded, still exact, tiles have the full size"
    for h, w in ((20, 50), (20, 20), (50, 17)):
        img = _rng.normal(size=(h, w))
        shapes = []

        def model(t):
            shapes.append(t.shape)
            return _sigmoid(t)

        got = _np.asarray(sliding_window_predict(img, model, 32, 8))
        assert got.shape == (h, w), f"{h}×{w}: output shape {got.shape}"
        assert _np.abs(got - _sigmoid(img)).max() < 1e-9, f"{h}×{w}: result differs from the model"
        assert all(s == (32, 32) for s in shapes), f"{h}×{w}: model got tiles of shapes {set(shapes)}"


def test_sliding_window_coverage():
    "every pixel is seen by the model; tile count = rows × columns of the grid"
    for (h, w), tile, overlap in [((100, 130), 32, 8), ((97, 61), 32, 16), ((64, 96), 32, 0)]:
        img = _np.arange(h * w, dtype=float).reshape(h, w)   # every pixel has its own value
        seen = _np.zeros(h * w, dtype=bool)
        calls = []

        def model(t):
            calls.append(t.shape)
            seen[t.astype(int).ravel()] = True
            return _np.full(t.shape, 0.5)

        got = _np.asarray(sliding_window_predict(img, model, tile, overlap))
        assert seen.all(), f"{h}×{w}: {int((~seen).sum())} pixels never reached the model (last tile not at the border?)"
        assert _np.allclose(got, 0.5) and not _np.isnan(got).any(), f"{h}×{w}: constant 0.5 model should give 0.5 everywhere"
        stride = tile - overlap
        n = _n_tiles(h, tile, stride) * _n_tiles(w, tile, stride)
        assert len(calls) == n, f"{h}×{w}, tile {tile}, stride {stride}: {len(calls)} model calls, expected {n}"
        assert all(s == (tile, tile) for s in calls), f"tiles must be {tile}×{tile}, got {set(calls)}"


def test_sliding_window_weights():
    "blending uses the tent weights w(i) = min(i + 1, tile − i) in each direction, normalised"
    h, w, tile, overlap = 12, 14, 8, 4
    img = _np.arange(h * w, dtype=float).reshape(h, w)
    model = lambda t: _np.full(t.shape, t[0, 0])     # each tile predicts one constant: its top-left value
    got = _np.asarray(sliding_window_predict(img, model, tile, overlap))
    ramp = _np.minimum(_np.arange(1, tile + 1), _np.arange(tile, 0, -1)).astype(float)
    acc, ws = _np.zeros((h, w)), _np.zeros((h, w))
    for y in (0, 4):
        for x in (0, 4, 6):
            acc[y:y + tile, x:x + tile] += _np.outer(ramp, ramp) * img[y, x]
            ws[y:y + tile, x:x + tile] += _np.outer(ramp, ramp)
    want = acc / ws
    err = _np.abs(got - want).max()
    assert err < 1e-9, f"max difference {err:.3g} from the tent-weighted average"


def test_sliding_window_seams():
    "a model that is wrong near tile edges: overlap + blending gives far fewer bad pixels"
    img = _rng.normal(size=(100, 130))

    def lossy(t):
        out = _sigmoid(t)
        out[:2], out[-2:], out[:, :2], out[:, -2:] = 0.5, 0.5, 0.5, 0.5   # no context near the tile edge
        return out

    def bad(overlap):
        err = _np.abs(_np.asarray(sliding_window_predict(img, lossy, 32, overlap)) - _sigmoid(img))
        return int((err[2:-2, 2:-2] > 0.05).sum())   # the 2-px image frame is always wrong, so skip it

    b0, b16 = bad(0), bad(16)
    assert b16 * 4 < b0, f"bad pixels: {b0} without overlap, {b16} with overlap 16 (expected at least 4× fewer)"


# ---------- 5. Panoptic quality ----------

def _pq_hand():
    # one class (7). gt segments 1, 2, 3 have 10 pixels each.
    gt = _np.zeros((4, 10), dtype=int)
    gt[0], gt[1], gt[2] = 1, 2, 3
    pred = _np.zeros((4, 10), dtype=int)
    pred[0, :8] = 11          # 8 of segment 1, nothing else: IoU 8 / 10 = 0.8 -> TP
    pred[1, :6] = 12          # 6 of segment 2: IoU 0.6 -> TP
    pred[2, :3] = 13          # 3 of segment 3: IoU 0.3 -> FP, and segment 3 is FN
    return gt, pred, {1: 7, 2: 7, 3: 7}, {11: 7, 12: 7, 13: 7}


def test_pq_hand_example():
    "PQ hand example: TP IoU 0.8 and 0.6, 1 FP, 1 FN -> SQ 0.7, RQ 2/3, PQ ≈ 0.4667"
    res = panoptic_quality(*_pq_hand())
    for k in ("pq", "sq", "rq", "per_class"):
        assert k in res, f"missing key {k!r} in the result"
    assert 7 in res["per_class"], f"per_class keys {list(res['per_class'])}, expected class 7"
    assert _counts(res, 7) == (2, 1, 1), f"class 7 (tp, fp, fn) = {_counts(res, 7)}, expected (2, 1, 1)"
    _np.testing.assert_allclose([res["sq"], res["rq"], res["pq"]], [0.7, 2 / 3, 1.4 / 3], atol=1e-12)
    _np.testing.assert_allclose(res["per_class"][7]["pq"], 1.4 / 3, atol=1e-12)


def test_pq_merge():
    "two touching instances merged into one: semantic IoU stays 1, PQ drops to 0 (IoU 0.5 is not > 0.5)"
    gt = _np.zeros((10, 20), dtype=int)
    gt[:, :10], gt[:, 10:] = 1, 2                     # two cars side by side, 100 pixels each
    good = gt.copy()
    merged = _np.where(gt > 0, 5, 0)                  # one segment over both cars
    # the class map (car vs void) is the same, so semantic IoU is 1 in both cases
    assert _np.array_equal(good > 0, merged > 0)
    r_good = panoptic_quality(gt, good, {1: 3, 2: 3}, {1: 3, 2: 3})
    assert abs(r_good["pq"] - 1.0) < 1e-12, f"perfect instances: PQ {r_good['pq']}, expected 1"
    r = panoptic_quality(gt, merged, {1: 3, 2: 3}, {5: 3})
    assert _counts(r, 3) == (0, 1, 2), f"merged: (tp, fp, fn) = {_counts(r, 3)}, expected (0, 1, 2)"
    assert r["pq"] == 0.0 and r["sq"] == 0.0 and r["rq"] == 0.0, f"merged: got PQ {r['pq']}, SQ {r['sq']}, RQ {r['rq']}"


def test_pq_classes():
    "segments match only within their class; overall PQ = mean of per-class PQ over the classes that occur"
    gt = _np.zeros((8, 10), dtype=int)
    gt[0:2], gt[2:4], gt[4:6], gt[6:8] = 1, 2, 3, 4  # 20 pixels each
    pred = gt.copy()
    pred[3, 2:] = 0                                   # segment 2 keeps 12 of 20 px: IoU 0.6
    pred[4:6] = 30                                    # perfect shape of segment 3, wrong class
    res = panoptic_quality(gt, pred, {1: 2, 2: 5, 3: 5, 4: 5}, {1: 2, 2: 5, 4: 5, 30: 2})
    pc = res["per_class"]
    assert sorted(pc) == [2, 5], f"per_class keys {sorted(pc)}, expected [2, 5] (no absent classes)"
    assert _counts(res, 2) == (1, 1, 0), f"class 2 (tp, fp, fn) = {_counts(res, 2)}, expected (1, 1, 0)"
    assert _counts(res, 5) == (2, 0, 1), f"class 5 (tp, fp, fn) = {_counts(res, 5)}, expected (2, 0, 1)"
    # class 2: SQ 1, RQ 1 / 1.5 = 2/3, PQ 2/3.  class 5: SQ (0.6 + 1) / 2 = 0.8, RQ 2 / 2.5 = 0.8, PQ 0.64
    _np.testing.assert_allclose([pc[2]["pq"], pc[5]["pq"]], [2 / 3, 0.64], atol=1e-12)
    want = [(2 / 3 + 0.64) / 2, (1 + 0.8) / 2, (2 / 3 + 0.8) / 2]   # PQ is the mean of per-class PQ, not SQ × RQ
    _np.testing.assert_allclose([res["pq"], res["sq"], res["rq"]], want, atol=1e-12)


def test_pq_void():
    "void (0) in gt: pred pixels on void don't lower IoU; a pred segment mostly on void is not an FP"
    gt = _np.zeros((4, 10), dtype=int)
    gt[0, :6] = 1                                     # 6-pixel segment; the rest is void
    pred = _np.zeros((4, 10), dtype=int)
    pred[0, :] = 4                                    # covers segment 1 (6 px) and 4 void pixels
    pred[2, :6] = 8                                   # lies on void only
    pred[3, 0] = 9                                    # also on void
    res = panoptic_quality(gt, pred, {1: 1}, {4: 1, 8: 1, 9: 1})
    # IoU of 1 and 4 = 6 / (6 + 10 - 6 - 4) = 1: the 4 void pixels are left out of the union
    assert _counts(res, 1) == (1, 0, 0), f"(tp, fp, fn) = {_counts(res, 1)}, expected (1, 0, 0)"
    _np.testing.assert_allclose([res["pq"], res["sq"], res["rq"]], [1.0, 1.0, 1.0], atol=1e-12)
    # now half of segment 8 (3 of 6 px) lies on a gt segment of another class: exactly half on void
    # is not "more than half", so 8 is an FP of class 1, and the new gt segment is an FN of class 2
    gt2 = gt.copy()
    gt2[2, :3] = 2
    res = panoptic_quality(gt2, pred, {1: 1, 2: 2}, {4: 1, 8: 1, 9: 1})
    assert _counts(res, 1) == (1, 1, 0), f"class 1 (tp, fp, fn) = {_counts(res, 1)}, expected (1, 1, 0)"
    assert _counts(res, 2) == (0, 0, 1), f"class 2 (tp, fp, fn) = {_counts(res, 2)}, expected (0, 0, 1)"


_results = []
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        try:
            _fn()
            _results.append({"id": _name, "name": _fn.__doc__, "ok": True})
        except NotImplementedError:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": "not implemented yet", "code": "not_implemented"})
        except Exception as _e:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": f"{type(_e).__name__}: {str(_e)[:300]}"})
_json.dumps(_results)
