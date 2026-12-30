# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _ref_match(anchors, gt, pos_thr, neg_thr):
    # plain-Python reference: thresholds on each anchor's best IoU, then each gt's best anchor is positive
    n, m = len(anchors), len(gt)
    labels, matched = [0] * n, [-1] * n
    if m == 0:
        return labels, matched
    ious = [[_ref_iou(a, g) for g in gt] for a in anchors]
    for k in range(n):
        best = max(ious[k])
        if best >= pos_thr:
            labels[k], matched[k] = 1, ious[k].index(best)
        elif best >= neg_thr:
            labels[k] = -1
    for j in range(m):
        col = [ious[k][j] for k in range(n)]
        k = col.index(max(col))
        if col[k] > 0:
            labels[k], matched[k] = 1, j
    return labels, matched


def _boxes(n, lo=0.0, hi=200.0, wmin=8.0, wmax=80.0):
    xy = _rng.uniform(lo, hi, (n, 2))
    wh = _rng.uniform(wmin, wmax, (n, 2))
    return _np.concatenate([xy, xy + wh], axis=1)


def _ints(x):
    return [int(v) for v in _np.asarray(x).reshape(-1)]


def test_anchor_shape_order():
    "generate_anchors: shape and order (row, column, size, ratio)"
    a = _np.asarray(generate_anchors(2, 3, 10, [10, 20], [0.5, 1.0]))
    assert a.shape == (24, 4), f"shape {a.shape}, expected (24, 4)"
    _np.testing.assert_allclose(a[23], [15, 5, 35, 25], atol=1e-9, err_msg="anchor 23 = row 1, col 2, size 20, ratio 1")
    w, h = 10 / _math.sqrt(0.5), 10 * _math.sqrt(0.5)
    _np.testing.assert_allclose(a[0], [5 - w / 2, 5 - h / 2, 5 + w / 2, 5 + h / 2], atol=1e-9, err_msg="anchor 0 = row 0, col 0, size 10, ratio 0.5")
    _np.testing.assert_allclose(a[1], [0, 0, 10, 10], atol=1e-9, err_msg="anchor 1 = row 0, col 0, size 10, ratio 1")
    _np.testing.assert_allclose(a[4][[0, 2]].mean(), 15, atol=1e-9, err_msg="anchor 4 should be in column 1 (centre x = 15)")
    _np.testing.assert_allclose(a[12][[1, 3]].mean(), 15, atol=1e-9, err_msg="anchor 12 should be in row 1 (centre y = 15)")


def test_anchor_area_ratio():
    "every anchor has area size² and height / width = ratio"
    sizes, ratios = [32, 64, 128], [0.5, 1.0, 2.0]
    a = _np.asarray(generate_anchors(4, 5, 16, sizes, ratios))
    w, h = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    s = _np.tile(_np.repeat(sizes, 3), 20).astype(float)
    r = _np.tile(ratios, 3 * 20)
    _np.testing.assert_allclose(w * h, s ** 2, rtol=1e-9)
    _np.testing.assert_allclose(h / w, r, rtol=1e-9)
    loc = _np.arange(len(a)) // 9                      # location index = i * 5 + j
    want = _np.stack([(loc % 5 + 0.5) * 16, (loc // 5 + 0.5) * 16], axis=1)
    _np.testing.assert_allclose((a[:, :2] + a[:, 2:]) / 2, want, atol=1e-9, err_msg="centres should be at ((j + 0.5) * stride, (i + 0.5) * stride)")


def test_encode_example():
    "encode matches the worked example: (0.5, 0.125, ln 1.25, ln 0.625)"
    d = _np.asarray(encode(_np.array([[0, 0, 64, 64.0]]), _np.array([[24, 20, 104, 60.0]])))
    assert d.shape == (1, 4), f"shape {d.shape}, expected (1, 4)"
    _np.testing.assert_allclose(d[0], [0.5, 0.125, _math.log(1.25), _math.log(0.625)], atol=1e-12)


def test_round_trip():
    "decode(anchors, encode(anchors, gt)) gives back gt, and the other way round"
    a = _boxes(50)
    g = _boxes(50)
    _np.testing.assert_allclose(decode(a, encode(a, g)), g, atol=1e-8)
    d = _rng.normal(0, 0.5, (50, 4))
    _np.testing.assert_allclose(encode(a, decode(a, d)), d, atol=1e-9)


def test_decode_zero():
    "zero deltas give the anchors back; dw = ln 2 doubles the width around the same centre"
    a = _boxes(5)
    _np.testing.assert_allclose(decode(a, _np.zeros((5, 4))), a, atol=1e-9)
    b = _np.asarray(decode(_np.array([[10, 10, 30, 20.0]]), _np.array([[0, 0, _math.log(2), 0.0]])))
    _np.testing.assert_allclose(b[0], [0, 10, 40, 20], atol=1e-9)


def test_match_hand():
    "match: positive, ignored and negative on a hand example; matched index only for positives"
    anchors = _np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)  # IoU 1, 1/3, 0
    gt = _np.array([[0, 0, 10, 10]], dtype=float)
    lab, mt = match(anchors, gt, 0.5, 0.4)
    assert _ints(lab) == [1, 0, 0], f"labels {_ints(lab)}, expected [1, 0, 0]"
    lab, mt = match(anchors, gt, 0.5, 0.3)
    assert _ints(lab) == [1, -1, 0], f"labels {_ints(lab)} at neg_thr 0.3, expected [1, -1, 0]"
    assert _ints(mt) == [0, -1, -1], f"matched {_ints(mt)}, expected [0, -1, -1]"
    assert _np.issubdtype(_np.asarray(lab).dtype, _np.integer), f"labels dtype {_np.asarray(lab).dtype}, expected integers"


def test_match_boundaries():
    "IoU equal to pos_thr is positive; IoU equal to neg_thr is ignored"
    gt = _np.array([[0, 0, 1, 1], [10, 0, 14, 10]], dtype=float)
    # anchor 0: IoU 0.5 with gt 0; anchor 1: IoU 0.4 with gt 1; anchor 2 equals gt 1 (so gt 1's best anchor is anchor 2)
    anchors = _np.array([[0, 0, 2, 1], [10, 0, 20, 10], [10, 0, 14, 10]], dtype=float)
    lab, mt = match(anchors, gt, 0.5, 0.4)
    assert _ints(lab) == [1, -1, 1], f"labels {_ints(lab)}, expected [1, -1, 1] (0.5 >= pos_thr; 0.4 is not < neg_thr)"
    assert _ints(mt) == [0, -1, 1], f"matched {_ints(mt)}, expected [0, -1, 1]"
    lab, _ = match(anchors, gt, 0.55, 0.45)
    assert _ints(lab) == [1, 0, 1], f"labels {_ints(lab)} at (0.55, 0.45), expected [1, 0, 1]: anchor 0 is gt 0's best anchor"


def test_match_empty_gt():
    "no ground-truth boxes: every anchor is negative, matched is all -1"
    lab, mt = match(_boxes(7), _np.zeros((0, 4)), 0.5, 0.4)
    assert _ints(lab) == [0] * 7, f"labels {_ints(lab)}, expected all 0"
    assert _ints(mt) == [-1] * 7, f"matched {_ints(mt)}, expected all -1"


def test_best_anchor_rule():
    "a small object below every threshold still gets its best anchor as a positive"
    anchors = _np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    small = _np.array([[11, 2, 14, 5]], dtype=float)  # only anchor 1 overlaps: IoU 9 / 100
    lab, mt = match(anchors, small, 0.5, 0.4)
    assert _ints(lab) == [0, 1, 0], f"labels {_ints(lab)}, expected [0, 1, 0]"
    assert _ints(mt) == [-1, 0, -1], f"matched {_ints(mt)}, expected [-1, 0, -1]"
    far = _np.array([[100, 100, 110, 110]], dtype=float)  # overlaps nothing: no forced positive
    lab, _ = match(anchors, far, 0.5, 0.4)
    assert _ints(lab) == [0, 0, 0], f"a gt with IoU 0 everywhere should not create a positive, got {_ints(lab)}"


def test_match_multi_gt():
    "each positive is matched to the gt it overlaps most"
    anchors = _np.array([[0, 0, 10, 10], [8, 0, 18, 10]], dtype=float)
    gt = _np.array([[9, 0, 19, 10], [0, 0, 9, 10]], dtype=float)
    lab, mt = match(anchors, gt, 0.5, 0.4)
    assert _ints(lab) == [1, 1], f"labels {_ints(lab)}, expected [1, 1]"
    assert _ints(mt) == [1, 0], f"matched {_ints(mt)}, expected [1, 0]"


def test_match_reference():
    "match agrees with a reference on random anchors and objects"
    anchors = _np.asarray(generate_anchors(8, 8, 32, [32, 64, 128], [0.5, 1.0, 2.0]))
    for pos, neg in ((0.5, 0.4), (0.7, 0.3), (0.6, 0.6)):
        for n_gt in (1, 3, 6):
            gt = _boxes(n_gt, 0, 200, 10, 120)
            lab, mt = match(anchors, gt, pos, neg)
            want_l, want_m = _ref_match(anchors, gt, pos, neg)
            assert _ints(lab) == want_l, f"pos {pos}, neg {neg}, {n_gt} gt: labels differ at {[k for k, (x, y) in enumerate(zip(_ints(lab), want_l)) if x != y][:5]}"
            assert _ints(mt) == want_m, f"pos {pos}, neg {neg}, {n_gt} gt: matched differ at {[k for k, (x, y) in enumerate(zip(_ints(mt), want_m)) if x != y][:5]}"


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
