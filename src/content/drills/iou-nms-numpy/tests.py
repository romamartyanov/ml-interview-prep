# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_iou(a, b):
    # plain-Python IoU of two xyxy boxes; 0 when the union is 0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _ref_nms(boxes, scores, thr):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    keep = []
    for i in order:
        if all(_ref_iou(boxes[i], boxes[k]) <= thr for k in keep):
            keep.append(i)
    return keep


def _ref_batched(boxes, scores, cls, thr):
    keep = []
    for c in sorted(set(cls.tolist())):
        idx = _np.flatnonzero(cls == c)
        keep += [int(idx[k]) for k in _ref_nms(boxes[idx], scores[idx], thr)]
    return sorted(keep, key=lambda i: (-scores[i], i))


def _scene(n_obj=6, per=5, spread=8.0):
    # clusters of jittered boxes around random objects, like a detector's raw output
    out = []
    for _ in range(n_obj):
        x, y = _rng.uniform(0, 200, 2)
        w, h = _rng.uniform(20, 60, 2)
        for _ in range(per):
            j = _rng.normal(0, spread, 4)
            out.append([x + j[0], y + j[1], x + w + j[2], y + h + j[3]])
    return _np.array(out), _rng.uniform(0.05, 1.0, n_obj * per)


def _list(x):
    return [int(i) for i in _np.asarray(x).reshape(-1)]


def test_box_area():
    "box_area: width × height, 0 for empty or flipped boxes"
    got = box_area(_np.array([[0, 0, 4, 3], [1, 1, 1, 5], [5, 5, 2, 8], [0.5, 0, 2, 2]], dtype=float))
    _np.testing.assert_allclose(got, [12, 0, 0, 3])


def test_iou_example():
    "iou matches the worked example: 4 / 28, identical = 1, disjoint = 0"
    got = iou(_np.array([0, 0, 4, 4.0]), _np.array([[2, 2, 6, 6], [0, 0, 4, 4], [10, 10, 12, 12]], dtype=float))
    assert _np.shape(got) == (3,), f"shape {_np.shape(got)}, expected (3,)"
    _np.testing.assert_allclose(got, [4 / 28, 1, 0], atol=1e-12)


def test_iou_degenerate():
    "zero-area boxes and touching edges give IoU 0, not NaN"
    z = _np.array([1, 1, 1, 1.0])
    got = iou(z, _np.array([[1, 1, 1, 1], [0, 0, 2, 2], [1, 0, 3, 2]], dtype=float))
    assert not _np.any(_np.isnan(got)), f"got NaN: {got}"
    _np.testing.assert_allclose(got, [0, 0, 0])
    _np.testing.assert_allclose(iou(_np.array([0, 0, 2, 2.0]), _np.array([[2, 0, 4, 2.0]])), [0])


def test_iou_matrix():
    "iou_matrix (N, M) matches a reference, including empty inputs"
    a, _ = _scene(3, 3)
    b, _ = _scene(2, 4)
    got = iou_matrix(a, b)
    assert _np.shape(got) == (9, 8), f"shape {_np.shape(got)}, expected (9, 8)"
    want = [[_ref_iou(x, y) for y in b] for x in a]
    _np.testing.assert_allclose(got, want, atol=1e-10)
    assert _np.shape(iou_matrix(_np.zeros((0, 4)), b)) == (0, 8)
    assert _np.shape(iou_matrix(a, _np.zeros((0, 4)))) == (9, 0)


def test_nms_example():
    "nms keeps the best box of each cluster, highest score first"
    boxes = _np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [51, 50, 61, 60], [0, 0, 9, 10]], dtype=float)
    scores = _np.array([0.6, 0.9, 0.7, 0.95, 0.1])
    keep = nms(boxes, scores, 0.5)
    assert _list(keep) == [3, 1], f"got {_list(keep)}, expected [3, 1]"
    assert _np.issubdtype(_np.asarray(keep).dtype, _np.integer), f"dtype {_np.asarray(keep).dtype}, expected integers"


def test_nms_reference():
    "nms matches a reference on random clustered boxes at several thresholds"
    for thr in (0.3, 0.5, 0.7):
        boxes, scores = _scene()
        got, want = _list(nms(boxes, scores, thr)), _ref_nms(boxes, scores, thr)
        assert got == want, f"threshold {thr}: got {got}, expected {want}"


def test_nms_boundary():
    "remove only when IoU > threshold: IoU exactly 0.5 survives at 0.5"
    boxes = _np.array([[0, 0, 2, 1], [0, 0, 1, 1]], dtype=float)   # IoU = 1 / 2 exactly
    scores = _np.array([0.9, 0.8])
    assert _list(nms(boxes, scores, 0.5)) == [0, 1], f"at 0.5 got {_list(nms(boxes, scores, 0.5))}, expected [0, 1]"
    assert _list(nms(boxes, scores, 0.49)) == [0], f"at 0.49 got {_list(nms(boxes, scores, 0.49))}, expected [0]"


def test_nms_ties():
    "equal scores: lower index first; identical boxes keep only one"
    same = _np.array([[0, 0, 4, 4]] * 3, dtype=float)
    assert _list(nms(same, _np.array([0.5, 0.5, 0.5]), 0.5)) == [0], "three identical boxes should give [0]"
    apart = _np.array([[0, 0, 1, 1], [5, 5, 6, 6], [9, 9, 10, 10]], dtype=float)
    assert _list(nms(apart, _np.array([0.3, 0.7, 0.3]), 0.5)) == [1, 0, 2], "tied, non-overlapping boxes keep index order"


def test_nms_edge_cases():
    "empty input gives an empty int array; zero-area boxes never suppress"
    keep = nms(_np.zeros((0, 4)), _np.zeros(0), 0.5)
    assert _np.asarray(keep).shape == (0,), f"empty input gave shape {_np.asarray(keep).shape}"
    assert _np.issubdtype(_np.asarray(keep).dtype, _np.integer), f"empty input gave dtype {_np.asarray(keep).dtype}"
    zero = _np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 2, 2]], dtype=float)
    assert _list(nms(zero, _np.array([0.9, 0.8, 0.7]), 0.0)) == [0, 1, 2], "zero-area boxes have IoU 0 with everything"


def test_batched_independent():
    "batched_nms: same box in two classes is kept twice, in one class once"
    boxes = _np.array([[0, 0, 10, 10], [0, 0, 10, 10], [1, 0, 11, 10]], dtype=float)
    scores = _np.array([0.9, 0.8, 0.7])
    got = _list(batched_nms(boxes, scores, _np.array([0, 1, 0]), 0.5))
    assert got == [0, 1], f"got {got}, expected [0, 1]"
    got = _list(batched_nms(boxes, scores, _np.array([2, 2, 2]), 0.5))
    assert got == [0], f"got {got}, expected [0]"


def test_batched_reference():
    "batched_nms matches per-class NMS, also with negative coordinates"
    for shift in (0.0, -150.0):
        boxes, scores = _scene(8, 4)
        boxes = boxes + shift
        cls = _rng.integers(0, 3, len(scores))
        got, want = _list(batched_nms(boxes, scores, cls, 0.5)), _ref_batched(boxes, scores, cls, 0.5)
        assert got == want, f"shift {shift}: got {got}, expected {want}"
    keep = batched_nms(_np.zeros((0, 4)), _np.zeros(0), _np.zeros(0, dtype=int), 0.5)
    assert _np.asarray(keep).shape == (0,), "empty input should give an empty array"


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
