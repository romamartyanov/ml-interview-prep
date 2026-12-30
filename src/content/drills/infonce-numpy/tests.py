# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _naive_clip(img, txt, tau):
    n = img.shape[0]
    a = [[x / _math.sqrt(sum(y * y for y in v)) for x in v] for v in img.tolist()]
    c = [[x / _math.sqrt(sum(y * y for y in v)) for x in v] for v in txt.tolist()]
    s = [[sum(p * q for p, q in zip(a[i], c[j])) / tau for j in range(n)] for i in range(n)]
    row = sum(-_math.log(_math.exp(s[i][i]) / sum(_math.exp(s[i][j]) for j in range(n))) for i in range(n)) / n
    col = sum(-_math.log(_math.exp(s[j][j]) / sum(_math.exp(s[i][j]) for i in range(n))) for j in range(n)) / n
    return (row + col) / 2


def _ref_ce_both(img, txt, tau):
    a = img / _np.linalg.norm(img, axis=1, keepdims=True)
    c = txt / _np.linalg.norm(txt, axis=1, keepdims=True)
    s = a @ c.T / tau
    row = -_np.mean(_np.diag(s) - _np.log(_np.exp(s).sum(1)))
    col = -_np.mean(_np.diag(s) - _np.log(_np.exp(s).sum(0)))
    return row, col


def test_unit_norms():
    "l2_normalize gives unit-length rows, keeps direction, and maps a zero row to zeros (no NaN)"
    x = _rng.normal(size=(6, 5)) * 3
    y = l2_normalize(x)
    assert y.shape == x.shape, f"shape {y.shape}"
    _np.testing.assert_allclose(_np.linalg.norm(y, axis=1), 1.0, atol=1e-10)
    _np.testing.assert_allclose(y * _np.linalg.norm(x, axis=1, keepdims=True), x, atol=1e-10)
    z = l2_normalize(_np.zeros((2, 3)))
    assert _np.all(_np.isfinite(z)), f"zero rows gave {z}; clamp the norm with eps"
    _np.testing.assert_allclose(z, 0.0)


def test_logits_shape_scale():
    "clip_logits is (N, N), cosines in [-1, 1] at τ = 1, and scales as 1/τ"
    img, txt = _rng.normal(size=(4, 8)), _rng.normal(size=(4, 8))
    a, b = clip_logits(img, txt, 1.0), clip_logits(img, txt, 0.1)
    assert a.shape == (4, 4), f"shape {a.shape}"
    _np.testing.assert_allclose(b, a * 10, atol=1e-10)
    assert _np.all(_np.abs(a) <= 1 + 1e-9), "with τ = 1 logits must be cosines in [-1, 1]"


def test_perfect_match_near_zero():
    "identical img/txt pairs with small τ give loss ≈ 0; shuffling the pairs gives a large loss"
    x = _rng.normal(size=(8, 64))
    loss = clip_loss(x, x.copy(), 0.01)
    assert loss < 1e-3, f"matched pairs: loss {loss}"
    bad = clip_loss(x, _np.roll(x, 1, axis=0), 0.01)
    assert bad > 10, f"shuffled pairs: loss {bad}; targets must be the diagonal"


def test_both_directions():
    "clip_loss averages image→text (rows) and text→image (columns), not just one of them"
    img = _rng.normal(size=(4, 6))
    txt = img.copy()
    txt[1] = txt[0] + 0.1 * _rng.normal(size=6)   # two near-duplicate captions: rows and columns now differ
    row, col = _ref_ce_both(img, txt, 0.1)
    assert abs(row - col) > 0.05, "test setup"
    got = clip_loss(img, txt, 0.1)
    if abs(got - row) < 1e-6 or abs(got - col) < 1e-6:
        raise AssertionError(f"got {got:.6f}, which is only one direction (rows {row:.6f}, columns {col:.6f})")
    _np.testing.assert_allclose(got, (row + col) / 2, atol=1e-9)


def test_all_equal_ln_n():
    "all-equal embeddings give loss = ln N"
    x = _np.ones((5, 3))
    _np.testing.assert_allclose(clip_loss(x, x, 0.07), _np.log(5), atol=1e-9)


def test_symmetric():
    "swapping img and txt gives the same loss"
    img, txt = _rng.normal(size=(6, 8)), _rng.normal(size=(6, 8))
    _np.testing.assert_allclose(clip_loss(img, txt, 0.1), clip_loss(txt, img, 0.1), atol=1e-10)


def test_matches_naive():
    "clip_loss matches a naive loop implementation"
    img, txt = _rng.normal(size=(5, 7)), _rng.normal(size=(5, 7))
    _np.testing.assert_allclose(clip_loss(img, txt, 0.2), _naive_clip(img, txt, 0.2), atol=1e-9)


def test_stable_large_logits():
    "very small τ / large t (logits ~ 1e4) keep both losses finite"
    img, txt = _rng.normal(size=(6, 8)), _rng.normal(size=(6, 8))
    loss = clip_loss(img, txt, 1e-4)
    assert _np.isfinite(loss), f"loss {loss}"
    s = sigmoid_loss(img, txt, 1e4, -10.0)
    assert _np.isfinite(s), f"sigmoid loss {s}"


def test_scale_invariant():
    "multiplying img by 5 changes neither clip_loss nor sigmoid_loss"
    img, txt = _rng.normal(size=(5, 8)), _rng.normal(size=(5, 8))
    _np.testing.assert_allclose(clip_loss(img * 5, txt, 0.1), clip_loss(img, txt, 0.1), atol=1e-10)
    _np.testing.assert_allclose(sigmoid_loss(img * 5, txt, 10.0, -5.0), sigmoid_loss(img, txt, 10.0, -5.0), atol=1e-10)


def test_sigmoid_2x2():
    "sigmoid_loss matches a hand-computed 2×2 case"
    img = _np.array([[1.0, 0.0], [0.0, 1.0]])
    txt = _np.array([[1.0, 0.0], [1.0, 1.0]])
    t, b = 2.0, -1.0
    c = 1 / _math.sqrt(2)
    logits = [[t * 1 + b, t * c + b], [t * 0 + b, t * c + b]]
    lab = [[1, -1], [-1, 1]]
    want = -sum(_math.log(1 / (1 + _math.exp(-lab[i][j] * logits[i][j]))) for i in range(2) for j in range(2)) / 4
    _np.testing.assert_allclose(sigmoid_loss(img, txt, t, b), want, atol=1e-10)


def test_zero_shot():
    "zero_shot_predict picks the highest cosine (not the highest raw dot product) for each image"
    cls = _np.array([[10.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])   # class prompts of different norms
    img = _np.array([[0.1, 0.9, 0.0], [5.0, 1.0, 0.0], [0.0, 0.2, 0.3], [0.0, -3.0, -1.0]])
    pred = _np.asarray(zero_shot_predict(img, cls))
    assert pred.shape == (4,), f"shape {pred.shape}"
    _np.testing.assert_array_equal(pred, [1, 0, 2, 0])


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
