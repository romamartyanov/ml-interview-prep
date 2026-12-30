# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _sigmoid(z):
    return 1.0 / (1.0 + _np.exp(-z))


def test_log_softmax_matches():
    "log_softmax matches log(softmax) and exp of each row sums to 1"
    x = _rng.normal(size=(4, 6))
    e = _np.exp(x - x.max(-1, keepdims=True))
    ref = _np.log(e / e.sum(-1, keepdims=True))
    got = log_softmax(x)
    assert got.shape == (4, 6), f"shape {got.shape}"
    _np.testing.assert_allclose(got, ref, atol=1e-10)
    _np.testing.assert_allclose(_np.exp(got).sum(-1), 1.0, atol=1e-12)


def test_log_softmax_stable():
    "log_softmax([1000, 0]) is finite: [0, -1000]"
    got = log_softmax(_np.array([[1000.0, 0.0]]))
    assert _np.all(_np.isfinite(got)), f"got {got}"
    _np.testing.assert_allclose(got, [[0.0, -1000.0]], atol=1e-9)


def test_ce_uniform():
    "uniform logits over K classes give CE = ln K"
    for k in (2, 5, 10):
        got = cross_entropy(_np.zeros((3, k)), _np.array([0, 1, k - 1]))
        _np.testing.assert_allclose(got, _np.log(k), atol=1e-12)


def test_ce_large_logits():
    "CE is finite for huge logits and ≈1000 when the wrong class wins by 1000"
    got = cross_entropy(_np.array([[1000.0, 0.0], [0.0, 1000.0]]), _np.array([1, 0]))
    assert _np.isfinite(got), f"got {got}"
    _np.testing.assert_allclose(got, 1000.0, atol=1e-6)


def test_ce_grad_fd():
    "cross_entropy_grad matches finite differences"
    x = _rng.normal(size=(3, 4))
    t = _np.array([0, 3, 1])
    g = cross_entropy_grad(x, t)
    assert g.shape == x.shape, f"shape {g.shape}"
    num = _np.zeros_like(x)
    h = 1e-6
    for idx in _np.ndindex(x.shape):
        a, b = x.copy(), x.copy()
        a[idx] += h
        b[idx] -= h
        num[idx] = (cross_entropy(a, t) - cross_entropy(b, t)) / (2 * h)
    _np.testing.assert_allclose(g, num, atol=1e-7)


def test_ce_grad_rows_sum_zero():
    "each row of the CE gradient sums to 0"
    x = _rng.normal(size=(5, 7)) * 3
    g = cross_entropy_grad(x, _rng.integers(0, 7, size=5))
    _np.testing.assert_allclose(g.sum(-1), 0.0, atol=1e-12)


def test_bce_matches_naive():
    "bce_with_logits matches −[y·log σ(z) + (1−y)·log(1−σ(z))] on safe inputs"
    z = _rng.normal(size=20) * 3
    y = _rng.integers(0, 2, size=20).astype(float)
    p = _sigmoid(z)
    ref = -_np.mean(y * _np.log(p) + (1 - y) * _np.log(1 - p))
    _np.testing.assert_allclose(bce_with_logits(z, y), ref, atol=1e-10)


def test_bce_stable():
    "bce_with_logits is finite for z = ±1000"
    got = bce_with_logits(_np.array([1000.0, -1000.0]), _np.array([0.0, 1.0]))
    assert _np.isfinite(got), f"got {got}"
    _np.testing.assert_allclose(got, 1000.0, atol=1e-6)


def test_huber_regions():
    "Huber is 0.5·r² inside delta and delta·(|r| − 0.5·delta) outside"
    _np.testing.assert_allclose(huber(_np.array([0.5]), _np.array([0.0])), 0.125)
    _np.testing.assert_allclose(huber(_np.array([3.0]), _np.array([0.0])), 2.5)
    _np.testing.assert_allclose(huber(_np.array([0.0]), _np.array([3.0]), delta=2.0), 4.0)
    _np.testing.assert_allclose(huber(_np.array([0.5, 3.0]), _np.array([0.0, 0.0])), (0.125 + 2.5) / 2)


def test_focal_special_case():
    "focal with gamma=0, alpha=0.5 equals 0.5·BCE"
    z = _rng.normal(size=15) * 2
    y = _rng.integers(0, 2, size=15).astype(float)
    p = _sigmoid(z)
    bce = -_np.mean(y * _np.log(p) + (1 - y) * _np.log(1 - p))
    _np.testing.assert_allclose(focal_loss(z, y, gamma=0.0, alpha=0.5), 0.5 * bce, atol=1e-10)


def test_focal_downweights_easy():
    "focal matches the RetinaNet formula and is far below α-weighted BCE on easy examples"
    z = _np.array([4.0, -4.0, 0.3, -0.2])
    y = _np.array([1.0, 0.0, 0.0, 1.0])
    p = _sigmoid(z)
    pt = _np.where(y == 1, p, 1 - p)
    at = _np.where(y == 1, 0.25, 0.75)
    ref = _np.mean(-at * (1 - pt) ** 2 * _np.log(pt))
    _np.testing.assert_allclose(focal_loss(z, y), ref, atol=1e-10)
    easy = focal_loss(z[:2], y[:2]) / focal_loss(z[:2], y[:2], gamma=0.0)
    assert easy < 1e-3, f"easy examples only scaled by {easy}"


def test_scalar_outputs():
    "every loss returns a scalar (mean over the batch)"
    x = _rng.normal(size=(4, 3))
    t = _np.array([0, 1, 2, 0])
    z, y = _rng.normal(size=4), _np.array([0.0, 1.0, 1.0, 0.0])
    for name, v in [("cross_entropy", cross_entropy(x, t)), ("bce_with_logits", bce_with_logits(z, y)),
                    ("huber", huber(z, y)), ("focal_loss", focal_loss(z, y))]:
        assert _np.ndim(v) == 0, f"{name} returned shape {_np.shape(v)}"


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
