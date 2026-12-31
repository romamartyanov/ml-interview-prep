# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np


class _FixedRng:
    # stands in for np.random.Generator: random(shape) returns preset uniforms
    def __init__(self, u):
        self.u = _np.asarray(u, dtype=float)

    def random(self, shape=None):
        assert tuple(shape) == self.u.shape, f"rng.random called with shape {shape}, expected {self.u.shape}"
        return self.u.copy()


def test_dropout_hand():
    "hand example: x = [2, 4, 6, 8], p = 0.5, u = [0.7, 0.2, 0.9, 0.4] → out [4, 0, 12, 0], mask [1, 0, 1, 0]"
    x = _np.array([2.0, 4.0, 6.0, 8.0])
    out, mask = dropout_forward(x, 0.5, _FixedRng([0.7, 0.2, 0.9, 0.4]))
    _np.testing.assert_allclose(_np.asarray(mask, dtype=float), [1, 0, 1, 0], err_msg="keep a unit where u >= p")
    _np.testing.assert_allclose(out, [4.0, 0.0, 12.0, 0.0], err_msg="kept units are divided by 1 - p")


def test_dropout_expectation():
    "inverted dropout keeps the mean: p = 0.3 on a million ones gives ~30% zeros, kept values 1/0.7, mean ≈ 1"
    x = _np.ones(1_000_000)
    out, mask = dropout_forward(x, 0.3, _np.random.default_rng(0))
    zero_share = _np.mean(out == 0)
    assert abs(zero_share - 0.3) < 0.005, f"share of zeros {zero_share:.4f}, expected about 0.3 (p is the DROP probability)"
    _np.testing.assert_allclose(_np.unique(out[out != 0]), [1 / 0.7], rtol=1e-12)
    assert abs(out.mean() - 1.0) < 0.005, f"mean {out.mean():.4f}, expected about 1"


def test_dropout_reproducible():
    "the mask is rng.random(x.shape) >= p, drawn once, so the same seed gives the same mask; a second call gives a new one"
    x = _np.arange(1.0, 13.0).reshape(3, 4)
    out, mask = dropout_forward(x, 0.25, _np.random.default_rng(7))
    keep = _np.random.default_rng(7).random(x.shape) >= 0.25
    _np.testing.assert_array_equal(_np.asarray(mask, dtype=bool), keep)
    _np.testing.assert_allclose(out, x * keep / 0.75)
    r = _np.random.default_rng(1)
    _, m1 = dropout_forward(_np.ones(100), 0.5, r)
    _, m2 = dropout_forward(_np.ones(100), 0.5, r)
    assert not _np.array_equal(m1, m2), "each call must draw a new mask"


def test_dropout_eval_identity():
    "train=False returns the input unchanged and mask None; p = 0 in training is also the identity"
    x = _np.random.default_rng(3).normal(size=(4, 5))
    out, mask = dropout_forward(x, 0.5, _np.random.default_rng(0), train=False)
    _np.testing.assert_array_equal(out, x)
    assert mask is None, "mask must be None when train=False"
    out0, _ = dropout_forward(x, 0.0, _np.random.default_rng(0))
    _np.testing.assert_allclose(out0, x)


def test_dropout_backward():
    "backward reuses the forward mask and scale; it matches finite differences, and is the identity when mask is None"
    r = _np.random.default_rng(5)
    x = r.normal(size=(6, 3))
    g = r.normal(size=(6, 3))
    out, mask = dropout_forward(x, 0.4, _np.random.default_rng(11))
    dx = dropout_backward(g, mask, 0.4)
    # loss = sum(out * g); with the mask fixed, d loss / dx = g * mask / (1 - p)
    h = 1e-6
    num = _np.zeros_like(x)
    for idx in _np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += h
        xm = x.copy(); xm[idx] -= h
        op, _ = dropout_forward(xp, 0.4, _np.random.default_rng(11))
        om, _ = dropout_forward(xm, 0.4, _np.random.default_rng(11))
        num[idx] = (_np.sum(op * g) - _np.sum(om * g)) / (2 * h)
    _np.testing.assert_allclose(dx, num, atol=1e-6)
    _np.testing.assert_array_equal(dropout_backward(g, None, 0.4), g)


def test_sgd_hand():
    "hand example: w = 2, grad = 0.5, lr = 0.1, lam = 0.01 → 1.948 for both updates"
    a = sgd_step_l2(_np.array([2.0]), _np.array([0.5]), 0.1, 0.01)
    b = sgd_step_decoupled(_np.array([2.0]), _np.array([0.5]), 0.1, 0.01)
    _np.testing.assert_allclose(a, [1.948], rtol=1e-12)
    _np.testing.assert_allclose(b, [1.948], rtol=1e-12)


def test_sgd_equivalent():
    "for SGD, the L2 step and the decoupled step agree on random weights; with grad = 0 the weight shrinks by (1 - lr·lam)"
    r = _np.random.default_rng(2)
    for _ in range(5):
        w, g = r.normal(size=10), r.normal(size=10)
        lr, lam = 10 ** r.uniform(-3, -1), 10 ** r.uniform(-3, 0)
        _np.testing.assert_allclose(sgd_step_l2(w, g, lr, lam), sgd_step_decoupled(w, g, lr, lam), rtol=1e-12, atol=1e-15)
    w = _np.array([100.0, -50.0])
    _np.testing.assert_allclose(sgd_step_decoupled(w, _np.zeros(2), 0.1, 0.1), [99.0, -49.5])


def test_sgd_no_inplace():
    "the steps return new arrays and leave w untouched"
    w = _np.array([1.0, 2.0, 3.0])
    w0 = w.copy()
    sgd_step_l2(w, _np.ones(3), 0.1, 0.1)
    sgd_step_decoupled(w, _np.ones(3), 0.1, 0.1)
    _np.testing.assert_array_equal(w, w0)


def test_smoothing_targets():
    "K = 5, eps = 0.1: 0.92 on the true class, 0.02 elsewhere; rows sum to 1; eps = 0 gives one-hot"
    q = label_smoothing_targets(_np.array([1, 4]), 5, 0.1)
    assert _np.shape(q) == (2, 5), f"shape {_np.shape(q)}"
    _np.testing.assert_allclose(q[0], [0.02, 0.92, 0.02, 0.02, 0.02], err_msg="PyTorch convention: eps/K on every class plus 1 - eps on the true one")
    _np.testing.assert_allclose(q[1], [0.02, 0.02, 0.02, 0.02, 0.92])
    _np.testing.assert_allclose(q.sum(axis=1), 1.0)
    _np.testing.assert_allclose(label_smoothing_targets(_np.array([0, 2]), 3, 0.0), [[1, 0, 0], [0, 0, 1]])


def test_smoothed_ce_pytorch():
    "smoothed CE matches PyTorch label_smoothing=0.1: logits [2, 0.5, -1], y = 0 → 0.391311 (eps/(K-1) would give 0.4663)"
    v = smoothed_cross_entropy(_np.array([[2.0, 0.5, -1.0]]), _np.array([0]), 0.1)
    assert abs(v - 0.3913113) < 1e-5, f"got {v:.6f}; 0.4663 means eps was spread as eps/(K-1) over the wrong classes only"
    v0 = smoothed_cross_entropy(_np.array([[2.0, 0.5, -1.0]]), _np.array([0]), 0.0)
    assert abs(v0 - 0.2413) < 1e-3, f"eps = 0 must be plain cross-entropy (0.2413), got {v0:.4f}"


def test_smoothed_ce_batch_stable():
    "batch mean of the per-row losses; finite and correct for logits around 1000"
    L = _np.array([[2.0, 0.5, -1.0], [0.0, 3.0, 1.0]])
    y = _np.array([0, 2])
    a = smoothed_cross_entropy(L[:1], y[:1], 0.2)
    b = smoothed_cross_entropy(L[1:], y[1:], 0.2)
    _np.testing.assert_allclose(smoothed_cross_entropy(L, y, 0.2), (a + b) / 2, rtol=1e-10)
    big = smoothed_cross_entropy(L + 1000.0, y, 0.2)
    assert _np.isfinite(big), "overflow: subtract the row max before exp"
    _np.testing.assert_allclose(big, (a + b) / 2, rtol=1e-10)


def test_mixup():
    "lam = 1 is the identity; lam = 0 gives the permuted batch; lam = 0.7 hand example; label rows still sum to 1"
    x = _np.array([[1.0, 0.0], [0.0, 2.0], [4.0, 4.0]])
    y = _np.eye(3)
    perm = _np.array([2, 0, 1])
    xm, ym = mixup_batch(x, y, 1.0, perm)
    _np.testing.assert_allclose(xm, x); _np.testing.assert_allclose(ym, y)
    xm, ym = mixup_batch(x, y, 0.0, perm)
    _np.testing.assert_allclose(xm, x[perm]); _np.testing.assert_allclose(ym, y[perm])
    xm, ym = mixup_batch(x, y, 0.7, perm)
    _np.testing.assert_allclose(xm[0], [0.7 * 1 + 0.3 * 4, 0.3 * 4])
    _np.testing.assert_allclose(ym[0], [0.7, 0.0, 0.3])
    _np.testing.assert_allclose(ym.sum(axis=1), 1.0)


def test_mixup_images():
    "works for image batches of shape (B, C, H, W) with the same lam for inputs and labels"
    r = _np.random.default_rng(4)
    x = r.normal(size=(4, 3, 5, 5))
    y = _np.eye(10)[[1, 3, 3, 7]]
    perm = _np.array([3, 2, 1, 0])
    xm, ym = mixup_batch(x, y, 0.25, perm)
    assert _np.shape(xm) == x.shape and _np.shape(ym) == y.shape
    _np.testing.assert_allclose(xm[1], 0.25 * x[1] + 0.75 * x[2])
    _np.testing.assert_allclose(ym[0], 0.25 * y[0] + 0.75 * y[3])


def test_early_stop_hand():
    "hand example: [1.00, 0.90, 0.85, 0.86, 0.87], patience 2 → best 2, stop 4"
    assert tuple(early_stopping_epoch([1.00, 0.90, 0.85, 0.86, 0.87], 2)) == (2, 4)


def test_early_stop_ties():
    "a tie is not an improvement: [1.0, 0.9, 0.9, 0.9], patience 2 → best 1 (the earliest), stop 3"
    assert tuple(early_stopping_epoch([1.0, 0.9, 0.9, 0.9], 2)) == (1, 3)


def test_early_stop_never_improves():
    "never improves: [1.0, 1.1, 1.2, 1.3, 1.4], patience 3 → best 0, stop 3"
    assert tuple(early_stopping_epoch([1.0, 1.1, 1.2, 1.3, 1.4], 3)) == (0, 3)


def test_early_stop_no_trigger():
    "never runs out of patience: always improving [5, 4, 3, 2, 1] → (4, 4); a single epoch → (0, 0)"
    assert tuple(early_stopping_epoch([5.0, 4.0, 3.0, 2.0, 1.0], 2)) == (4, 4)
    assert tuple(early_stopping_epoch([0.7], 3)) == (0, 0)


def test_early_stop_recovers():
    "a bad epoch inside the patience window does not stop training: [1, .9, .95, .85, .9, .95, .99], patience 2 → (3, 5)"
    assert tuple(early_stopping_epoch([1.0, 0.9, 0.95, 0.85, 0.9, 0.95, 0.99], 2)) == (3, 5)
    assert tuple(early_stopping_epoch([1.0, 0.9, 0.95, 0.85, 0.9, 0.95, 0.99], 1)) == (1, 2)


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
