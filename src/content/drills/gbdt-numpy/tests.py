# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np


def _sse(v):
    v = _np.asarray(v, dtype=float)
    return float(((v - v.mean()) ** 2).sum()) if len(v) else 0.0


def _brute(x, y):
    # reference: try every midpoint, keep the first (smallest) best
    vals = _np.unique(x)
    best_t, best_g = None, -_np.inf
    for a, b in zip(vals[:-1], vals[1:]):
        t = (a + b) / 2
        g = _sse(y) - _sse(y[x <= t]) - _sse(y[x > t])
        if g > best_g + 1e-12:
            best_t, best_g = t, g
    return best_t, best_g


def _data(seed, n=60, d=3):
    r = _np.random.default_rng(seed)
    X = r.uniform(-2, 2, size=(n, d))
    y = _np.sin(2 * X[:, 0]) + 0.5 * (X[:, 1] > 0.3) + 0.2 * r.normal(size=n)
    return X, y


def test_best_split_by_hand():
    "best_split by hand: y = 1, 2, 3, 10, 11, 12 → threshold 3.5, gain 121.5"
    t, g = best_split(_np.array([1.0, 2, 3, 4, 5, 6]), _np.array([1.0, 2, 3, 10, 11, 12]))
    assert t == 3.5, f"threshold {t}, expected 3.5"
    _np.testing.assert_allclose(g, 121.5, atol=1e-9)


def test_best_split_unsorted_duplicates():
    "best_split works on unsorted x with repeated values and never cuts between equal values"
    t, g = best_split(_np.array([2.0, 1, 2, 1, 5]), _np.array([0.0, 0, 0, 0, 9]))
    assert t == 3.5, f"threshold {t}, expected 3.5 (midpoint of 2 and 5)"
    _np.testing.assert_allclose(g, 64.8, atol=1e-9)
    t, g = best_split(_np.array([0.0, 0, 1, 1]), _np.array([5.0, 1, 2, 2]))
    assert t == 0.5, f"threshold {t}, expected 0.5: the only cut between distinct values"


def test_best_split_brute_force():
    "best_split finds the same threshold and gain as a brute-force search (random data)"
    for seed in range(5):
        r = _np.random.default_rng(seed)
        x = _np.round(r.uniform(0, 10, size=40), 1)   # rounding creates ties in x
        y = r.normal(size=40) + (x > 6.3)
        t, g = best_split(x, y)
        bt, bg = _brute(x, y)
        _np.testing.assert_allclose(g, bg, atol=1e-9)
        _np.testing.assert_allclose(t, bt, atol=1e-12)


def test_best_split_ties_and_edges():
    "ties go to the smallest threshold; no possible cut returns (None, 0.0)"
    t, g = best_split(_np.array([1.0, 2, 3, 4]), _np.array([0.0, 1, 0, 1]))
    assert t == 1.5, f"cuts at 1.5 and 3.5 both gain 1/3; expected the smaller, got {t}"
    _np.testing.assert_allclose(g, 1 / 3, atol=1e-9)
    assert best_split(_np.array([2.0, 2, 2]), _np.array([1.0, 5, 3])) == (None, 0.0)
    assert best_split(_np.array([7.0]), _np.array([1.0])) == (None, 0.0)


def test_fit_stump():
    "fit_stump picks the most useful column, the smallest index on ties, and leaf means"
    X = _np.array([[0.0, 5, 5], [1, 4, 4], [2, 3, 3], [3, 2, 2]])
    y = _np.array([1.0, 1, 4, 4])
    s = fit_stump(X, y)
    # every column separates the pairs perfectly; column 0 wins the tie
    assert s["feature"] == 0, f"feature {s['feature']}, expected 0 (ties → smallest index)"
    _np.testing.assert_allclose([s["threshold"], s["left"], s["right"]], [1.5, 1.0, 4.0])
    # column 0's best cut leaves SSE 25; column 1 separates the zeros and leaves SSE 16
    X2 = _np.column_stack([_np.arange(6.0), [0, 1, 0, 1, 1, 1.0]])
    s2 = fit_stump(X2, _np.array([0.0, 5, 0, 5, 9, 9]))
    assert s2["feature"] == 1, f"feature {s2['feature']}: column 1 explains more"
    _np.testing.assert_allclose([s2["threshold"], s2["left"], s2["right"]], [0.5, 0.0, 7.0])


def test_fit_stump_no_split():
    "if no column can be split, the stump predicts mean(y) everywhere"
    s = fit_stump(_np.ones((4, 2)), _np.array([1.0, 2, 3, 6]))
    assert s["feature"] == 0 and s["threshold"] == _np.inf, f"got {s}"
    _np.testing.assert_allclose([s["left"], s["right"]], [3.0, 3.0])
    _np.testing.assert_allclose(predict_stump(s, _np.ones((2, 2))), [3.0, 3.0])


def test_predict_stump():
    "predict_stump returns shape (n,), left where x ≤ threshold (equality goes left)"
    s = {"feature": 1, "threshold": 0.5, "left": -2.0, "right": 3.0}
    got = predict_stump(s, _np.array([[9.0, 0.5], [9.0, 0.51], [-9.0, -1.0]]))
    assert _np.shape(got) == (3,), f"shape {_np.shape(got)}"
    _np.testing.assert_allclose(got, [-2.0, 3.0, -2.0])


def test_boost_by_hand():
    "gradient_boost by hand: y = 1, 2, 6, 7, lr = 0.5 → 2.75 / 5.25 after one stump, 2.125 / 5.875 after two"
    X = _np.array([[1.0], [2], [3], [4]])
    y = _np.array([1.0, 2, 6, 7])
    _np.testing.assert_allclose(gradient_boost(X, y, 0, 0.5)(X), [4.0, 4, 4, 4])
    _np.testing.assert_allclose(gradient_boost(X, y, 1, 0.5)(X), [2.75, 2.75, 5.25, 5.25])
    _np.testing.assert_allclose(gradient_boost(X, y, 2, 0.5)(X), [2.125, 2.125, 5.875, 5.875])


def test_boost_lr1_equals_stump():
    "with lr = 1, one round of boosting equals a stump fitted to y directly"
    X, y = _data(1)
    Xq = _data(2, n=25)[0]
    pred = gradient_boost(X, y, 1, 1.0)
    s = fit_stump(X, y)
    _np.testing.assert_allclose(pred(X), predict_stump(s, X), atol=1e-9)
    _np.testing.assert_allclose(pred(Xq), predict_stump(s, Xq), atol=1e-9)


def test_boost_train_mse_never_rises():
    "training MSE never goes up as trees are added (lr = 0.3, 0 to 30 trees)"
    X, y = _data(3)
    mses = [float(_np.mean((y - gradient_boost(X, y, m, 0.3)(X)) ** 2)) for m in range(31)]
    for a, b in zip(mses, mses[1:]):
        assert b <= a + 1e-12, f"MSE went up: {a:.6f} → {b:.6f}"
    assert mses[30] < 0.5 * mses[0], f"MSE fell too little: {mses[0]:.3f} → {mses[30]:.3f}"


def test_boost_residuals_shrink():
    "residuals shrink with more trees, and their mean stays 0 (stump leaves are means)"
    X, y = _data(4)
    norms = []
    for m in (0, 5, 20, 80):
        r = y - gradient_boost(X, y, m, 0.2)(X)
        _np.testing.assert_allclose(r.mean(), 0.0, atol=1e-9)
        norms.append(float(_np.linalg.norm(r)))
    assert norms[0] > norms[1] > norms[2] > norms[3], f"residual norms {norms}"


def test_boost_shapes():
    "the predictor returns shape (len(Xnew),) for new data of any length"
    X, y = _data(5)
    pred = gradient_boost(X, y, 10, 0.1)
    for k in (1, 7, 60):
        out = pred(_data(6, n=k)[0])
        assert _np.shape(out) == (k,), f"shape {_np.shape(out)} for {k} rows"
        assert _np.all(_np.isfinite(out))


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
