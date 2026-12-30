# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _reg_data(n=40, d=3, noise=0.3):
    X = _rng.normal(size=(n, d)) * _np.array([1.0, 3.0, 0.5])[:d] + _np.array([2.0, -1.0, 0.5])[:d]
    w = _np.array([1.5, -0.7, 2.0])[:d]
    y = X @ w + 4.0 + noise * _rng.normal(size=n)
    return X, y


def _cls_data(n=200, seed=1):
    r = _np.random.default_rng(seed)
    X = r.normal(size=(n, 2))
    logit = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.3
    y = (r.random(n) < 1.0 / (1.0 + _np.exp(-logit))).astype(float)
    return X, y


def _newton(X, y, lam):
    # reference: Newton's method on mean log-loss + (lam/2)|w|^2, bias unpenalised
    n, d = X.shape
    A = _np.hstack([X, _np.ones((n, 1))])
    th = _np.zeros(d + 1)
    R = lam * _np.eye(d + 1)
    R[d, d] = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + _np.exp(-(A @ th)))
        g = A.T @ (p - y) / n + R @ th
        H = (A * (p * (1 - p))[:, None]).T @ A / n + R
        th = th - _np.linalg.solve(H, g)
    return th[:d], th[d]


def test_ridge_lam0_lstsq():
    "ridge_fit with lam = 0 matches np.linalg.lstsq with a column of ones"
    X, y = _reg_data()
    w, b = ridge_fit(X, y, 0.0)
    ref = _np.linalg.lstsq(_np.hstack([X, _np.ones((len(y), 1))]), y, rcond=None)[0]
    assert _np.shape(w) == (3,), f"w has shape {_np.shape(w)}, expected (3,)"
    _np.testing.assert_allclose(w, ref[:3], atol=1e-8)
    _np.testing.assert_allclose(b, ref[3], atol=1e-8)


def test_ridge_optimality():
    "ridge solution has zero gradient: -2Xᵀr + 2λw = 0 and Σr = 0"
    X, y = _reg_data()
    lam = 5.0
    w, b = ridge_fit(X, y, lam)
    r = y - X @ w - b
    _np.testing.assert_allclose(-2 * X.T @ r + 2 * lam * w, 0.0, atol=1e-7)
    _np.testing.assert_allclose(r.sum(), 0.0, atol=1e-7)


def test_ridge_shrinks():
    "‖w‖ shrinks as λ grows; with a huge λ, w → 0 and b → mean(y)"
    X, y = _reg_data()
    norms = [_np.linalg.norm(ridge_fit(X, y, lam)[0]) for lam in (0.0, 0.1, 1.0, 10.0, 100.0, 1e4)]
    assert all(a > c for a, c in zip(norms, norms[1:])), f"norms {norms}"
    w, b = ridge_fit(X, y, 1e12)
    _np.testing.assert_allclose(w, 0.0, atol=1e-8)
    _np.testing.assert_allclose(b, y.mean(), atol=1e-6)


def test_ridge_bias_free():
    "the bias is not penalised: adding 5 to every y adds exactly 5 to b and leaves w unchanged"
    X, y = _reg_data()
    w1, b1 = ridge_fit(X, y, 10.0)
    w2, b2 = ridge_fit(X, y + 5.0, 10.0)
    _np.testing.assert_allclose(w2, w1, atol=1e-9)
    _np.testing.assert_allclose(b2 - b1, 5.0, atol=1e-9)


def test_predict_linear():
    "predict_linear returns X @ w + b with shape (n,)"
    X = _np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 0.5]])
    got = predict_linear(X, _np.array([2.0, -1.0]), 0.5)
    _np.testing.assert_allclose(got, [0.5, 1.5, 6.0])


def test_sigmoid_stable():
    "sigmoid is exact on small inputs, symmetric, and has no overflow for z = ±1000"
    z = _np.linspace(-20, 20, 41)
    _np.testing.assert_allclose(sigmoid(z), 1.0 / (1.0 + _np.exp(-z)), rtol=1e-6)
    _np.testing.assert_allclose(sigmoid(-z), 1.0 - sigmoid(z), atol=1e-15)
    with _np.errstate(over="raise", invalid="raise"):
        got = sigmoid(_np.array([-1000.0, 0.0, 1000.0]))
    _np.testing.assert_allclose(got, [0.0, 0.5, 1.0], atol=1e-300)


def test_log_loss_values():
    "log_loss matches the naive formula, adds (λ/2)‖w‖² without b, and stays finite for huge logits"
    X, y = _cls_data(30)
    w, b = _np.array([0.4, -0.2]), 0.1
    p = 1.0 / (1.0 + _np.exp(-(X @ w + b)))
    ref = -_np.mean(y * _np.log(p) + (1 - y) * _np.log(1 - p))
    _np.testing.assert_allclose(log_loss(X, y, w, b), ref, atol=1e-12)
    _np.testing.assert_allclose(log_loss(X, y, w, b, lam=2.0), ref + 1.0 * (0.16 + 0.04), atol=1e-12)
    _np.testing.assert_allclose(log_loss(X, y, w, 3.0, lam=2.0) - log_loss(X, y, w, 3.0), 0.2, atol=1e-12)
    with _np.errstate(over="raise", invalid="raise", divide="raise"):
        big = log_loss(_np.array([[1.0], [1.0]]), _np.array([0.0, 1.0]), _np.array([1000.0]), 0.0)
    _np.testing.assert_allclose(big, 500.0, atol=1e-9)


def test_logreg_gradient_fd():
    "each gradient step equals finite differences of log_loss (at the start and after one step)"
    X, y = _cls_data(50)
    lam, lr, h = 0.3, 0.5, 1e-6

    def fd(w, b):
        g = _np.zeros(3)
        for k in range(3):
            wp, wm, bp, bm = w.copy(), w.copy(), b, b
            if k < 2:
                wp[k] += h
                wm[k] -= h
            else:
                bp, bm = b + h, b - h
            g[k] = (log_loss(X, y, wp, bp, lam) - log_loss(X, y, wm, bm, lam)) / (2 * h)
        return g

    w1, b1 = logreg_fit(X, y, lr=lr, steps=1, lam=lam)
    w2, b2 = logreg_fit(X, y, lr=lr, steps=2, lam=lam)
    step1 = -_np.append(w1, b1) / lr
    step2 = (_np.append(w1, b1) - _np.append(w2, b2)) / lr
    _np.testing.assert_allclose(step1, fd(_np.zeros(2), 0.0), atol=1e-7)
    _np.testing.assert_allclose(step2, fd(_np.asarray(w1, dtype=float), float(b1)), atol=1e-7)


def test_logreg_optimum():
    "gradient descent reaches the optimum found by Newton's method"
    X, y = _cls_data(200)
    lam = 0.1
    w, b = logreg_fit(X, y, lr=1.0, steps=2000, lam=lam)
    wr, br = _newton(X, y, lam)
    _np.testing.assert_allclose(w, wr, atol=1e-6)
    _np.testing.assert_allclose(b, br, atol=1e-6)


def test_logreg_bias_free():
    "with a strong penalty, w → 0 but b still learns the base rate: 90% ones → b ≈ ln 9"
    r = _np.random.default_rng(5)
    X = r.normal(size=(200, 2))
    y = _np.zeros(200)
    y[:180] = 1.0
    w, b = logreg_fit(X, y, lr=0.03, steps=6000, lam=50.0)
    assert _np.linalg.norm(w) < 0.02, f"|w| = {_np.linalg.norm(w)}"
    _np.testing.assert_allclose(b, _np.log(9.0), atol=0.02)


def test_predict_proba():
    "predict_proba = sigmoid(X @ w + b) in (0, 1), and a fitted model gets most points right"
    X, y = _cls_data(200)
    w, b = logreg_fit(X, y, lr=1.0, steps=500)
    p = predict_proba(X, w, b)
    assert _np.shape(p) == (200,), f"shape {_np.shape(p)}"
    assert _np.all((p > 0) & (p < 1)), "probabilities must be in (0, 1)"
    _np.testing.assert_allclose(p, 1.0 / (1.0 + _np.exp(-(X @ w + b))), atol=1e-12)
    assert _np.mean((p >= 0.5) == (y == 1)) > 0.7, "accuracy too low"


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
