# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_softmax(x):
    e = _np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _ref_attn(Q, K, V, mask=None):
    s = Q @ _np.swapaxes(K, -1, -2) / _np.sqrt(Q.shape[-1])
    if mask is not None:
        s = _np.where(mask, s, -1e30)
    w = _ref_softmax(s)
    return w @ V, w


def test_softmax_matches():
    "softmax matches a reference and rows sum to 1"
    x = _rng.normal(size=(4, 7))
    _np.testing.assert_allclose(softmax(x), _ref_softmax(x), atol=1e-10)
    _np.testing.assert_allclose(softmax(x).sum(-1), 1.0, atol=1e-12)


def test_softmax_stable():
    "softmax is stable for large logits (no overflow)"
    y = softmax(_np.array([[1000.0, 1001.0, 1002.0]]))
    assert _np.all(_np.isfinite(y)), f"got {y}"
    _np.testing.assert_allclose(y.sum(), 1.0)


def test_softmax_all_masked():
    "a row of all -inf gives zeros, not NaN"
    y = softmax(_np.array([[-_np.inf, -_np.inf], [0.0, -_np.inf]]))
    assert not _np.any(_np.isnan(y)), f"got NaN: {y}"
    _np.testing.assert_allclose(y, [[0, 0], [1, 0]])


def test_causal_mask():
    "causal_mask(4) is lower-triangular booleans"
    m = causal_mask(4)
    assert m.dtype == bool, f"dtype {m.dtype}"
    _np.testing.assert_array_equal(m, _np.tril(_np.ones((4, 4), dtype=bool)))


def test_attention_matches():
    "attention matches softmax(QKᵀ/√d)V and returns weights"
    Q, K, V = _rng.normal(size=(5, 8)), _rng.normal(size=(6, 8)), _rng.normal(size=(6, 3))
    out, w = attention(Q, K, V)
    ro, rw = _ref_attn(Q, K, V)
    assert out.shape == (5, 3) and w.shape == (5, 6), f"shapes {out.shape} {w.shape}"
    _np.testing.assert_allclose(out, ro, atol=1e-10)
    _np.testing.assert_allclose(w, rw, atol=1e-10)


def test_attention_batched():
    "leading batch dimensions work"
    Q = _rng.normal(size=(2, 3, 5, 4))
    out, w = attention(Q, Q, Q)
    _np.testing.assert_allclose(out, _ref_attn(Q, Q, Q)[0], atol=1e-10)


def test_causal_zero_future():
    "with a causal mask, future weights are exactly 0 and token 0 copies V[0]"
    X = _rng.normal(size=(5, 4))
    out, w = attention(X, X, X, causal_mask(5))
    assert _np.all(w[_np.triu_indices(5, 1)] == 0), "future positions got weight"
    _np.testing.assert_allclose(out[0], X[0], atol=1e-12)


def test_causal_invariance():
    "changing future tokens does not change earlier outputs"
    X = _rng.normal(size=(6, 4))
    Y = X.copy()
    Y[4:] = _rng.normal(size=(2, 4)) * 10
    a, _ = attention(X, X, X, causal_mask(6))
    b, _ = attention(Y, Y, Y, causal_mask(6))
    _np.testing.assert_allclose(a[:4], b[:4], atol=1e-12)


def test_mha():
    "multi_head_attention matches a reference (4 heads, causal)"
    n, d, h = 5, 8, 4
    X = _rng.normal(size=(n, d))
    Ws = [_rng.normal(size=(d, d)) / _np.sqrt(d) for _ in range(4)]
    got = multi_head_attention(X, *Ws, n_heads=h, causal=True)
    q, k, v = (X @ W for W in Ws[:3])
    heads = []
    for i in range(h):
        sl = slice(i * d // h, (i + 1) * d // h)
        heads.append(_ref_attn(q[:, sl], k[:, sl], v[:, sl], _np.tril(_np.ones((n, n), bool)))[0])
    _np.testing.assert_allclose(got, _np.concatenate(heads, -1) @ Ws[3], atol=1e-10)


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
