# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_softmax(z):
    z = _np.asarray(z, dtype=float)
    e = _np.exp(z - z.max())
    return e / e.sum()


def _ref_top_k(z, k):
    z = _np.asarray(z, dtype=float)
    if k >= len(z):
        return z.copy()
    out = _np.full_like(z, -_np.inf)
    keep = _np.argsort(-z, kind="stable")[:k]
    out[keep] = z[keep]
    return out


def _ref_top_p(z, p):
    z = _np.asarray(z, dtype=float)
    if p >= 1:
        return z.copy()
    pr = _ref_softmax(z)
    order = _np.argsort(-pr, kind="stable")
    before = _np.cumsum(pr[order]) - pr[order]
    out = _np.full_like(z, -_np.inf)
    keep = order[before < p]
    out[keep] = z[keep]
    return out


def _ref_min_p(z, m):
    z = _np.asarray(z, dtype=float)
    pr = _ref_softmax(z)
    return _np.where(pr >= m * pr.max(), z, -_np.inf)


def _ref_dist(z, t, k, p):
    z = _np.asarray(z, dtype=float) / t
    if k is not None:
        z = _ref_top_k(z, k)
    if p is not None:
        z = _ref_top_p(z, p)
    return _ref_softmax(z)


def _kept(x):
    return [int(i) for i in _np.flatnonzero(_np.isfinite(_np.asarray(x, dtype=float)))]


def _same_filter(got, want, what):
    got = _np.asarray(got, dtype=float)
    assert got.shape == want.shape, f"{what}: shape {got.shape}, expected {want.shape}"
    assert _kept(got) == _kept(want), f"{what}: kept {_kept(got)}, expected {_kept(want)}"
    _np.testing.assert_allclose(got[_np.isfinite(want)], want[_np.isfinite(want)], err_msg=f"{what}: kept logits must not change")
    assert _np.all(_np.isneginf(got[~_np.isfinite(want)])), f"{what}: removed logits must be -inf"


# probabilities 0.15, 0.5, 0.05, 0.3 in shuffled order
_EX = _np.log(_np.array([0.15, 0.5, 0.05, 0.3]))


def test_softmax_basic():
    "softmax_t matches the worked example [2, 1, 0] at T = 1, 0.5 and 2"
    for t, want in [(1.0, [0.66524, 0.24473, 0.09003]), (0.5, [0.86681, 0.11731, 0.01588]), (2.0, [0.50648, 0.30720, 0.18632])]:
        got = softmax_t(_np.array([2.0, 1.0, 0.0]), t)
        assert _np.shape(got) == (3,), f"T = {t}: shape {_np.shape(got)}, expected (3,)"
        _np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"T = {t}")


def test_softmax_stable():
    "softmax_t: no overflow on large logits, -inf gives 0, T = 0 or tiny T gives the argmax"
    _np.testing.assert_allclose(softmax_t(_np.array([1000.0, 1001.0]), 1.0), [0.26894, 0.73106], atol=1e-4)
    _np.testing.assert_allclose(softmax_t(_np.array([0.0, -_np.inf, 0.0]), 1.0), [0.5, 0, 0.5], atol=1e-12)
    for t in (0.0, 1e-4):
        got = softmax_t(_np.array([1.0, 3.0, 2.0]), t)
        assert not _np.any(_np.isnan(got)), f"T = {t}: got NaN {got}"
        _np.testing.assert_allclose(got, [0, 1, 0], atol=1e-6, err_msg=f"T = {t}")


def test_top_k():
    "top_k_filter keeps exactly the k largest logits, sets the rest to -inf, does not change the input"
    z = _rng.normal(0, 2, 50)
    before = z.copy()
    for k in (1, 5, 20):
        _same_filter(top_k_filter(z, k), _ref_top_k(z, k), f"k = {k}")
    _np.testing.assert_array_equal(z, before, err_msg="the input array was modified")


def test_top_k_edges():
    "top_k_filter: k equal to or larger than the vocabulary keeps everything"
    z = _rng.normal(0, 1, 7)
    for k in (7, 100):
        got = _np.asarray(top_k_filter(z, k), dtype=float)
        _np.testing.assert_allclose(got, z, err_msg=f"k = {k} should keep all 7 logits")


def test_top_p_example():
    "top_p_filter on probabilities 0.5 / 0.3 / 0.15 / 0.05: p = 0.4 keeps 1, 0.75 keeps 2, 0.85 keeps 3"
    for p, want in [(0.4, [1]), (0.75, [1, 3]), (0.85, [0, 1, 3])]:
        got = top_p_filter(_EX, p)
        assert _kept(got) == want, f"p = {p}: kept {_kept(got)}, expected {want}"
        _np.testing.assert_allclose(_np.asarray(got)[want], _EX[want], err_msg=f"p = {p}: kept logits must not change")


def test_top_p_reference():
    "top_p_filter matches a reference on random logits for several p"
    for p in (0.3, 0.6, 0.9, 0.99):
        z = _rng.normal(0, 1.5, 40)
        _same_filter(top_p_filter(z, p), _ref_top_p(z, p), f"p = {p}")


def test_top_p_edges():
    "top_p_filter: p = 1 keeps all, tiny p keeps the top token, -inf inputs stay -inf"
    z = _rng.normal(0, 1, 9)
    _np.testing.assert_allclose(_np.asarray(top_p_filter(z, 1.0), dtype=float), z, err_msg="p = 1 should keep all tokens")
    assert _kept(top_p_filter(z, 1e-9)) == [int(_np.argmax(z))], "a tiny p must still keep the top token"
    w = _np.array([2.0, -_np.inf, 1.0, -_np.inf, 0.5])
    got = _np.asarray(top_p_filter(w, 0.99), dtype=float)
    assert not _np.any(_np.isnan(got)), f"got NaN: {got}"
    assert _kept(got) == [0, 2, 4], f"kept {_kept(got)}, expected [0, 2, 4]"


def test_min_p():
    "min_p_filter keeps p >= min_p × p_max: example and random reference; min_p = 0 keeps all"
    assert _kept(min_p_filter(_EX, 0.2)) == [0, 1, 3], f"min_p = 0.2 (bar 0.1): kept {_kept(min_p_filter(_EX, 0.2))}, expected [0, 1, 3]"
    assert _kept(min_p_filter(_EX, 0.35)) == [1, 3], f"min_p = 0.35 (bar 0.175): kept {_kept(min_p_filter(_EX, 0.35))}, expected [1, 3]"
    z = _rng.normal(0, 1.5, 40)
    for m in (0.05, 0.1, 0.3):
        _same_filter(min_p_filter(z, m), _ref_min_p(z, m), f"min_p = {m}")
    _np.testing.assert_allclose(_np.asarray(min_p_filter(z, 0.0), dtype=float), z, err_msg="min_p = 0 should keep all tokens")


def test_sample_greedy():
    "sample: temperature 0 or 1e-6, and top_k = 1, always return the argmax as an int"
    z = _rng.normal(0, 1, 30)
    a = int(_np.argmax(z))
    rng = _np.random.default_rng(1)
    for t, k in [(0.0, None), (1e-6, None), (1.0, 1)]:
        for _ in range(20):
            got = sample(z, rng, temperature=t, top_k=k)
            assert isinstance(got, (int, _np.integer)), f"returned {type(got).__name__}, expected an int"
            assert int(got) == a, f"temperature {t}, top_k {k}: got token {got}, expected argmax {a}"


def test_sample_frequencies():
    "sample: with a fixed seed, frequencies match the filtered distribution; removed tokens never appear"
    z = _np.array([1.2, 2.0, 0.3, -0.5, 1.6, 0.9])
    want = _ref_dist(z, 0.7, 4, 0.9)
    rng = _np.random.default_rng(0)
    n = 6000
    counts = _np.bincount([int(sample(z, rng, temperature=0.7, top_k=4, top_p=0.9)) for _ in range(n)], minlength=6)
    assert _np.all(counts[want == 0] == 0), f"sampled removed tokens: counts {counts.tolist()}, allowed {_np.flatnonzero(want > 0).tolist()}"
    got = counts / n
    assert _np.max(_np.abs(got - want)) < 0.03, f"frequencies {_np.round(got, 3).tolist()}, expected about {_np.round(want, 3).tolist()}"


def test_sample_order():
    "sample applies temperature before top-p: logits [2, 1, 0], T = 2, top_p = 0.9 keeps all 3 tokens"
    z = _np.array([2.0, 1.0, 0.0])
    rng = _np.random.default_rng(5)
    n = 3000
    counts = _np.bincount([int(sample(z, rng, temperature=2.0, top_p=0.9)) for _ in range(n)], minlength=3)
    want = _ref_dist(z, 2.0, None, 0.9)   # 0.506, 0.307, 0.186
    got = counts / n
    assert counts[2] > 0, "token 2 never appeared: top-p was applied before temperature (at T = 1 it keeps only 2 tokens)"
    assert _np.max(_np.abs(got - want)) < 0.03, f"frequencies {_np.round(got, 3).tolist()}, expected about {_np.round(want, 3).tolist()}"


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
