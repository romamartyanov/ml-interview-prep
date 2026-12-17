# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_adam(w, g, m, v, t, lr, b1, b2, eps, l2=0.0, decoupled=0.0):
    # element by element, plain Python floats (PyTorch's formulas)
    w2, m2, v2 = [], [], []
    for wi, gi, mi, vi in zip(w.ravel(), g.ravel(), m.ravel(), v.ravel()):
        wi = wi * (1 - lr * decoupled)
        gi = gi + l2 * wi
        mi = b1 * mi + (1 - b1) * gi
        vi = b2 * vi + (1 - b2) * gi * gi
        mh, vh = mi / (1 - b1 ** t), vi / (1 - b2 ** t)
        w2.append(wi - lr * mh / (_math.sqrt(vh) + eps)); m2.append(mi); v2.append(vi)
    sh = w.shape
    return _np.array(w2).reshape(sh), _np.array(m2).reshape(sh), _np.array(v2).reshape(sh)


def _triple(got, name):
    assert isinstance(got, tuple) and len(got) == 3, f"{name} should return (new_w, new_m, new_v)"
    return got


def test_sgd_momentum():
    "SGD with momentum: buf = 0.9·buf + g, w −= lr·buf; two steps by hand"
    w, g = _np.array([1.0, -1.0]), _np.array([0.5, 2.0])
    got = sgd_momentum_step(w, g, _np.zeros(2), lr=0.1)
    assert isinstance(got, tuple) and len(got) == 2, "return (new_w, new_buf)"
    w1, b1 = got
    _np.testing.assert_allclose(b1, [0.5, 2.0], err_msg="buffer after step 1")
    _np.testing.assert_allclose(w1, [0.95, -1.2], err_msg="weights after step 1")
    w2, b2 = sgd_momentum_step(w1, g, b1, lr=0.1)
    _np.testing.assert_allclose(b2, [0.95, 3.8], err_msg="buffer after step 2: 0.9·0.5 + 0.5 = 0.95")
    _np.testing.assert_allclose(w2, [0.855, -1.58], err_msg="weights after step 2")


def test_adam_first_step():
    "Adam step 1 by hand: bias correction makes the step ≈ lr·sign(g)"
    w, g = _np.array([1.0, 1.0]), _np.array([0.5, -2.0])
    w1, m1, v1 = _triple(adam_step(w, g, _np.zeros(2), _np.zeros(2), t=1, lr=0.1), "adam_step")
    _np.testing.assert_allclose(m1, [0.05, -0.2], err_msg="m = 0.1·g")
    _np.testing.assert_allclose(v1, [0.00025, 0.004], err_msg="v = 0.001·g²")
    _np.testing.assert_allclose(w1, [0.9, 1.1], atol=1e-7, err_msg="with bias correction, step 1 moves each weight by lr (without it: 0.684 and 1.316)")


def test_adam_reference():
    "Adam over 6 steps with changing gradients matches a reference"
    w = _rng.normal(0, 1, (3, 4)); m = _np.zeros_like(w); v = _np.zeros_like(w)
    rw, rm, rv = w.copy(), m.copy(), v.copy()
    for t in range(1, 7):
        g = _rng.normal(0, 1, w.shape) * (10.0 if t == 3 else 1.0)
        w, m, v = _triple(adam_step(w, g, m, v, t, lr=0.01, beta1=0.9, beta2=0.99, eps=1e-8), "adam_step")
        rw, rm, rv = _ref_adam(rw, g, rm, rv, t, 0.01, 0.9, 0.99, 1e-8)
        _np.testing.assert_allclose(w, rw, rtol=1e-9, atol=1e-12, err_msg=f"weights at step {t}")
        _np.testing.assert_allclose(v, rv, rtol=1e-9, atol=1e-15, err_msg=f"v at step {t}")


def test_adam_l2():
    "Adam's weight_decay is L2: it is added to the gradient and goes through m and v"
    w = _np.array([2.0, -3.0, 0.5]); g = _np.array([0.1, 0.2, -0.3])
    got = _triple(adam_step(w, g, _np.zeros(3), _np.zeros(3), t=1, lr=0.1, weight_decay=0.5), "adam_step")
    want = _ref_adam(w, g, _np.zeros(3), _np.zeros(3), 1, 0.1, 0.9, 0.999, 1e-8, l2=0.5)
    _np.testing.assert_allclose(got[1], want[1], err_msg="m should include weight_decay·w")
    _np.testing.assert_allclose(got[0], want[0], rtol=1e-9)


def test_adamw_decoupled():
    "AdamW: w·(1 − lr·wd), then a plain Adam step; decay stays out of m and v"
    w = _rng.normal(0, 2, 5); m = _np.zeros(5); v = _np.zeros(5)
    rw, rm, rv = w.copy(), m.copy(), v.copy()
    for t in range(1, 4):
        g = _rng.normal(0, 1, 5)
        w, m, v = _triple(adamw_step(w, g, m, v, t, lr=0.05, weight_decay=0.1), "adamw_step")
        rw, rm, rv = _ref_adam(rw, g, rm, rv, t, 0.05, 0.9, 0.999, 1e-8, decoupled=0.1)
        _np.testing.assert_allclose(m, rm, rtol=1e-12, atol=1e-15, err_msg=f"m at step {t}: weight decay must not enter the moments")
        _np.testing.assert_allclose(w, rw, rtol=1e-9, atol=1e-12, err_msg=f"weights at step {t}")


def test_adamw_not_l2():
    "AdamW ≠ Adam + L2: with a zero gradient, AdamW shrinks w by exactly lr·wd·w"
    w = _np.array([1.0, -20.0, 100.0]); z = _np.zeros(3)
    aw, _, _ = _triple(adamw_step(w, z, z, z, t=1, lr=0.1, weight_decay=0.1), "adamw_step")
    _np.testing.assert_allclose(aw, w * 0.99, rtol=1e-12, err_msg="decoupled decay: w·(1 − 0.1·0.1)")
    al, _, _ = adam_step(w, z, z, z, t=1, lr=0.1, weight_decay=0.1)
    _np.testing.assert_allclose(al, w - 0.1 * _np.sign(w), atol=1e-6, err_msg="L2 in Adam: the decay is normalised too, so every weight moves by ≈ lr")
    assert not _np.allclose(aw, al), "AdamW and Adam + L2 should give different weights"


def test_clip_scales():
    "global-norm clipping: norm of [3, 4] and [12] is 13; clipped to 6.5 keeps the direction"
    gs = [_np.array([3.0, 4.0]), _np.array([[12.0]])]
    got = clip_by_global_norm(gs, 6.5)
    assert isinstance(got, tuple) and len(got) == 2, "return (clipped_list, total_norm)"
    clipped, total = got
    assert abs(total - 13.0) < 1e-9, f"total_norm should be 13 (norm over ALL arrays together), got {total}"
    _np.testing.assert_allclose(clipped[0], [1.5, 2.0], rtol=1e-6)
    _np.testing.assert_allclose(clipped[1], [[6.0]], rtol=1e-6)
    assert clipped[1].shape == (1, 1), "keep each array's shape"
    new_norm = _np.sqrt(sum(float(_np.sum(c * c)) for c in clipped))
    assert abs(new_norm - 6.5) < 1e-5, f"new global norm should be 6.5, got {new_norm}"


def test_clip_noop():
    "clipping does nothing when the norm is already below max_norm; inputs not modified"
    gs = [_rng.normal(0, 0.1, (4, 4)), _rng.normal(0, 0.1, 7)]
    keep = [g.copy() for g in gs]
    clipped, total = clip_by_global_norm(gs, 100.0)
    for c, k in zip(clipped, keep):
        _np.testing.assert_allclose(c, k, rtol=1e-12)
    big = [g * 1000 for g in keep]
    big_keep = [b.copy() for b in big]
    clip_by_global_norm(big, 1.0)
    for b, k in zip(big, big_keep):
        _np.testing.assert_array_equal(b, k, err_msg="the input gradients were changed in place")


def test_schedule_endpoints():
    "cosine_with_warmup: 0 at step 0, peak at the end of warmup, min_lr at the end, midpoint halfway"
    f = cosine_with_warmup
    assert abs(f(0, 100, 1000, 1e-3, 1e-4)) < 1e-15, "step 0 should give 0"
    assert abs(f(50, 100, 1000, 1e-3, 1e-4) - 5e-4) < 1e-15, "halfway through warmup: peak / 2"
    assert abs(f(100, 100, 1000, 1e-3, 1e-4) - 1e-3) < 1e-15, "end of warmup: peak"
    assert abs(f(550, 100, 1000, 1e-3, 1e-4) - 5.5e-4) < 1e-12, "halfway through the decay: (peak + min_lr) / 2"
    assert abs(f(1000, 100, 1000, 1e-3, 1e-4) - 1e-4) < 1e-15, "last step: min_lr"
    assert abs(f(1500, 100, 1000, 1e-3, 1e-4) - 1e-4) < 1e-15, "after total: stay at min_lr"
    assert abs(f(0, 0, 1000, 1e-3) - 1e-3) < 1e-15, "no warmup: start at peak"


def test_schedule_monotone():
    "the schedule rises during warmup and never rises after it"
    lr = [float(cosine_with_warmup(s, 200, 2000, 3e-4, 3e-5)) for s in range(2001)]
    assert all(lr[i] < lr[i + 1] for i in range(199)), "warmup should increase every step"
    assert all(lr[i + 1] <= lr[i] + 1e-18 for i in range(200, 2000)), "decay should never increase"
    assert max(lr) <= 3e-4 + 1e-18 and min(lr[200:]) >= 3e-5 - 1e-18, "stays within [min_lr, peak]"


def test_no_inplace():
    "optimizer steps return new arrays and leave w, g and the state unchanged"
    w = _rng.normal(0, 1, 6); g = _rng.normal(0, 1, 6); m = _rng.normal(0, 0.1, 6); v = _rng.uniform(0, 0.1, 6)
    keep = [a.copy() for a in (w, g, m, v)]
    sgd_momentum_step(w, g, m, lr=0.1)
    adam_step(w, g, m, v, t=3, lr=0.1, weight_decay=0.1)
    adamw_step(w, g, m, v, t=3, lr=0.1)
    for a, k, n in zip((w, g, m, v), keep, ("w", "g", "m/buf", "v")):
        _np.testing.assert_array_equal(a, k, err_msg=f"{n} was modified in place")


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
