# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)
_V = [6.0, 4.0, 2.0, -2.0]  # the teacher of the page's worked example (cat, dog, fox, truck)
_Z = [3.0, 3.0, 1.0, 0.0]  # the student


def _close(a, b, tol, what):
    a, b = _np.asarray(a, dtype=float), _np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape}, expected {b.shape}"
    assert _np.allclose(a, b, atol=tol, rtol=0), f"{what}: got {_np.round(a, 4).tolist()}, expected {_np.round(b, 4).tolist()}"


def _ref_soft(z, T=1.0):
    z = _np.asarray(z, dtype=float) / T
    e = _np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _ref_loss(s, t, y, T, a):
    ls = _np.log(_ref_soft(s)); n = s.shape[0]
    ce = -ls[_np.arange(n), y].mean()
    pt, ps = _ref_soft(t, T), _ref_soft(s, T)
    return a * ce + (1 - a) * T * T * (pt * (_np.log(pt) - _np.log(ps))).sum(-1).mean()


def test_softmax_by_hand():
    "softmax_t by hand: logits [6, 4, 2, −2] → [0.867, 0.117, 0.016, 0.0003] at T = 1 and [0.474, 0.287, 0.174, 0.064] at T = 4"
    _close(softmax_t(_np.array(_V), 1.0), [0.8668, 0.1173, 0.0159, 0.0003], 1e-3, "T = 1")
    _close(softmax_t(_np.array(_V), 4.0), [0.4740, 0.2875, 0.1744, 0.0642], 1e-3, "T = 4")
    p = softmax_t(_np.array([_V, _Z]), 2.0)
    _close(_np.asarray(p).sum(axis=-1), [1.0, 1.0], 1e-12, "rows of a (2, 4) input should each sum to 1")


def test_softmax_stable():
    "softmax_t is stable: logits [1000, 1001, 1002] at T = 0.5 give the same as [0, 1, 2]; T <= 0 raises ValueError"
    big = softmax_t(_np.array([1000.0, 1001.0, 1002.0]), 0.5)
    assert _np.all(_np.isfinite(big)), "overflow: subtract the row max before exp"
    _close(big, _ref_soft(_np.array([0.0, 1.0, 2.0]), 0.5), 1e-12, "shifted logits")
    _close(softmax_t(_np.array([-1000.0, 0.0]), 1.0), [0.0, 1.0], 1e-12, "very negative logit")
    for bad in (0.0, -1.0):
        try:
            softmax_t(_np.array(_V), bad)
        except ValueError:
            continue
        raise AssertionError(f"T = {bad} should raise ValueError")


def test_softmax_limits():
    "temperature limits: T → large gives uniform, T → small gives one-hot; the order of classes never changes"
    _close(softmax_t(_np.array(_V), 1e6), [0.25] * 4, 1e-5, "T = 1e6")
    _close(softmax_t(_np.array(_V), 0.01), [1, 0, 0, 0], 1e-9, "T = 0.01")
    z = _rng.normal(0, 3, 9)
    for T in (0.5, 1, 3, 10):
        assert list(_np.argsort(softmax_t(z, T))) == list(_np.argsort(z)), f"order changed at T = {T}"


def test_kd_loss_by_hand():
    "kd_loss by hand (page example, label cat): α = 0, T = 4 → 16 × 0.0669 = 1.070; α = 1 → CE = −ln 0.458 = 0.781; α = 0.5 → the average"
    s, t, y = _np.array([_Z]), _np.array([_V]), _np.array([0])
    soft = kd_loss(s, t, y, 4.0, 0.0)
    hard = kd_loss(s, t, y, 4.0, 1.0)
    assert abs(soft - 1.0702) < 2e-3, f"α = 0, T = 4: got {soft:.4f}, expected 16 × KL = 1.0702"
    want = -_math.log(_ref_soft(_np.array(_Z))[0])
    assert abs(hard - want) < 1e-9, f"α = 1: got {hard:.4f}, expected CE {want:.4f}"
    mid = kd_loss(s, t, y, 4.0, 0.5)
    assert abs(mid - 0.5 * (soft + hard)) < 1e-9, f"α = 0.5: got {mid:.4f}, expected {(soft + hard) / 2:.4f}"


def test_kd_loss_reduces_to_ce():
    "T = 1 and α = 1 reduce kd_loss to the mean cross-entropy (and then T does not matter); random batch N = 6, K = 5"
    s, t = _rng.normal(0, 2, (6, 5)), _rng.normal(0, 2, (6, 5)); y = _rng.integers(0, 5, 6)
    ce = -_np.log(_ref_soft(s))[_np.arange(6), y].mean()
    assert abs(kd_loss(s, t, y, 1.0, 1.0) - ce) < 1e-10, "T = 1, α = 1 should equal the mean CE"
    assert abs(kd_loss(s, t, y, 3.0, 1.0) - ce) < 1e-10, "with α = 1 the temperature should not matter"
    got = kd_loss(s, t, y, 2.5, 0.3)
    assert abs(got - _ref_loss(s, t, y, 2.5, 0.3)) < 1e-9, f"T = 2.5, α = 0.3: got {got:.6f}, expected {_ref_loss(s, t, y, 2.5, 0.3):.6f}"


def test_kd_loss_zero_and_shift():
    "with α = 0, kd_loss is 0 when the student equals the teacher, > 0 otherwise, and does not change when a constant is added to a row of logits"
    t = _rng.normal(0, 2, (4, 6)); y = _rng.integers(0, 6, 4)
    assert abs(kd_loss(t.copy(), t, y, 2.0, 0.0)) < 1e-12, "student = teacher should give 0"
    s = _rng.normal(0, 2, (4, 6))
    base = kd_loss(s, t, y, 2.0, 0.0)
    assert base > 0, "KL should be positive when the student differs"
    shifted = kd_loss(s + _np.array([[5.0], [-3.0], [100.0], [0.0]]), t - 7.0, y, 2.0, 0.0)
    assert abs(shifted - base) < 1e-9, "adding a constant to logits must not change the loss"


def test_kd_grad_by_hand():
    "kd_grad by hand, α = 0, T = 4, one row: T · (p_S − p_T) = [−0.597, 0.149, 0.090, 0.357]; two copies of the row halve it (batch mean)"
    g = kd_grad(_np.array([_Z]), _np.array([_V]), _np.array([0]), 4.0, 0.0)
    _close(g, [[-0.597, 0.149, 0.090, 0.357]], 2e-3, "gradient")
    g2 = kd_grad(_np.array([_Z, _Z]), _np.array([_V, _V]), _np.array([0, 0]), 4.0, 0.0)
    _close(g2, _np.asarray(g).repeat(2, axis=0) / 2, 1e-12, "batch of two equal rows")


def test_kd_grad_finite_diff():
    "kd_grad matches central finite differences of kd_loss (N = 5, K = 7; T and α = (1, 1), (2, 0.5), (4, 0.1), (8, 0))"
    s, t = _rng.normal(0, 2, (5, 7)), _rng.normal(0, 2, (5, 7)); y = _rng.integers(0, 7, 5)
    h = 1e-5
    for T, a in ((1.0, 1.0), (2.0, 0.5), (4.0, 0.1), (8.0, 0.0)):
        g = _np.asarray(kd_grad(s, t, y, T, a))
        assert g.shape == s.shape, f"gradient shape {g.shape}, expected {s.shape}"
        num = _np.zeros_like(s)
        for i in range(5):
            for j in range(7):
                sp, sm = s.copy(), s.copy(); sp[i, j] += h; sm[i, j] -= h
                num[i, j] = (_ref_loss(sp, t, y, T, a) - _ref_loss(sm, t, y, T, a)) / (2 * h)
        err = _np.abs(g - num).max()
        assert err < 1e-6, f"T = {T}, α = {a}: max error {err:.2e} against finite differences"


def test_kl_by_hand():
    "KL by hand: p = [0.5, 0.5], q = [0.9, 0.1] → forward KL(p‖q) = 0.5108, reverse KL(q‖p) = 0.3681; reverse_kl(p, q) = forward_kl(q, p)"
    p, q = _np.array([0.5, 0.5]), _np.array([0.9, 0.1])
    f, r = forward_kl(p, q), reverse_kl(p, q)
    assert abs(f - 0.5108) < 1e-4, f"forward_kl = {f:.4f}, expected 0.5108"
    assert abs(r - 0.3681) < 1e-4, f"reverse_kl = {r:.4f}, expected 0.3681"
    assert abs(reverse_kl(p, q) - forward_kl(q, p)) < 1e-12, "reverse_kl(p, q) should be forward_kl(q, p)"


def test_kl_properties():
    "KL properties on random rows (N = 50, K = 6): ≥ 0, = 0 for equal rows, asymmetric; (N, K) input returns an (N,) array"
    P, Q = _ref_soft(_rng.normal(0, 2, (50, 6))), _ref_soft(_rng.normal(0, 2, (50, 6)))
    f, r = _np.asarray(forward_kl(P, Q)), _np.asarray(reverse_kl(P, Q))
    assert f.shape == (50,) and r.shape == (50,), f"shapes {f.shape}, {r.shape}, expected (50,)"
    assert (f >= -1e-12).all() and (r >= -1e-12).all(), "KL must be non-negative"
    assert _np.abs(_np.asarray(forward_kl(P, P))).max() < 1e-12, "KL(p‖p) must be 0"
    assert _np.abs(f - r).max() > 1e-3, "forward and reverse KL should differ"


def test_kl_zeros_eps():
    "zeros: p = [1, 0], q = [0.5, 0.5] → ln 2 (a zero in p adds nothing); q = [1, 0] where p > 0 stays finite with eps = 1e-12: 0.5 · ln(0.5 / 1e-12) − 0.5 · ln 2 ≈ 13.12"
    a = forward_kl(_np.array([1.0, 0.0]), _np.array([0.5, 0.5]))
    assert abs(a - _math.log(2)) < 1e-9, f"got {a:.6f}, expected ln 2 = 0.693147"
    b = forward_kl(_np.array([0.5, 0.5]), _np.array([1.0, 0.0]))
    want = 0.5 * _math.log(0.5 / 1e-12) + 0.5 * _math.log(0.5)
    assert _math.isfinite(b) and abs(b - want) < 1e-6, f"got {b}, expected {want:.4f} (clip q to eps inside the log)"


def test_prune_counts():
    "magnitude_prune zeros exactly round(sparsity · size) entries, the smallest |w|, and keeps the rest unchanged (sparsity 0, 0.29, 0.5, 0.9, 1 on a (10, 10) array)"
    w = _rng.normal(0, 1, (10, 10)); w0 = w.copy()
    for sp in (0.0, 0.29, 0.5, 0.9, 1.0):
        out = _np.asarray(magnitude_prune(w, sp))
        assert out.shape == w.shape, f"shape {out.shape}"
        k = round(sp * 100)
        assert int((out == 0).sum()) == k, f"sparsity {sp}: {int((out == 0).sum())} zeros, expected {k}"
        kept = out != 0
        assert _np.array_equal(out[kept], w[kept]), "kept weights must not change"
        if 0 < k < 100:
            assert _np.abs(w[~kept]).max() <= _np.abs(w[kept]).min(), "the pruned weights must be the smallest |w|"
    assert _np.array_equal(w, w0), "the input array was changed"
    for bad in (-0.1, 1.5):
        try:
            magnitude_prune(w, bad)
        except ValueError:
            continue
        raise AssertionError(f"sparsity {bad} should raise ValueError")


def test_prune_global():
    "global, not per layer: layers [[0.1, −0.2], [0.3, −0.05]] and [[5, −4], [3, 2]] at 50% → the whole first layer is pruned, the second is untouched"
    a, b = _np.array([[0.1, -0.2], [0.3, -0.05]]), _np.array([[5.0, -4.0], [3.0, 2.0]])
    out = magnitude_prune([a, b], 0.5)
    assert isinstance(out, (list, tuple)) and len(out) == 2, "a list of layers should give back a list of the same length"
    _close(out[0], _np.zeros((2, 2)), 0, "layer 0")
    _close(out[1], b, 0, "layer 1")


def test_prune_ties():
    "ties: w = [1, −1, 1, 0.5, −1] at sparsity 0.6 prunes 0.5 and then the FIRST two of the equal |1| entries → [0, 0, 1, 0, −1]"
    out = magnitude_prune(_np.array([1.0, -1.0, 1.0, 0.5, -1.0]), 0.6)
    _close(out, [0, 0, 1, 0, -1], 0, "ties")


def test_prune_2_4_by_hand():
    "prune_2_4 by hand: [1, −3, 2, 0.5 | 2, −2, 2, 1] → [0, −3, 2, 0 | 2, −2, 0, 0] (ties keep the lower index)"
    out = prune_2_4(_np.array([[1.0, -3.0, 2.0, 0.5, 2.0, -2.0, 2.0, 1.0]]))
    _close(out, [[0, -3, 2, 0, 2, -2, 0, 0]], 0, "2:4")


def test_prune_2_4_pattern():
    "2:4 pattern on a random (3, 5, 16) array: in every group of 4 exactly 2 non-zeros, the 2 largest |w|, values unchanged; 50% overall; last axis 6 raises ValueError"
    w = _rng.normal(0, 1, (3, 5, 16)); w0 = w.copy()
    out = _np.asarray(prune_2_4(w))
    assert out.shape == w.shape, f"shape {out.shape}, expected {w.shape}"
    g, go = w.reshape(-1, 4), out.reshape(-1, 4)
    assert ((go != 0).sum(axis=1) == 2).all(), "every group of 4 must keep exactly 2"
    for row, orow in zip(g, go):
        top = set(_np.argsort(-_np.abs(row), kind="stable")[:2].tolist())
        assert set(_np.nonzero(orow)[0].tolist()) == top, "kept entries must be the 2 largest |w| of the group"
    assert _np.array_equal(go[go != 0], g[go != 0]), "kept values must not change"
    assert int((out == 0).sum()) == w.size // 2, "2:4 is exactly 50% sparsity"
    assert _np.array_equal(w, w0), "the input array was changed"
    try:
        prune_2_4(_np.ones((2, 6)))
    except ValueError:
        return
    raise AssertionError("a last axis of 6 should raise ValueError")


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
