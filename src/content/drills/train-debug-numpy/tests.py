# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def test_init_loss_uniform():
    "expected_initial_loss: balanced classes give ln C (10 classes → 2.302585, 2 classes → 0.693147); returns a float"
    v = expected_initial_loss([7] * 10)
    assert isinstance(v, float), f"return a Python float, got {type(v).__name__}"
    assert _close(v, _math.log(10)), f"got {v:.6f}, expected ln 10 = {_math.log(10):.6f}"
    assert _close(expected_initial_loss(_np.array([3, 3])), _math.log(2)), "two balanced classes should give ln 2"


def test_init_loss_prior():
    "expected_initial_loss: 1% positives → 0.056002; [55, 25, 12, 8] → 1.131874; empty classes are skipped ([5, 0, 5] → ln 2)"
    v = expected_initial_loss([1, 99])
    assert _close(v, 0.056001534354847, 1e-9), f"got {v:.6f}, expected −(0.01 ln 0.01 + 0.99 ln 0.99) = 0.056002" + (
        " (did you use log2? use the natural log)" if _close(v, 0.0807931, 1e-5) else "")
    assert _close(expected_initial_loss([55, 25, 12, 8]), 1.1318738565842, 1e-9), "[55, 25, 12, 8] should give 1.131874"
    w = expected_initial_loss([5, 0, 5])
    assert _close(w, _math.log(2)), f"got {w}, expected ln 2: a class with 0 examples adds nothing (0 · ln 0 = 0), not NaN"


def test_numgrad_values():
    "numerical_grad: sum(x²) → 2x and sum(sin x) → cos x on a (2, 3) array, to 1e-7; same shape as x"
    x = _np.array([[0.5, -1.0, 2.0], [3.0, -0.25, 0.0]])
    g = numerical_grad(lambda z: float((z ** 2).sum()), x)
    assert _np.shape(g) == x.shape, f"shape {_np.shape(g)}, expected {x.shape}"
    assert _np.allclose(g, 2 * x, atol=1e-7), f"got {g}, expected 2x = {2 * x}"
    g2 = numerical_grad(lambda z: float(_np.sin(z).sum()), x)
    assert _np.allclose(g2, _np.cos(x), atol=1e-7), "sum(sin x) should give cos x (central differences, eps = 1e-5)"


def test_numgrad_central():
    "numerical_grad is central: on f = x³ at x = 1 it is 3 + eps² (one-sided would give ≈ 3 + 3·eps)"
    g = numerical_grad(lambda z: float((z ** 3).sum()), _np.array([1.0]), eps=1e-3)
    assert _close(g[0], 3.000001, 1e-9), f"got {float(g[0]):.9f}; central differences give 3 + eps² = 3.000001" + (
        " (that is a one-sided difference)" if abs(float(g[0]) - 3.003001) < 1e-6 or abs(float(g[0]) - 2.997001) < 1e-6 else "")


def test_numgrad_no_mutation():
    "numerical_grad: the caller's x is unchanged afterwards"
    x = _np.array([1.0, 2.0, 3.0])
    numerical_grad(lambda z: float((z ** 2).sum()), x)
    assert _np.array_equal(x, [1.0, 2.0, 3.0]), f"x was changed to {x}: restore each entry or work on a copy"


def test_gradcheck_correct():
    "grad_check: a correct gradient of a cubic with cross terms gives a max relative error below 1e-6"
    f = lambda z: float((z ** 3).sum() + z[0] * z[1] - 2.0 * z[2])
    gf = lambda z: 3 * z ** 2 + _np.array([z[1], z[0], -2.0])
    e = grad_check(f, gf, _np.array([0.7, -1.3, 2.1]))
    assert e < 1e-6, f"max relative error {e:.3g} for a correct gradient; should be < 1e-6"


def test_gradcheck_bug():
    "grad_check: a buggy gradient is caught — x instead of 2x gives 0.5, a sign error gives 2.0"
    f = lambda z: float((z ** 2).sum())
    x = _np.array([1.0, -2.0, 3.0])
    e = grad_check(f, lambda z: z, x)
    assert _close(e, 0.5, 1e-6), f"got {e}, expected |x − 2x| / |2x| = 0.5 (divide by the LARGER of |a| and |n|)"
    e2 = grad_check(f, lambda z: -2 * z, x)
    assert _close(e2, 2.0, 1e-6), f"got {e2}, expected |−2x − 2x| / |2x| = 2"


def test_gradcheck_guard():
    "grad_check guard: both gradients 0 → 0 (not NaN); analytic 1e-10 vs numerical 0 → 1e-10 / 1e-8 = 0.01"
    const = lambda z: 0.0
    e0 = grad_check(const, lambda z: _np.zeros_like(z), _np.ones(3))
    assert e0 == 0.0, f"got {e0}; 0 / max(0, 0, 1e-8) = 0"
    e = grad_check(const, lambda z: _np.full_like(z, 1e-10), _np.ones(3))
    assert _close(e, 0.01, 1e-12), f"got {e}, expected 1e-10 / max(1e-10, 0, 1e-8) = 0.01" + (
        " (no guard: 1e-10 / 1e-10 = 1)" if _close(e, 1.0, 1e-9) else "")


def test_dead_fraction():
    "dead_fraction: [[1, −1, 0], [2, −3, 0]] → 2/3 (0 counts as off); all ≤ 0 → 1.0; one positive sample keeps a unit alive"
    v = dead_fraction([[1, -1, 0], [2, -3, 0]])
    assert isinstance(v, float), f"return a float, got {type(v).__name__}"
    assert _close(v, 2 / 3), f"got {v}, expected 2/3: units 2 and 3 are ≤ 0 for every sample" + (
        " (a unit is dead only if it is ≤ 0 for EVERY sample, i.e. reduce over axis 0)" if _close(v, 0.5) else "")
    assert _close(dead_fraction(-_np.abs(_np.random.default_rng(0).normal(size=(8, 5)))), 1.0), "all values ≤ 0 → 1.0"
    a = -_np.ones((64, 4))
    a[17, 2] = 0.3
    assert _close(dead_fraction(a), 0.75), "a unit that is positive for one sample out of 64 is alive: 3 of 4 dead"


def test_first_nonfinite():
    "first_nonfinite: [1, 2, NaN] → 2; NaN at step 0 → 0; −inf → its index; all finite or empty → −1"
    assert first_nonfinite([1.0, 2.0, float("nan")]) == 2
    assert first_nonfinite([float("nan"), 1.0]) == 0, "a NaN at step 0 is index 0"
    assert first_nonfinite(_np.array([0.5, 0.4, -_np.inf, _np.nan])) == 2, "−inf counts as non-finite too"
    assert first_nonfinite([1.0, 2.0]) == -1 and first_nonfinite([]) == -1, "no non-finite value → −1"
    assert isinstance(first_nonfinite([_np.inf]), int), "return a Python int"


def test_spikes_hand():
    "find_spikes: window 5, k 5 on [1.0, 1.1, 0.9, 1.0, 1.05, 3.0, 1.0, 0.98] → [5] (median 1.0, MAD 0.05, threshold 1.25)"
    got = list(find_spikes([1.0, 1.1, 0.9, 1.0, 1.05, 3.0, 1.0, 0.98], 5, 5))
    assert got == [5], f"got {got}, expected [5]; at step 6 the window holds the spike, median 1.05, MAD 0.05: 1.0 is not a spike"


def test_spikes_none_and_start():
    "find_spikes: a smooth falling curve has no spikes; a large finite value inside the first window is never a spike"
    smooth = [2.0 * _math.exp(-i / 30) + 0.5 for i in range(200)]
    assert list(find_spikes(smooth, 20, 4)) == [], "a smooth decreasing loss has no spikes"
    got = list(find_spikes([1.0, 100.0, 1.0, 1.0, 1.0, 1.0], 3, 3))
    assert got == [], f"got {got}: index 1 is inside the first window (i < window), so it is not a spike"


def test_spikes_nonfinite():
    "find_spikes: NaN at step 0 and Inf later are spikes; NaN in the history is ignored (window 3 → [2, 7])"
    got = list(find_spikes([float("nan"), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, float("inf")], 3, 3))
    assert got == [0, 7], f"got {got}, expected [0, 7]: non-finite values are always spikes, even at step 0"
    got2 = list(find_spikes([1.0, 1.2, float("nan"), 1.1, 0.9, 1.0, 1.05, 5.0], 3, 3))
    assert got2 == [2, 7], f"got {got2}, expected [2, 7]: compute the median and MAD over the FINITE values of the window only"


def test_spikes_mad_zero():
    "find_spikes: a flat history has MAD 0, so any rise is a spike ([2]·6 + [2.0001] → [6]); an equal value is not"
    assert list(find_spikes([2.0] * 6 + [2.0001], 4, 3)) == [6], "MAD = 0: 2.0001 > 2 + 3·0 is a spike"
    assert list(find_spikes([2.0] * 8, 4, 3)) == [], "strictly above: 2.0 is not > 2.0"


def test_token_mean():
    "token_mean_loss: sums (200, 300), tokens (100, 300) → (1.25, 1.5); the question's example → (1.9375, 2.1667); edge cases"
    pt, mm = token_mean_loss([200.0, 300.0], [100, 300])
    assert _close(pt, 1.25) and _close(mm, 1.5), f"got ({pt}, {mm}), expected (500/400, (2 + 1)/2) = (1.25, 1.5)"
    pt, mm = token_mean_loss(_np.array([1024.0, 384.0, 576.0]), _np.array([512, 128, 384]))
    assert _close(pt, 1.9375) and _close(mm, 6.5 / 3), f"got ({pt}, {mm}), expected (1984/1024, 6.5/3)"
    pt, mm = token_mean_loss([0.0, 10.0], [0, 5])
    assert _close(pt, 2.0) and _close(mm, 2.0), f"got ({pt}, {mm}): a micro-batch with 0 tokens is skipped in the mean of means"
    a, b = token_mean_loss([0.0], [0])
    assert _math.isnan(a) and _math.isnan(b), "no tokens at all → (nan, nan)"


def test_no_mutation():
    "no function changes its inputs"
    c = _np.array([3.0, 0.0, 5.0])
    expected_initial_loss(c)
    acts = _np.array([[1.0, -1.0], [-2.0, 0.0]])
    dead_fraction(acts)
    l = _np.array([1.0, 1.1, _np.nan, 0.9, 5.0])
    find_spikes(l, 2, 3)
    first_nonfinite(l)
    s, n = _np.array([2.0, 3.0]), _np.array([1.0, 2.0])
    token_mean_loss(s, n)
    x = _np.array([0.5, 1.5])
    grad_check(lambda z: float((z ** 2).sum()), lambda z: 2 * z, x)
    assert _np.array_equal(c, [3.0, 0.0, 5.0]) and _np.array_equal(acts, [[1.0, -1.0], [-2.0, 0.0]])
    assert _np.array_equal(l, [1.0, 1.1, _np.nan, 0.9, 5.0], equal_nan=True)
    assert _np.array_equal(s, [2.0, 3.0]) and _np.array_equal(n, [1.0, 2.0]) and _np.array_equal(x, [0.5, 1.5]), "an input was changed"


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
