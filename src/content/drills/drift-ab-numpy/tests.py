# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import bisect as _bisect
import json as _json
import math as _math

import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _ref_quantile(s, q):
    # numpy's default ("linear") quantile on a sorted list, written out by hand
    h = (len(s) - 1) * q
    lo = int(_math.floor(h))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def _ref_psi(ref, cur, n_bins=10, eps=1e-4):
    # independent reference in plain Python: inner edges at quantiles i / n_bins, duplicates merged,
    # bins (-inf, e1), [e1, e2), ..., [e_last, +inf); shares floored at eps, not renormalised
    s = sorted(float(v) for v in ref)
    edges = sorted(set(_ref_quantile(s, i / n_bins) for i in range(1, n_bins)))
    k = len(edges) + 1
    rc, cc = [0] * k, [0] * k
    for v in ref:
        rc[_bisect.bisect_right(edges, float(v))] += 1
    for v in cur:
        cc[_bisect.bisect_right(edges, float(v))] += 1
    tot = 0.0
    for a, b in zip(rc, cc):
        r = max(a / len(ref), eps)
        c = max(b / len(cur), eps)
        tot += (c - r) * _math.log(c / r)
    return tot


def _ref_ks(a, b):
    # brute force: evaluate both empirical CDFs at every observed point
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    best = 0.0
    for x in a + b:
        fa = sum(v <= x for v in a) / len(a)
        fb = sum(v <= x for v in b) / len(b)
        best = max(best, abs(fa - fb))
    return best


def _raises(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except ValueError:
        return True
    return False


def test_psi_identical():
    "psi: identical samples give 0; PSI is never negative"
    rng = _np.random.default_rng(1)
    x = rng.normal(size=500)
    assert abs(psi(x, x)) < 1e-12, f"psi(x, x) = {psi(x, x)}, expected 0"
    assert abs(psi(list(range(50)), list(range(50)), n_bins=5)) < 1e-12
    for _ in range(5):
        v = psi(rng.normal(size=300), rng.normal(0.2, 1.3, size=200), n_bins=10)
        assert v >= 0, f"PSI must be >= 0, got {v}"


def test_psi_hand():
    "psi: by hand, 2 bins: psi(1..10, 1..20) = 0.25 ln 2 + 0.25 ln 1.5 ≈ 0.274653; swapped ≈ 4.6043 (not symmetric)"
    v = psi(_np.arange(1, 11), _np.arange(1, 21), n_bins=2)
    assert _close(v, 0.25 * _math.log(2) + 0.25 * _math.log(1.5), 1e-9), f"got {v}, expected 0.274653"
    w = psi(_np.arange(1, 21), _np.arange(1, 11), n_bins=2)
    assert _close(w, 0.5 * _math.log(2) + (1e-4 - 0.5) * _math.log(1e-4 / 0.5), 1e-9), \
        f"swapped: got {w}, expected 4.6043 (an empty bin floored at eps = 1e-4)"


def test_psi_four_bins():
    "psi: reference 0..99 in 4 quantile bins (25% each), current shares 10/20/30/40% → 0.228217"
    cur = [0] * 10 + [30] * 20 + [60] * 30 + [90] * 40
    v = psi(_np.arange(100), cur, n_bins=4)
    want = sum((c - 0.25) * _math.log(c / 0.25) for c in (0.1, 0.2, 0.3, 0.4))
    assert _close(v, want, 1e-9), f"got {v}, expected {want:.6f}"


def test_psi_open_outer_bins():
    "psi: the outer bins are open-ended, so values far outside the reference range still count"
    want = (1 - 0.25) * _math.log(1 / 0.25) + 3 * (1e-4 - 0.25) * _math.log(1e-4 / 0.25)
    hi = psi(_np.arange(100), [1000.0] * 5, n_bins=4)
    lo = psi(_np.arange(100), [-1000.0] * 5, n_bins=4)
    assert _close(hi, want, 1e-9), f"all current values above the max: got {hi}, expected {want:.4f}"
    assert _close(lo, want, 1e-9), f"all current values below the min: got {lo}, expected {want:.4f}"


def test_psi_ties_and_conventions():
    "psi: many ties merge duplicate quantile edges (np.unique); value on an edge goes to the right bin; matches a reference"
    t = [0, 0, 0, 0, 0, 0, 1, 2, 3, 4]
    c = [0, 1, 1, 2, 3, 4, 4, 4]
    v = psi(t, c, n_bins=5)
    assert _math.isfinite(v), "PSI must stay finite when quantile edges repeat"
    assert _close(v, _ref_psi(t, c, 5), 1e-9), f"got {v}, expected {_ref_psi(t, c, 5):.6f}"
    # a value equal to an edge belongs to the bin on its right: 1..10 with 2 bins has the edge 5.5
    assert _close(psi(_np.arange(1, 11), [5.5] * 4, n_bins=2), _ref_psi(list(range(1, 11)), [5.5] * 4, 2), 1e-9)
    assert _close(psi([1, 2, 3, 4], [2, 2, 2, 2], n_bins=4), _ref_psi([1, 2, 3, 4], [2, 2, 2, 2], 4), 1e-9), \
        "values equal to an edge go to the bin on the right (searchsorted side='right')"


def test_psi_eps_and_random():
    "psi: empty bins use the eps floor without renormalising; random inputs match a reference for several bin counts"
    a = psi(_np.arange(100), [1000.0] * 5, n_bins=4, eps=1e-3)
    assert _close(a, _ref_psi(list(range(100)), [1000.0] * 5, 4, 1e-3), 1e-9), f"eps = 1e-3: got {a}"
    rng = _np.random.default_rng(7)
    for bins in (2, 5, 10, 20):
        r = rng.normal(size=400)
        c = rng.normal(0.3, 1.2, size=250)
        assert _close(psi(r, c, n_bins=bins), _ref_psi(r, c, bins), 1e-9), f"n_bins = {bins}: mismatch with the reference"
    assert _raises(psi, [], [1.0]) and _raises(psi, [1.0], []), "empty input must raise ValueError"


def test_ks_hand():
    "ks_statistic: [1, 2, 3, 4] vs [3, 4, 5, 6] → 0.5; identical → 0; disjoint → 1; ties [1, 1, 2] vs [1, 2, 2] → 1/3"
    assert _close(ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]), 0.5)
    assert _close(ks_statistic([1, 2, 3], [3, 2, 1]), 0.0), "identical samples (in any order) give 0"
    assert _close(ks_statistic([1, 2], [10, 20, 30]), 1.0)
    assert _close(ks_statistic([1, 1, 2], [1, 2, 2]), 1 / 3), "with ties, compare the CDFs after all equal values"


def test_ks_random():
    "ks_statistic: matches a brute-force reference on random samples of different sizes (and scipy, if installed)"
    rng = _np.random.default_rng(3)
    for n, m in ((5, 9), (40, 17), (100, 100)):
        a = _np.round(rng.normal(size=n), 1)   # rounding creates ties
        b = _np.round(rng.normal(0.4, 1.0, size=m), 1)
        got = ks_statistic(a, b)
        assert _close(got, _ref_ks(a, b), 1e-12), f"n = {n}, m = {m}: got {got}, expected {_ref_ks(a, b)}"
        assert _close(ks_statistic(b, a), got, 1e-12), "D must be symmetric in a and b"
    try:
        from scipy import stats as _st
    except Exception:
        return
    a, b = rng.normal(size=300), rng.normal(0.2, 1.0, size=200)
    assert _close(ks_statistic(a, b), _st.ks_2samp(a, b).statistic, 1e-12)


def test_srm_hand():
    "srm_pvalue: 50,500 vs 49,500 → χ² = 10, p ≈ 0.0015654; an exact 50/50 split → 1; 9,000 vs 1,000 planned 90/10 → 1"
    assert _close(srm_pvalue(50500, 49500), 0.0015654022580025, 1e-6), f"got {srm_pvalue(50500, 49500)}"
    assert _close(srm_pvalue(50000, 50000), 1.0, 1e-12)
    assert _close(srm_pvalue(9000, 1000, 0.9), 1.0, 1e-9), "expected_ratio is the planned share of A"
    assert _close(srm_pvalue(49500, 50500), srm_pvalue(50500, 49500), 1e-12)


def test_srm_scale():
    "srm_pvalue: Fabijan et al.'s 821,588 vs 815,482 is below 1 in 500,000; the same 50.5% share matters more at larger n"
    p = srm_pvalue(821588, 815482)
    assert p < 1 / 500000, f"got {p}, expected below 2e-6"
    assert srm_pvalue(505, 495) > 0.7 and srm_pvalue(5050, 4950) > 0.3 and srm_pvalue(505000, 495000) < 1e-20
    assert _raises(srm_pvalue, 0, 0) and _raises(srm_pvalue, 10, 10, 1.0) and _raises(srm_pvalue, -1, 10), \
        "ValueError for a zero total, negative counts or expected_ratio outside (0, 1)"


def test_sample_size_hand():
    "sample_size_proportions: 10% → 12% needs 3,839 per arm; 5% → 5.25% needs 122,121 (163,485 at 90% power); an int"
    n = sample_size_proportions(0.10, 0.02)
    assert n == 3839 and isinstance(n, int), f"got {n!r}, expected the int 3839 (rounded up)"
    assert sample_size_proportions(0.05, 0.0025) == 122121, f"got {sample_size_proportions(0.05, 0.0025)}"
    assert sample_size_proportions(0.05, 0.0025, power=0.9) == 163485
    assert sample_size_proportions(0.01, 0.002) == 42691


def test_sample_size_scaling():
    "sample_size_proportions: half the MDE needs about 4× the users; stricter α and higher power need more; drops work too"
    a = sample_size_proportions(0.05, 0.0025)
    b = sample_size_proportions(0.05, 0.00125)
    assert 3.8 < b / a < 4.1, f"ratio {b / a:.2f}, expected about 4"
    assert sample_size_proportions(0.05, 0.0025, alpha=0.01) > a
    assert sample_size_proportions(0.05, -0.0025) == 116470, "a drop of 0.25 pp uses p2 = 4.75%"
    assert _raises(sample_size_proportions, 0.05, 0.0) and _raises(sample_size_proportions, 0.99, 0.02) \
        and _raises(sample_size_proportions, 0.0, 0.01), "ValueError for mde 0 or rates outside (0, 1)"


def test_cuped_variance():
    "cuped: var(y_adj) = (1 − ρ²)·var(y) exactly, the mean does not move, θ is the least-squares slope"
    rng = _np.random.default_rng(0)
    x = rng.gamma(2.0, 2.0, 20000)
    y = 0.8 * x + rng.gamma(2.0, 1.0, 20000)
    y_adj, theta = cuped(y, x)
    r = _np.corrcoef(y, x)[0, 1]
    assert _close(_np.var(y_adj, ddof=1), (1 - r * r) * _np.var(y, ddof=1), 1e-9), "variance must shrink by exactly 1 − ρ²"
    assert _close(_np.mean(y_adj), _np.mean(y), 1e-9), "the mean of y_adj must equal the mean of y"
    assert _close(theta, _np.polyfit(x, y, 1)[0], 1e-9), f"theta {theta} is not the OLS slope"


def test_cuped_edges():
    "cuped: y = 2x + 3 → θ = 2 and a constant y_adj; uncorrelated x → θ near 0; ValueError for mismatched lengths"
    x = _np.arange(10.0)
    y_adj, theta = cuped(2 * x + 3, x)
    assert _close(theta, 2.0, 1e-12) and _np.allclose(y_adj, y_adj[0]), "a perfect predictor leaves a constant"
    rng = _np.random.default_rng(5)
    _, th = cuped(rng.normal(size=5000), rng.normal(size=5000))
    assert abs(th) < 0.05, f"theta {th} should be near 0 for independent x and y"
    assert _raises(cuped, [1.0, 2.0, 3.0], [1.0, 2.0]) and _raises(cuped, [1.0, 2.0], [3.0, 3.0]), \
        "ValueError for different lengths or constant x"


def test_no_mutation():
    "no function changes its inputs; lists and numpy arrays both work"
    r = _np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    c = _np.array([2.0, 9.0, 1.0])
    kr, kc = r.copy(), c.copy()
    lst = [3.0, 1.0, 2.0, 5.0, 4.0]
    psi(r, c, n_bins=2); psi(lst, [2.0, 9.0, 1.0], n_bins=2)
    ks_statistic(r, c); ks_statistic(lst, [2.0, 9.0, 1.0])
    cuped(r, _np.array([1.0, 0.0, 2.0, 4.0, 3.0])); cuped(lst, [1.0, 0.0, 2.0, 4.0, 3.0])
    assert (r == kr).all() and (c == kc).all(), "an input array was modified (sort a copy, not in place)"
    assert lst == [3.0, 1.0, 2.0, 5.0, 4.0], "an input list was modified"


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
