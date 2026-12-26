# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def _brute_auc(y, s):
    # every positive against every negative, ties count half
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _brute_ap(y, s):
    # one threshold per distinct score, from high to low; P and R recomputed from scratch each time
    n_pos = sum(y)
    ap, prev_r = 0.0, 0.0
    for t in sorted(set(s), reverse=True):
        tp = sum(1 for v, l in zip(s, y) if v >= t and l == 1)
        fp = sum(1 for v, l in zip(s, y) if v >= t and l == 0)
        r = tp / n_pos
        ap += (r - prev_r) * tp / (tp + fp)
        prev_r = r
    return ap


def _brute_ece(y, p, n_bins):
    bins = {}
    for t, v in zip(y, p):
        b = min(int(_math.floor(v * n_bins)), n_bins - 1)
        bins.setdefault(b, []).append((t, v))
    return sum(len(g) / len(p) * abs(sum(t for t, _ in g) / len(g) - sum(v for _, v in g) / len(g)) for g in bins.values())


def test_confusion():
    "confusion: counts by hand; score equal to the threshold counts as positive"
    y = [1, 0, 1, 1, 0, 0]
    s = [0.9, 0.8, 0.5, 0.3, 0.5, 0.1]
    got = confusion(y, s, 0.5)
    assert tuple(got) == (2, 2, 1, 1), f"got {got}, expected (2, 2, 1, 1)"
    assert all(isinstance(v, (int, _np.integer)) for v in got), "return integer counts"
    got = confusion(_np.array(y), _np.array(s), 0.95)
    assert tuple(got) == (0, 0, 3, 3), f"threshold above every score: got {got}, expected (0, 0, 3, 3)"


def test_prf():
    "precision_recall_f1: page example (40, 20, 10) and 0 for every 0/0"
    p, r, f = precision_recall_f1(40, 20, 10)
    assert _close(p, 40 / 60) and _close(r, 0.8) and _close(f, 80 / 110), f"got {(p, r, f)}, expected (0.667, 0.8, 0.727)"
    for args, want in [((0, 0, 0), (0, 0, 0)), ((0, 5, 3), (0, 0, 0)), ((5, 0, 0), (1, 1, 1)), ((0, 0, 4), (0, 0, 0))]:
        got = precision_recall_f1(*args)
        assert all(_close(a, b) for a, b in zip(got, want)), f"{args}: got {got}, expected {want}"
        assert not any(_math.isnan(float(v)) for v in got), f"{args}: got NaN"


def test_auc_example():
    "roc_auc: worked example 6.5 / 9 = 0.722; perfect = 1, reversed = 0, all tied = 0.5"
    y = [1, 1, 1, 0, 0, 0]
    got = roc_auc(y, [0.9, 0.7, 0.4, 0.8, 0.4, 0.2])
    assert _close(got, 6.5 / 9), f"got {got}, expected {6.5 / 9:.6f}"
    assert _close(roc_auc(y, [3, 2, 1, 0, -1, -2]), 1.0)
    assert _close(roc_auc(y, [-3, -2, -1, 0, 1, 2]), 0.0)
    assert _close(roc_auc(y, [0.5] * 6), 0.5), "all scores equal: every pair is a tie"


def test_auc_bruteforce():
    "roc_auc matches a brute-force pair count on random scores with many ties"
    for n in (7, 60, 400):
        y = _rng.integers(0, 2, n)
        y[0], y[1] = 0, 1
        s = _np.round(_rng.normal(y * 0.8, 1.0), 1)          # rounding creates ties
        got, want = roc_auc(y, s), _brute_auc(y.tolist(), s.tolist())
        assert _close(got, want), f"n={n}: got {got}, expected {want}"
    got = roc_auc([1, 1, 1], [0.2, 0.5, 0.9])
    assert got != got, f"only one class present: expected nan, got {got}"


def test_ap_example():
    "average_precision: worked example 0.756; equal scores form one threshold"
    got = average_precision([1, 1, 1, 0, 0, 0], [0.9, 0.7, 0.4, 0.8, 0.4, 0.2])
    assert _close(got, 1 / 3 + 2 / 9 + 1 / 5), f"got {got}, expected {1 / 3 + 2 / 9 + 1 / 5:.6f}"
    for y in ([1, 1, 0, 0], [1, 0, 1, 0]):
        got = average_precision(y, [0.9, 0.8, 0.8, 0.3])
        assert _close(got, 0.5 + 0.5 * 2 / 3), f"y={y}, tied 0.8s: got {got}, expected 0.8333 (group equal scores)"
    assert _close(average_precision([0, 1, 1], [0.1, 0.5, 0.9]), 1.0)
    assert _close(average_precision([0, 0, 0], [0.1, 0.5, 0.9]), 0.0), "no positives: expected 0.0"


def test_ap_reference():
    "average_precision matches a brute-force threshold sweep on random data"
    for n, p in ((50, 0.3), (300, 0.05), (200, 0.5)):
        y = (_rng.random(n) < p).astype(int)
        y[0] = 1
        s = _np.round(_rng.normal(y * 1.0, 1.0), 1)
        got, want = average_precision(y, s), _brute_ap(y.tolist(), s.tolist())
        assert _close(got, want), f"n={n}: got {got}, expected {want}"


def test_ece_example():
    "ece: hand examples 0.225 (2 bins) and 0.2075 (10 bins); p = 1 goes into the last bin"
    got = ece([1, 0, 1, 1], [0.9, 0.2, 0.6, 0.8], n_bins=2)
    assert _close(got, 0.225), f"2 bins: got {got}, expected 0.225"
    got = ece([0, 0, 1, 1], [0.1, 0.15, 0.12, 0.8], n_bins=10)
    assert _close(got, 0.75 * abs(1 / 3 - 0.37 / 3) + 0.25 * 0.2), f"10 bins: got {got}, expected 0.2075"
    assert _close(ece([0, 1], [0.0, 1.0]), 0.0), "perfect 0 and 1 predictions: expected 0 (p = 1 must not crash)"
    assert _close(ece([1, 0, 0, 0] * 5, [0.25] * 20), 0.0), "predicting the base rate gives ECE 0"


def test_ece_reference():
    "ece matches a reference on random probabilities for 5, 10 and 15 bins"
    p = _rng.random(500)
    y = (_rng.random(500) < p ** 1.5).astype(int)
    for nb in (5, 10, 15):
        got, want = ece(y, p, n_bins=nb), _brute_ece(y.tolist(), p.tolist(), nb)
        assert _close(got, want), f"{nb} bins: got {got}, expected {want}"


def test_ndcg():
    "ndcg_at_k: worked examples 0.835 and 0.630, gain 2^rel - 1, edge cases"
    want = (3 + 7 / _math.log2(3) + 1 / _math.log2(5)) / (7 + 3 / _math.log2(3) + 1 / 2)
    assert _close(ndcg_at_k([2, 3, 0, 1], 4), want), f"[2, 3, 0, 1] @4: got {ndcg_at_k([2, 3, 0, 1], 4)}, expected {want:.4f}"
    want = (7 / _math.log2(3) + 3 / 2) / (7 + 3 / _math.log2(3) + 1 / 2)
    assert _close(ndcg_at_k([0, 3, 2, 1], 3), want), f"[0, 3, 2, 1] @3: got {ndcg_at_k([0, 3, 2, 1], 3)}, expected {want:.4f}"
    want = (1 + 3 / _math.log2(3)) / (3 + 1 / _math.log2(3))
    assert _close(ndcg_at_k([1, 2], 2), want), f"[1, 2] @2: got {ndcg_at_k([1, 2], 2)}, expected {want:.4f} (gain 2^rel - 1, not rel)"
    assert _close(ndcg_at_k([3, 2, 1, 0], 4), 1.0), "ideal order gives 1"
    assert _close(ndcg_at_k([0, 0, 0], 3), 0.0), "no relevant items: expected 0.0"
    assert _close(ndcg_at_k([0, 2, 1], 10), ndcg_at_k([0, 2, 1], 3)), "k larger than the list uses the whole list"


def test_mrr():
    "mrr: mean of 1/rank of the first relevant item; 0 for queries with no hit"
    got = mrr([[0, 1, 0], [1, 0], [0, 0, 0], [0, 0, 1]])
    assert _close(got, (1 / 2 + 1 + 0 + 1 / 3) / 4), f"got {got}, expected {(1 / 2 + 1 + 0 + 1 / 3) / 4:.4f}"
    assert _close(mrr([[0, 2, 3]]), 0.5), "graded relevance: any grade > 0 counts"
    assert _close(mrr([]), 0.0), "no queries: expected 0.0"


def test_no_mutation():
    "no function changes its inputs"
    y = _np.array([1, 0, 1, 0, 1, 0, 0])
    s = _np.array([0.3, 0.9, 0.8, 0.1, 0.8, 0.5, 0.2])
    rel = _np.array([0, 3, 1, 2])
    y0, s0, rel0 = y.copy(), s.copy(), rel.copy()
    lst = [0, 3, 1, 2]
    confusion(y, s, 0.5); roc_auc(y, s); average_precision(y, s); ece(y, s, 5); ndcg_at_k(rel, 3); ndcg_at_k(lst, 3)
    assert (y == y0).all() and (s == s0).all(), "y_true or y_score was modified"
    assert (rel == rel0).all() and lst == [0, 3, 1, 2], "relevance was modified (sort a copy, not in place)"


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
