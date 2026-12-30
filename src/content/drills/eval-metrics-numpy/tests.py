# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def _paired_pair():
    # two models on the same 400 questions; they disagree on only 30 of them
    rng = _np.random.default_rng(1)
    a = (rng.random(400) < 0.7).astype(int)
    b = a.copy()
    flip = rng.choice(400, 30, replace=False)
    b[flip] = 1 - b[flip]
    return a, b


def _bt_synthetic():
    # true strengths 1/4 ... 8, 3000 games per pair, outcomes drawn from the Bradley–Terry model
    true = _np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    k = len(true)
    wins = _np.zeros((k, k), dtype=int)
    rng = _np.random.default_rng(7)
    for i in range(k):
        for j in range(i + 1, k):
            w = rng.binomial(3000, true[i] / (true[i] + true[j]))
            wins[i, j], wins[j, i] = w, 3000 - w
    return true, wins


def test_accuracy_ci_example():
    "accuracy_ci: 80 of 100 correct gives 0.8 ± 1.96·0.04 = (0.7216, 0.8784); z is used"
    correct = [1] * 80 + [0] * 20
    got = accuracy_ci(correct)
    assert all(_close(g, w) for g, w in zip(got, (0.8, 0.7216, 0.8784))), f"got {got}, expected (0.8, 0.7216, 0.8784)"
    got = accuracy_ci(_np.array(correct), z=2.576)
    want = (0.8, 0.8 - 2.576 * 0.04, 0.8 + 2.576 * 0.04)
    assert all(_close(g, w) for g, w in zip(got, want)), f"z=2.576: got {got}, expected {want}"
    got = accuracy_ci([True, False, True, True])
    se = _math.sqrt(0.75 * 0.25 / 4)
    assert all(_close(g, w) for g, w in zip(got, (0.75, 0.75 - 1.96 * se, 0.75 + 1.96 * se))), f"booleans: got {got}"


def test_accuracy_ci_formula():
    "accuracy_ci matches acc ± z·√(acc(1−acc)/N) for several N; half-width shrinks as 1/√N; all correct gives zero width"
    rng = _np.random.default_rng(2)
    for n in (10, 57, 1000):
        c = (rng.random(n) < 0.6).astype(int)
        acc = c.mean()
        half = 1.96 * _math.sqrt(acc * (1 - acc) / n)
        got = accuracy_ci(c)
        assert all(_close(g, w) for g, w in zip(got, (acc, acc - half, acc + half))), f"N={n}: got {got}, expected {(acc, acc - half, acc + half)}"
    w100 = accuracy_ci([1, 0] * 50)
    w400 = accuracy_ci([1, 0] * 200)
    ratio = (w100[2] - w100[1]) / (w400[2] - w400[1])
    assert _close(ratio, 2.0, 1e-9), f"4× more questions should halve the interval, width ratio was {ratio:.4f} (use the square root)"
    got = accuracy_ci([1] * 30)
    assert all(_close(g, 1.0) for g in got), f"all correct: got {got}, expected (1.0, 1.0, 1.0)"


def test_bootstrap_identical():
    "paired_bootstrap: identical arrays give exactly (0, 0, 0); the point estimate is mean(a) − mean(b)"
    a = (_np.random.default_rng(3).random(200) < 0.5).astype(int)
    got = paired_bootstrap(a, a.copy(), n_boot=500, seed=1)
    assert tuple(float(v) for v in got) == (0.0, 0.0, 0.0), f"got {got}, expected (0.0, 0.0, 0.0)"
    got = paired_bootstrap([1, 1, 0, 1], [0, 1, 0, 0], n_boot=500, seed=1)
    assert _close(got[0], 0.5), f"mean diff: got {got[0]}, expected 0.75 − 0.25 = 0.5"
    assert got[1] <= got[0] <= got[2], f"interval {got[1:]} does not contain the mean difference {got[0]}"


def test_bootstrap_seed():
    "paired_bootstrap is reproducible: same seed gives the same result (whatever the global RNG state), another seed changes it"
    rng = _np.random.default_rng(8)
    a = (rng.random(1000) < 0.6).astype(int)        # 1000 questions, many differences: percentiles rarely repeat by luck
    b = (rng.random(1000) < 0.5).astype(int)
    for seed in (5, 11):
        r1 = paired_bootstrap(a, b, n_boot=1000, seed=seed)
        _np.random.seed(123 + seed)
        _np.random.random(10)
        r2 = paired_bootstrap(a, b, n_boot=1000, seed=seed)
        assert tuple(r1) == tuple(r2), f"seed={seed} twice gave {r1} and {r2}; create the generator with np.random.default_rng(seed) inside the function"
    r3 = paired_bootstrap(a, b, n_boot=1000, seed=6)
    r4 = paired_bootstrap(a, b, n_boot=1000, seed=7)
    assert len({tuple(r1), tuple(r3), tuple(r4)}) > 1, "seeds 5, 6 and 7 gave identical intervals; is the seed argument used?"


def test_bootstrap_paired_width():
    "paired_bootstrap resamples questions, not models: on highly correlated models the interval is ≈ ±1.96·sd(a−b)/√N, far narrower than an unpaired one"
    a, b = _paired_pair()
    d = (a - b).astype(float)
    se = d.std() / _math.sqrt(len(d))
    m, lo, hi = paired_bootstrap(a, b, n_boot=2000, seed=0)
    assert _close(m, d.mean()), f"mean diff: got {m}, expected {d.mean()}"
    ratio = (hi - lo) / (2 * 1.96 * se)
    assert ratio < 1.6, (
        f"interval ({lo:.4f}, {hi:.4f}) is {ratio:.2f}× the paired width; an unpaired bootstrap gives ≈ 2.4×. "
        "Use the same resampled question indices for a and b"
    )
    assert 0.85 < ratio < 1.15, f"interval ({lo:.4f}, {hi:.4f}) is {ratio:.2f}× the expected ±1.96·SE width; use the 2.5 and 97.5 percentiles"
    assert abs((lo + hi) / 2 - m) < 0.5 * se, f"interval ({lo:.4f}, {hi:.4f}) is not centred near the mean difference {m:.4f}"


def test_kappa_hand():
    "cohen_kappa: 2×2 example (20, 5, 10, 15) gives 0.4; perfect agreement 1; always disagreeing −1; one shared constant label 1"
    # rater x: yes on items 0–24; rater y: yes on items 0–19 and 25–34
    x = [1] * 25 + [0] * 25
    y = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    got = cohen_kappa(x, y)
    assert _close(got, 0.4), f"got {got}, expected (0.7 − 0.5) / (1 − 0.5) = 0.4"
    assert _close(cohen_kappa([0, 1, 2, 1, 0], [0, 1, 2, 1, 0]), 1.0), "perfect agreement should give 1"
    assert _close(cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]), -1.0), "always disagreeing with 50/50 marginals should give −1"
    got = cohen_kappa([3, 3, 3], [3, 3, 3])
    assert _close(got, 1.0) and got == got, f"both raters give one label to everything: p_e = 1, expected 1.0, got {got}"


def test_kappa_labels_and_chance():
    "cohen_kappa: uses the raters' own label frequencies (not 1/K), any integer labels, a label only one rater uses; independent raters ≈ 0"
    # skewed 3-class example: p_o = 0.7, p_e = 0.7·0.6 + 0.2·0.3 + 0.1·0.1 = 0.49
    x = [0] * 7 + [1] * 2 + [2]
    y = [0] * 6 + [1] + [1, 2, 1]
    got = cohen_kappa(x, y)
    want = (0.7 - 0.49) / (1 - 0.49)
    assert _close(got, want), f"got {got}, expected (0.7 − 0.49) / 0.51 = {want:.4f} (chance agreement uses each rater's own label frequencies)"
    relabel = {0: 9, 1: 2, 2: 5}
    got = cohen_kappa([relabel[v] for v in x], [relabel[v] for v in y])
    assert _close(got, want), f"labels 9, 2, 5 instead of 0, 1, 2: got {got}, expected {want:.4f}"
    # y uses label 4 that x never uses: p_o = 0.5, p_e = 0.5·0.25 + 0.5·0.25 = 0.25
    got = cohen_kappa([1, 1, 7, 7], [1, 4, 7, 4])
    assert _close(got, (0.5 - 0.25) / 0.75), f"label used by one rater only: got {got}, expected 1/3"
    rng = _np.random.default_rng(4)
    got = cohen_kappa(rng.integers(0, 3, 20000), rng.choice(3, 20000, p=[0.6, 0.3, 0.1]))
    assert abs(got) < 0.03, f"independent random raters: got {got}, expected ≈ 0"


def test_debias_cases():
    "debias_pairwise: hand example gives scores [1, 0, 0.5, 0.5] and bias rate 0.25; v_ba = 0 means A won"
    scores, rate = debias_pairwise([1, 0, 1, 0], [0, 1, 1, 0])
    scores = _np.asarray(scores, dtype=float)
    assert scores.shape == (4,), f"expected one score per pair, shape (4,), got {scores.shape}"
    assert _np.allclose(scores, [1, 0, 0.5, 0.5]), (
        f"got {scores.tolist()}, expected [1, 0, 0.5, 0.5]. In the second order B is shown first, "
        "so v_ba = 0 (judge picked the second answer) is a win for A"
    )
    assert _close(rate, 0.25), f"bias rate: got {rate}, expected 0.25 (only pair 3 picked the first answer both times)"
    scores, rate = debias_pairwise(_np.ones(5), _np.zeros(5))
    assert _np.allclose(scores, 1.0) and _close(rate, 0.0), f"judge always prefers A: got {list(scores)}, {rate}"
    scores, rate = debias_pairwise([0, 0, 0], [1, 1, 1])
    assert _np.allclose(scores, 0.0) and _close(rate, 0.0), f"judge always prefers B: got {list(scores)}, {rate}"


def test_debias_position_bias():
    "debias_pairwise: a judge that always picks the first answer gives all ties (0.5) and bias rate 1; always-second gives ties and rate 0"
    scores, rate = debias_pairwise([1] * 6, [1] * 6)
    assert _np.allclose(scores, 0.5), f"always-first judge: got {list(scores)}, expected all 0.5"
    assert _close(rate, 1.0), f"always-first judge: bias rate {rate}, expected 1.0"
    scores, rate = debias_pairwise([0] * 6, [0] * 6)
    assert _np.allclose(scores, 0.5), f"always-second judge: got {list(scores)}, expected all 0.5"
    assert _close(rate, 0.0), f"always-second judge: rate {rate}, expected 0.0 (it counts first-position picks only)"
    rng = _np.random.default_rng(5)
    v_ab, v_ba = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000)
    scores, rate = debias_pairwise(v_ab, v_ba)
    assert _close(rate, _np.mean((v_ab == 1) & (v_ba == 1))), f"random verdicts: rate {rate} is not the fraction with v_ab = v_ba = 1"
    assert _close(_np.mean(scores), (_np.mean(v_ab) + 1 - _np.mean(v_ba)) / 2), "random verdicts: mean score is wrong"


def test_bt_small():
    "bradley_terry: a 3–1 record gives p = (√3, 1/√3); a symmetric matrix gives all ones; a non-zero diagonal changes nothing"
    p = _np.asarray(bradley_terry(_np.array([[0, 3], [1, 0]])), dtype=float)
    assert _np.allclose(p, [_math.sqrt(3), 1 / _math.sqrt(3)]), f"got {p.tolist()}, expected [1.732, 0.577] (ratio 3, geometric mean 1)"
    sym = _np.array([[0, 4, 7, 1], [4, 0, 2, 5], [7, 2, 0, 3], [1, 5, 3, 0]])
    p = _np.asarray(bradley_terry(sym), dtype=float)
    assert _np.allclose(p, 1.0), f"every model has the same record against every other: got {p.tolist()}, expected all 1"
    _, wins = _bt_synthetic()
    base = _np.asarray(bradley_terry(wins), dtype=float)
    noisy = wins.copy()
    _np.fill_diagonal(noisy, 50)
    p = _np.asarray(bradley_terry(noisy), dtype=float)
    assert _np.allclose(p, base, rtol=1e-6), "a non-zero diagonal (self-play counts) changed the result; zero the diagonal in a copy of wins"


def test_bt_recovers():
    "bradley_terry: recovers the order and the strength ratios of a synthetic 6-model arena; expected wins = observed wins; geometric mean 1"
    true, wins = _bt_synthetic()
    p = _np.asarray(bradley_terry(wins), dtype=float)
    assert p.shape == (6,), f"expected shape (6,), got {p.shape}"
    assert _close(_np.exp(_np.mean(_np.log(p))), 1.0, 1e-6), f"geometric mean of p is {_np.exp(_np.mean(_np.log(p))):.4f}, expected 1 (normalise every iteration)"
    assert (_np.argsort(p) == _np.arange(6)).all(), f"wrong order: {p.round(3).tolist()}"
    rel = (p / p[2]) / true
    assert _np.allclose(rel, 1.0, rtol=0.1), f"p / p[2] = {(p / p[2]).round(3).tolist()}, expected ≈ {true.tolist()}"
    n = wins + wins.T
    expected = (n * p[:, None] / (p[:, None] + p[None, :])).sum(axis=1)
    observed = wins.sum(axis=1)
    assert _np.allclose(expected, observed, rtol=1e-6), (
        f"at the maximum-likelihood p, each model's expected wins equal its real wins: expected {expected.round(2).tolist()}, "
        f"observed {observed.tolist()}"
    )


def test_elo_scale():
    "elo_scale: p = 1 is 1000, 10× strength is +400, and the Elo win probability matches p_i / (p_i + p_j)"
    assert _close(elo_scale(10 ** (400 / 400)) - elo_scale(1), 400), "10× the strength should be exactly 400 points"
    assert _close(elo_scale(1.0), 1000), f"elo_scale(1) = {elo_scale(1.0)}, expected 1000"
    p = _np.array([0.5, 1.0, 3.0])
    r = _np.asarray(elo_scale(p), dtype=float)
    assert r.shape == (3,), "elo_scale should work on an array"
    for i in range(3):
        for j in range(3):
            want = p[i] / (p[i] + p[j])
            got = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
            assert _close(got, want, 1e-9), f"Elo win probability {got:.4f} ≠ Bradley–Terry {want:.4f} for models {i}, {j}"


def test_faithfulness():
    "faithfulness: mean over answers of the supported-claim fraction (not pooled over claims); answers with no claims are skipped; none left gives nan"
    got = faithfulness([[1, 1, 1, 1], [0]])
    assert _close(got, 0.5), f"got {got}, expected (1 + 0) / 2 = 0.5; pooling all claims would give 4/5 = 0.8"
    got = faithfulness([[1, 0], [], _np.array([1, 1, 0, 1]), [1]])
    want = (0.5 + 0.75 + 1.0) / 3
    assert _close(got, want), f"got {got}, expected {want:.4f} (the empty answer is excluded, not counted as 0 or 1)"
    got = faithfulness([[], []])
    assert got != got, f"no answer has a claim: expected nan, got {got}"


def test_no_mutation():
    "no function changes its inputs"
    a, b = _paired_pair()
    a0, b0 = a.copy(), b.copy()
    _, wins = _bt_synthetic()
    _np.fill_diagonal(wins, 3)
    w0 = wins.copy()
    accuracy_ci(a); paired_bootstrap(a, b, n_boot=200); cohen_kappa(a, b); debias_pairwise(a, b); bradley_terry(wins, n_iter=20)
    assert (a == a0).all() and (b == b0).all(), "a 0/1 input array was modified"
    assert (wins == w0).all(), "bradley_terry modified the wins matrix (copy it before zeroing the diagonal)"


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
