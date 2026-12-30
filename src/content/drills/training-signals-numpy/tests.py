# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def _categorical_pair():
    # a policy q and a reference p over 8 tokens, 200 000 tokens sampled from the POLICY
    rng = _np.random.default_rng(3)
    q = _np.array([0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02])
    p = _np.array([0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.05])
    x = rng.choice(8, size=200_000, p=q)
    return q, p, _np.log(q[x]), _np.log(p[x])


def test_kl_identical():
    "kl_estimates: identical log-probs give exactly (0, 0); returns two floats"
    lp = _np.array([[-0.2, -1.5, -3.0], [-0.7, -0.1, -2.2]])
    k1, k3 = kl_estimates(lp, lp.copy())
    assert _np.ndim(k1) == 0 and _np.ndim(k3) == 0, "return two scalars (means over all tokens)"
    assert _close(k1, 0.0, 1e-12) and _close(k3, 0.0, 1e-12), f"got ({k1}, {k3}), expected (0, 0)"


def test_kl_hand():
    "kl_estimates: 2 tokens with r = p_ref/p_policy = (0.5, 4) give k1 = −ln2/2 = −0.346574, k3 = (2.5 − ln2)/2 = 0.903426"
    k1, k3 = kl_estimates([_math.log(0.4), _math.log(0.1)], [_math.log(0.2), _math.log(0.4)])
    want1, want3 = -_math.log(2) / 2, (2.5 - _math.log(2)) / 2
    assert _close(k1, want1), f"k1 = {k1:.6f}, expected −ln2/2 = {want1:.6f} (log r = logp_ref − logp_policy, k1 = −log r)"
    assert _close(k3, want3), f"k3 = {k3:.6f}, expected {want3:.6f}; got 0.471573? then log r has the wrong sign; " \
                              f"1.349302? then you estimated KL(ref ‖ policy) with r·log r − (r − 1)"


def test_kl_per_token_signs():
    "per token: k3 ≥ 0 always, k1 < 0 exactly when the reference gives the token a higher log-prob; works on (B, T) arrays"
    rng = _np.random.default_rng(1)
    lp_pol = _np.log(rng.uniform(1e-4, 1.0, size=300))
    lp_ref = _np.log(rng.uniform(1e-4, 1.0, size=300))
    lp_ref[:5] = lp_pol[:5] + _np.array([1e-9, -1e-9, 1e-6, -1e-6, 0.0])   # nearly equal tokens
    for a, b in zip(lp_pol, lp_ref):
        k1, k3 = kl_estimates(_np.array([a]), _np.array([b]))
        assert k3 >= -1e-15, f"k3 = {k3} < 0 for one token: k3 = (r − 1) − log r can never be negative"
        if b - a > 1e-12:
            assert k1 < 0, "k1 should be negative when logp_ref > logp_policy (k1 = logp_policy − logp_ref)"
    k1, k3 = kl_estimates(lp_pol.reshape(10, 30), lp_ref.reshape(10, 30))
    d = lp_pol - lp_ref
    assert _close(k1, d.mean(), 1e-9), "k1 on a (B, T) array should be the mean over all tokens"
    assert _close(k3, (_np.exp(-d) - 1 + d).mean(), 1e-6), "k3 on a (B, T) array should be the mean over all tokens"


def test_kl_unbiased():
    "on 200 000 tokens sampled from the policy, k1 and k3 are both close to the exact KL(policy ‖ ref), not KL(ref ‖ policy)"
    q, p, lp_pol, lp_ref = _categorical_pair()
    kl_qp = float((q * _np.log(q / p)).sum())                    # exact KL(policy ‖ ref) ≈ 0.514
    kl_pq = float((p * _np.log(p / q)).sum())                    # the other direction ≈ 0.416
    log_r = lp_ref - lp_pol
    se1 = log_r.std() / _math.sqrt(len(log_r))
    se3 = (_np.exp(log_r) - 1 - log_r).std() / _math.sqrt(len(log_r))
    k1, k3 = kl_estimates(lp_pol, lp_ref)
    assert abs(k3 - kl_qp) < 4 * se3, f"k3 mean {k3:.4f}, exact KL(policy ‖ ref) = {kl_qp:.4f} (KL(ref ‖ policy) = {kl_pq:.4f})"
    assert abs(k1 - kl_qp) < 4 * se1, f"k1 mean {k1:.4f}, exact KL(policy ‖ ref) = {kl_qp:.4f}"


def test_dpo_both_falling():
    "dpo_monitor: hand example, β = 0.1; both log-probs fall while accuracy is 1 and the margin grows → both_falling = True"
    m = dpo_monitor(_np.array([-32.0, -40.0]), _np.array([-38.0, -50.0]),
                    _np.array([-30.0, -41.0]), _np.array([-33.0, -45.0]), 0.1)
    want = {"reward_chosen": -0.05, "reward_rejected": -0.5, "margin": 0.45, "accuracy": 1.0,
            "logp_change_chosen": -0.5, "logp_change_rejected": -5.0}
    for k, v in want.items():
        assert k in m, f"missing key {k!r}"
        assert _close(m[k], v, 1e-9), f"{k} = {m[k]}, expected {v}" + (
            " (rewards are multiplied by β; log-prob changes are not)" if "reward" in k or "change" in k or k == "margin" else "")
    assert m["both_falling"] is True or (isinstance(m["both_falling"], _np.bool_) and bool(m["both_falling"])), \
        f"both_falling = {m['both_falling']!r}, expected True: chosen changes by −0.5 and rejected by −5 on average"


def test_dpo_accuracy_ties():
    "dpo_monitor: policy = reference gives accuracy 0 (a tie is not a win), margin 0, both_falling False; mixed batch gives 0.5"
    c, r = _np.array([-20.0, -35.0, -12.0]), _np.array([-22.0, -30.0, -15.0])
    m = dpo_monitor(c, r, c.copy(), r.copy(), 0.5)
    assert _close(m["accuracy"], 0.0), f"accuracy {m['accuracy']} at step 0, expected 0: count only r_c > r_r, ties are not wins"
    assert _close(m["margin"], 0.0) and _close(m["reward_chosen"], 0.0), "margin and rewards must be 0 when policy = reference"
    assert not m["both_falling"], "both_falling must be False when nothing changed (0 is not < 0)"
    m = dpo_monitor(_np.array([-10.0, -20.0, -30.0, -40.0]), _np.array([-15.0, -18.0, -35.0, -38.0]),
                    _np.array([-12.0, -19.0, -31.0, -41.0]), _np.array([-14.0, -19.0, -33.0, -39.0]), 0.2)
    assert _close(m["accuracy"], 0.5), f"accuracy {m['accuracy']}, expected 0.5: pairs 1 and 3 win, pair 4 is a tie"
    assert _close(m["logp_change_chosen"], 0.75) and _close(m["logp_change_rejected"], -0.25), \
        "mean log-prob changes should be +0.75 (chosen) and −0.25 (rejected)"
    assert _close(m["margin"], 0.2), f"margin {m['margin']}, expected β · mean(Δchosen − Δrejected) = 0.2 · 1 = 0.2"
    assert not m["both_falling"], "chosen log-prob went up, so both_falling must be False"


def test_ema_update():
    "ema_update: decay·ema + (1 − decay)·params; returns a new array and leaves ema unchanged; matches the closed form"
    ema = _np.array([0.0, 1.0, 2.0])
    keep = ema.copy()
    out = ema_update(ema, _np.array([1.0, 1.0, -2.0]), 0.9)
    _np.testing.assert_allclose(out, [0.1, 1.0, 1.6], atol=1e-12,
                                err_msg="expected 0.9·ema + 0.1·params (decay goes on the OLD value)")
    assert _np.array_equal(ema, keep), "ema was changed in place: return a new array instead"
    assert out is not ema, "return a new array, not the same object"
    rng = _np.random.default_rng(5)
    xs = rng.normal(size=(50, 4))
    e = _np.zeros(4)
    for x in xs:
        e = ema_update(e, x, 0.95)
    w = 0.05 * 0.95 ** _np.arange(49, -1, -1)                     # weight of x_k after 50 updates
    _np.testing.assert_allclose(e, (w[:, None] * xs).sum(0), atol=1e-10, err_msg="50 updates do not match the closed form")


def test_ema_bias_correction():
    "ema_bias_corrected: a constant signal started from 0 is recovered exactly at every step (step = number of updates)"
    for decay in (0.9, 0.999):
        e = _np.zeros(2)
        for t in range(1, 21):
            e = ema_update(e, _np.array([3.0, -1.5]), decay)
            got = ema_bias_corrected(e, decay, t)
            _np.testing.assert_allclose(got, [3.0, -1.5], rtol=1e-9,
                                        err_msg=f"decay {decay}, step {t}: expected the constant back; divide by 1 − decay**step")
    rng = _np.random.default_rng(2)
    xs = rng.normal(size=30)
    e = 0.0
    for x in xs:
        e = float(ema_update(e, x, 0.8))
    w = 0.8 ** _np.arange(29, -1, -1)
    assert _close(ema_bias_corrected(e, 0.8, 30), (w * xs).sum() / w.sum(), 1e-10), \
        "the corrected EMA should be a weighted average whose weights sum to 1"


def test_mc_choice():
    "mc_loglik_choice: raw sum picks the short option, length normalisation picks the long one; ties pick the first"
    lp, n = [-6.0, -9.0], [2, 6]
    assert mc_loglik_choice(lp, n, False) == 0, "raw: −6 > −9, so option 0"
    assert mc_loglik_choice(lp, n, True) == 1, "normalised: −6/2 = −3 < −9/6 = −1.5, so option 1"
    assert isinstance(mc_loglik_choice(lp, n, True), (int, _np.integer)), "return an integer index"
    assert mc_loglik_choice(_np.array([-4.0, -2.0, -2.0, -5.0]), _np.array([1, 1, 1, 1]), False) == 1, "tie: pick the first best"
    assert mc_loglik_choice([-12.0, -10.0, -14.0], [4, 2, 7], True) == 2, "per-token scores −3, −5, −2: option 2"


def test_mc_accuracy():
    "mc_accuracy: questions with different numbers of options; normalised and raw accuracy differ (3/4 vs 2/4)"
    lps = [[-6.0, -9.0], [-3.0, -8.0, -10.0], [-5.0, -4.0, -30.0, -9.0], [-2.0, -10.0]]
    lens = [[2, 6], [1, 4, 10], [1, 2, 10, 3], [1, 8]]
    ans = [1, 2, 1, 0]
    a_raw = mc_accuracy(lps, lens, ans, False)
    a_norm = mc_accuracy(lps, lens, ans, True)
    assert _np.ndim(a_raw) == 0, "return a float"
    assert _close(a_raw, 0.5), f"raw accuracy {a_raw}, expected 2/4 (picks 0, 0, 1, 0)"
    assert _close(a_norm, 0.75), f"normalised accuracy {a_norm}, expected 3/4 (picks 1, 2, 1, 1)"


def test_best_no_patience():
    "best_checkpoint without patience: best by max or by min, the first one on ties; stop_index = the last evaluation"
    assert tuple(best_checkpoint([0.50, 0.62, 0.70, 0.70, 0.68])) == (2, 4), "max mode: 0.70 first appears at index 2"
    assert tuple(best_checkpoint(_np.array([2.3, 1.9, 1.7, 1.75, 1.7, 1.8]), mode="min")) == (2, 5), \
        "min mode (a loss): 1.7 first appears at index 2"
    assert tuple(best_checkpoint([1.0, 3.0, 2.0], mode="min")) == (0, 2), "min mode picks the smallest value"


def test_best_patience():
    "patience: stop after `patience` evaluations in a row with no gain over the best so far (not over the previous one); later evaluations ignored"
    loss = [3.0, 2.5, 2.2, 2.3, 2.25, 2.4, 1.0]
    got = tuple(best_checkpoint(loss, mode="min", patience=3))
    assert got == (2, 5), f"got {got}, expected (2, 5): 2.3, 2.25, 2.4 are 3 evaluations in a row worse than 2.2. " \
                          "2.25 beats the previous value but not the best; the 1.0 at index 6 never ran"
    got = tuple(best_checkpoint(loss, mode="min", patience=4))
    assert got == (6, 6), f"got {got}, expected (6, 6): patience 4 is never used up, so all evaluations run"
    got = tuple(best_checkpoint([0.1, 0.2, 0.2, 0.2], mode="max", patience=2))
    assert got == (1, 3), f"got {got}, expected (1, 3): equal values are no improvement"


def test_best_min_delta():
    "min_delta: gains of min_delta or less do not reset patience; the reference moves only on a real gain; best_index is still the true best"
    acc = [0.600, 0.700, 0.705, 0.708, 0.709, 0.650]
    got = tuple(best_checkpoint(acc, mode="max", patience=3, min_delta=0.01))
    assert got == (4, 4), f"got {got}, expected (4, 4): +0.005, +0.008, +0.009 over 0.700 are below min_delta 0.01, " \
                          "so patience runs out at index 4; the best of 0..4 is still 0.709 at index 4"
    got = tuple(best_checkpoint([0.600, 0.606, 0.612, 0.618, 0.624], mode="max", patience=3, min_delta=0.01))
    assert got == (4, 4), f"got {got}, expected (4, 4): 0.612 beats the reference 0.600 by 0.012 > 0.01 and resets the count"
    got = tuple(best_checkpoint([2.0, 1.5, 1.0], mode="min", patience=1, min_delta=0.5))
    assert got == (1, 1), f"got {got}, expected (1, 1): a drop of exactly min_delta = 0.5 is not enough, it must be MORE"


def test_no_mutation():
    "no function changes its inputs"
    a, b = _np.array([-0.5, -1.0, -2.0]), _np.array([-0.7, -0.9, -2.5])
    args = [a.copy(), b.copy()]
    kl_estimates(*args)
    assert all(_np.array_equal(x, y) for x, y in zip(args, (a, b))), "kl_estimates changed its inputs"
    d = [_np.array([-10.0, -20.0]), _np.array([-12.0, -25.0]), _np.array([-11.0, -19.0]), _np.array([-12.5, -24.0])]
    dc = [x.copy() for x in d]
    dpo_monitor(*dc, 0.1)
    assert all(_np.array_equal(x, y) for x, y in zip(d, dc)), "dpo_monitor changed its inputs"
    e, p = _np.array([1.0, 2.0]), _np.array([3.0, 4.0])
    ema_bias_corrected(e, 0.9, 3)
    ema_update(e, p, 0.9)
    assert _np.array_equal(e, [1.0, 2.0]) and _np.array_equal(p, [3.0, 4.0]), "the EMA functions changed their inputs"
    lp, n = _np.array([-6.0, -9.0]), _np.array([2.0, 6.0])
    mc_loglik_choice(lp, n, True)
    mc_accuracy([lp], [n], [1], True)
    assert _np.array_equal(lp, [-6.0, -9.0]) and _np.array_equal(n, [2.0, 6.0]), "the multiple-choice functions changed their inputs"
    m = _np.array([0.3, 0.2, 0.25])
    best_checkpoint(m, mode="min", patience=1)
    assert _np.array_equal(m, [0.3, 0.2, 0.25]), "best_checkpoint changed its input"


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
