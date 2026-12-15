# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_logprobs(logits, labels):
    out = _np.zeros(labels.shape)
    for b in range(labels.shape[0]):
        for t in range(labels.shape[1]):
            row = logits[b, t].astype(float)
            m = row.max()
            out[b, t] = row[labels[b, t]] - m - _np.log(_np.exp(row - m).sum())
    return out


def test_token_logprobs():
    "token_logprobs: shape (B, T) and equal to log softmax(logits)[label]"
    logits = _rng.normal(size=(2, 3, 5))
    labels = _rng.integers(0, 5, size=(2, 3))
    lp = _np.asarray(token_logprobs(logits, labels))
    assert lp.shape == (2, 3), f"shape {lp.shape}, expected (2, 3)"
    _np.testing.assert_allclose(lp, _ref_logprobs(logits, labels), atol=1e-10)
    assert _np.all(lp <= 0), "log-probabilities must be ≤ 0"


def test_logprobs_stable():
    "stable with huge logits (1e4) and unchanged when a constant is added to every logit"
    logits = _rng.normal(size=(2, 4, 6)) * 1e4
    labels = _rng.integers(0, 6, size=(2, 4))
    lp = _np.asarray(token_logprobs(logits, labels))
    assert _np.all(_np.isfinite(lp)), "got inf or nan: subtract the max over the vocabulary before exp"
    _np.testing.assert_allclose(lp, _ref_logprobs(logits, labels), atol=1e-6)
    small = _rng.normal(size=(1, 3, 4))
    lab = _rng.integers(0, 4, size=(1, 3))
    _np.testing.assert_allclose(token_logprobs(small + 1000.0, lab), token_logprobs(small, lab), atol=1e-9,
                                err_msg="adding 1000 to all logits must not change log-probs")


def test_sequence_logprob_mask():
    "sequence_logprob sums only response tokens; prompt and padding positions are ignored"
    logits = _rng.normal(size=(2, 5, 7))
    labels = _rng.integers(0, 7, size=(2, 5))
    mask = _np.array([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=float)
    s = _np.asarray(sequence_logprob(logits, labels, mask))
    assert s.shape == (2,), f"shape {s.shape}, expected (2,)"
    _np.testing.assert_allclose(s, (_ref_logprobs(logits, labels) * mask).sum(-1), atol=1e-10)
    changed = logits.copy()
    changed[mask == 0] = _rng.normal(size=changed[mask == 0].shape) * 50
    _np.testing.assert_allclose(sequence_logprob(changed, labels, mask), s, atol=1e-10,
                                err_msg="changing logits at masked positions changed the result")


def test_sft_loss_uniform():
    "sft_loss: uniform logits over V tokens give exactly log V"
    V = 11
    logits = _np.zeros((3, 4, V))
    labels = _rng.integers(0, V, size=(3, 4))
    mask = _np.ones((3, 4))
    loss = sft_loss(logits, labels, mask)
    assert _np.ndim(loss) == 0, "sft_loss must return a scalar"
    assert abs(float(loss) - _np.log(V)) < 1e-10, f"got {float(loss)}, expected log {V} = {_np.log(V):.6f}"


def test_sft_loss_token_mean():
    "sft_loss is the mean over unmasked tokens of the whole batch, not the mean of per-sequence means"
    logits = _rng.normal(size=(2, 4, 5))
    labels = _rng.integers(0, 5, size=(2, 4))
    mask = _np.array([[1, 1, 1, 1], [0, 0, 0, 1]], dtype=float)
    nll = -_ref_logprobs(logits, labels)
    want = (nll * mask).sum() / mask.sum()
    got = float(sft_loss(logits, labels, mask))
    assert abs(got - want) < 1e-10, f"got {got:.6f}, expected {want:.6f} = sum of NLL over the 5 unmasked tokens / 5"


def test_dpo_equal_policy_and_reference():
    "dpo_loss: when the policy equals the reference, loss = log 2 and both rewards are 0"
    lp_c, lp_r = _np.array([-12.0, -40.0, -7.5]), _np.array([-15.0, -33.0, -9.0])
    loss, rc, rr = dpo_loss(lp_c, lp_r, lp_c.copy(), lp_r.copy(), 0.1)
    assert abs(float(loss) - _np.log(2)) < 1e-12, f"loss {float(loss)}, expected log 2 = 0.693147"
    _np.testing.assert_allclose(rc, 0, atol=1e-12)
    _np.testing.assert_allclose(rr, 0, atol=1e-12)


def test_dpo_values():
    "dpo_loss: rewards = beta × (policy − reference); hand-computed loss 0.474077 for margin 0.5"
    loss, rc, rr = dpo_loss(_np.array([-25.0]), _np.array([-28.0]), _np.array([-30.0]), _np.array([-28.0]), 0.1)
    _np.testing.assert_allclose(rc, [0.5], atol=1e-12, err_msg="chosen reward")
    _np.testing.assert_allclose(rr, [0.0], atol=1e-12, err_msg="rejected reward")
    assert abs(float(loss) - 0.4740769841801067) < 1e-9, f"loss {float(loss)}, expected log(1 + e^-0.5) = 0.474077"
    loss2, _, _ = dpo_loss(_np.array([-35.0]), _np.array([-25.0]), _np.array([-30.0]), _np.array([-30.0]), 0.1)
    assert abs(float(loss2) - 1.3132616875182228) < 1e-9, f"wrong-order pair: loss {float(loss2)}, expected 1.313262"


def test_dpo_gradient_direction():
    "raising log π(chosen) lowers the loss, raising log π(rejected) raises it; slope = β·σ(−margin)/B"
    pc, pr = _np.array([-20.0, -31.0]), _np.array([-22.0, -30.0])
    rc, rr = _np.array([-21.0, -30.0]), _np.array([-21.0, -29.0])
    beta, eps = 0.5, 1e-6

    def L(pc_, pr_):
        return float(dpo_loss(pc_, pr_, rc, rr, beta)[0])

    e0 = _np.array([eps, 0.0])
    g_c = (L(pc + e0, pr) - L(pc - e0, pr)) / (2 * eps)
    g_r = (L(pc, pr + e0) - L(pc, pr - e0)) / (2 * eps)
    assert g_c < 0, "increasing the chosen log-prob should lower the loss"
    assert g_r > 0, "increasing the rejected log-prob should raise the loss"
    margin = beta * ((pc[0] - rc[0]) - (pr[0] - rr[0]))
    want = beta / (1 + _np.exp(margin)) / 2
    assert abs(-g_c - want) < 1e-6, f"slope {-g_c:.6f}, expected β·σ(−margin)/B = {want:.6f}"


def test_dpo_stable():
    "dpo_loss is finite for margins of ±1000: ≈ 0 when far right, ≈ |margin| when far wrong"
    loss, _, _ = dpo_loss(_np.array([0.0]), _np.array([-10000.0]), _np.array([0.0]), _np.array([0.0]), 0.1)
    assert _np.isfinite(loss) and abs(float(loss)) < 1e-12, f"margin +1000: loss {loss}, expected ≈ 0"
    loss, _, _ = dpo_loss(_np.array([-10000.0]), _np.array([0.0]), _np.array([0.0]), _np.array([0.0]), 0.1)
    assert _np.isfinite(loss), "margin −1000 gave inf or nan: use np.logaddexp(0, -margin)"
    assert abs(float(loss) - 1000.0) < 1e-6, f"margin −1000: loss {float(loss)}, expected 1000"


def test_dpo_batch():
    "dpo_loss returns a scalar loss (mean over the batch) and rewards of shape (B,)"
    B = 6
    pc, pr, rc, rr = (_rng.normal(size=B) * 5 - 30 for _ in range(4))
    loss, c, r = dpo_loss(pc, pr, rc, rr, 0.2)
    assert _np.ndim(loss) == 0, "loss must be a scalar"
    assert _np.shape(c) == (B,) and _np.shape(r) == (B,), f"reward shapes {_np.shape(c)}, {_np.shape(r)}; expected ({B},)"
    m = 0.2 * ((pc - rc) - (pr - rr))
    assert abs(float(loss) - _np.mean(_np.log1p(_np.exp(-m)))) < 1e-10, "loss should be the mean of per-pair losses"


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
