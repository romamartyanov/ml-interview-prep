# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def test_v_target_scalar_t():
    "v_target with one int t: v = √ᾱ·noise − √(1−ᾱ)·x0 (ᾱ = 0.64 → [1.8, 2.0])"
    ab = _np.array([0.64, 0.36])
    v = v_target(_np.array([[1.0, 2.0]]), _np.array([[3.0, 4.0]]), 0, ab)
    _np.testing.assert_allclose(v, [[1.8, 2.0]], atol=1e-12)  # 0.8·[3, 4] − 0.6·[1, 2]
    v = v_target(_np.array([[1.0, 2.0]]), _np.array([[3.0, 4.0]]), 1, ab)
    _np.testing.assert_allclose(v, [[1.0, 0.8]], atol=1e-12)  # 0.6·[3, 4] − 0.8·[1, 2]


def test_v_target_per_example_t():
    "v_target with one t per example broadcasts ᾱ over the other axes"
    ab = _np.linspace(0.99, 0.01, 10)
    x0, noise = _rng.normal(size=(3, 2, 4, 4)), _rng.normal(size=(3, 2, 4, 4))
    t = _np.array([0, 5, 9])
    v = v_target(x0, noise, t, ab)
    assert _np.shape(v) == x0.shape, f"shape {_np.shape(v)}, expected {x0.shape}"
    for i, ti in enumerate(t):
        _np.testing.assert_allclose(v[i], _np.sqrt(ab[ti]) * noise[i] - _np.sqrt(1 - ab[ti]) * x0[i], atol=1e-12)


def test_min_snr_epsilon():
    "min_snr_weights for ε-prediction: SNR 20, 1, 5 with γ = 5 → 0.25, 1, 1"
    ab = _np.array([20 / 21, 0.5, 5 / 6])  # SNR = ᾱ / (1 − ᾱ) = 20, 1, 5
    w = min_snr_weights(_np.array([0, 1, 2]), ab, gamma=5.0, prediction="epsilon")
    _np.testing.assert_allclose(w, [0.25, 1.0, 1.0], atol=1e-12)


def test_min_snr_v():
    "min_snr_weights for v-prediction divides by SNR + 1 → 5/21, 1/2, 5/6"
    ab = _np.array([20 / 21, 0.5, 5 / 6])
    w = min_snr_weights(_np.array([0, 1, 2]), ab, gamma=5.0, prediction="v_prediction")
    _np.testing.assert_allclose(w, [5 / 21, 0.5, 5 / 6], atol=1e-12)


def test_dreambooth_loss_halves():
    "dreambooth_loss: instance = first half, prior = second half; total = instance + λ · prior"
    pred = _np.zeros((4, 1, 2))
    target = _np.array([[[1.0, 1.0]], [[3.0, 3.0]], [[2.0, 2.0]], [[0.0, 0.0]]])
    total, inst, prior = dreambooth_loss(pred, target, prior_weight=1.0)
    assert abs(inst - 5.0) < 1e-12, f"instance loss {inst}, expected (1 + 9) / 2 = 5"
    assert abs(prior - 2.0) < 1e-12, f"prior loss {prior}, expected (4 + 0) / 2 = 2"
    assert abs(total - 7.0) < 1e-12, f"total {total}, expected 5 + 1 × 2 = 7"
    total, _, _ = dreambooth_loss(pred, target, prior_weight=0.5)
    assert abs(total - 6.0) < 1e-12, f"total {total}, expected 5 + 0.5 × 2 = 6"


def test_dreambooth_loss_weights():
    "dreambooth_loss with per-example weights (e.g. Min-SNR): weights multiply the per-example MSE"
    pred = _np.zeros((4, 1, 2))
    target = _np.array([[[1.0, 1.0]], [[3.0, 3.0]], [[2.0, 2.0]], [[0.0, 0.0]]])
    total, inst, prior = dreambooth_loss(pred, target, prior_weight=1.0, weights=_np.array([1.0, 0.0, 1.0, 1.0]))
    assert abs(inst - 0.5) < 1e-12, f"instance loss {inst}, expected (1·1 + 0·9) / 2 = 0.5"
    assert abs(prior - 2.0) < 1e-12, f"prior loss {prior}, expected 2"
    assert abs(total - 2.5) < 1e-12, f"total {total}, expected 2.5"


def test_textual_inversion_only_new_rows():
    "textual_inversion_step changes only the new token rows, and leaves the input table untouched"
    emb = _rng.normal(size=(6, 4))
    keep = emb.copy()
    grad = _np.ones((6, 4))  # the frozen rows get a gradient too; it must be ignored
    out = textual_inversion_step(emb, grad, [3, 5], lr=0.1)
    _np.testing.assert_allclose(emb, keep, err_msg="the input table was modified in place")
    _np.testing.assert_allclose(out[[0, 1, 2, 4]], keep[[0, 1, 2, 4]], err_msg="a frozen row changed")
    _np.testing.assert_allclose(out[[3, 5]], keep[[3, 5]] - 0.1, atol=1e-12, err_msg="new rows: emb − lr · grad")


def test_merge_by_hand():
    "merge_loras: W + s · (α / r) · B @ A; rank 1, α = 2, s = 0.5 gives [[1, 0], [2, 0]]"
    W = _np.zeros((2, 2))
    lora = {"A": _np.array([[1.0, 0.0]]), "B": _np.array([[1.0], [2.0]]), "alpha": 2.0}
    out = merge_loras(W, [lora], [0.5])
    _np.testing.assert_allclose(out, [[1.0, 0.0], [2.0, 0.0]], atol=1e-12)
    _np.testing.assert_allclose(W, _np.zeros((2, 2)), err_msg="W was modified in place")
    _np.testing.assert_allclose(merge_loras(W, [lora], [0.0]), W, err_msg="strength 0 must give W back")


def test_merge_two_and_roundtrip():
    "two LoRAs of ranks 2 and 3 add up with their own α / r; unmerge_loras restores W"
    W = _rng.normal(size=(5, 4))
    l1 = {"A": _rng.normal(size=(2, 4)), "B": _rng.normal(size=(5, 2)), "alpha": 4.0}
    l2 = {"A": _rng.normal(size=(3, 4)), "B": _rng.normal(size=(5, 3)), "alpha": 3.0}
    s = [0.8, 1.2]
    out = merge_loras(W, [l1, l2], s)
    ref = W + 0.8 * 2.0 * l1["B"] @ l1["A"] + 1.2 * 1.0 * l2["B"] @ l2["A"]
    _np.testing.assert_allclose(out, ref, atol=1e-12)
    _np.testing.assert_allclose(unmerge_loras(out, [l1, l2], s), W, atol=1e-12)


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
