# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _close(a, b, tol, what):
    a, b = _np.asarray(a, dtype=float), _np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{what}: shape {a.shape}, expected {b.shape}"
    assert _np.allclose(a, b, atol=tol, rtol=0), f"{what}: got {_np.round(a, 4).tolist()}, expected {_np.round(b, 4).tolist()}"


def _sm(x):
    x = _np.asarray(x, dtype=float)
    e = _np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _ref_dino(s, t, c, ts, tt):
    pt = _sm((t - c) / tt)
    lps = _np.log(_sm(s / ts))
    terms = [(-(pt[i] * lps[v]).sum(-1)).mean() for i in range(t.shape[0]) for v in range(s.shape[0]) if v != i]
    return float(_np.mean(terms))


def test_dino_by_hand():
    "dino_loss by hand: 2 views, 1 image, K = 2, τ_s = τ_t = 1, centre 0; teacher views [ln 3, 0] and [0, 0], student views [0, 0] and [ln 3, 0]; pair (teacher 0, student 1) → entropy of (0.75, 0.25) = 0.5623, pair (teacher 1, student 0) → ln 2 = 0.6931; mean 0.6277"
    t = _np.array([[[_math.log(3), 0.0]], [[0.0, 0.0]]])
    s = _np.array([[[0.0, 0.0]], [[_math.log(3), 0.0]]])
    # pair (teacher 0, student 1): teacher (0.75, 0.25) vs student (0.75, 0.25) → entropy 0.5623
    # pair (teacher 1, student 0): teacher (0.5, 0.5) vs student (0.5, 0.5) → ln 2 = 0.6931
    got = dino_loss(s, t, _np.zeros(2), 1.0, 1.0)
    h = -(0.75 * _math.log(0.75) + 0.25 * _math.log(0.25))
    _close(got, (h + _math.log(2)) / 2, 1e-9, "loss")


def test_dino_identical_is_entropy():
    "identical distributions: when every student view equals the teacher's output, the loss equals the teacher's entropy (cross-entropy H(p, p) = H(p))"
    K, B = 8, 5
    base = _rng.normal(size=(B, K))
    c = _rng.normal(size=K) * 0.1
    tt, ts = 0.04, 0.1
    p = _sm((base * 0.05 - c) / tt)
    t = _np.stack([base * 0.05, base * 0.05])                  # two global views, same logits
    s = _np.stack([ts * _np.log(p)] * 6)                        # student logits whose softmax at τ_s equals p
    H = float((-(p * _np.log(p)).sum(-1)).mean())
    _close(dino_loss(s, t, c, ts, tt), H, 1e-8, "loss on identical distributions")


def test_dino_pairs_skip_same_view():
    "pairs: every teacher (global) view against every OTHER student view, same view skipped, mean over pairs: 2 global + 8 local crops → 18 terms; matches a reference on random logits"
    s = _rng.normal(size=(10, 4, 16))
    t = _rng.normal(size=(2, 4, 16))
    c = _rng.normal(size=16) * 0.3
    _close(dino_loss(s, t, c, 0.1, 0.04), _ref_dino(s, t, c, 0.1, 0.04), 1e-9, "random batch")
    # if the same view were included, a student copy of the teacher view would lower the loss; check it is not counted
    s2 = s.copy()
    s2[0] = t[0]
    with_same = _np.mean([(-(_sm((t[i] - c) / 0.04) * _np.log(_sm(s2[v] / 0.1))).sum(-1)).mean() for i in range(2) for v in range(10)])
    got = dino_loss(s2, t, c, 0.1, 0.04)
    _close(got, _ref_dino(s2, t, c, 0.1, 0.04), 1e-9, "same-view pair must be skipped")
    assert abs(got - with_same) > 1e-6, "result equals the version that includes same-view pairs"


def test_dino_centre_and_temperature():
    "the centre is subtracted before the teacher softmax (adding the same number to every entry of it changes nothing); a lower τ_t sharpens the target and changes the loss"
    s = _rng.normal(size=(4, 3, 6))
    t = _rng.normal(size=(2, 3, 6))
    c = _rng.normal(size=6)
    a = dino_loss(s, t, c, 0.1, 0.04)
    _close(dino_loss(s, t, c + 5.0, 0.1, 0.04), a, 1e-9, "centre shifted by a constant")
    _close(dino_loss(s, t, c, 0.1, 0.07), _ref_dino(s, t, c, 0.1, 0.07), 1e-9, "τ_t = 0.07")
    assert abs(dino_loss(s, t, _np.zeros(6), 0.1, 0.04) - a) > 1e-6, "the centre has no effect"


def test_update_center():
    "update_center: c ← m·c + (1 − m)·mean of all teacher rows; [1, 0] with rows [3, 1], [1, 3] and m = 0.9 → [1.1, 0.2]; accepts (V, B, K) input"
    _close(update_center(_np.array([1.0, 0.0]), _np.array([[3.0, 1.0], [1.0, 3.0]]), 0.9), [1.1, 0.2], 1e-12, "hand example")
    t = _rng.normal(size=(2, 5, 7))
    c0 = _rng.normal(size=7)
    _close(update_center(c0, t, 0.9), 0.9 * c0 + 0.1 * t.reshape(-1, 7).mean(0), 1e-12, "(V, B, K) input")
    _close(update_center(c0, t, 0.0), t.reshape(-1, 7).mean(0), 1e-12, "m = 0 is the batch mean")


def test_ema_update():
    "ema_update: every tensor becomes m·teacher + (1 − m)·student; m = 1 keeps the teacher, m = 0 copies the student; the inputs are not changed"
    te = {"w": _np.array([[1.0, 2.0]]), "b": _np.array([0.0])}
    st = {"w": _np.array([[3.0, 0.0]]), "b": _np.array([1.0])}
    te0 = {k: v.copy() for k, v in te.items()}
    out = ema_update(te, st, 0.996)
    _close(out["w"], [[1.008, 1.992]], 1e-12, "w")
    _close(out["b"], [0.004], 1e-12, "b")
    _close(ema_update(te, st, 1.0)["w"], te["w"], 0, "m = 1")
    _close(ema_update(te, st, 0.0)["b"], st["b"], 0, "m = 0")
    for k in te:
        assert _np.array_equal(te[k], te0[k]), "the teacher dict was changed in place"


def test_vicreg_by_hand():
    "vicreg_loss by hand: z_a = [[0], [2]], z_b = [[0], [1]] (n = 2, d = 1): invariance (0 + 1) / 2 = 0.5; std √2 ≥ 1 → 0 and √0.5 → 1 − 0.7072; no covariance for d = 1 → 25·0.5 + 25·0.2928 = 19.82"
    got = vicreg_loss(_np.array([[0.0], [2.0]]), _np.array([[0.0], [1.0]]))
    want = 25 * 0.5 + 25 * (1 - _math.sqrt(0.5 + 1e-4))
    _close(got, want, 1e-9, "loss")


def test_vicreg_variance_zero():
    "variance term is 0 when every dimension has std ≥ γ: with λ = ν = 0 and wide embeddings the loss is exactly 0; collapsed embeddings give μ·2·(γ − √ε)"
    z = _rng.normal(size=(64, 8)) * 3.0
    assert z.std(axis=0, ddof=1).min() >= 1.0
    _close(vicreg_loss(z, z + 0.1, lam=0.0, mu=1.0, nu=0.0), 0.0, 1e-12, "variance term with std ≥ 1")
    flat = _np.ones((16, 4))
    _close(vicreg_loss(flat, flat, lam=0.0, mu=1.0, nu=0.0), 2 * (1 - _math.sqrt(1e-4)), 1e-12, "collapsed embeddings")


def test_vicreg_covariance_and_reference():
    "covariance term: 0 for uncorrelated columns, > 0 for duplicated columns; a random pair with the defaults (25, 25, 1, ε = 1e-4, γ = 1) matches a reference"
    a = _np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]) * 2
    _close(vicreg_loss(a, a, lam=0.0, mu=0.0, nu=1.0), 0.0, 1e-12, "uncorrelated columns")
    dup = _np.repeat(_rng.normal(size=(32, 1)), 3, axis=1)
    assert vicreg_loss(dup, dup, lam=0.0, mu=0.0, nu=1.0) > 0.1, "duplicated columns should be penalised"
    za, zb = _rng.normal(size=(32, 6)) * 0.7, _rng.normal(size=(32, 6))
    n, d = za.shape

    def ref(z):
        zc = z - z.mean(0)
        C = zc.T @ zc / (n - 1)
        return _np.maximum(0, 1 - _np.sqrt(z.var(0, ddof=1) + 1e-4)).mean(), ((C - _np.diag(_np.diag(C))) ** 2).sum() / d

    va, ca = ref(za)
    vb, cb = ref(zb)
    want = 25 * ((za - zb) ** 2).mean() + 25 * (va + vb) + 1 * (ca + cb)
    _close(vicreg_loss(za, zb), want, 1e-9, "defaults")


def test_masking_keep_count():
    "random_masking keeps int(n · (1 − ratio)) patches: 196 at 0.75 → 49, 196 at 0.5 → 98, 10 at 0.6 → 4; the mask has 0 = keep, 1 = removed; ratio outside [0, 1) raises ValueError"
    for n, r, keep in [(196, 0.75, 49), (196, 0.5, 98), (10, 0.6, 4), (16, 0.0, 16)]:
        ids_keep, mask, ids_restore = random_masking(n, r, _np.random.default_rng(1))
        assert len(ids_keep) == keep, f"n = {n}, ratio = {r}: kept {len(ids_keep)}, expected {keep}"
        assert _np.asarray(mask).shape == (n,) and int(_np.asarray(mask).sum()) == n - keep, "mask must have n − keep ones"
        assert (_np.asarray(mask)[ids_keep] == 0).all(), "kept patches must have mask 0"
        assert len(set(_np.asarray(ids_keep).tolist())) == keep, "kept ids must be distinct"
    for bad in (1.0, -0.1, 1.5):
        try:
            random_masking(10, bad, _np.random.default_rng(0))
        except ValueError:
            continue
        raise AssertionError(f"ratio = {bad} should raise ValueError")


def test_masking_restore_inverse():
    "ids_restore undoes the shuffle: [kept tokens, then mask tokens] gathered with ids_restore puts every kept token back at its own position and mask tokens where mask = 1; same rng seed → same result as the MAE recipe (argsort of rng.random(n))"
    n, r = 49, 0.75
    ids_keep, mask, ids_restore = random_masking(n, r, _np.random.default_rng(7))
    ids_keep, mask, ids_restore = map(_np.asarray, (ids_keep, mask, ids_restore))
    assert sorted(ids_restore.tolist()) == list(range(n)), "ids_restore must be a permutation of 0..n−1"
    x = _np.arange(n, dtype=float)
    full = _np.concatenate([x[ids_keep], -_np.ones(n - len(ids_keep))])
    back = full[ids_restore]
    assert _np.array_equal(back[mask == 0], x[mask == 0]), "kept tokens are not back in place"
    assert (back[mask == 1] == -1).all(), "mask tokens should land where mask = 1"
    shuffle = _np.argsort(_np.random.default_rng(7).random(n))
    assert _np.array_equal(ids_keep, shuffle[: int(n * (1 - r))]), "use noise = rng.random(n) once and keep the lowest-noise patches"


def test_effective_rank():
    "effective_rank (RankMe): identity 6 × 6 → 6; a rank-1 matrix → ≈ 1; two equal directions → 2; does not change when Z is scaled"
    _close(effective_rank(_np.eye(6)), 6.0, 1e-6, "identity")
    u, v = _rng.normal(size=(50, 1)), _rng.normal(size=(1, 8))
    _close(effective_rank(u @ v), 1.0, 1e-3, "rank 1")
    _close(effective_rank(_np.diag([3.0, 3.0, 0.0, 0.0])), 2.0, 1e-6, "two equal directions")
    z = _rng.normal(size=(40, 5))
    _close(effective_rank(10 * z), effective_rank(z), 1e-9, "scale")


def test_knn_by_hand():
    "knn_predict by hand: train [1, 0] (class 0), [0.6, 0.8] and [0.6, −0.8] (class 1), test [1, 0], k = 3: T = 0.07 → class 0 (e^{1/0.07} beats 2·e^{0.6/0.07}); T = 1 → class 1 (2·e^{0.6} = 3.64 > e = 2.72); an exact tie goes to the lower class index"
    tr = _np.array([[1.0, 0.0], [0.6, 0.8], [0.6, -0.8]])
    y = _np.array([0, 1, 1])
    te = _np.array([[1.0, 0.0]])
    assert int(_np.asarray(knn_predict(tr, y, te, k=3, T=0.07, n_classes=2))[0]) == 0, "T = 0.07 should give class 0"
    assert int(_np.asarray(knn_predict(tr, y, te, k=3, T=1.0, n_classes=2))[0]) == 1, "T = 1 should give class 1"
    tie = knn_predict(_np.array([[1.0, 0.0], [0.0, 1.0]]), _np.array([1, 0]), _np.array([[1.0, 1.0]]), k=2, T=0.07, n_classes=2)
    assert int(_np.asarray(tie)[0]) == 0, "a tie in class score should go to the lower class index"


def test_knn_clusters_and_norm():
    "knn_predict on 4 well-separated clusters (k = 20, T = 0.07): 100% accuracy; features are L2-normalised first (scaling a test vector changes nothing); k larger than the train set raises ValueError"
    centres = _np.eye(4) * 5
    tr = _np.concatenate([centres[c] + _rng.normal(size=(30, 4)) * 0.3 for c in range(4)])
    y = _np.repeat(_np.arange(4), 30)
    te = _np.concatenate([centres[c] + _rng.normal(size=(10, 4)) * 0.3 for c in range(4)])
    yt = _np.repeat(_np.arange(4), 10)
    pred = _np.asarray(knn_predict(tr, y, te, k=20, T=0.07, n_classes=4))
    assert pred.shape == (40,), f"shape {pred.shape}, expected (40,)"
    assert (pred == yt).all(), f"accuracy {(pred == yt).mean():.2f}, expected 1.00"
    _close(_np.asarray(knn_predict(tr, y, te * 100, k=20, T=0.07, n_classes=4)), pred, 0, "scaled test features")
    try:
        knn_predict(tr, y, te, k=1000, T=0.07, n_classes=4)
    except ValueError:
        return
    raise AssertionError("k > number of training samples should raise ValueError")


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
